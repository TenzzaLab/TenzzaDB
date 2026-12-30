// SPDX-License-Identifier: Apache-2.0
// Zero-include self-contained CUDA/ROCm HIP device runtime snippets for Whole-Stage E5 JIT.
// Emitted selectively per kernel to minimize PTX size and NVRTC/hipRTC compile time.

#include "fused_agg_snippets.hpp"
#include "jit_lane_refill.hpp"

#include <string>

namespace tenzza::jit {

const char *JitLaneRefillDeviceSource() {
    static constexpr char kSnippet[] = R"rtc(
struct LaneRefillSmem { uint32_t rows[512]; uint32_t wave_counts[8]; uint32_t count; };
__device__ __forceinline__ void initLaneRefill(LaneRefillSmem& s) {
    if (threadIdx.x == 0u) s.count = 0u;
    if (threadIdx.x < 8u) s.wave_counts[threadIdx.x] = 0u;
}
__device__ __forceinline__ void laneRefillBallot(int pred, uint32_t tid, uint32_t& wid, uint32_t& lane, uint32_t& in_off, uint32_t& wcnt, uint32_t& nw) {
#if defined(__HIP_DEVICE_COMPILE__) || defined(__HIP_PLATFORM_AMD__)
    const uint32_t ws = uint32_t(warpSize);
    const Word mask = Word(__ballot(pred));
    lane = tid & (ws - 1u);
    wid = (ws == 64u) ? (tid >> 6u) : (tid >> 5u);
    nw = (ws == 64u) ? 4u : 8u;
    const Word below = (lane == 0u) ? 0ULL : ((1ULL << lane) - 1ULL);
    in_off = uint32_t(__popcll(mask & below));
    wcnt = uint32_t(__popcll(mask));
#else
    const uint32_t mask = __ballot_sync(0xFFFFFFFFu, pred);
    lane = tid & 31u; wid = tid >> 5u; nw = 8u;
    const uint32_t below = (lane == 0u) ? 0u : ((1u << lane) - 1u);
    in_off = uint32_t(__popc(mask & below));
    wcnt = uint32_t(__popc(mask));
#endif
}
)rtc";
    return kSnippet;
}

namespace detail {

using std::string;
using std::to_string;

const char kDevTypesBase[] = R"rtc(
namespace stage {
using uint64_t = unsigned long long; using uint32_t = unsigned int;
using uint16_t = unsigned short; using uint8_t = unsigned char;
using int64_t = long long; using int32_t = int; using int16_t = short; using int8_t = signed char;
using Int = long long; using Word = unsigned long long; using Byte = unsigned char;
struct FlatColArg { const void* data; const void* valid; };
struct CompColArg { const void* d_segs; const Byte* d_payload; const Word* d_valid; const uint32_t* d_rle_prefix; uint32_t num_segs, _pad; };
struct KernelCols {
    const FlatColArg* d_flat; const CompColArg* d_comp; const Word* const* d_agg_filter;
    const uint32_t* d_sip_bloom_words; Word sip_bloom_num_blocks;
    Int sip_min_i64; Int sip_max_i64;
    uint32_t num_flat, num_comp, num_agg_filters, sip_has_zonemap;
};
)rtc";

const char kDevWideBase[] = R"rtc(
using Wide = __int128; using Bits = unsigned __int128;
struct WideRaw { Word lo; Int hi; };
__device__ __forceinline__ Wide loadWideRaw(const void* d, Word r) {
    const WideRaw w = static_cast<const WideRaw*>(d)[r];
    return Wide((Bits(Word(w.hi)) << 64u) | Bits(w.lo));
}
__device__ __forceinline__ double wideToDouble(Wide v) {
    constexpr double kTwo64 = 18446744073709551616.0;
    const Bits b = Bits(v); const Word lo = Word(b); const Int hi = Int(Word(b >> 64u));
    if (hi < 0) {
        if (hi == (-9223372036854775807LL - 1LL) && lo == 0ULL) return -9223372036854775808.0 * kTwo64;
        const Word nlo = ~lo + 1ULL, carry = (nlo == 0ULL) ? 1ULL : 0ULL;
        const Word nhi = Word(~hi) + carry;
        return -(double(nhi) * kTwo64 + double(nlo));
    }
    return double(Word(hi)) * kTwo64 + double(lo);
}
)rtc";

const char kDevA0Struct[] = "struct A0Partial { Word u0, u1, u2, u3; };\n";
const char kDevBStructs[] = "struct AggSoaSlotPtrs { Word *u64_a, *u64_b, *u64_c, *u64_d; double *f64_a; };\nstruct AggSoaDev { AggSoaSlotPtrs ptrs[8]; };\n";

const char kDevCellBase[] = R"rtc(
template<class T> struct Cell { T value; bool valid, failed; };
template<class T> __device__ __forceinline__ Cell<T> good(T v) { return {v, true, false}; }
template<class T> __device__ __forceinline__ Cell<T> missing(bool fail = false) { return {T{}, false, fail}; }
template<class T> __device__ __forceinline__ Cell<T> depend(Cell<T> r, bool f) { r.failed |= f; return r; }
struct InBitset64 { Word base, mask; bool fast; };
__device__ __forceinline__ InBitset64 buildInBitsetS(const Word* vals, uint32_t k) {
    Int mn = Int(vals[0]), mx = mn;
    for (uint32_t i = 1u; i < k; ++i) { Int v = Int(vals[i]); if (v < mn) mn = v; if (v > mx) mx = v; }
    const Word base = Word(mn), span = Word(mx) - base;
    if (span >= 64ULL) return {0ULL, 0ULL, false};
    Word m = 0ULL;
    for (uint32_t i = 0u; i < k; ++i) m |= (1ULL << uint32_t(vals[i] - base));
    return {base, m, true};
}
__device__ __forceinline__ InBitset64 buildInBitsetU(const Word* vals, uint32_t k) {
    Word mn = vals[0], mx = mn;
    for (uint32_t i = 1u; i < k; ++i) { Word v = vals[i]; if (v < mn) mn = v; if (v > mx) mx = v; }
    const Word span = mx - mn;
    if (span >= 64ULL) return {0ULL, 0ULL, false};
    Word m = 0ULL;
    for (uint32_t i = 0u; i < k; ++i) m |= (1ULL << uint32_t(vals[i] - mn));
    return {mn, m, true};
}
__device__ __forceinline__ bool evalInBitset64(const InBitset64& bs, Word v) {
    const Word d = v - bs.base;
    return (d < 64ULL) && (((bs.mask >> d) & 1ULL) != 0ULL);
}
)rtc";

const char kDevFloatBits[] = R"rtc(
__device__ __forceinline__ double asDouble(Word bits) { union { Word raw; double real; } u = {bits}; return u.real; }
__device__ __forceinline__ float asFloat(Word bits) { union { uint32_t raw; float real; } u = {uint32_t(bits)}; return (bits >> 32u) ? float(asDouble(bits)) : u.real; }
__device__ __forceinline__ Word doubleBits(double v) { union { double real; Word raw; } u = {v}; return u.raw; }
__device__ __forceinline__ uint32_t floatBits(float v) { union { float real; uint32_t raw; } u = {v}; return u.raw; }
)rtc";

const char kDevCompare[] = "template<class T> __device__ __forceinline__ int compare(T a, T b) { if (a != a) return (b != b) ? 0 : 1; return (b != b) ? -1 : ((a > b) - (a < b)); }\n";
const char kDevCanonical[] = "template<class T> __device__ __forceinline__ T canonical(T v) { if (v != v) return sizeof(T) == 4 ? T(asFloat(0x7fc00000u)) : T(asDouble(0x7ff8000000000000ULL)); return v; }\n";
const char kDevLimits[] = "template<class T> __device__ __forceinline__ constexpr Word upper() { return ~0ULL >> (64 - 8 * sizeof(T) + (T(-1) < 0)); }\ntemplate<class T> __device__ __forceinline__ constexpr Int lower() { return T(-1) < 0 ? -Int(upper<T>()) - 1 : 0; }\n";
const char kDevMagnitude[] = "__device__ __forceinline__ Word magnitude(Int v) { return v < 0 ? 0ULL - Word(v) : Word(v); }\n";
const char kDevPower10[] = "__device__ __forceinline__ Int power10(int n) { Int s = 1; while (n-- > 0) s *= 10; return s; }\n";
const char kDevNarrowRead[] = R"rtc(
__device__ __forceinline__ Word readNarrowSigned(const void* d, int w, Word r) {
    if (w == 1) return Word(Int(static_cast<const int8_t*>(d)[r]));
    if (w == 2) return Word(Int(static_cast<const int16_t*>(d)[r]));
    if (w == 4) return Word(Int(static_cast<const int32_t*>(d)[r]));
    return Word(static_cast<const Int*>(d)[r]);
}
)rtc";
const char kDevBitValid[] = "__device__ __forceinline__ bool bitValid(const Word* bits, Word r) { return !bits || (((bits[r >> 6u] >> (r & 63u)) & 1ULL) != 0ULL); }\n";
const char kDevByteValid[] = "__device__ __forceinline__ bool byteValid(const Byte* bytes, Word r) { return !bytes || (bytes[r] != 0u); }\n";

const char kDevOrderKeyF32[] = R"rtc(
__device__ __forceinline__ uint32_t floatOrderKey(float v) {
    uint32_t b = floatBits(v);
    if (((b & 0x7F800000u) == 0x7F800000u) && ((b & 0x007FFFFFu) != 0u)) return 0xFFFFFFFFu;
    if ((b & 0x7FFFFFFFu) == 0u) b = 0u;
    return b ^ ((b & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u);
}
__device__ __forceinline__ uint32_t floatMinMaxOrderKey(float v) {
    const uint32_t b = floatBits(v);
    if (((b & 0x7F800000u) == 0x7F800000u) && ((b & 0x007FFFFFu) != 0u)) return 0xFFFFFFFFu;
    return b ^ ((b & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u);
}
)rtc";
const char kDevOrderKeyF64[] = R"rtc(
__device__ __forceinline__ Word doubleOrderKey(double v) {
    Word b = doubleBits(v);
    if (((b & 0x7FF0000000000000ULL) == 0x7FF0000000000000ULL) && ((b & 0x000FFFFFFFFFFFFFULL) != 0ULL)) return ~0ULL;
    if ((b & 0x7FFFFFFFFFFFFFFFULL) == 0ULL) b = 0ULL;
    return b ^ ((b & 0x8000000000000000ULL) ? ~0ULL : 0x8000000000000000ULL);
}
__device__ __forceinline__ Word doubleMinMaxOrderKey(double v) {
    const Word b = doubleBits(v);
    if (((b & 0x7FF0000000000000ULL) == 0x7FF0000000000000ULL) && ((b & 0x000FFFFFFFFFFFFFULL) != 0ULL)) return ~0ULL;
    return b ^ ((b & 0x8000000000000000ULL) ? ~0ULL : 0x8000000000000000ULL);
}
)rtc";

const char kDevHash[] = R"rtc(
__device__ __forceinline__ Word splitMix64(Word x) {
    x += 0x9E3779B97F4A7C15ULL; x = (x ^ (x >> 30u)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27u)) * 0x94D049BB133111EBULL; return x ^ (x >> 31u);
}
__device__ __forceinline__ Word combineHash64(Word s, Word v) { return splitMix64(s ^ (v + 0x9E3779B97F4A7C15ULL + (s << 6u) + (s >> 2u))); }
)rtc";

const char kDevSipBloom[] = R"rtc(
__device__ __forceinline__ bool sipBloomTest(const uint32_t* words, Word num_blocks, Word kh) {
    if (!words || num_blocks == 0ULL) return true;
    Word h = combineHash64(0x243F6A8885A308D3ULL, kh);
    if (h == 0ULL) h = 1ULL;
    const uint32_t* base = words + (h % num_blocks) * 16ULL;
    const Word h2 = splitMix64(h ^ 0xA24BAED4963EE407ULL);
    const uint32_t b0 = uint32_t(h & 511ULL), b1 = uint32_t((h >> 16u) & 511ULL);
    const uint32_t b2 = uint32_t(h2 & 511ULL), b3 = uint32_t((h2 >> 16u) & 511ULL);
    return (((base[b0 >> 5u] >> (b0 & 31u)) & 1u) != 0u) &&
           (((base[b1 >> 5u] >> (b1 & 31u)) & 1u) != 0u) &&
           (((base[b2 >> 5u] >> (b2 & 31u)) & 1u) != 0u) &&
           (((base[b3 >> 5u] >> (b3 & 31u)) & 1u) != 0u);
}
)rtc";

const char kDevAtomicAddU64[] = "__device__ __forceinline__ Word atomicAddU64(Word* p, Word v) { return atomicAdd(reinterpret_cast<unsigned long long*>(p), (unsigned long long)v); }\n";
const char kDevAtomicCasOr[] = R"rtc(
__device__ __forceinline__ Word atomicCasU64(Word* p, Word e, Word d) { return atomicCAS(reinterpret_cast<unsigned long long*>(p), (unsigned long long)e, (unsigned long long)d); }
__device__ __forceinline__ Word atomicOrU64(Word* p, Word v) { return atomicOr(reinterpret_cast<unsigned long long*>(p), (unsigned long long)v); }
)rtc";

const char kDevAtomicMinMax[] = R"rtc(
__device__ __forceinline__ void atomicMinU64(Word* p, Word v) {
    if (v >= *reinterpret_cast<const volatile Word*>(p)) return;
#if (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 350) || defined(__HIP_DEVICE_COMPILE__)
    atomicMin(reinterpret_cast<unsigned long long*>(p), (unsigned long long)v);
#else
    auto* u = reinterpret_cast<unsigned long long*>(p); unsigned long long cur = *u;
    while (v < cur) { unsigned long long prev = atomicCAS(u, cur, (unsigned long long)v); if (prev == cur) break; cur = prev; }
#endif
}
__device__ __forceinline__ void atomicMaxU64(Word* p, Word v) {
    if (v <= *reinterpret_cast<const volatile Word*>(p)) return;
#if (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 350) || defined(__HIP_DEVICE_COMPILE__)
    atomicMax(reinterpret_cast<unsigned long long*>(p), (unsigned long long)v);
#else
    auto* u = reinterpret_cast<unsigned long long*>(p); unsigned long long cur = *u;
    while (v > cur) { unsigned long long prev = atomicCAS(u, cur, (unsigned long long)v); if (prev == cur) break; cur = prev; }
#endif
}
)rtc";

const char kDevAtomicMinMaxI128[] = R"rtc(
__device__ __noinline__ void atomicMinMaxI128(Word* p_hi, Word* p_lo, Word* p_lock, Word* p_cnt, Word vlo, Int vhi, bool is_min) {
    const Word ord_hi = Word(vhi) ^ 0x8000000000000000ULL;
    if (*reinterpret_cast<const volatile Word*>(p_cnt) != 0ULL) {
        __threadfence();
        const Word cur_hi = *reinterpret_cast<const volatile Word*>(p_hi);
        if (is_min ? (ord_hi > cur_hi) : (ord_hi < cur_hi)) return;
    }
    bool pending = true;
#if defined(__HIP_DEVICE_COMPILE__) || defined(__HIP_PLATFORM_AMD__)
    const uint32_t lane = threadIdx.x & (uint32_t(warpSize) - 1u);
    while (unsigned long long m = __ballot(pending ? 1 : 0)) {
        const uint32_t winner = uint32_t(__ffsll(static_cast<long long>(m)) - 1);
        if (lane == winner) {
            while (atomicCasU64(p_lock, 0ULL, 1ULL) != 0ULL) {}
            __threadfence();
            const Word cnt = *reinterpret_cast<const volatile Word*>(p_cnt);
            const Word cur_hi = *reinterpret_cast<const volatile Word*>(p_hi);
            const Word cur_lo = *reinterpret_cast<const volatile Word*>(p_lo);
            if (cnt == 0ULL || (is_min ? (ord_hi < cur_hi || (ord_hi == cur_hi && vlo < cur_lo))
                                       : (ord_hi > cur_hi || (ord_hi == cur_hi && vlo > cur_lo)))) {
                *reinterpret_cast<volatile Word*>(p_hi) = ord_hi;
                *reinterpret_cast<volatile Word*>(p_lo) = vlo;
                if (cnt == 0ULL) {
                    __threadfence();
                    *reinterpret_cast<volatile Word*>(p_cnt) = 1ULL;
                }
                __threadfence();
            }
            atomicExch(reinterpret_cast<unsigned long long*>(p_lock), 0ULL);
            pending = false;
        }
    }
#else
    const uint32_t lane = threadIdx.x & 31u;
    while (uint32_t m = __ballot_sync(__activemask(), pending ? 1 : 0)) {
        const uint32_t winner = uint32_t(__ffs(static_cast<int>(m)) - 1);
        if (lane == winner) {
            while (atomicCasU64(p_lock, 0ULL, 1ULL) != 0ULL) {}
            __threadfence();
            const Word cnt = *reinterpret_cast<const volatile Word*>(p_cnt);
            const Word cur_hi = *reinterpret_cast<const volatile Word*>(p_hi);
            const Word cur_lo = *reinterpret_cast<const volatile Word*>(p_lo);
            if (cnt == 0ULL || (is_min ? (ord_hi < cur_hi || (ord_hi == cur_hi && vlo < cur_lo))
                                       : (ord_hi > cur_hi || (ord_hi == cur_hi && vlo > cur_lo)))) {
                *reinterpret_cast<volatile Word*>(p_hi) = ord_hi;
                *reinterpret_cast<volatile Word*>(p_lo) = vlo;
                if (cnt == 0ULL) {
                    __threadfence();
                    *reinterpret_cast<volatile Word*>(p_cnt) = 1ULL;
                }
                __threadfence();
            }
            atomicExch(reinterpret_cast<unsigned long long*>(p_lock), 0ULL);
            pending = false;
        }
    }
#endif
}
)rtc";

const char kDevAtomicF64[] = R"rtc(
__device__ __forceinline__ void atomicAddF64(double* p, double v) {
#if (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 600) || defined(__HIP_DEVICE_COMPILE__)
    atomicAdd(p, v);
#else
    auto* u = reinterpret_cast<unsigned long long*>(p); unsigned long long cur = *u, ass;
    do { ass = cur; cur = atomicCAS(u, ass, doubleBits(asDouble(ass) + v)); } while (cur != ass);
#endif
}
)rtc";

const char kDevAtomicI192[] = R"rtc(
__device__ __forceinline__ void atomicAddI192(Word* lo_p, Word* hi_p, Word* ext_p, Word vlo, Int vhi, Word vext) {
    const Word old_lo = atomicAddU64(lo_p, vlo), c0 = ((old_lo + vlo) < old_lo) ? 1ULL : 0ULL, vhi_u = Word(vhi);
    Word c1 = 0ULL;
    if (vhi_u != 0ULL) { const Word oh = atomicAddU64(hi_p, vhi_u); if ((oh + vhi_u) < oh) c1 += 1ULL; }
    if (c0 != 0ULL) { if (atomicAddU64(hi_p, 1ULL) == ~0ULL) c1 += 1ULL; }
    if (vext + c1 != 0ULL) atomicAddU64(ext_p, vext + c1);
}
)rtc";

const char kDevIntArith[] = R"rtc(
template<class T, int Op> __device__ __forceinline__ Cell<T> arithmetic(T lhs, T rhs) {
    constexpr Word high = upper<T>(); constexpr Int low = lower<T>();
    if constexpr (Op == 6 || Op == 27 || Op == 28) {
        if (!rhs) return missing<T>();
        if constexpr (T(-1) < 0) { if (lhs == T(low) && rhs == T(-1)) return Op == 28 ? good(T(0)) : missing<T>(true); }
        return good(T(Op == 28 ? lhs % rhs : lhs / rhs));
    } else {
        Word left = Word(lhs), right = Word(rhs); bool ovf = false;
        if constexpr (T(-1) < 0) {
            if constexpr (Op == 3) ovf = rhs < 0 ? lhs < low - rhs : lhs > Int(high) - rhs;
            else if constexpr (Op == 4) ovf = rhs < 0 ? lhs > Int(high) + rhs : lhs < low + rhs;
            else { __int128 p = __int128(lhs) * __int128(rhs); ovf = (p < __int128(low) || p > __int128(high)); }
        } else {
            if constexpr (Op == 3) ovf = left > high - right;
            else if constexpr (Op == 4) ovf = left < right;
            else { unsigned __int128 p = (unsigned __int128)(left) * (unsigned __int128)(right); ovf = (p > (unsigned __int128)(high)); }
        }
        return ovf ? missing<T>(true) : good(T(Op == 3 ? left + right : Op == 4 ? left - right : left * right));
    }
}
)rtc";

const char kDevCasts[] = R"rtc(
template<class Dest, class Src> __device__ __forceinline__ Cell<Dest> convert(Src val, bool strict) {
    if constexpr (Dest(0.5) != 0) {
        Dest r = Dest(val);
        if (isfinite(double(val)) && !isfinite(double(r))) return missing<Dest>(strict);
        return good(r);
    } else {
        constexpr Int low = lower<Dest>(); constexpr Word high = upper<Dest>();
        if constexpr (Src(0.5) != 0) {
            double real = double(val), lim = double(high) + 1.0;
            if (!(real >= double(low) && real < lim)) return missing<Dest>(strict);
            double rd = nearbyint(real);
            return good(rd == lim ? Dest(low) : Dest(rd));
        } else {
            if (val < 0 ? Int(val) < low : Word(val) > high) return missing<Dest>(strict);
            return good(Dest(val));
        }
    }
}
)rtc";

const char kDevLogicalCasts[] = R"rtc(
__device__ __forceinline__ double roundHalfAway(double v) { return (v >= 0.0) ? floor(v + 0.5) : ceil(v - 0.5); }
__device__ __forceinline__ double decFactorF64(int s) { return s <= 18 ? double(power10(s)) : 1e19 * double(power10(s - 19)); }
template<class Flt> __device__ __forceinline__ Flt decToFloat(Int v, int sc) {
    const Int exact = sizeof(Flt) == 4 ? (1LL << 24) : (1LL << 53), dv = power10(sc);
    return (!sc || (v >= -exact && v <= exact)) ? Flt(v) / Flt(dv) : (Flt(v / dv) + Flt(v % dv) / Flt(dv));
}
__device__ __forceinline__ bool decScaleRoundI64(Int v, int ss, int ds, Int& out) {
    if (ss == ds) { out = v; return true; }
    if (ds > ss) {
        int d = ds - ss; if (d > 18) { if (v != 0) return false; out = 0; return true; }
        Int f = power10(d);
        if (v != 0 && magnitude(v) > (0x7FFFFFFFFFFFFFFFULL + (v < 0)) / Word(f)) return false;
        out = Int(Word(v) * Word(f)); return true;
    }
    int drop = ss - ds; if (drop > 18) { out = 0; return true; }
    Word dv = Word(power10(drop)), mag = magnitude(v), q = mag / dv, r = mag % dv;
    bool neg = v < 0; if (r >= (dv >> 1u)) q += 1ULL;
    if (q > (0x7FFFFFFFFFFFFFFFULL + neg)) return false;
    out = neg ? Int(0ULL - q) : Int(q); return true;
}
template<class Dest, class Src> __device__ __forceinline__ Cell<Dest> convertLogical(Src raw_v, Word meta, int src_dt, int dst_dt, bool is_try) {
    const int sdom = int(meta & 255u), ddom = int((meta >> 8u) & 255u), sw = int((meta >> 16u) & 255u),
              ss = int((meta >> 24u) & 255u), dw = int((meta >> 32u) & 255u), ds = int((meta >> 40u) & 255u);
    const bool throws = !is_try || (sdom >= 4 && ((sdom == 2 && ddom >= 4) || (sdom >= 4 && ddom >= 2)));
    if (sdom == 8) { Word b = Word(raw_v); return good(Dest(b + (((b & 0xFFFFFFULL) * 1000000ULL) << 24u))); }
    if (sdom >= 2 || ddom >= 2) {
        const Int x = Int(raw_v), inf = (sdom == 2) ? 2147483647LL : 9223372036854775807LL;
        if (x == inf || x == -inf) {
            if (ddom == 3 || (sdom == 5 && ddom == 2)) return missing<Dest>(throws);
            Int bnd = (ddom == 2) ? 2147483647LL : 9223372036854775807LL;
            return good(Dest(x < 0 ? -bnd : bnd));
        }
        Int us = x, fac = (sdom == 2) ? 86400000000LL : (sdom == 4) ? 1000000LL : (sdom == 5) ? 1000LL : 1LL;
        if (sdom == 7) us = x / 1000LL;
        else if (fac != 1) {
            if (x != 0 && magnitude(x) > (0x7FFFFFFFFFFFFFFFULL + (x < 0)) / Word(fac)) return missing<Dest>(throws);
            us = Int(Word(x) * Word(fac));
        }
        Int res = us;
        if (ddom == 2) res = us / 86400000000LL - (us % 86400000000LL < 0);
        else if (ddom == 3) { Int r = us % 86400000000LL; res = r < 0 ? r + 86400000000LL : r; }
        else if (ddom == 7) {
            if (us != 0 && magnitude(us) > (0x7FFFFFFFFFFFFFFFULL + (us < 0)) / 1000ULL) return missing<Dest>(throws);
            res = Int(Word(us) * 1000ULL);
        } else if (ddom == 5 || ddom == 4) { Int tw = us / (ddom == 5 ? 500LL : 500000LL); res = (tw + (tw < 0 ? -1 : 1)) / 2; }
        return good(Dest(res));
    }
    if (src_dt == 8 || src_dt == 9) {
        double lim = decFactorF64(dw), sc = roundHalfAway(double(raw_v) * decFactorF64(ds));
        if (!(sc > -lim && sc < lim)) return missing<Dest>(throws);
        if (src_dt == 8) sc = float(sc);
        return good(Dest(Int(sc)));
    }
    if (src_dt == 10 && ds == dw) return good(Dest(raw_v != 0));
    if (src_dt >= 4 && src_dt <= 7 && Word(raw_v) > 9223372036854775807ULL) return missing<Dest>(throws);
    Int val = Int(raw_v);
    if (dst_dt == 10) return good(Dest(val != 0));
    if (dst_dt == 9) return good(Dest(decToFloat<double>(val, ss)));
    if (dst_dt == 8) return good(Dest(decToFloat<float>(val, ss)));
    if (ddom == 1 && ss > ds && sw >= dw + ss - ds) {
        Word mag = magnitude(val), u = Word(power10(ss)), lim = Word(power10(dw + ss - ds));
        if (mag >= lim || (mag % u >= u / 2 && mag >= lim - u)) return missing<Dest>(throws);
    }
    Int adj = val;
    if (!decScaleRoundI64(val, ss, ds, adj)) return missing<Dest>(throws);
    if (ddom == 1) { Int lim = power10(dw); if (adj <= -lim || adj >= lim) return missing<Dest>(throws); return good(Dest(adj)); }
    return convert<Dest>(adj, throws);
}
)rtc";

const char kDevRounding[] = R"rtc(
template<class T> __device__ __forceinline__ T roundedValue(T v, Int d) {
    if constexpr (T(0.5) != 0) {
        double r = double(v), f = pow(10.0, fabs(double(d)));
        double res = d < 0 ? round(r / f) * f : round(r * f) / f;
        return isfinite(res) ? T(res) : (d < 0 ? T(0) : v);
    } else {
        if (d >= 0 || T(-1) > 0) return v;
        if (d <= -19) return 0;
        Int f = power10(int(-d)), adj = (v < 0 ? -f : f) / 2;
        return T(Word(Int(Word(v) + Word(adj)) / f) * Word(f));
    }
}
)rtc";

// Full INT128 / DECIMAL(38,s) checked arithmetic using pure 64-bit divModBits (zero __udivti3 on ROCm hipRTC!).
const char kDevDecimal[] = R"rtc(
constexpr Bits signBit = Bits(1) << 127;
__device__ __forceinline__ Bits absoluteWide(Wide v) { return v < 0 ? Bits(0) - Bits(v) : Bits(v); }
__device__ __forceinline__ Bits factor10(int n) { Bits s = 1; while (n-- > 0) s *= 10; return s; }
__device__ __noinline__ Bits divModBits(Bits num, Bits den, Bits& rem) {
    if (((num | den) >> 64) == 0) { Word n64 = Word(num), d64 = Word(den); rem = Bits(n64 % d64); return Bits(n64 / d64); }
    Bits q = 0, r = 0;
    #pragma unroll 1
    for (int bit = 127; bit >= 0; --bit) { r = (r << 1) | ((num >> bit) & Bits(1)); if (r >= den) { r -= den; q |= (Bits(1) << bit); } }
    rem = r; return q;
}
__device__ __forceinline__ Bits divBits(Bits num, Bits den) { Bits r = 0; return divModBits(num, den, r); }
__device__ __forceinline__ Cell<Wide> int128DivMod(Wide lhs, Wide rhs, bool is_mod) {
    if (rhs == 0) return missing<Wide>();
    if (lhs == Wide(signBit) && rhs == Wide(-1)) return is_mod ? good(Wide(0)) : missing<Wide>(true);
    const Bits l = absoluteWide(lhs), r = absoluteWide(rhs);
    Bits rem = 0; const Bits q = divModBits(l, r, rem);
    if (is_mod) return good(lhs < 0 ? Wide(Bits(0) - rem) : Wide(rem));
    const bool neg = (lhs < 0) != (rhs < 0);
    return good(neg ? Wide(Bits(0) - q) : Wide(q));
}
template<class Dest> __device__ __forceinline__ Cell<Dest> narrow(Wide v) {
    if constexpr (sizeof(Dest) < 16) {
        if (v < lower<Dest>() || v > Wide(upper<Dest>())) return missing<Dest>(true);
    }
    return good(Dest(v));
}
template<class Dest> __device__ __forceinline__ Cell<Dest> fixed(int op, Wide lhs, Wide rhs, int width, int shift) {
    Bits left = absoluteWide(lhs), right = absoluteWide(rhs), result = 0;
    const bool negative = (lhs < 0) != (rhs < 0);
    if (op == 3 || op == 4) {
        result = (op == 3) ? (Bits(lhs) + Bits(rhs)) : (Bits(lhs) - Bits(rhs));
        if (negative == (op == 4) && (Wide(result) < 0) != (lhs < 0)) return missing<Dest>(true);
    } else if (op == 5) {
        const Bits lim = (signBit - 1) + (negative ? Bits(1) : Bits(0));
        const Word lh = Word(left >> 64u), rh = Word(right >> 64u);
        Bits prod = 0;
        if ((lh | rh) == 0ULL) {
            prod = left * right;
            if (prod > lim) return missing<Dest>(true);
        } else if (lh != 0ULL && rh != 0ULL) {
            return missing<Dest>(true);
        } else {
            const Word ahi = (lh != 0ULL) ? lh : rh;
            const Word alo = (lh != 0ULL) ? Word(left) : Word(right);
            const Word blo = (lh != 0ULL) ? Word(right) : Word(left);
            const Bits p_lo = Bits(alo) * Bits(blo);
            const Bits p_mid = Bits(ahi) * Bits(blo) + Bits(Word(p_lo >> 64u));
            if ((p_mid >> 64u) != 0) return missing<Dest>(true);
            prod = (p_mid << 64u) | Bits(Word(p_lo));
            if (prod > lim) return missing<Dest>(true);
        }
        result = negative ? (Bits(0) - prod) : prod;
    } else {
        if (!right) return missing<Dest>();
        if (shift > 0) { if (left && (shift > 38 || left > divBits(signBit - 1, factor10(shift)))) return missing<Dest>(true); if (left) left *= factor10(shift); }
        else if (shift < 0) { if (shift < -38 || right > divBits(signBit - 1, factor10(-shift))) return good(Dest(0)); right *= factor10(-shift); }
        const Bits q = divBits(left, right); if (q > signBit - 1 + negative) return missing<Dest>(true);
        result = negative ? (Bits(0) - q) : q;
    }
    if (width && absoluteWide(Wide(result)) >= factor10(width)) return missing<Dest>(true);
    return narrow<Dest>(Wide(result));
}
template<class Dest> __device__ __forceinline__ Cell<Dest> quantize(Wide val, Int d, int w, unsigned sc, unsigned enc, bool near) {
    constexpr unsigned places = sizeof(Dest) == 16 ? 38u : 18u;
    unsigned tgt = enc ? enc - 1u : d <= 0 ? 0u : d >= Int(sc) ? sc : unsigned(d);
    if (sc > places || tgt > places) return missing<Dest>(true);
    if (d < 0 && d <= Int(sc) - w) return good(Dest(0));
    int kept = d > Int(sc) ? int(sc) : int(d), drop = int(sc) - kept;
    if (drop > int(places)) return good(Dest(0));
    const bool neg = val < 0;
    Bits dv = factor10(drop), rem = 0;
    Bits q = divModBits(absoluteWide(val), dv, rem);
    if (near && drop && rem >= (dv >> 1u)) q += 1;
    Wide res = neg ? Wide(Bits(0) - q) : Wide(q);
    int sh = int(tgt) - kept;
    if (sh > 0 && res) { if (sh > int(places)) return missing<Dest>(true); return fixed<Dest>(5, res, Wide(factor10(sh)), 0, 0); }
    else if (sh < 0) { const bool rn = res < 0; Bits rq = divBits(absoluteWide(res), factor10(-sh)); res = rn ? Wide(Bits(0) - rq) : Wide(rq); }
    return narrow<Dest>(res);
}
)rtc";

const char kDevCalendar[] = R"rtc(
constexpr Int dayUnit = 86400000000LL, timeMax = 9223372036854775807LL, dateMax = 2147483647LL;
__device__ __forceinline__ Int divideDown(Int v, Int u) { return v / u - (v % u < 0); }
__device__ __forceinline__ Int positiveMod(Int v, Int u) { Int r = v % u; return r < 0 ? r + u : r; }
struct Civil { Int year, month, day; };
__device__ __forceinline__ Civil civil(Int days) {
    const Int z = days + 719468LL;
    Int era;
    unsigned int off;
    if (z >= 0) {
        const Word uz = static_cast<Word>(z);
        const Word ue = uz / 146097ULL;
        era = static_cast<Int>(ue);
        off = static_cast<unsigned int>(uz - ue * 146097ULL);
    } else {
        era = divideDown(z, 146097LL);
        off = static_cast<unsigned int>(z - era * 146097LL);
    }
    const unsigned int y = (off - off / 1460u + off / 36524u - off / 146096u) / 365u;
    const unsigned int ord = off - (365u * y + y / 4u - y / 100u);
    const unsigned int idx = (5u * ord + 2u) / 153u;
    const unsigned int day = ord - (153u * idx + 2u) / 5u + 1u;
    const unsigned int mon = idx < 10u ? (idx + 3u) : (idx - 9u);
    return {Int(y) + 400LL * era + Int(idx >= 10u), Int(mon), Int(day)};
}
__device__ __forceinline__ Int daysFrom(Int y, Int m, Int d) {
    y -= m <= 2;
    Int era;
    unsigned int off;
    if (y >= 0) {
        const Word uy = static_cast<Word>(y);
        const Word ue = uy / 400ULL;
        era = static_cast<Int>(ue);
        off = static_cast<unsigned int>(uy - ue * 400ULL);
    } else {
        era = divideDown(y, 400LL);
        off = static_cast<unsigned int>(y - 400LL * era);
    }
    const unsigned int mp = static_cast<unsigned int>(m > 2 ? (m - 3) : (m + 9));
    return era * 146097LL + Int(365u * off + off / 4u - off / 100u + (153u * mp + 2u) / 5u) + d - 719469LL;
}
__device__ __forceinline__ Int lengthOfMonth(Int y, Int m) { return daysFrom(y + (m == 12), m == 12 ? 1 : m + 1, 1) - daysFrom(y, m, 1); }
template<class Dest> __device__ __forceinline__ Cell<Dest> makeDate(Int y, Int m, Int d) {
    if (y < -6000000 || y > 6000000 || m < 1 || m > 12 || d < 1 || d > lengthOfMonth(y, m)) return missing<Dest>(true);
    Int days = daysFrom(y, m, d); return magnitude(days) >= Word(dateMax) ? missing<Dest>(true) : good(Dest(days));
}
template<class Dest, class Src> __device__ __forceinline__ Cell<Dest> temporal(int op, Src input, Int months = 0) {
    constexpr bool is_date = (sizeof(Src) == 4); constexpr Int limit = is_date ? dateMax : timeMax;
    const Int raw = input;
    if (magnitude(raw) >= Word(limit)) {
        if (op == 18 || op == 20 || (op >= 46 && op <= 54)) return missing<Dest>();
        Int b = sizeof(Dest) == 4 ? dateMax : timeMax;
        return good(Dest(raw > 0 ? b : -b - (raw < -limit && !(op == 83 && is_date && sizeof(Dest) == 8))));
    }
    if (op == 54) return good(Dest(is_date ? double(raw) * 86400.0 : double(raw) / 1e6));
    if (op == 39) {
        if (is_date) return good(Dest(Int(Word(raw) * Word(dayUnit))));
        if (raw >= 0) { const Word u = static_cast<Word>(raw); return good(Dest(Int((u / 1000000ULL) * 1000000ULL))); }
        return good(Dest(Int(Word(divideDown(raw, 1000000LL)) * 1000000ULL)));
    }
    if (op == 19) {
        if (is_date) return good(Dest(Int(Word(raw) * Word(dayUnit))));
        if (raw >= 0) { const Word u = static_cast<Word>(raw); return good(Dest(Int((u / 60000000ULL) * 60000000ULL))); }
        return good(Dest(Int(Word(divideDown(raw, 60000000LL)) * 60000000ULL)));
    }
    if (op == 40) {
        if (is_date) return good(Dest(Int(Word(raw) * Word(dayUnit))));
        if (raw >= 0) { const Word u = static_cast<Word>(raw); return good(Dest(Int((u / 3600000000ULL) * 3600000000ULL))); }
        return good(Dest(Int(Word(divideDown(raw, 3600000000LL)) * 3600000000ULL)));
    }
    Int days = raw, clock = 0;
    if (!is_date) {
        if (raw >= 0) {
            const Word u = static_cast<Word>(raw);
            const Word ud = u / 86400000000ULL;
            days = static_cast<Int>(ud);
            clock = static_cast<Int>(u - ud * 86400000000ULL);
        } else {
            const Int q = raw / dayUnit;
            const Int r = raw - q * dayUnit;
            days = q - (r < 0);
            clock = (r < 0) ? (r + dayUnit) : r;
        }
    }
    if (op == 41 || op == 55) return good(Dest(days));
    if (op == 46) return good(Dest((static_cast<Word>(clock) / 1000000ULL) % 60ULL));
    if (op == 20) return good(Dest((static_cast<Word>(clock) / 60000000ULL) % 60ULL));
    if (op == 47) return good(Dest(static_cast<Word>(clock) / 3600000000ULL));
    if (op == 51) { const Int d4 = days + 4; return good(Dest(d4 >= 0 ? Int(static_cast<Word>(d4) % 7ULL) : positiveMod(d4, 7))); }
    Int mon = days - positiveMod(days + 3, 7), thu = mon + 3;
    if (op == 42) return good(Dest(sizeof(Dest) == 4 ? mon : Int(Word(mon) * dayUnit)));
    if (op == 53) return good(Dest((thu - daysFrom(civil(thu).year, 1, 1)) / 7 + 1));
    Civil p = civil(days);
    if (op == 83) {
        if (magnitude(months) > 150000000ULL) return missing<Dest>(true);
        Int idx = months + p.month - 1, y = p.year + divideDown(idx, 12), m = positiveMod(idx, 12) + 1;
        Int last = lengthOfMonth(y, m), nxt = daysFrom(y, m, p.day > last ? last : p.day);
        if (magnitude(nxt) >= Word(dateMax)) return missing<Dest>(true);
        if (is_date && sizeof(Dest) == 4) return good(Dest(nxt));
        if (nxt < -timeMax / dayUnit || nxt > (timeMax - 1 - clock) / dayUnit) return missing<Dest>(true);
        return good(Dest(sizeof(Dest) == 4 ? nxt : nxt * dayUnit + clock));
    }
    if (op >= 43 && op <= 45) { Int m = op == 43 ? p.month : op == 44 ? (p.month - 1) / 3 * 3 + 1 : 1; Int st = daysFrom(p.year, m, 1); return good(Dest(sizeof(Dest) == 4 ? st : Int(Word(st) * dayUnit))); }
    return good(Dest(op == 18 ? p.year : op == 48 ? p.day : op == 49 ? p.month : op == 50 ? (p.month - 1) / 3 + 1 : (days - daysFrom(p.year, 1, 1) + 1)));
}
)rtc";

namespace {

constexpr char kDevCompCore[] = R"rtc(
struct FixedCompSegDesc {
    Word row_start; uint32_t row_count; int32_t encoding;
    uint8_t src_width, is_signed, seg_has_null, valid_kind;
    Int const_val, min_val, max_val; Word payload_off;
    uint32_t payload_bytes, aux_off, entry_count, rle_prefix_off;
    Word valid_off; uint32_t valid_bytes, has_minmax;
};
__device__ __forceinline__ uint16_t compU16(const Byte* p) {
    if ((reinterpret_cast<Word>(p) & 1ULL) == 0ULL) return *reinterpret_cast<const uint16_t*>(p);
    return uint16_t(p[0]) | uint16_t(uint16_t(p[1]) << 8u);
}
__device__ __forceinline__ uint32_t compU32(const Byte* p) {
    if ((reinterpret_cast<Word>(p) & 3ULL) == 0ULL) return *reinterpret_cast<const uint32_t*>(p);
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8u) | (uint32_t(p[2]) << 16u) | (uint32_t(p[3]) << 24u);
}
__device__ __forceinline__ Word compU64(const Byte* p) {
    if ((reinterpret_cast<Word>(p) & 7ULL) == 0ULL) return *reinterpret_cast<const Word*>(p);
    return Word(compU32(p)) | (Word(compU32(p + 4u)) << 32u);
}
__device__ __forceinline__ Word compReadRaw(const Byte* p, Byte w) { return w == 1u ? Word(p[0]) : w == 2u ? Word(compU16(p)) : w == 4u ? Word(compU32(p)) : compU64(p); }
__device__ __forceinline__ Word compExtend(Word raw, Byte w, Byte sgn) {
    if (w == 1u) return sgn ? Word(Int(int8_t(raw))) : (raw & 0xFFULL);
    if (w == 2u) return sgn ? Word(Int(int16_t(raw))) : (raw & 0xFFFFULL);
    if (w == 4u) return sgn ? Word(Int(int32_t(raw))) : (raw & 0xFFFFFFFFULL);
    return raw;
}
__device__ __noinline__ uint32_t compFindSeg(const FixedCompSegDesc* segs, uint32_t n, Word row) {
    uint32_t lo = 0u, hi = n;
    #pragma unroll 1
    while (lo + 1u < hi) { uint32_t m = lo + ((hi - lo) >> 1u); if (segs[m].row_start <= row) lo = m; else hi = m; }
    return lo;
}
)rtc";

constexpr char kDevCompValid[] = R"rtc(
__device__ __forceinline__ bool compSegValid(const FixedCompSegDesc& seg, const Word* dv, uint32_t lr) {
    if (seg.valid_kind == 0u) return true;
    if (seg.valid_kind == 1u) return false;
    return !dv || (((dv[(seg.valid_off >> 3u) + (lr >> 6u)] >> (lr & 63u)) & 1ULL) != 0ULL);
}
)rtc";

constexpr char kDevCompRle[] = R"rtc(
__device__ __noinline__ uint32_t compFindRle(const uint32_t* pre, uint32_t n, uint32_t lr) {
    uint32_t lo = 1u, hi = n;
    #pragma unroll 1
    while (lo < hi) { uint32_t m = lo + ((hi - lo) >> 1u); if (pre[m] <= lr) lo = m + 1u; else hi = m; }
    return lo > 0u ? lo - 1u : 0u;
}
)rtc";

constexpr char kDevCompBpBody[] = R"rtc(Word compExtractBp(const Byte* pk, uint32_t gi, uint32_t bw) {
    if (bw == 0u) return 0ULL;
    const Byte* sb = pk + Word(gi >> 5u) * 4ULL * bw;
    const uint32_t bp = (gi & 31u) * bw, wi = bp >> 5u, sh = bp & 31u;
    Word v = Word(compU32(sb + wi * 4u)) >> sh;
    if (sh + bw > 32u) v |= Word(compU32(sb + (wi + 1u) * 4u)) << (32u - sh);
    if (sh + bw > 64u) v |= Word(compU32(sb + (wi + 2u) * 4u)) << (64u - sh);
    return bw < 64u ? (v & ((1ULL << bw) - 1ULL)) : v;
}
__device__ __forceinline__ Word compExtractBpSmem(const uint32_t* pk, uint32_t sub_off, uint32_t lane, uint32_t bw) {
    if (bw == 0u) return 0ULL;
    const uint32_t bp = lane * bw, wi = sub_off + (bp >> 5u), sh = bp & 31u;
    Word v = Word(pk[wi]) >> sh;
    if (sh + bw > 32u) v |= Word(pk[wi + 1u]) << (32u - sh);
    if (sh + bw > 64u) v |= Word(pk[wi + 2u]) << (64u - sh);
    return bw < 64u ? (v & ((1ULL << bw) - 1ULL)) : v;
}
)rtc";

constexpr char kDevCompBpHelper[] = R"rtc(
__device__ __noinline__ Word compDecodeBpNonDelta(const Byte* sb, Byte mode, uint32_t off, uint32_t gi, Byte w, Byte sgn) {
    const Byte* gp = sb + off;
    const Word f = compReadRaw(gp, w);
    Word raw = f;
    if (mode != 2u) {
        const Word p1 = compReadRaw(gp + w, w);
        if (mode == 3u) raw = p1 * Word(gi) + f;
        else { uint32_t bw = uint32_t(p1); if (bw > uint32_t(w) * 8u) bw = uint32_t(w) * 8u; raw = compExtractBp(gp + 2u * w, gi, bw) + f; }
    }
    return compExtend(raw, w, sgn);
}
)rtc";

} // namespace

void EmitCompCacheSupport(string &src, const CompEmitConfig &cfg) {
    src += kDevCompCore;
    if (cfg.need_null) src += kDevCompValid;
    if (cfg.need_rle) src += kDevCompRle;
    if (cfg.need_bp) {
        src += "constexpr uint32_t kBpGroupSize = 2048u;\n__device__ " +
               string((cfg.num_dfor > 0u || cfg.need_dfor_slow) ? "__noinline__ " : "__forceinline__ ") +
               kDevCompBpBody;
    }
    if (cfg.num_dfor > 0u) src += kDevCompBpHelper;
    const uint32_t rle_tile_cap =
        (cfg.need_rle && cfg.smem_comp > 0u) ? ((cfg.num_dfor > 0u) ? 256u : 512u) : 0u;
    const uint32_t rle_smem_slots =
        (cfg.need_rle && cfg.smem_comp > 0u)
            ? ((cfg.smem_comp < ((cfg.num_dfor >= 3u) ? 2u : 3u))
                   ? cfg.smem_comp
                   : ((cfg.num_dfor >= 3u) ? 2u : 3u))
            : 0u;
    src += "constexpr uint32_t kNumComp = " + to_string(cfg.smem_comp) + "u;\n";
    if (rle_smem_slots > 0u) {
        src += "constexpr uint32_t kNumRleSmem = " + to_string(rle_smem_slots) + "u, kRleTileCap = " +
               to_string(rle_tile_cap) + "u;\n";
    }
    if (cfg.need_bp && cfg.smem_comp > 0u) {
        const uint32_t bp_words_cap = (cfg.num_dfor > 0u) ? 512u : 1024u;
        src += "constexpr uint32_t kBpWordsCap = " + to_string(bp_words_cap) + "u;\n";
    }
    if (cfg.num_dfor > 0u) {
        src += "constexpr uint32_t kNumDfor = " + to_string(cfg.num_dfor) + "u, kDforMask = " +
               to_string(cfg.dfor_mask) + "u;\n";
    }
    src += "struct CompCache {\n"
           "    FixedCompSegDesc segs[kNumComp]; Byte uniform[kNumComp]; Word cached_start, cached_end;\n";
    if (cfg.need_rle) {
        if (rle_smem_slots > 0u) {
            src += "    Word rle_val[kNumRleSmem][kRleTileCap]; Word rle_row0, rle_row1;\n";
        }
        src += "    Word rle_single[kNumComp]; uint32_t rle_lo[kNumComp], rle_hi[kNumComp], rle_prev_end[kNumComp];\n";
        if (rle_smem_slots > 0u) {
            src += "    uint16_t rle_pre[kNumRleSmem][kRleTileCap]; Byte rle_slot[kNumComp];\n";
        }
        src += "    Byte rle_mode[kNumComp]; Word rle_valid_end;\n";
    }
    if (cfg.need_bp && cfg.smem_comp > 0u) {
        src += "    uint32_t bp_words[kBpWordsCap]; Word bp_frame[kNumComp], bp_param[kNumComp];\n"
               "    uint32_t bp_grp[kNumComp], bp_off[kNumComp]; uint16_t bp_word_off[kNumComp];\n"
               "    Byte bp_sub0[kNumComp], bp_bw[kNumComp], bp_mode[kNumComp];\n"
               "    Word bp_row0, bp_row1, bp_cache_end;\n";
    }
    if (cfg.num_dfor > 0u) {
        src += "    Word df_bp_carry[kNumComp], df_vals[kNumDfor][256], df_scan_tmp[256];\n"
               "    uint32_t df_bp_group[kNumComp], df_bp_next_gi[kNumComp];\n"
               "    Byte df_slot[kNumComp], has_any_df_active; Word bp_valid_end, df_row0;\n";
    }
    src += "};\n__device__ __forceinline__ void initCompCache(CompCache& s) {\n"
           "    const uint32_t tid = threadIdx.x;\n"
           "    if (tid < kNumComp) { s.uniform[tid]=0u;\n";
    if (cfg.need_rle) {
        src += "        s.rle_mode[tid]=0u; s.rle_lo[tid]=0u; s.rle_hi[tid]=0u; s.rle_prev_end[tid]=0u; s.rle_single[tid]=0ULL;\n";
        if (rle_smem_slots > 0u) src += "        s.rle_slot[tid]=0xFFu;\n";
    }
    if (cfg.need_bp && cfg.smem_comp > 0u) {
        src += "        s.bp_mode[tid]=0u; s.bp_grp[tid]=0u; s.bp_off[tid]=0u; s.bp_word_off[tid]=0u; s.bp_sub0[tid]=0u; s.bp_bw[tid]=0u; s.bp_frame[tid]=0ULL; s.bp_param[tid]=0ULL;\n";
    }
    if (cfg.num_dfor > 0u) src += "        s.df_slot[tid]=0xFFu; s.df_bp_group[tid]=0xFFFFFFFFu; s.df_bp_next_gi[tid]=0u; s.df_bp_carry[tid]=0ULL;\n";
    src += "    }\n    if (tid == 0u) { s.cached_start=1ULL; s.cached_end=0ULL;\n";
    if (cfg.need_rle) {
        src += "        s.rle_valid_end=0ULL;\n";
        if (rle_smem_slots > 0u) src += "        s.rle_row0=1ULL; s.rle_row1=0ULL;\n";
    }
    if (cfg.need_bp && cfg.smem_comp > 0u) {
        src += "        s.bp_row0=1ULL; s.bp_row1=0ULL; s.bp_cache_end=0ULL;\n";
    }
    if (cfg.num_dfor > 0u) src += "        s.has_any_df_active=0u; s.bp_valid_end=0ULL; s.df_row0=0ULL;\n";
    src += "    }\n}\n";
    if (rle_smem_slots > 0u) {
        src += "__device__ __forceinline__ Word compLookupRleSmem(const CompCache& sc, uint32_t cidx, Byte slot, Word row) {\n"
               "    const uint32_t d = uint32_t(row - sc.rle_row0);\n"
               "    uint32_t l = 1u, r = sc.rle_hi[cidx] - sc.rle_lo[cidx] + 1u;\n"
               "    #pragma unroll 1\n"
               "    while (l < r) { const uint32_t m = l + ((r - l) >> 1u); if (uint32_t(sc.rle_pre[slot][m]) <= d) l = m + 1u; else r = m; }\n"
               "    return sc.rle_val[slot][l - 1u];\n"
               "}\n";
    }
    if (cfg.num_dfor > 0u) {
        src += "__device__ __noinline__ void blockScanU64(Word* a, uint32_t tid) {\n"
               "    __syncthreads();\n#pragma unroll 1\n    for (uint32_t o=1u; o<256u; o<<=1u) { Word v=(tid>=o)?a[tid-o]:0ULL; __syncthreads(); a[tid]+=v; __syncthreads(); }\n}\n";
    }
    src += "__device__ __noinline__ Word refreshCompCache(const CompColArg* cols, Word row0, Word row_last, CompCache& s) {\n"
           "    __syncthreads(); const uint32_t tid = threadIdx.x;\n"
           "    const bool seg_hit = (row0 >= s.cached_start && row_last < s.cached_end);\n";
    if (cfg.need_rle) src += "    const bool rle_need = (!seg_hit || row_last >= s.rle_valid_end);\n";
    src += "    if (tid < kNumComp) {\n"
           "        const CompColArg& col = cols[tid];\n"
           "        if (!seg_hit) {\n";
    if (cfg.need_rle) src += "            s.rle_lo[tid]=0u; s.rle_hi[tid]=0u; s.rle_prev_end[tid]=0u; s.rle_mode[tid]=0u;\n";
    if (cfg.num_dfor > 0u) src += "            s.df_slot[tid]=0xFFu; s.df_bp_group[tid]=0xFFFFFFFFu; s.df_bp_next_gi[tid]=0u; s.df_bp_carry[tid]=0ULL;\n";
    src += "            if (col.num_segs > 0u) {\n"
           "                const auto* segs = reinterpret_cast<const FixedCompSegDesc*>(col.d_segs);\n"
           "                const FixedCompSegDesc seg = segs[compFindSeg(segs, col.num_segs, row0)];\n"
           "                if (row0 >= seg.row_start && row_last < seg.row_start + Word(seg.row_count)) {\n"
           "                    s.segs[tid] = seg; s.uniform[tid] = 1u;\n"
           "                } else { s.uniform[tid] = 0u; }\n"
           "            } else { s.uniform[tid] = 0u; }\n"
           "        }\n";
    if (cfg.need_rle) {
        src += R"rtc(
        if (rle_need && s.uniform[tid] != 0u) {
            const FixedCompSegDesc& seg = s.segs[tid];
            if (seg.encoding == 2 && col.d_rle_prefix && seg.entry_count > 0u && row0 >= seg.row_start) {
                if (!(seg_hit && s.rle_mode[tid] == 1u && row_last < seg.row_start + Word(s.rle_prev_end[tid]))) {
                    const uint32_t nr = seg.entry_count, lr0 = uint32_t(row0 - seg.row_start), lr1 = uint32_t(row_last - seg.row_start);
                    const uint32_t* pre = col.d_rle_prefix + seg.rle_prefix_off;
                    uint32_t lo = 0u;
                    const uint32_t prev = seg_hit ? s.rle_hi[tid] : 0u;
                    if (seg_hit && prev < nr && pre[prev] <= lr0) {
                        if (prev + 1u >= nr || pre[prev + 1u] > lr0) lo = prev;
                        else if (prev + 2u >= nr || pre[prev + 2u] > lr0) lo = prev + 1u;
                        else {
                            uint32_t b = prev + 1u, step = 1u;
                            #pragma unroll 1
                            while (step < nr - b && pre[b + step] <= lr0) { b += step; step <<= 1u; }
                            uint32_t l = b + 1u, r = (step < nr - b) ? (b + step) : nr;
                            #pragma unroll 1
                            while (l < r) { uint32_t m = l + ((r - l) >> 1u); if (pre[m] <= lr0) l = m + 1u; else r = m; }
                            lo = l - 1u;
                        }
                    } else {
                        lo = compFindRle(pre, nr, lr0);
                    }
                    if (lo + 1u >= nr || pre[lo + 1u] > lr1) {
                        const Byte* vals = col.d_payload + seg.payload_off + 8u;
                        s.rle_lo[tid] = lo; s.rle_hi[tid] = lo; s.rle_prev_end[tid] = (lo + 1u < nr) ? pre[lo + 1u] : seg.row_count;
                        s.rle_single[tid] = compExtend(compReadRaw(vals + Word(lo) * seg.src_width, seg.src_width), seg.src_width, seg.is_signed);
                        s.rle_mode[tid] = 1u;
                    } else {
                        const uint32_t span_max = lr1 - lr0 + 1u;
                        uint32_t l = lo + 1u, r = (span_max < nr - lo) ? (lo + span_max) : nr;
                        #pragma unroll 1
                        while (l < r) { uint32_t m = l + ((r - l) >> 1u); if (pre[m] <= lr1) l = m + 1u; else r = m; }
                        const uint32_t hi = l - 1u;
                        const uint32_t ls = pre[lo], he = (hi + 1u < nr) ? pre[hi + 1u] : seg.row_count;
                        s.rle_lo[tid] = lo; s.rle_hi[tid] = hi; s.rle_prev_end[tid] = ls;
                        s.rle_mode[tid] = ((he - ls) == (hi - lo + 1u)) ? 2u : 3u;
                    }
                }
            }
        }
)rtc";
    }
    src += "    }\n    __syncthreads();\n"
           "    Word lo = 0ULL, hi = ~0ULL; bool all_u = true;\n";
    if (cfg.need_rle) src += "    Word rve = ~0ULL;\n";
    if (cfg.emit_const_tile) src += "    bool all_c = true;\n";
    src += "    #pragma unroll 1\n    for (uint32_t c = 0u; c < kNumComp; ++c) {\n"
           "        if (s.uniform[c] == 0u) { all_u = false; " + string(cfg.emit_const_tile ? "all_c = false; " : "") + "continue; }\n"
           "        const FixedCompSegDesc& sg = s.segs[c];\n"
           "        const Word rs = sg.row_start, re = rs + Word(sg.row_count);\n"
           "        if (rs > lo) lo = rs; if (re < hi) hi = re;\n";
    if (cfg.need_rle) {
        src += "        if (sg.encoding == 2) {\n"
               "            if (s.rle_mode[c] != 1u) rve = 0ULL;\n"
               "            else { Word er = rs + Word(s.rle_prev_end[c]); if (er < rve) rve = er; }\n"
               "        }\n";
    }
    if (cfg.emit_const_tile) {
        src += "        const bool cc = (sg.valid_kind != 2u) && (sg.encoding == 0 || sg.encoding == 1" +
               string(cfg.need_rle ? " || (sg.encoding == 2 && s.rle_mode[c] == 1u)" : "") +
               "); if (!cc) all_c = false;\n";
    }
    src += "    }\n"
           "    const bool cvalid = (all_u && lo <= row0 && row_last < hi);\n"
           "    const Word new_cstart = cvalid ? lo : 1ULL, new_cend = cvalid ? hi : 0ULL;\n"
           "    if (tid == 0u) { s.cached_start = new_cstart; s.cached_end = new_cend;" +
           string(cfg.need_rle ? " s.rle_valid_end = rve;" : "") + " }\n";
    if (rle_smem_slots > 0u) {
        src += R"rtc(
    if (rle_need) {
        if (tid < kNumComp) s.rle_slot[tid] = 0xFFu;
        __syncthreads();
        if (row_last >= row0 && (row_last - row0) < 65535ULL) {
            uint32_t rle_used = 0u;
            #pragma unroll 1
            for (uint32_t c = 0u; c < kNumComp; ++c) {
                if (s.uniform[c] == 0u || s.segs[c].encoding != 2 || s.rle_mode[c] != 3u) continue;
                const uint32_t lo_r = s.rle_lo[c], nruns = s.rle_hi[c] - lo_r + 1u;
                if (nruns > kRleTileCap || rle_used >= kNumRleSmem) continue;
                const uint32_t slot = rle_used++;
                const FixedCompSegDesc& seg = s.segs[c];
                const uint32_t lr0 = uint32_t(row0 - seg.row_start);
                const uint32_t* pre = cols[c].d_rle_prefix + seg.rle_prefix_off;
                const Byte* vals = cols[c].d_payload + seg.payload_off + 8u;
                const Byte w = seg.src_width, sgn = seg.is_signed;
                #pragma unroll 1
                for (uint32_t i = tid; i < nruns; i += 256u) {
                    s.rle_pre[slot][i] = (i == 0u) ? uint16_t(0u) : uint16_t(pre[lo_r + i] - lr0);
                    s.rle_val[slot][i] = compExtend(compReadRaw(vals + Word(lo_r + i) * w, w), w, sgn);
                }
                if (tid == 0u) s.rle_slot[c] = Byte(slot);
            }
        }
        if (tid == 0u) { s.rle_row0 = row0; s.rle_row1 = row_last; }
        __syncthreads();
    }
)rtc";
    }
    if (cfg.need_bp && cfg.smem_comp > 0u) {
        src += R"rtc(
    if (!seg_hit || row0 < s.bp_row0 || row_last >= s.bp_cache_end) {
        if (tid < kNumComp) s.bp_mode[tid] = 0u;
        __syncthreads();
        uint32_t bp_used = 0u; Word bp_end = ~0ULL;
        #pragma unroll 1
        for (uint32_t c = 0u; c < kNumComp; ++c) {
            if (s.uniform[c] == 0u) continue;
            const FixedCompSegDesc seg = s.segs[c];
            if (seg.encoding != 3) continue;
            const uint32_t lr0 = uint32_t(row0 - seg.row_start), lr1 = uint32_t(row_last - seg.row_start);
            const uint32_t g0 = lr0 / kBpGroupSize, g1 = lr1 / kBpGroupSize;
            if (g0 != g1) { bp_end = 0ULL; continue; }
            const Byte* sb = cols[c].d_payload + seg.payload_off;
            const uint32_t e0 = compU32(sb + (seg.aux_off - (g0 + 1u) * 4u));
            const Byte m0 = Byte(e0 >> 24u); const uint32_t o0 = e0 & 0x00FFFFFFu;
            const Byte w = seg.src_width, sgn = seg.is_signed;
            const Word ge_loc = Word(g0 + 1u) * kBpGroupSize;
            const Word ge = seg.row_start + ((ge_loc < Word(seg.row_count)) ? ge_loc : Word(seg.row_count));
            if (m0 == 2u) {
                if (tid == 0u) { s.bp_mode[c] = 2u; s.bp_grp[c] = g0; s.bp_frame[c] = compExtend(compReadRaw(sb + o0, w), w, sgn); }
                if (ge < bp_end) bp_end = ge;
            } else if (m0 == 3u) {
                if (tid == 0u) { s.bp_mode[c] = 3u; s.bp_grp[c] = g0; s.bp_frame[c] = compReadRaw(sb + o0, w); s.bp_param[c] = compReadRaw(sb + o0 + w, w); }
                if (ge < bp_end) bp_end = ge;
            } else if (m0 == 5u) {
                uint32_t bw = uint32_t(compReadRaw(sb + o0 + w, w));
                if (bw > uint32_t(w) * 8u) bw = uint32_t(w) * 8u;
                if (bw == 0u) {
                    if (tid == 0u) { s.bp_mode[c] = 2u; s.bp_grp[c] = g0; s.bp_frame[c] = compExtend(compReadRaw(sb + o0, w), w, sgn); }
                    if (ge < bp_end) bp_end = ge;
                } else {
                    const uint32_t gi0 = lr0 - g0 * kBpGroupSize, gi1 = lr1 - g0 * kBpGroupSize;
                    const uint32_t sub0 = gi0 >> 5u, sub1 = gi1 >> 5u, nsubs = sub1 - sub0 + 1u, nwords = nsubs * bw;
                    const Word pk_off = Word(o0 + 2u * uint32_t(w)) + Word(sub0) * 4ULL * Word(bw);
                    if (bp_used + nwords <= kBpWordsCap && pk_off + Word(nwords) * 4ULL <= Word(seg.payload_bytes)) {
                        const Byte* src_p = sb + pk_off;
                        if ((reinterpret_cast<Word>(src_p) & 3ULL) == 0ULL) {
                            const uint32_t* src32 = reinterpret_cast<const uint32_t*>(src_p);
                            #pragma unroll 1
                            for (uint32_t i = tid; i < nwords; i += 256u) s.bp_words[bp_used + i] = src32[i];
                        } else {
                            Byte* dst8 = reinterpret_cast<Byte*>(&s.bp_words[bp_used]);
                            const uint32_t nbytes = nwords * 4u;
                            #pragma unroll 1
                            for (uint32_t i = tid; i < nbytes; i += 256u) dst8[i] = src_p[i];
                        }
                        if (tid == 0u) {
                            s.bp_mode[c] = 5u; s.bp_grp[c] = g0; s.bp_bw[c] = Byte(bw);
                            s.bp_sub0[c] = Byte(sub0); s.bp_word_off[c] = uint16_t(bp_used);
                            s.bp_frame[c] = compReadRaw(sb + o0, w);
                        }
                        bp_used += nwords;
                        const Word te = row_last + 1ULL; if (te < bp_end) bp_end = te;
                    } else {
                        if (tid == 0u) {
                            s.bp_mode[c] = 6u; s.bp_grp[c] = g0; s.bp_bw[c] = Byte(bw);
                            s.bp_off[c] = o0 + 2u * uint32_t(w); s.bp_frame[c] = compReadRaw(sb + o0, w);
                        }
                        if (ge < bp_end) bp_end = ge;
                    }
                }
            } else {
                if (ge < bp_end) bp_end = ge;
            }
        }
        if (tid == 0u) { s.bp_row0 = row0; s.bp_row1 = row_last; s.bp_cache_end = bp_end; }
        __syncthreads();
    }
)rtc";
    }
    if (cfg.num_dfor > 0u) {
        src += R"rtc(
    if (!seg_hit || s.has_any_df_active != 0u || row_last >= s.bp_valid_end) {
        if (tid < kNumComp) s.df_slot[tid] = 0xFFu;
        __syncthreads();
        uint32_t df_used = 0u, tlen = uint32_t(row_last - row0 + 1ULL); Word bp_end = ~0ULL;
        #pragma unroll 1
        for (uint32_t c = 0u; c < kNumComp; ++c) {
            if (((kDforMask >> c) & 1u) == 0u) continue;
            if (s.uniform[c] == 0u) { bp_end = 0ULL; continue; }
            const FixedCompSegDesc seg = s.segs[c]; if (seg.encoding != 3) continue;
            const Byte* sb = cols[c].d_payload + seg.payload_off; const Byte w = seg.src_width, sgn = seg.is_signed;
            const uint32_t lr0 = uint32_t(row0 - seg.row_start), lr1 = uint32_t(row_last - seg.row_start);
            const uint32_t g0 = lr0 / kBpGroupSize, gi0 = lr0 - g0 * kBpGroupSize, g1 = lr1 / kBpGroupSize;
            const uint32_t e0 = compU32(sb + (seg.aux_off - (g0 + 1u) * 4u));
            Byte m0 = Byte(e0 >> 24u), m1 = m0; uint32_t o0 = e0 & 0x00FFFFFFu, o1 = o0;
            if (g1 != g0) { uint32_t e1 = compU32(sb + (seg.aux_off - (g1 + 1u) * 4u)); m1 = Byte(e1 >> 24u); o1 = e1 & 0x00FFFFFFu; }
            if (m0 != 4u && (g1 == g0 || m1 != 4u)) { Word ge = seg.row_start + Word(g1 + 1u) * kBpGroupSize; if (ge < bp_end) bp_end = ge; continue; }
            if (df_used >= kNumDfor) { bp_end = 0ULL; continue; }
            const uint32_t slot = df_used++, len0 = (g1 == g0) ? tlen : (kBpGroupSize - gi0), len1 = tlen - len0;
            if (m0 == 4u) {
                const Byte* gp0 = sb + o0; const Word f0 = compReadRaw(gp0, w), d0 = compReadRaw(gp0 + 2u * w, w);
                uint32_t bw0 = uint32_t(compReadRaw(gp0 + w, w)); if (bw0 > uint32_t(w) * 8u) bw0 = uint32_t(w) * 8u;
                const Byte* pk0 = sb + o0 + 3u * w;
                const bool seq = seg_hit && (s.df_bp_group[c] == g0) && (s.df_bp_next_gi[c] == gi0);
                Word carry = seq ? s.df_bp_carry[c] : d0;
                if (!seq && gi0 > 0u) {
                    for (uint32_t t0 = 0u; t0 < gi0; t0 += 256u) {
                        uint32_t ch = (t0 + 256u < gi0) ? 256u : (gi0 - t0);
                        s.df_vals[slot][tid] = (tid < ch) ? (compExtractBp(pk0, t0 + tid, bw0) + f0) : 0ULL;
                        blockScanU64(s.df_vals[slot], tid); carry += s.df_vals[slot][ch - 1u]; __syncthreads();
                    }
                }
                s.df_vals[slot][tid] = (tid < len0) ? (compExtractBp(pk0, gi0 + tid, bw0) + f0) : 0ULL;
                blockScanU64(s.df_vals[slot], tid);
                Word v0 = (tid < len0) ? compExtend(carry + s.df_vals[slot][tid], w, sgn) : 0ULL, nc0 = carry + s.df_vals[slot][len0 - 1u];
                __syncthreads(); if (tid < len0) s.df_vals[slot][tid] = v0;
                if (tid == 0u && g1 == g0) { s.df_bp_group[c] = g0; s.df_bp_next_gi[c] = gi0 + len0; s.df_bp_carry[c] = nc0; }
                __syncthreads();
            } else { if (tid < len0) s.df_vals[slot][tid] = compDecodeBpNonDelta(sb, m0, o0, gi0 + tid, w, sgn); __syncthreads(); }
            if (len1 > 0u) {
                if (m1 == 4u) {
                    const Byte* gp1 = sb + o1; const Word f1 = compReadRaw(gp1, w), d1 = compReadRaw(gp1 + 2u * w, w);
                    uint32_t bw1 = uint32_t(compReadRaw(gp1 + w, w)); if (bw1 > uint32_t(w) * 8u) bw1 = uint32_t(w) * 8u;
                    s.df_scan_tmp[tid] = (tid < len1) ? (compExtractBp(sb + o1 + 3u * w, tid, bw1) + f1) : 0ULL;
                    blockScanU64(s.df_scan_tmp, tid);
                    if (tid < len1) s.df_vals[slot][len0 + tid] = compExtend(d1 + s.df_scan_tmp[tid], w, sgn);
                    if (tid == 0u) { s.df_bp_group[c] = g1; s.df_bp_next_gi[c] = len1; s.df_bp_carry[c] = d1 + s.df_scan_tmp[len1 - 1u]; }
                    __syncthreads();
                } else { if (tid < len1) s.df_vals[slot][len0 + tid] = compDecodeBpNonDelta(sb, m1, o1, tid, w, sgn); __syncthreads(); }
            }
            if (tid == 0u) s.df_slot[c] = Byte(slot);
            __syncthreads();
        }
        if (tid == 0u) { s.df_row0 = row0; s.has_any_df_active = df_used > 0u ? 1u : 0u; s.bp_valid_end = df_used > 0u ? 0ULL : bp_end; }
        __syncthreads();
    }
)rtc";
        src += "    Word ve = new_cend;\n";
        if (cfg.need_rle) src += "    if (rve < ve) ve = rve;\n";
        if (cfg.need_bp && cfg.smem_comp > 0u) src += "    if (s.bp_cache_end < ve) ve = s.bp_cache_end;\n";
        src += "    if (s.bp_valid_end < ve) ve = s.bp_valid_end;\n"
               "    if (new_cend <= row_last || s.has_any_df_active != 0u) ve = 0ULL;\n";
        if (cfg.emit_const_tile) {
            src += "    return ((all_c && s.has_any_df_active == 0u) ? (1ULL << 63u) : 0ULL) | (ve & 0x7FFFFFFFFFFFFFFFULL);\n}\n";
        } else {
            src += "    return ve;\n}\n";
        }
    } else {
        src += "    Word ve = (new_cend <= row_last) ? 0ULL : new_cend;\n";
        if (cfg.need_rle) src += "    if (rve < ve) ve = rve;\n";
        if (cfg.need_bp && cfg.smem_comp > 0u) src += "    if (s.bp_cache_end < ve) ve = s.bp_cache_end;\n";
        if (cfg.emit_const_tile) {
            src += "    return (all_c ? (1ULL << 63u) : 0ULL) | (ve & 0x7FFFFFFFFFFFFFFFULL);\n}\n";
        } else {
            src += "    return ve;\n}\n";
        }
    }

    // L1/global-safe slow path: handles both non-uniform segments AND excess compressed cols (cidx >= kNumComp).
    src += "struct CompLoadRes { Word val; Byte ok; Byte fb; };\n"
           "__device__ __noinline__ CompLoadRes loadCompScalarSlow(const CompColArg* col, uint32_t cidx, Word row, const CompCache* sc) {\n"
           "    const bool unif = (sc != nullptr && cidx < kNumComp && sc->uniform[cidx] != 0u);\n"
           "    const FixedCompSegDesc* segp = unif ? &sc->segs[cidx] : nullptr;\n"
           "    if (!unif) { const auto* segs = reinterpret_cast<const FixedCompSegDesc*>(col->d_segs); segp = &segs[compFindSeg(segs, col->num_segs, row)]; }\n"
           "    const FixedCompSegDesc& seg = *segp;\n"
           "    const int32_t enc = seg.encoding;\n"
           "    if (enc == 1 || seg.valid_kind == 1u) return {0ULL, 0u, 0u};\n"
           "    const uint32_t lr = uint32_t(row - seg.row_start);\n";
    if (cfg.need_null) src += "    if (!compSegValid(seg, col->d_valid, lr)) return {0ULL, 0u, 0u};\n";
    if (cfg.need_const) src += "    if (enc == 0) return {Word(seg.const_val), 1u, 0u};\n";
    if (cfg.need_uncomp || cfg.need_rle || cfg.need_bp) {
        src += "    const Byte w = seg.src_width, sgn = seg.is_signed;\n"
               "    Word raw = 0ULL; bool got = false;\n";
    }
    if (cfg.need_uncomp) {
        src += "    if (enc == 4) { raw = compReadRaw(col->d_payload + seg.payload_off + Word(lr) * w, w); got = true; }\n";
    }
    if (cfg.need_rle) {
        src += "    if (enc == 2) {\n"
               "        const Byte rm = unif ? sc->rle_mode[cidx] : 0u;\n"
               "        if (rm == 1u) return {sc->rle_single[cidx], 1u, 0u};\n";
        if (rle_smem_slots > 0u) {
            src += "        if (unif && sc->rle_slot[cidx] < kNumRleSmem && row >= sc->rle_row0 && row <= sc->rle_row1)\n"
                   "            return {compLookupRleSmem(*sc, cidx, sc->rle_slot[cidx], row), 1u, 0u};\n";
        }
        src += R"rtc(
        const uint32_t* pre = col->d_rle_prefix + seg.rle_prefix_off; const Byte* vals = col->d_payload + seg.payload_off + 8u;
        uint32_t rk = 0u;
        if (rm == 2u) rk = sc->rle_lo[cidx] + (lr - sc->rle_prev_end[cidx]);
        else if (rm == 3u) {
            uint32_t l = sc->rle_lo[cidx] + 1u, r = sc->rle_hi[cidx] + 1u;
            #pragma unroll 1
            while (l < r) { uint32_t m = l + ((r - l) >> 1u); if (pre[m] <= lr) l = m + 1u; else r = m; }
            rk = l - 1u;
        } else { rk = compFindRle(pre, seg.entry_count, lr); }
        raw = compReadRaw(vals + Word(rk) * w, w); got = true;
    }
)rtc";
    }
    if (cfg.need_bp) {
        src += R"rtc(
    if (enc == 3) {
        const Byte* sb = col->d_payload + seg.payload_off;
        const uint32_t g = lr / kBpGroupSize, gi = lr - g * kBpGroupSize, e = compU32(sb + (seg.aux_off - (g + 1u) * 4u));
        const Byte mode = Byte(e >> 24u); const uint32_t off = e & 0x00FFFFFFu;
        if (mode == 2u || mode == 3u || mode == 5u) {
            const Byte* gp = sb + off; const Word f = compReadRaw(gp, w);
            if (mode == 2u) { raw = f; }
            else {
                const Word p1 = compReadRaw(gp + w, w);
                if (mode == 3u) raw = p1 * Word(gi) + f;
                else { uint32_t bw = uint32_t(p1); if (bw > uint32_t(w) * 8u) bw = uint32_t(w) * 8u; raw = compExtractBp(gp + 2u * w, gi, bw) + f; }
            }
            got = true;
        }
)rtc";
        if (cfg.num_dfor > 0u || cfg.need_dfor_slow) {
            src += R"rtc(
        else if (mode == 4u) {
            const Byte* gp = sb + off; const Word f = compReadRaw(gp, w), d = compReadRaw(gp + 2u * w, w);
            uint32_t bw = uint32_t(compReadRaw(gp + w, w)); if (bw > uint32_t(w) * 8u) bw = uint32_t(w) * 8u;
            const Byte* pk = gp + 3u * w; Word acc = d;
            #pragma unroll 1
            for (uint32_t k = 0u; k <= gi; ++k) acc += f + compExtractBp(pk, k, bw);
            raw = acc; got = true;
        }
)rtc";
        }
        src += "    }\n";
    }
    if (cfg.need_uncomp || cfg.need_rle || cfg.need_bp) {
        src += "    if (got) return {compExtend(raw, w, sgn), 1u, 0u};\n";
    }
    src += "    return {0ULL, 0u, 1u};\n}\n";

    if (cfg.need_rle) {
        src += "__device__ __forceinline__ CompLoadRes loadCompRleFast(const CompColArg& col, uint32_t cidx, Word row, const CompCache& sc) {\n"
               "    if (sc.uniform[cidx] != 0u) {\n"
               "        const FixedCompSegDesc& seg = sc.segs[cidx];\n"
               "        if (seg.encoding == 1 || seg.valid_kind == 1u) return {0ULL, 0u, 0u};\n";
        if (cfg.need_null) src += "        if (!compSegValid(seg, col.d_valid, uint32_t(row - seg.row_start))) return {0ULL, 0u, 0u};\n";
        if (cfg.need_const) src += "        if (seg.encoding == 0) return {Word(seg.const_val), 1u, 0u};\n";
        src += "        if (seg.encoding == 2) {\n"
               "            if (sc.rle_mode[cidx] == 1u) return {sc.rle_single[cidx], 1u, 0u};\n";
        if (rle_smem_slots > 0u) {
            src += "            const Byte rsl = sc.rle_slot[cidx];\n"
                   "            if (rsl < kNumRleSmem && row >= sc.rle_row0 && row <= sc.rle_row1)\n"
                   "                return {compLookupRleSmem(sc, cidx, rsl, row), 1u, 0u};\n";
        }
        src += "        }\n"
               "    }\n    return loadCompScalarSlow(&col, cidx, row, &sc);\n}\n";
    }
    src += "__device__ __forceinline__ CompLoadRes loadCompScalar(const CompColArg& col, uint32_t cidx, Word row, const CompCache& sc) {\n"
           "    if (sc.uniform[cidx] != 0u) {\n"
           "        const FixedCompSegDesc& seg = sc.segs[cidx];\n"
           "        const int32_t enc = seg.encoding;\n"
           "        if (enc == 1 || seg.valid_kind == 1u) return {0ULL, 0u, 0u};\n";
    if (cfg.need_null || cfg.need_uncomp || (cfg.need_bp && cfg.smem_comp > 0u)) src += "        const uint32_t lr = uint32_t(row - seg.row_start);\n";
    if (cfg.need_null) src += "        if (!compSegValid(seg, col.d_valid, lr)) return {0ULL, 0u, 0u};\n";
    if (cfg.need_const) src += "        if (enc == 0) return {Word(seg.const_val), 1u, 0u};\n";
    if (cfg.need_uncomp) src += "        if (enc == 4) { const Byte w = seg.src_width; return {compExtend(compReadRaw(col.d_payload + seg.payload_off + Word(lr) * w, w), w, seg.is_signed), 1u, 0u}; }\n";
    if (cfg.need_rle) {
        src += "        if (enc == 2) {\n"
               "            if (sc.rle_mode[cidx] == 1u) return {sc.rle_single[cidx], 1u, 0u};\n";
        if (rle_smem_slots > 0u) {
            src += "            const Byte rsl = sc.rle_slot[cidx];\n"
                   "            if (rsl < kNumRleSmem && row >= sc.rle_row0 && row <= sc.rle_row1)\n"
                   "                return {compLookupRleSmem(sc, cidx, rsl, row), 1u, 0u};\n";
        }
        src += "        }\n";
    }
    if (cfg.need_bp && cfg.smem_comp > 0u) {
        src += "        if (enc == 3) {\n"
               "            const Byte bm = sc.bp_mode[cidx];\n"
               "            if (bm == 5u && row >= sc.bp_row0 && row <= sc.bp_row1) {\n"
               "                const uint32_t gi = lr - sc.bp_grp[cidx] * kBpGroupSize;\n"
               "                const uint32_t bw = uint32_t(sc.bp_bw[cidx]);\n"
               "                const uint32_t sub_off = uint32_t(sc.bp_word_off[cidx]) + ((gi >> 5u) - uint32_t(sc.bp_sub0[cidx])) * bw;\n"
               "                return {compExtend(compExtractBpSmem(sc.bp_words, sub_off, gi & 31u, bw) + sc.bp_frame[cidx], seg.src_width, seg.is_signed), 1u, 0u};\n"
               "            }\n"
               "            if (bm != 0u) {\n"
               "                const uint32_t gbase = sc.bp_grp[cidx] * kBpGroupSize;\n"
               "                if (lr >= gbase && (lr - gbase) < kBpGroupSize) {\n"
               "                    const uint32_t gi = lr - gbase;\n"
               "                    if (bm == 2u) return {sc.bp_frame[cidx], 1u, 0u};\n"
               "                    if (bm == 3u) return {compExtend(sc.bp_param[cidx] * Word(gi) + sc.bp_frame[cidx], seg.src_width, seg.is_signed), 1u, 0u};\n"
               "                    if (bm == 6u) return {compExtend(compExtractBp(col.d_payload + seg.payload_off + sc.bp_off[cidx], gi, uint32_t(sc.bp_bw[cidx])) + sc.bp_frame[cidx], seg.src_width, seg.is_signed), 1u, 0u};\n"
               "                }\n"
               "            }\n"
               "        }\n";
    }
    if (cfg.num_dfor > 0u) {
        src += "        if (enc == 3 && sc.df_slot[cidx] < kNumDfor && row >= sc.df_row0 && (row - sc.df_row0) < 256ULL) return {sc.df_vals[sc.df_slot[cidx]][row - sc.df_row0], 1u, 0u};\n";
    }
    src += "    }\n    return loadCompScalarSlow(&col, cidx, row, &sc);\n}\n";
}

} // namespace detail
} // namespace tenzza::jit
