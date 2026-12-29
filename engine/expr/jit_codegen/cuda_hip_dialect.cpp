// SPDX-License-Identifier: Apache-2.0
// CUDA (NVRTC) and AMD ROCm HIP (hipRTC) dialect backend for modular StageIR JIT.
// Emits minimal, zero-include, wave32/wave64-portable device runtime helpers gated by
// StagePreludeFlags. All GPU -0.0 canonicalizers live strictly in this .cpp (SC-04).

#include "expr/jit_codegen/cuda_hip_dialect.hpp"

#include <string>

namespace tenzza::jit {
namespace {

using std::string;
using std::to_string;

constexpr char kDevTypesBase[] = R"rtc(
namespace stage {
using uint64_t = unsigned long long;
using uint32_t = unsigned int;
using uint16_t = unsigned short;
using uint8_t = unsigned char;
using int64_t = long long;
using int32_t = int;
using int16_t = short;
using int8_t = signed char;
using Int = long long;
using Word = unsigned long long;
using Byte = unsigned char;
struct FlatColArg { const void* data; const void* valid; };
struct CompColArg {
    const void* d_segs;
    const Byte* d_payload;
    const Word* d_valid;
    const uint32_t* d_rle_prefix;
    uint32_t num_segs;
    uint32_t _pad;
};
struct StageKernelCols {
    const FlatColArg* d_flat;
    const CompColArg* d_comp;
    const Word* const* d_agg_filter;
    const uint32_t* d_sip_bloom_words;
    Word sip_bloom_num_blocks;
    Int sip_min_i64;
    Int sip_max_i64;
    uint32_t num_flat;
    uint32_t num_comp;
    uint32_t num_agg_filters;
    uint32_t sip_has_zonemap;
};
)rtc";

constexpr char kDevProjectOutStruct[] = R"rtc(
struct ProjectOutArg { void* data; Word* valid_bits; Byte* valid_u8; };
)rtc";

constexpr char kDevWideBase[] = R"rtc(
using Wide = __int128;
using Bits = unsigned __int128;
struct WideRaw { Word lo; Int hi; };
__device__ __forceinline__ Wide loadWideRaw(const void* d, Word r) {
    const WideRaw w = static_cast<const WideRaw*>(d)[r];
    return Wide((Bits(Word(w.hi)) << 64u) | Bits(w.lo));
}
__device__ __forceinline__ void storeWideRaw(void* d, Word r, Wide v) {
    const Bits b = Bits(v);
    static_cast<WideRaw*>(d)[r] = {Word(b), Int(Word(b >> 64u))};
}
__device__ __forceinline__ double wideToDouble(Wide v) {
    constexpr double kTwo64 = 18446744073709551616.0;
    const Bits b = Bits(v);
    const Word lo = Word(b);
    const Int hi = Int(Word(b >> 64u));
    if (hi < 0) {
        if (hi == (-9223372036854775807LL - 1LL) && lo == 0ULL) return -9223372036854775808.0 * kTwo64;
        const Word nlo = ~lo + 1ULL;
        const Word carry = (nlo == 0ULL) ? 1ULL : 0ULL;
        const Word nhi = Word(~hi) + carry;
        return -(double(nhi) * kTwo64 + double(nlo));
    }
    return double(Word(hi)) * kTwo64 + double(lo);
}
)rtc";

constexpr char kDevCellBase[] = R"rtc(
template<class T> struct Cell { T value; bool valid; bool failed; };
template<class T> __device__ __forceinline__ Cell<T> good(T v) { return {v, true, false}; }
template<class T> __device__ __forceinline__ Cell<T> missing(bool fail = false) { return {T{}, false, fail}; }
template<class T> __device__ __forceinline__ Cell<T> depend(Cell<T> r, bool f) { r.failed |= f; return r; }
__device__ __forceinline__ Cell<Byte> predicate(Byte raw) { return {Byte(raw == 1u), raw < 2u, false}; }
)rtc";

constexpr char kDevFloatBits[] = R"rtc(
__device__ __forceinline__ double asDouble(Word bits) { union { Word raw; double real; } u = {bits}; return u.real; }
__device__ __forceinline__ float asFloat(Word bits) { union { uint32_t raw; float real; } u = {uint32_t(bits)}; return (bits >> 32u) ? float(asDouble(bits)) : u.real; }
__device__ __forceinline__ Word doubleBits(double v) { union { double real; Word raw; } u = {v}; return u.raw; }
__device__ __forceinline__ uint32_t floatBits(float v) { union { float real; uint32_t raw; } u = {v}; return u.raw; }
__device__ __forceinline__ float canonNegZeroF32(float v) {
    const uint32_t b = floatBits(v);
    return ((b & 0x7FFFFFFFu) == 0u) ? 0.0f : v;
}
__device__ __forceinline__ double canonNegZeroF64(double v) {
    const Word b = doubleBits(v);
    return ((b & 0x7FFFFFFFFFFFFFFFULL) == 0ULL) ? 0.0 : v;
}
)rtc";

constexpr char kDevCompare[] = R"rtc(
template<class T> __device__ __forceinline__ int compare(T a, T b) {
    if (a != a) return (b != b) ? 0 : 1;
    return (b != b) ? -1 : ((a > b) - (a < b));
}
)rtc";

constexpr char kDevCanonicalNaN[] = R"rtc(
template<class T> __device__ __forceinline__ T canonicalNaN(T v) {
    if (v != v) return (sizeof(T) == 4) ? T(asFloat(0x7FC00000u)) : T(asDouble(0x7FF8000000000000ULL));
    return v;
}
)rtc";

constexpr char kDevLimits[] = R"rtc(
template<class T> __device__ __forceinline__ constexpr Word upper() { return ~0ULL >> (64 - 8 * sizeof(T) + (T(-1) < 0)); }
template<class T> __device__ __forceinline__ constexpr Int lower() { return T(-1) < 0 ? -Int(upper<T>()) - 1 : 0; }
)rtc";

constexpr char kDevMagnitude[] =
    "__device__ __forceinline__ Word magnitude(Int v) { return v < 0 ? 0ULL - Word(v) : Word(v); }\n";

constexpr char kDevPower10[] =
    "__device__ __forceinline__ Int power10(int n) { Int s = 1; while (n-- > 0) s *= 10; return s; }\n";

constexpr char kDevBitValid[] =
    "__device__ __forceinline__ bool bitValid(const Word* bits, Word r) { return !bits || (((bits[r >> 6u] >> (r & 63u)) & 1ULL) != 0ULL); }\n";

constexpr char kDevByteValid[] =
    "__device__ __forceinline__ bool byteValid(const Byte* bytes, Word r) { return !bytes || (bytes[r] != 0u); }\n";

constexpr char kDevOrderKeyF32[] = R"rtc(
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

constexpr char kDevOrderKeyF64[] = R"rtc(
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

constexpr char kDevHash64[] = R"rtc(
__device__ __forceinline__ Word splitMix64(Word x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30u)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27u)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31u);
}
__device__ __forceinline__ Word combineHash64(Word s, Word v) {
    return splitMix64(s ^ (v + 0x9E3779B97F4A7C15ULL + (s << 6u) + (s >> 2u)));
}
)rtc";

constexpr char kDevSipBloom[] = R"rtc(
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

constexpr char kDevAtomicU64[] = R"rtc(
__device__ __forceinline__ Word atomicAddU64(Word* p, Word v) { return atomicAdd(reinterpret_cast<unsigned long long*>(p), (unsigned long long)v); }
__device__ __forceinline__ Word atomicCasU64(Word* p, Word e, Word d) { return atomicCAS(reinterpret_cast<unsigned long long*>(p), (unsigned long long)e, (unsigned long long)d); }
__device__ __forceinline__ Word atomicOrU64(Word* p, Word v) { return atomicOr(reinterpret_cast<unsigned long long*>(p), (unsigned long long)v); }
)rtc";

constexpr char kDevAtomicF64[] = R"rtc(
__device__ __forceinline__ void atomicAddF64(double* p, double v) {
#if (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 600) || defined(__HIP_DEVICE_COMPILE__)
    atomicAdd(p, v);
#else
    auto* u = reinterpret_cast<unsigned long long*>(p);
    unsigned long long cur = *u, ass;
    do { ass = cur; cur = atomicCAS(u, ass, doubleBits(asDouble(ass) + v)); } while (cur != ass);
#endif
}
)rtc";

constexpr char kDevAtomicMinMax[] = R"rtc(
__device__ __forceinline__ void atomicMinU64(Word* p, Word v) {
    if (v >= *reinterpret_cast<const volatile Word*>(p)) return;
#if (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 350) || defined(__HIP_DEVICE_COMPILE__)
    atomicMin(reinterpret_cast<unsigned long long*>(p), (unsigned long long)v);
#else
    auto* u = reinterpret_cast<unsigned long long*>(p);
    unsigned long long cur = *u;
    while (v < cur) { unsigned long long prev = atomicCAS(u, cur, (unsigned long long)v); if (prev == cur) break; cur = prev; }
#endif
}
__device__ __forceinline__ void atomicMaxU64(Word* p, Word v) {
    if (v <= *reinterpret_cast<const volatile Word*>(p)) return;
#if (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 350) || defined(__HIP_DEVICE_COMPILE__)
    atomicMax(reinterpret_cast<unsigned long long*>(p), (unsigned long long)v);
#else
    auto* u = reinterpret_cast<unsigned long long*>(p);
    unsigned long long cur = *u;
    while (v > cur) { unsigned long long prev = atomicCAS(u, cur, (unsigned long long)v); if (prev == cur) break; cur = prev; }
#endif
}
)rtc";

constexpr char kDevAtomicI192[] = R"rtc(
__device__ __forceinline__ void atomicAddI192(Word* lo_p, Word* hi_p, Word* ext_p, Word vlo, Int vhi, Word vext) {
    const Word old_lo = atomicAddU64(lo_p, vlo);
    const Word c0 = ((old_lo + vlo) < old_lo) ? 1ULL : 0ULL;
    const Word vhi_u = Word(vhi);
    Word c1 = 0ULL;
    if (vhi_u != 0ULL) { const Word oh = atomicAddU64(hi_p, vhi_u); if ((oh + vhi_u) < oh) c1 += 1ULL; }
    if (c0 != 0ULL) { if (atomicAddU64(hi_p, 1ULL) == ~0ULL) c1 += 1ULL; }
    if (vext + c1 != 0ULL) atomicAddU64(ext_p, vext + c1);
}
)rtc";

constexpr char kDevBlockChunk[] = R"rtc(
__device__ __forceinline__ void computeBlockChunk(Word num_rows, Word tile_rows, Word& begin_out, Word& end_out) {
    const Word total_tiles = (num_rows + tile_rows - 1ULL) / tile_rows;
    const Word per_blk = (total_tiles + Word(gridDim.x) - 1ULL) / Word(gridDim.x);
    const Word t0 = Word(blockIdx.x) * per_blk;
    const Word t1 = (t0 + per_blk < total_tiles) ? (t0 + per_blk) : total_tiles;
    begin_out = t0 * tile_rows;
    const Word raw_end = t1 * tile_rows;
    end_out = (raw_end < num_rows) ? raw_end : num_rows;
}
)rtc";

constexpr char kDevPackBits256[] = R"rtc(
__device__ __forceinline__ void packBlockBits256(uint32_t* s_wmask, int pred, Word block_row, Word num_rows, Word* dst_bits) {
    const uint32_t tid = threadIdx.x;
#if defined(__HIP_DEVICE_COMPILE__) || defined(__HIP_PLATFORM_AMD__)
    if (warpSize == 64) {
        const Word w64 = Word(__ballot(pred));
        if ((tid & 63u) == 0u) {
            const Word wi = (block_row >> 6u) + Word(tid >> 6u);
            if ((wi << 6u) < num_rows) dst_bits[wi] = w64;
        }
    } else {
        const uint32_t m = uint32_t(__ballot(pred));
        if ((tid & 31u) == 0u) s_wmask[tid >> 5u] = m;
        __syncthreads();
        if (tid < 4u) {
            const Word wi = (block_row >> 6u) + Word(tid);
            if ((wi << 6u) < num_rows) {
                dst_bits[wi] = Word(s_wmask[tid * 2u]) | (Word(s_wmask[tid * 2u + 1u]) << 32u);
            }
        }
    }
#else
    const uint32_t m = __ballot_sync(~0u, pred);
    if ((tid & 31u) == 0u) s_wmask[tid >> 5u] = m;
    __syncthreads();
    if (tid < 4u) {
        const Word wi = (block_row >> 6u) + Word(tid);
        if ((wi << 6u) < num_rows) {
            dst_bits[wi] = Word(s_wmask[tid * 2u]) | (Word(s_wmask[tid * 2u + 1u]) << 32u);
        }
    }
#endif
}
)rtc";

constexpr char kDevIntArith[] = R"rtc(
template<class T, int Op> __device__ __forceinline__ Cell<T> arithmetic(T lhs, T rhs) {
    constexpr Word high = upper<T>();
    constexpr Int low = lower<T>();
    if constexpr (Op == 6 || Op == 27 || Op == 28) {
        if (!rhs) return missing<T>();
        if constexpr (T(-1) < 0) {
            if (lhs == T(low) && rhs == T(-1)) return (Op == 28) ? good(T(0)) : missing<T>(true);
        }
        return good(T((Op == 28) ? (lhs % rhs) : (lhs / rhs)));
    } else {
        const Word left = Word(lhs), right = Word(rhs);
        bool ovf = false;
        if constexpr (T(-1) < 0) {
            if constexpr (Op == 3) ovf = (rhs < 0) ? (Int(lhs) < low - Int(rhs)) : (Int(lhs) > Int(high) - Int(rhs));
            else if constexpr (Op == 4) ovf = (rhs < 0) ? (Int(lhs) > Int(high) + Int(rhs)) : (Int(lhs) < low + Int(rhs));
            else {
                const __int128 p = __int128(lhs) * __int128(rhs);
                ovf = (p < __int128(low) || p > __int128(high));
            }
        } else {
            if constexpr (Op == 3) ovf = (left > high - right);
            else if constexpr (Op == 4) ovf = (left < right);
            else {
                const unsigned __int128 p = (unsigned __int128)(left) * (unsigned __int128)(right);
                ovf = (p > (unsigned __int128)(high));
            }
        }
        return ovf ? missing<T>(true) : good(T((Op == 3) ? (left + right) : (Op == 4) ? (left - right) : (left * right)));
    }
}
)rtc";

constexpr char kDevCasts[] = R"rtc(
template<class Dest, class Src> __device__ __forceinline__ Cell<Dest> convert(Src val, bool strict) {
    if constexpr (Dest(0.5) != 0) {
        const Dest r = Dest(val);
        if (isfinite(double(val)) && !isfinite(double(r))) return missing<Dest>(strict);
        return good(r);
    } else {
        constexpr Int low = lower<Dest>();
        constexpr Word high = upper<Dest>();
        if constexpr (Src(0.5) != 0) {
            const double d = double(val);
            if (!isfinite(d)) return missing<Dest>(strict);
            const double rd = rint(d);
            if constexpr (Dest(-1) < 0) {
                if constexpr (sizeof(Dest) == 8) {
                    if (d < -9223372036854775808.0 || d >= 9223372036854775808.0 ||
                        rd < -9223372036854775808.0 || rd >= 9223372036854775808.0) {
                        return missing<Dest>(strict);
                    }
                } else {
                    if (d < double(low) || rd < double(low) || rd > double(high)) {
                        return missing<Dest>(strict);
                    }
                }
                return good(Dest(Int(rd)));
            } else {
                if (d < 0.0 || rd < 0.0 || rd >= 18446744073709551616.0 || Word(rd) > high) {
                    return missing<Dest>(strict);
                }
                return good(Dest(Word(rd)));
            }
        } else {
            if constexpr (Src(-1) < 0) {
                if (Int(val) < low || (val >= 0 && Word(val) > high)) return missing<Dest>(strict);
            } else {
                if (Word(val) > high) return missing<Dest>(strict);
            }
            return good(Dest(val));
        }
    }
}
)rtc";

constexpr char kDevLogicalCasts[] = R"rtc(
__device__ __forceinline__ double roundHalfAway(double v) { return (v >= 0.0) ? floor(v + 0.5) : ceil(v - 0.5); }
__device__ __forceinline__ double decFactorF64(int s) { return (s <= 18) ? double(power10(s)) : 1e19 * double(power10(s - 19)); }
template<class Flt> __device__ __forceinline__ Flt decToFloat(Int v, int sc) {
    const Int exact = (sizeof(Flt) == 4) ? (1LL << 24) : (1LL << 53);
    const Int dv = power10(sc);
    return (!sc || (v >= -exact && v <= exact)) ? (Flt(v) / Flt(dv)) : (Flt(v / dv) + Flt(v % dv) / Flt(dv));
}
__device__ __forceinline__ bool decScaleRoundI64(Int v, int ss, int ds, Int& out) {
    if (ss == ds) { out = v; return true; }
    if (ds > ss) {
        const int d = ds - ss;
        if (d > 18) { if (v != 0) return false; out = 0; return true; }
        const Int f = power10(d);
        if (v != 0 && magnitude(v) > (0x7FFFFFFFFFFFFFFFULL + (v < 0)) / Word(f)) return false;
        out = Int(Word(v) * Word(f));
        return true;
    }
    const int drop = ss - ds;
    if (drop > 18) { out = 0; return true; }
    const Word dv = Word(power10(drop)), mag = magnitude(v);
    Word q = mag / dv;
    const Word r = mag % dv;
    const bool neg = v < 0;
    if (r >= (dv >> 1u)) q += 1ULL;
    if (q > (0x7FFFFFFFFFFFFFFFULL + neg)) return false;
    out = neg ? Int(0ULL - q) : Int(q);
    return true;
}
template<class Dest, class Src> __device__ __forceinline__ Cell<Dest> convertLogical(Src raw_v, Word meta, int src_dt, int dst_dt, bool is_try) {
    const int sdom = int(meta & 255u), ddom = int((meta >> 8u) & 255u), sw = int((meta >> 16u) & 255u),
              ss = int((meta >> 24u) & 255u), dw = int((meta >> 32u) & 255u), ds = int((meta >> 40u) & 255u);
    const bool throws = !is_try || (sdom >= 4 && ((sdom == 2 && ddom >= 4) || (sdom >= 4 && ddom >= 2)));
    if (sdom == 8) { const Word b = Word(raw_v); return good(Dest(b + (((b & 0xFFFFFFULL) * 1000000ULL) << 24u))); }
    if (sdom >= 2 || ddom >= 2) {
        const Int x = Int(raw_v), inf = (sdom == 2) ? 2147483647LL : 9223372036854775807LL;
        if (x == inf || x == -inf) {
            if (ddom == 3 || (sdom == 5 && ddom == 2)) return missing<Dest>(throws);
            const Int bnd = (ddom == 2) ? 2147483647LL : 9223372036854775807LL;
            return good(Dest(x < 0 ? -bnd : bnd));
        }
        Int us = x;
        const Int fac = (sdom == 2) ? 86400000000LL : (sdom == 4) ? 1000000LL : (sdom == 5) ? 1000LL : 1LL;
        if (sdom == 7) us = x / 1000LL;
        else if (fac != 1) {
            if (x != 0 && magnitude(x) > (0x7FFFFFFFFFFFFFFFULL + (x < 0)) / Word(fac)) return missing<Dest>(throws);
            us = Int(Word(x) * Word(fac));
        }
        Int res = us;
        if (ddom == 2) res = us / 86400000000LL - (us % 86400000000LL < 0);
        else if (ddom == 3) { const Int r = us % 86400000000LL; res = (r < 0) ? (r + 86400000000LL) : r; }
        else if (ddom == 7) {
            if (us != 0 && magnitude(us) > (0x7FFFFFFFFFFFFFFFULL + (us < 0)) / 1000ULL) return missing<Dest>(throws);
            res = Int(Word(us) * 1000ULL);
        } else if (ddom == 5 || ddom == 4) {
            const Int tw = us / (ddom == 5 ? 500LL : 500000LL);
            res = (tw + (tw < 0 ? -1 : 1)) / 2;
        }
        return good(Dest(res));
    }
    if (src_dt == 8 || src_dt == 9) {
        const double lim = decFactorF64(dw);
        double sc = roundHalfAway(double(raw_v) * decFactorF64(ds));
        if (!(sc > -lim && sc < lim)) return missing<Dest>(throws);
        if (src_dt == 8) sc = float(sc);
        return good(Dest(Int(sc)));
    }
    if (src_dt == 10 && ds == dw) return good(Dest(raw_v != 0));
    if (src_dt >= 4 && src_dt <= 7 && Word(raw_v) > 9223372036854775807ULL) return missing<Dest>(throws);
    const Int val = Int(raw_v);
    if (dst_dt == 10) return good(Dest(val != 0));
    if (dst_dt == 9) return good(Dest(decToFloat<double>(val, ss)));
    if (dst_dt == 8) return good(Dest(decToFloat<float>(val, ss)));
    if (ddom == 1 && ss > ds && sw >= dw + ss - ds) {
        const Word mag = magnitude(val), u = Word(power10(ss)), lim = Word(power10(dw + ss - ds));
        if (mag >= lim || (mag % u >= u / 2 && mag >= lim - u)) return missing<Dest>(throws);
    }
    Int adj = val;
    if (!decScaleRoundI64(val, ss, ds, adj)) return missing<Dest>(throws);
    if (ddom == 1) {
        const Int lim = power10(dw);
        if (adj <= -lim || adj >= lim) return missing<Dest>(throws);
        return good(Dest(adj));
    }
    return convert<Dest>(adj, throws);
}
)rtc";

constexpr char kDevRounding[] = R"rtc(
template<class T> __device__ __forceinline__ T roundedValue(T v, Int d) {
    if constexpr (T(0.5) != 0) {
        const double r = double(v), f = pow(10.0, fabs(double(d)));
        const double res = (d < 0) ? (round(r / f) * f) : (round(r * f) / f);
        return isfinite(res) ? T(res) : ((d < 0) ? T(0) : v);
    } else {
        if (d >= 0 || T(-1) > 0) return v;
        if (d <= -19) return 0;
        const Int f = power10(int(-d)), adj = (v < 0 ? -f : f) / 2;
        return T(Word(Int(Word(v) + Word(adj)) / f) * Word(f));
    }
}
)rtc";

constexpr char kDevDecimal[] = R"rtc(
constexpr Bits signBit = Bits(1) << 127;
__device__ __forceinline__ Bits absoluteWide(Wide v) { return (v < 0) ? (Bits(0) - Bits(v)) : Bits(v); }
__device__ __forceinline__ Bits factor10(int n) { Bits s = 1; while (n-- > 0) s *= 10; return s; }
__device__ __noinline__ Bits divModBits(Bits num, Bits den, Bits& rem) {
    if (((num | den) >> 64) == 0) {
        const Word n64 = Word(num), d64 = Word(den);
        rem = Bits(n64 % d64);
        return Bits(n64 / d64);
    }
    Bits q = 0, r = 0;
    #pragma unroll 1
    for (int bit = 127; bit >= 0; --bit) {
        r = (r << 1) | ((num >> bit) & Bits(1));
        if (r >= den) { r -= den; q |= (Bits(1) << bit); }
    }
    rem = r;
    return q;
}
__device__ __forceinline__ Bits divBits(Bits num, Bits den) { Bits r = 0; return divModBits(num, den, r); }
__device__ __forceinline__ Cell<Wide> int128DivMod(Wide lhs, Wide rhs, bool is_mod) {
    if (rhs == 0) return missing<Wide>();
    if (lhs == Wide(signBit) && rhs == Wide(-1)) return is_mod ? good(Wide(0)) : missing<Wide>(true);
    const Bits l = absoluteWide(lhs), r = absoluteWide(rhs);
    Bits rem = 0;
    const Bits q = divModBits(l, r, rem);
    if (is_mod) return good((lhs < 0) ? Wide(Bits(0) - rem) : Wide(rem));
    const bool neg = (lhs < 0) != (rhs < 0);
    return good(neg ? Wide(Bits(0) - q) : Wide(q));
}
template<class Dest> __device__ __forceinline__ Cell<Dest> narrow(Wide v) {
    if constexpr (sizeof(Dest) < 16) {
        if (v < Wide(lower<Dest>()) || v > Wide(upper<Dest>())) return missing<Dest>(true);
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
        if (shift > 0) {
            if (left && (shift > 38 || left > divBits(signBit - 1, factor10(shift)))) return missing<Dest>(true);
            if (left) left *= factor10(shift);
        } else if (shift < 0) {
            if (shift < -38 || right > divBits(signBit - 1, factor10(-shift))) return good(Dest(0));
            right *= factor10(-shift);
        }
        const Bits q = divBits(left, right);
        if (q > signBit - 1 + negative) return missing<Dest>(true);
        result = negative ? (Bits(0) - q) : q;
    }
    if (width && absoluteWide(Wide(result)) >= factor10(width)) return missing<Dest>(true);
    return narrow<Dest>(Wide(result));
}
template<class Dest> __device__ __forceinline__ Cell<Dest> quantize(Wide val, Int d, int w, unsigned sc, unsigned enc, bool near) {
    constexpr unsigned places = (sizeof(Dest) == 16) ? 38u : 18u;
    const unsigned tgt = enc ? (enc - 1u) : (d <= 0 ? 0u : (d >= Int(sc) ? sc : unsigned(d)));
    if (sc > places || tgt > places) return missing<Dest>(true);
    if (d < 0 && d <= Int(sc) - w) return good(Dest(0));
    const int kept = (d > Int(sc)) ? int(sc) : int(d);
    const int drop = int(sc) - kept;
    if (drop > int(places)) return good(Dest(0));
    const bool neg = val < 0;
    const Bits dv = factor10(drop);
    Bits rem = 0;
    Bits q = divModBits(absoluteWide(val), dv, rem);
    if (near && drop && rem >= (dv >> 1u)) q += 1;
    Wide res = neg ? Wide(Bits(0) - q) : Wide(q);
    const int sh = int(tgt) - kept;
    if (sh > 0 && res) {
        if (sh > int(places)) return missing<Dest>(true);
        return fixed<Dest>(5, res, Wide(factor10(sh)), 0, 0);
    } else if (sh < 0) {
        const bool rn = res < 0;
        const Bits rq = divBits(absoluteWide(res), factor10(-sh));
        res = rn ? Wide(Bits(0) - rq) : Wide(rq);
    }
    return narrow<Dest>(res);
}
)rtc";

constexpr char kDevCalendar[] = R"rtc(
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
    const Int days = daysFrom(y, m, d);
    return (magnitude(days) >= Word(dateMax)) ? missing<Dest>(true) : good(Dest(days));
}
template<class Dest, class Src> __device__ __forceinline__ Cell<Dest> temporal(int op, Src input, Int months = 0) {
    constexpr bool is_date = (sizeof(Src) == 4);
    constexpr Int limit = is_date ? dateMax : timeMax;
    const Int raw = input;
    if (magnitude(raw) >= Word(limit)) {
        if (op == 18 || op == 20 || (op >= 46 && op <= 54)) return missing<Dest>();
        const Int b = (sizeof(Dest) == 4) ? dateMax : timeMax;
        return good(Dest(raw > 0 ? b : -b - (raw < -limit && !(op == 83 && is_date && sizeof(Dest) == 8))));
    }
    if (op == 54) return good(Dest(is_date ? (double(raw) * 86400.0) : (double(raw) / 1e6)));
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
    const Int mon = days - positiveMod(days + 3, 7), thu = mon + 3;
    if (op == 42) return good(Dest((sizeof(Dest) == 4) ? mon : Int(Word(mon) * dayUnit)));
    if (op == 53) return good(Dest((thu - daysFrom(civil(thu).year, 1, 1)) / 7 + 1));
    const Civil p = civil(days);
    if (op == 83) {
        if (magnitude(months) > 150000000ULL) return missing<Dest>(true);
        const Int idx = months + p.month - 1, y = p.year + divideDown(idx, 12), m = positiveMod(idx, 12) + 1;
        const Int last = lengthOfMonth(y, m), nxt = daysFrom(y, m, p.day > last ? last : p.day);
        if (magnitude(nxt) >= Word(dateMax)) return missing<Dest>(true);
        if (is_date && sizeof(Dest) == 4) return good(Dest(nxt));
        if (nxt < -timeMax / dayUnit || nxt > (timeMax - 1 - clock) / dayUnit) return missing<Dest>(true);
        return good(Dest((sizeof(Dest) == 4) ? nxt : (nxt * dayUnit + clock)));
    }
    if (op >= 43 && op <= 45) {
        const Int m = (op == 43) ? p.month : (op == 44) ? ((p.month - 1) / 3 * 3 + 1) : 1;
        const Int st = daysFrom(p.year, m, 1);
        return good(Dest((sizeof(Dest) == 4) ? st : Int(Word(st) * dayUnit)));
    }
    return good(Dest(op == 18 ? p.year : op == 48 ? p.day : op == 49 ? p.month : op == 50 ? (p.month - 1) / 3 + 1 : (days - daysFrom(p.year, 1, 1) + 1)));
}
)rtc";

// Exact 88-byte binary ABI mirror of tenzza::storage::internal::FixedCompSegDesc.
constexpr char kDevCompCore[] = R"rtc(
struct FixedCompSegDesc {
    Word row_start;
    uint32_t row_count;
    int32_t encoding;
    uint8_t src_width, is_signed, seg_has_null, valid_kind;
    Int const_val, min_val, max_val;
    Word payload_off;
    uint32_t payload_bytes, aux_off, entry_count, rle_prefix_off;
    Word valid_off;
    uint32_t valid_bytes, has_minmax;
};
__device__ __forceinline__ uint16_t compU16(const Byte* p) { return uint16_t(p[0]) | uint16_t(uint16_t(p[1]) << 8u); }
__device__ __forceinline__ uint32_t compU32(const Byte* p) { return uint32_t(p[0]) | (uint32_t(p[1]) << 8u) | (uint32_t(p[2]) << 16u) | (uint32_t(p[3]) << 24u); }
__device__ __forceinline__ Word compU64(const Byte* p) { return Word(compU32(p)) | (Word(compU32(p + 4u)) << 32u); }
__device__ __noinline__ Word compReadRaw(const Byte* p, Byte w) { return (w == 1u) ? Word(p[0]) : (w == 2u) ? Word(compU16(p)) : (w == 4u) ? Word(compU32(p)) : compU64(p); }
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
    return (lo > 0u) ? (lo - 1u) : 0u;
}
)rtc";

constexpr char kDevCompBp[] = R"rtc(
constexpr uint32_t kBpGroupSize = 2048u;
__device__ __forceinline__ Word compExtractBp(const Byte* pk, uint32_t gi, uint32_t bw) {
    if (bw == 0u) return 0ULL;
    const Byte* sb = pk + Word(gi >> 5u) * 4ULL * bw;
    const uint32_t bp = (gi & 31u) * bw, wi = bp >> 5u, sh = bp & 31u;
    Word v = Word(compU32(sb + wi * 4u)) >> sh;
    if (sh + bw > 32u) v |= Word(compU32(sb + (wi + 1u) * 4u)) << (32u - sh);
    if (sh + bw > 64u) v |= Word(compU32(sb + (wi + 2u) * 4u)) << (64u - sh);
    return (bw < 64u) ? (v & ((1ULL << bw) - 1ULL)) : v;
}
)rtc";

constexpr char kDevCompByteSplit[] = R"rtc(
__device__ __noinline__ Word compDecodeByteSplit(const Byte* seg_base, uint32_t lr, Byte w, Byte sgn, bool& ok_out) {
    const Word base_val = compU64(seg_base);
    const uint32_t n_rows = compU32(seg_base + 8u);
    const uint32_t eb = compU32(seg_base + 12u);
    const uint32_t ab = compU32(seg_base + 16u);
    const uint32_t bs_flags = compU32(seg_base + 20u);
    const Word sf = ((bs_flags & 2u) != 0u) ? compU64(seg_base + 24u) : 1ULL;
    const Word scale = (sf > 1ULL) ? sf : 1ULL;
    if (ab == 0u || ab > 8u || eb == 0u || eb > 8u || lr >= n_rows) { ok_out = false; return 0ULL; }
    const Byte* planes = seg_base + 32u;
    if ((bs_flags & 1u) == 0u) {
        Word delta = 0ULL;
        #pragma unroll 1
        for (uint32_t b = 0u; b < ab; ++b) {
            delta |= Word(planes[Word(b) * Word(n_rows) + Word(lr)]) << (b * 8u);
        }
        ok_out = true;
        return compExtend(base_val + delta * scale, w, sgn);
    }
    Word acc = 0ULL;
    #pragma unroll 1
    for (uint32_t k = 1u; k <= lr; ++k) {
        Word zz = 0ULL;
        #pragma unroll 1
        for (uint32_t b = 0u; b < ab; ++b) {
            zz |= Word(planes[Word(b) * Word(n_rows) + Word(k)]) << (b * 8u);
        }
        acc += (zz >> 1u) ^ (0ULL - (zz & 1ULL));
    }
    ok_out = true;
    return compExtend(base_val + acc * scale, w, sgn);
}
)rtc";

void EmitCompCacheSupport(string &src, const StageCompEmitConfig &cfg) {
    src += kDevCompCore;
    if (cfg.need_null) src += kDevCompValid;
    if (cfg.need_rle) src += kDevCompRle;
    if (cfg.need_bp) src += kDevCompBp;
    if (cfg.need_byte_split) src += kDevCompByteSplit;

    const uint32_t smem_comp = cfg.smem_comp;
    const uint32_t rle_tile_cap = (cfg.need_rle && smem_comp > 0u) ? 512u : 0u;
    const uint32_t rle_smem_slots =
        (cfg.need_rle && smem_comp > 0u) ? (smem_comp < 3u ? smem_comp : 3u) : 0u;

    src += "constexpr uint32_t kNumComp = " + to_string(smem_comp) + "u;\n";
    if (rle_smem_slots > 0u) {
        src += "constexpr uint32_t kNumRleSmem = " + to_string(rle_smem_slots) +
               "u, kRleTileCap = " + to_string(rle_tile_cap) + "u;\n";
    }
    src += "struct CompCache {\n";
    if (smem_comp > 0u) {
        src += "    FixedCompSegDesc segs[kNumComp];\n"
               "    Byte uniform[kNumComp];\n"
               "    Word cached_start, cached_end;\n";
        if (cfg.need_rle) {
            if (rle_smem_slots > 0u) {
                src += "    Word rle_val[kNumRleSmem][kRleTileCap];\n"
                       "    Word rle_row0, rle_row1;\n";
            }
            src += "    Word rle_single[kNumComp];\n"
                   "    uint32_t rle_lo[kNumComp], rle_hi[kNumComp], rle_prev_end[kNumComp];\n";
            if (rle_smem_slots > 0u) {
                src += "    uint16_t rle_pre[kNumRleSmem][kRleTileCap];\n"
                       "    Byte rle_slot[kNumComp];\n";
            }
            src += "    Byte rle_mode[kNumComp];\n"
                   "    Word rle_valid_end;\n";
        }
    } else {
        src += "    uint32_t _empty;\n";
    }
    src += "};\n";

    if (smem_comp > 0u) {
        src += "__device__ __forceinline__ void initCompCache(CompCache& s) {\n"
               "    const uint32_t tid = threadIdx.x;\n"
               "    if (tid < kNumComp) {\n"
               "        s.uniform[tid] = 0u;\n";
        if (cfg.need_rle) {
            src += "        s.rle_mode[tid] = 0u; s.rle_lo[tid] = 0u; s.rle_hi[tid] = 0u;\n"
                   "        s.rle_prev_end[tid] = 0u; s.rle_single[tid] = 0ULL;\n";
            if (rle_smem_slots > 0u) src += "        s.rle_slot[tid] = 0xFFu;\n";
        }
        src += "    }\n    if (tid == 0u) { s.cached_start = 1ULL; s.cached_end = 0ULL;";
        if (cfg.need_rle) {
            src += " s.rle_valid_end = 0ULL;";
            if (rle_smem_slots > 0u) src += " s.rle_row0 = 1ULL; s.rle_row1 = 0ULL;";
        }
        src += " }\n}\n";

        if (rle_smem_slots > 0u) {
            src += "__device__ __forceinline__ Word compLookupRleSmem(const CompCache& sc, uint32_t cidx, Byte slot, Word row) {\n"
                   "    const uint32_t d = uint32_t(row - sc.rle_row0);\n"
                   "    uint32_t l = 1u, r = sc.rle_hi[cidx] - sc.rle_lo[cidx] + 1u;\n"
                   "    #pragma unroll 1\n"
                   "    while (l < r) { const uint32_t m = l + ((r - l) >> 1u); if (uint32_t(sc.rle_pre[slot][m]) <= d) l = m + 1u; else r = m; }\n"
                   "    return sc.rle_val[slot][l - 1u];\n"
                   "}\n";
        }

        // Block-uniform SMEM segment + bracketed RLE prefix cache reload.
        src += "__device__ __noinline__ Word refreshCompCache(const CompColArg* cols, Word row0, Word row_last, CompCache& s) {\n"
               "    __syncthreads();\n"
               "    const uint32_t tid = threadIdx.x;\n"
               "    const bool seg_hit = (row0 >= s.cached_start && row_last < s.cached_end);\n";
        if (cfg.need_rle) src += "    const bool rle_need = (!seg_hit || row_last >= s.rle_valid_end);\n";
        src += "    if (tid < kNumComp) {\n"
               "        const CompColArg& col = cols[tid];\n"
               "        if (!seg_hit) {\n";
        if (cfg.need_rle) {
            src += "            s.rle_lo[tid] = 0u; s.rle_hi[tid] = 0u; s.rle_prev_end[tid] = 0u; s.rle_mode[tid] = 0u;\n";
        }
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
                    const uint32_t nr = seg.entry_count;
                    const uint32_t lr0 = uint32_t(row0 - seg.row_start);
                    const uint32_t lr1 = uint32_t(row_last - seg.row_start);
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
                        s.rle_lo[tid] = lo; s.rle_hi[tid] = lo;
                        s.rle_prev_end[tid] = (lo + 1u < nr) ? pre[lo + 1u] : seg.row_count;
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
        src += "    #pragma unroll 1\n    for (uint32_t c = 0u; c < kNumComp; ++c) {\n"
               "        if (s.uniform[c] == 0u) { all_u = false; continue; }\n"
               "        const FixedCompSegDesc& sg = s.segs[c];\n"
               "        const Word rs = sg.row_start, re = rs + Word(sg.row_count);\n"
               "        if (rs > lo) lo = rs; if (re < hi) hi = re;\n";
        if (cfg.need_rle) {
            src += "        if (sg.encoding == 2) {\n"
                   "            if (s.rle_mode[c] != 1u) rve = 0ULL;\n"
                   "            else { const Word er = rs + Word(s.rle_prev_end[c]); if (er < rve) rve = er; }\n"
                   "        }\n";
        }
        src += "    }\n"
               "    const bool cvalid = (all_u && lo <= row0 && row_last < hi);\n"
               "    const Word new_cstart = cvalid ? lo : 1ULL, new_cend = cvalid ? hi : 0ULL;\n"
               "    if (tid == 0u) { s.cached_start = new_cstart; s.cached_end = new_cend;";
        if (cfg.need_rle) src += " s.rle_valid_end = rve;";
        src += " }\n";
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
        src += "    __syncthreads();\n"
               "    Word ve = (new_cend <= row_last) ? 0ULL : new_cend;\n";
        if (cfg.need_rle) src += "    if (rve < ve) ve = rve;\n";
        src += "    return ve;\n}\n";
    }

    // L1/global-safe decoder: handles non-uniform segments and excess compressed cols (cidx >= 12).
    src += "struct CompLoadRes { Word val; Byte ok; Byte fb; };\n"
           "__device__ __noinline__ CompLoadRes loadCompScalarSlow(const CompColArg* col, uint32_t cidx, Word row, const CompCache* sc) {\n";
    if (smem_comp > 0u) {
        src += "    const bool unif = (sc != nullptr && cidx < kNumComp && sc->uniform[cidx] != 0u);\n"
               "    const FixedCompSegDesc* segp = unif ? &sc->segs[cidx] : nullptr;\n";
    } else {
        src += "    (void)cidx; (void)sc; const bool unif = false; const FixedCompSegDesc* segp = nullptr;\n";
    }
    src += "    if (!unif) { const auto* segs = reinterpret_cast<const FixedCompSegDesc*>(col->d_segs); segp = &segs[compFindSeg(segs, col->num_segs, row)]; }\n"
           "    const FixedCompSegDesc& seg = *segp;\n"
           "    const int32_t enc = seg.encoding;\n"
           "    if (enc == 1 || seg.valid_kind == 1u) return {0ULL, 0u, 0u};\n"
           "    const uint32_t lr = uint32_t(row - seg.row_start);\n";
    if (cfg.need_null) src += "    if (!compSegValid(seg, col->d_valid, lr)) return {0ULL, 0u, 0u};\n";
    if (cfg.need_const) src += "    if (enc == 0) return {Word(seg.const_val), 1u, 0u};\n";
    if (cfg.need_uncomp || cfg.need_rle || cfg.need_bp || cfg.need_byte_split) {
        src += "    const Byte w = seg.src_width, sgn = seg.is_signed;\n"
               "    Word raw = 0ULL; bool got = false;\n";
    }
    if (cfg.need_uncomp) {
        src += "    if (enc == 4) { raw = compReadRaw(col->d_payload + seg.payload_off + Word(lr) * w, w); got = true; }\n";
    }
    if (cfg.need_rle) {
        src += "    if (enc == 2) {\n";
        if (smem_comp > 0u) {
            src += "        const Byte rm = unif ? sc->rle_mode[cidx] : 0u;\n"
                   "        if (rm == 1u) return {sc->rle_single[cidx], 1u, 0u};\n";
            if (rle_smem_slots > 0u) {
                src += "        if (unif && sc->rle_slot[cidx] < kNumRleSmem && row >= sc->rle_row0 && row <= sc->rle_row1)\n"
                       "            return {compLookupRleSmem(*sc, cidx, sc->rle_slot[cidx], row), 1u, 0u};\n";
            }
        }
        src += "        const uint32_t* pre = col->d_rle_prefix + seg.rle_prefix_off;\n"
               "        const Byte* vals = col->d_payload + seg.payload_off + 8u;\n"
               "        uint32_t rk = 0u;\n";
        if (smem_comp > 0u) {
            src += "        if (rm == 2u) rk = sc->rle_lo[cidx] + (lr - sc->rle_prev_end[cidx]);\n"
                   "        else if (rm == 3u) {\n"
                   "            uint32_t l = sc->rle_lo[cidx] + 1u, r = sc->rle_hi[cidx] + 1u;\n"
                   "            #pragma unroll 1\n"
                   "            while (l < r) { uint32_t m = l + ((r - l) >> 1u); if (pre[m] <= lr) l = m + 1u; else r = m; }\n"
                   "            rk = l - 1u;\n"
                   "        } else { rk = compFindRle(pre, seg.entry_count, lr); }\n";
        } else {
            src += "        rk = compFindRle(pre, seg.entry_count, lr);\n";
        }
        src += "        raw = compReadRaw(vals + Word(rk) * w, w); got = true;\n"
               "    }\n";
    }
    if (cfg.need_bp) {
        src += R"rtc(
    if (enc == 3) {
        const Byte* sb = col->d_payload + seg.payload_off;
        const uint32_t g = lr / kBpGroupSize, gi = lr - g * kBpGroupSize;
        const uint32_t e = compU32(sb + (seg.aux_off - (g + 1u) * 4u));
        const Byte mode = Byte(e >> 24u);
        const uint32_t off = e & 0x00FFFFFFu;
        if (mode == 2u || mode == 3u || mode == 5u) {
            const Byte* gp = sb + off;
            const Word f = compReadRaw(gp, w);
            if (mode == 2u) { raw = f; }
            else {
                const Word p1 = compReadRaw(gp + w, w);
                if (mode == 3u) raw = p1 * Word(gi) + f;
                else {
                    uint32_t bw = uint32_t(p1);
                    if (bw > uint32_t(w) * 8u) bw = uint32_t(w) * 8u;
                    raw = compExtractBp(gp + 2u * w, gi, bw) + f;
                }
            }
            got = true;
        }
)rtc";
        if (cfg.need_dfor_slow) {
            src += R"rtc(
        else if (mode == 4u) {
            const Byte* gp = sb + off;
            const Word f = compReadRaw(gp, w), d = compReadRaw(gp + 2u * w, w);
            uint32_t bw = uint32_t(compReadRaw(gp + w, w));
            if (bw > uint32_t(w) * 8u) bw = uint32_t(w) * 8u;
            const Byte* pk = gp + 3u * w;
            Word acc = d;
            #pragma unroll 1
            for (uint32_t k = 0u; k <= gi; ++k) acc += f + compExtractBp(pk, k, bw);
            raw = acc; got = true;
        }
)rtc";
        }
        src += "    }\n";
    }
    if (cfg.need_byte_split) {
        src += "    if (enc == 5) {\n"
               "        bool bs_ok = false;\n"
               "        const Word bs_val = compDecodeByteSplit(col->d_payload + seg.payload_off, lr, w, sgn, bs_ok);\n"
               "        if (bs_ok) return {bs_val, 1u, 0u};\n"
               "    }\n";
    }
    if (cfg.need_uncomp || cfg.need_rle || cfg.need_bp) {
        src += "    if (got) return {compExtend(raw, w, sgn), 1u, 0u};\n";
    }
    src += "    return {0ULL, 0u, 1u};\n}\n";

    if (smem_comp > 0u) {
        src += "__device__ __forceinline__ CompLoadRes loadCompScalar(const CompColArg& col, uint32_t cidx, Word row, const CompCache& sc) {\n"
               "    if (sc.uniform[cidx] != 0u) {\n"
               "        const FixedCompSegDesc& seg = sc.segs[cidx];\n"
               "        const int32_t enc = seg.encoding;\n"
               "        if (enc == 1 || seg.valid_kind == 1u) return {0ULL, 0u, 0u};\n";
        if (cfg.need_null || cfg.need_uncomp || cfg.need_bp || cfg.need_byte_split) {
            src += "        const uint32_t lr = uint32_t(row - seg.row_start);\n";
        }
        if (cfg.need_null) src += "        if (!compSegValid(seg, col.d_valid, lr)) return {0ULL, 0u, 0u};\n";
        if (cfg.need_const) src += "        if (enc == 0) return {Word(seg.const_val), 1u, 0u};\n";
        if (cfg.need_uncomp) {
            src += "        if (enc == 4) { const Byte w = seg.src_width; return {compExtend(compReadRaw(col.d_payload + seg.payload_off + Word(lr) * w, w), w, seg.is_signed), 1u, 0u}; }\n";
        }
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
        if (cfg.need_bp) {
            // Fast inline FOR_BP & CONSTANT_DELTA decode directly from cached segment.
            src += "        if (enc == 3) {\n"
                   "            const Byte* sb = col.d_payload + seg.payload_off;\n"
                   "            const uint32_t g = lr / kBpGroupSize, gi = lr - g * kBpGroupSize;\n"
                   "            const uint32_t e = compU32(sb + (seg.aux_off - (g + 1u) * 4u));\n"
                   "            const Byte mode = Byte(e >> 24u);\n"
                   "            const uint32_t off = e & 0x00FFFFFFu;\n"
                   "            const Byte w = seg.src_width, sgn = seg.is_signed;\n"
                   "            if (mode == 5u) {\n"
                   "                const Byte* gp = sb + off;\n"
                   "                const Word f = compReadRaw(gp, w);\n"
                   "                uint32_t bw = uint32_t(compReadRaw(gp + w, w));\n"
                   "                if (bw > uint32_t(w) * 8u) bw = uint32_t(w) * 8u;\n"
                   "                return {compExtend(compExtractBp(gp + 2u * w, gi, bw) + f, w, sgn), 1u, 0u};\n"
                   "            }\n"
                   "            if (mode == 2u) { return {compExtend(compReadRaw(sb + off, w), w, sgn), 1u, 0u}; }\n"
                   "            if (mode == 3u) { const Byte* gp = sb + off; return {compExtend(compReadRaw(gp + w, w) * Word(gi) + compReadRaw(gp, w), w, sgn), 1u, 0u}; }\n"
                   "        }\n";
        }
        src += "    }\n"
               "    return loadCompScalarSlow(&col, cidx, row, &sc);\n}\n";
    }
}

StagePreludeFlags ResolveTransitiveFlags(const StagePreludeFlags &in) {
    StagePreludeFlags f = in;
    if (f.decimal) { f.wide = true; f.limits = true; f.cell = true; }
    if (f.logical_casts) { f.casts = true; f.limits = true; f.magnitude = true; f.power10 = true; f.float_bits = true; f.cell = true; }
    if (f.casts) { f.limits = true; f.cell = true; }
    if (f.int_arith) { f.limits = true; f.cell = true; }
    if (f.rounding) { f.power10 = true; }
    if (f.calendar) { f.magnitude = true; f.cell = true; }
    if (f.canonical_nan) { f.float_bits = true; }
    if (f.order_key_f32 || f.order_key_f64) { f.float_bits = true; }
    if (f.sip_bloom) { f.hash64 = true; }
    if (f.atomic_f64) { f.float_bits = true; }
    if (f.atomic_i192) { f.atomic_u64 = true; }
    return f;
}

} // namespace

std::string CudaHipDialect::ScalarTypeName(int32_t dtype) const {
    switch (dtype) {
    case TENZZA_DTYPE_I8:   return "int8_t";
    case TENZZA_DTYPE_I16:  return "int16_t";
    case TENZZA_DTYPE_I32:  return "int32_t";
    case TENZZA_DTYPE_I64:  return "Int";
    case TENZZA_DTYPE_U8:   return "uint8_t";
    case TENZZA_DTYPE_U16:  return "uint16_t";
    case TENZZA_DTYPE_U32:  return "uint32_t";
    case TENZZA_DTYPE_U64:  return "Word";
    case TENZZA_DTYPE_F32:  return "float";
    case TENZZA_DTYPE_F64:  return "double";
    case TENZZA_DTYPE_BOOL: return "Byte";
    case TENZZA_DTYPE_I128: return "Wide";
    default:                return {};
    }
}

std::string CudaHipDialect::WideTypeName() const {
    return "Wide";
}

std::string CudaHipDialect::GlobalPtr(const std::string &type,
                                      bool is_const,
                                      bool restrict_qual) const {
    string res = is_const ? ("const " + type + "*") : (type + "*");
    if (restrict_qual) res += " __restrict__";
    return res;
}

std::string CudaHipDialect::ConstPtr(const std::string &type, bool restrict_qual) const {
    return GlobalPtr(type, /*is_const=*/true, restrict_qual);
}

std::string CudaHipDialect::SharedDecl(const std::string &type,
                                       const std::string &name,
                                       const std::string &array_suffix) const {
    return "__shared__ " + type + " " + name + array_suffix + ";";
}

std::string CudaHipDialect::KernelAttr(uint32_t block_threads, uint32_t min_blocks) const {
    return "extern \"C\" __global__ __launch_bounds__(" + to_string(block_threads) + ", " +
           to_string(min_blocks) + ")";
}

std::string CudaHipDialect::KernelEntryHeader(const std::string &entry_name,
                                              uint32_t block_threads,
                                              uint32_t min_blocks,
                                              const std::vector<std::string> &params) const {
    string hdr = KernelAttr(block_threads, min_blocks) + " void " + entry_name + "(\n";
    for (std::size_t i = 0u; i < params.size(); ++i) {
        hdr += "    " + params[i];
        hdr += (i + 1u < params.size()) ? ",\n" : ") {\n";
    }
    if (params.empty()) hdr += ") {\n";
    return hdr;
}

std::string CudaHipDialect::ThreadIdxX() const { return "threadIdx.x"; }
std::string CudaHipDialect::BlockIdxX() const { return "blockIdx.x"; }
std::string CudaHipDialect::BlockDimX() const { return "blockDim.x"; }
std::string CudaHipDialect::GridDimX() const { return "gridDim.x"; }

std::string CudaHipDialect::BlockBarrier() const { return "__syncthreads();"; }

void CudaHipDialect::EmitWaveBallot64(const std::string &pred_expr,
                                      const std::string &dst_word_var,
                                      const std::string &s_wmask_expr,
                                      const std::string &tid_expr,
                                      const std::string &indent,
                                      std::string &out) const {
    out += indent + "Word " + dst_word_var + " = 0ULL;\n";
    out += "#if defined(__HIP_DEVICE_COMPILE__) || defined(__HIP_PLATFORM_AMD__)\n";
    out += indent + "if (warpSize == 64) {\n";
    out += indent + "    " + dst_word_var + " = Word(__ballot(" + pred_expr + "));\n";
    out += indent + "} else {\n";
    out += indent + "    const uint32_t _wb_m = uint32_t(__ballot(" + pred_expr + "));\n";
    out += indent + "    if ((" + tid_expr + " & 31u) == 0u) (" + s_wmask_expr + ")[" + tid_expr + " >> 5u] = _wb_m;\n";
    out += indent + "    __syncthreads();\n";
    out += indent + "    const uint32_t _wb_pair = (" + tid_expr + " >> 6u) * 2u;\n";
    out += indent + "    " + dst_word_var + " = Word((" + s_wmask_expr + ")[_wb_pair]) | (Word((" + s_wmask_expr + ")[_wb_pair + 1u]) << 32u);\n";
    out += indent + "}\n";
    out += "#else\n";
    out += indent + "{\n";
    out += indent + "    const uint32_t _wb_m = __ballot_sync(~0u, " + pred_expr + ");\n";
    out += indent + "    if ((" + tid_expr + " & 31u) == 0u) (" + s_wmask_expr + ")[" + tid_expr + " >> 5u] = _wb_m;\n";
    out += indent + "    __syncthreads();\n";
    out += indent + "    const uint32_t _wb_pair = (" + tid_expr + " >> 6u) * 2u;\n";
    out += indent + "    " + dst_word_var + " = Word((" + s_wmask_expr + ")[_wb_pair]) | (Word((" + s_wmask_expr + ")[_wb_pair + 1u]) << 32u);\n";
    out += indent + "}\n";
    out += "#endif\n";
}

void CudaHipDialect::EmitFilterSubTileZeroSkip(const std::string &u_expr,
                                               const std::string &sw0_expr,
                                               const std::string &swe_expr,
                                               const std::string &tid_expr,
                                               const std::string &indent,
                                               std::string &out) const {
    out += "#if defined(__HIP_DEVICE_COMPILE__) || defined(__HIP_PLATFORM_AMD__)\n";
    out += indent + "if (warpSize == 64) { if (" + tid_expr + " < uint32_t(" + swe_expr + " - " +
           sw0_expr + ")) d_dst_bits[" + sw0_expr + " + " + tid_expr + "] = 0ULL; }\n";
    out += indent + "else { if ((" + tid_expr + " & 31u) == 0u) s_wmask[" + u_expr + "][" +
           tid_expr + " >> 5u] = 0u; }\n";
    out += "#else\n";
    out += indent + "if ((" + tid_expr + " & 31u) == 0u) s_wmask[" + u_expr + "][" + tid_expr +
           " >> 5u] = 0u;\n";
    out += "#endif\n";
}

void CudaHipDialect::EmitFilterSubTileBallot(const std::string &pred_expr,
                                             const std::string &u_expr,
                                             const std::string &sub_row_expr,
                                             const std::string &tid_expr,
                                             const std::string &indent,
                                             std::string &out) const {
    out += "#if defined(__HIP_DEVICE_COMPILE__) || defined(__HIP_PLATFORM_AMD__)\n";
    out += indent + "if (warpSize == 64) {\n";
    out += indent + "    const Word w64 = Word(__ballot(" + pred_expr + "));\n";
    out += indent + "    if ((" + tid_expr + " & 63u) == 0u) {\n";
    out += indent + "        const Word wi = (" + sub_row_expr + " >> 6u) + Word(" + tid_expr + " >> 6u);\n";
    out += indent + "        if ((wi << 6u) < num_rows) { d_dst_bits[wi] = w64; if (w64 != 0ULL) local_pop += Word(__popcll(w64)); }\n";
    out += indent + "    }\n";
    out += indent + "} else {\n";
    out += indent + "    const uint32_t m = uint32_t(__ballot(" + pred_expr + "));\n";
    out += indent + "    if ((" + tid_expr + " & 31u) == 0u) s_wmask[" + u_expr + "][" + tid_expr + " >> 5u] = m;\n";
    out += indent + "}\n";
    out += "#else\n";
    out += indent + "{\n";
    out += indent + "    const uint32_t m = __ballot_sync(~0u, " + pred_expr + ");\n";
    out += indent + "    if ((" + tid_expr + " & 31u) == 0u) s_wmask[" + u_expr + "][" + tid_expr + " >> 5u] = m;\n";
    out += indent + "}\n";
    out += "#endif\n";
}

void CudaHipDialect::EmitFilterTileFlushWmask(const std::string &w0_expr,
                                              const std::string &we_expr,
                                              const std::string &tid_expr,
                                              const std::string &indent,
                                              std::string &out) const {
    out += "#if defined(__HIP_DEVICE_COMPILE__) || defined(__HIP_PLATFORM_AMD__)\n";
    out += indent + "if (warpSize != 64) {\n";
    out += indent + "    __syncthreads();\n";
    out += indent + "    if (" + tid_expr + " < uint32_t(" + we_expr + " - " + w0_expr + ")) {\n";
    out += indent + "        const uint32_t su = " + tid_expr + " >> 2u, sw = (" + tid_expr + " & 3u) * 2u;\n";
    out += indent + "        const Word w64 = Word(s_wmask[su][sw]) | (Word(s_wmask[su][sw + 1u]) << 32u);\n";
    out += indent + "        d_dst_bits[" + w0_expr + " + " + tid_expr + "] = w64;\n";
    out += indent + "        if (w64 != 0ULL) local_pop += Word(__popcll(w64));\n";
    out += indent + "    }\n";
    out += indent + "    __syncthreads();\n";
    out += indent + "}\n";
    out += "#else\n";
    out += indent + "__syncthreads();\n";
    out += indent + "if (" + tid_expr + " < uint32_t(" + we_expr + " - " + w0_expr + ")) {\n";
    out += indent + "    const uint32_t su = " + tid_expr + " >> 2u, sw = (" + tid_expr + " & 3u) * 2u;\n";
    out += indent + "    const Word w64 = Word(s_wmask[su][sw]) | (Word(s_wmask[su][sw + 1u]) << 32u);\n";
    out += indent + "    d_dst_bits[" + w0_expr + " + " + tid_expr + "] = w64;\n";
    out += indent + "    if (w64 != 0ULL) local_pop += Word(__popcll(w64));\n";
    out += indent + "}\n";
    out += indent + "__syncthreads();\n";
    out += "#endif\n";
}

std::string CudaHipDialect::AtomicAddU64(const std::string &ptr_expr,
                                         const std::string &val_expr) const {
    return "atomicAddU64(" + ptr_expr + ", " + val_expr + ")";
}

std::string CudaHipDialect::AtomicOrU32(const std::string &ptr_expr,
                                        const std::string &val_expr) const {
    return "atomicOr(" + ptr_expr + ", " + val_expr + ")";
}

std::string CudaHipDialect::AtomicAddF64(const std::string &ptr_expr,
                                         const std::string &val_expr) const {
    return "atomicAddF64(" + ptr_expr + ", " + val_expr + ")";
}

std::string CudaHipDialect::BitsToFloatExpr(const std::string &bits_expr) const {
    return "asFloat(" + bits_expr + ")";
}

std::string CudaHipDialect::BitsToDoubleExpr(const std::string &bits_expr) const {
    return "asDouble(" + bits_expr + ")";
}

std::string CudaHipDialect::CanonicalizeNegZeroExpr(int32_t dtype,
                                                    const std::string &val_expr) const {
    if (dtype == TENZZA_DTYPE_F32) return "canonNegZeroF32(" + val_expr + ")";
    if (dtype == TENZZA_DTYPE_F64) return "canonNegZeroF64(" + val_expr + ")";
    return val_expr;
}

std::string CudaHipDialect::CanonicalizeNaNExpr(int32_t dtype,
                                                const std::string &val_expr) const {
    if (dtype == TENZZA_DTYPE_F32 || dtype == TENZZA_DTYPE_F64) {
        return "canonicalNaN(" + val_expr + ")";
    }
    return val_expr;
}

void CudaHipDialect::EmitPrelude(const StagePreludeFlags &raw_flags, std::string &out) const {
    const StagePreludeFlags f = ResolveTransitiveFlags(raw_flags);
    out += kDevTypesBase;
    if (f.project_out_struct) out += kDevProjectOutStruct;
    if (f.wide) out += kDevWideBase;
    if (f.cell) out += kDevCellBase;
    if (f.float_bits) out += kDevFloatBits;
    if (f.compare) out += kDevCompare;
    if (f.canonical_nan) out += kDevCanonicalNaN;
    if (f.limits) out += kDevLimits;
    if (f.magnitude) out += kDevMagnitude;
    if (f.power10) out += kDevPower10;
    if (f.bit_valid) out += kDevBitValid;
    if (f.byte_valid) out += kDevByteValid;
    if (f.order_key_f32) out += kDevOrderKeyF32;
    if (f.order_key_f64) out += kDevOrderKeyF64;
    if (f.hash64) out += kDevHash64;
    if (f.sip_bloom) out += kDevSipBloom;
    if (f.atomic_u64) out += kDevAtomicU64;
    if (f.atomic_f64) out += kDevAtomicF64;
    if (f.atomic_minmax) out += kDevAtomicMinMax;
    if (f.atomic_i192) out += kDevAtomicI192;
    if (f.block_chunk) out += kDevBlockChunk;
    if (f.pack_bits_256) out += kDevPackBits256;
    if (f.int_arith) out += kDevIntArith;
    if (f.casts) out += kDevCasts;
    if (f.logical_casts) out += kDevLogicalCasts;
    if (f.rounding) out += kDevRounding;
    if (f.decimal) out += kDevDecimal;
    if (f.calendar) out += kDevCalendar;
    if (f.comp_cache) EmitCompCacheSupport(out, f.comp_cfg);
}

void CudaHipDialect::EmitEpilogue(std::string &out) const {
    out += "} // namespace stage\n";
}

} // namespace tenzza::jit
