// SPDX-License-Identifier: Apache-2.0
// Whole-stage E5 JIT IR lowering, zero-include CUDA/HIP kernel emitter, and permanent
// synchronous module cache for fused scan + compressed-read + filter + multi-expr + A0/A4 agg.

#include "fused_agg_jit.hpp"

#include "expr/expr_cast_spec.hpp"
#include "expr/expr_row_errors.hpp"
#include "jit_cache.hpp"
#include "rtc_loader.hpp"

#include <algorithm>
#include <cctype>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>

namespace tenzza::jit {
namespace {

using std::string;
using std::to_string;

class Fnv128 {
    using Word128 = unsigned __int128;
    Word128 state_ = (Word128{0x6c62272e07bb0142ULL} << 64u) | 0x62b821756295c58dULL;
public:
    void Byte(uint8_t b) { state_ = (state_ ^ b) * ((Word128{1} << 88u) | 0x13bu); }
    void U16(uint16_t v) { Byte(uint8_t(v & 0xFFu)); Byte(uint8_t(v >> 8u)); }
    void U64(uint64_t v) { for (unsigned s = 0u; s < 64u; s += 8u) Byte(uint8_t(v >> s)); }
    void Finish(uint64_t &lo, uint64_t &hi) const { lo = uint64_t(state_); hi = uint64_t(state_ >> 64u); }
};

constexpr const char *kScalarCTypes[11] = {
    "signed char", "short", "int", "Int", "Byte", "unsigned short",
    "unsigned int", "Word", "float", "double", "Byte"
};

bool IsFixedScalarDType(uint8_t dt) { return dt <= TENZZA_DTYPE_BOOL; }
bool IsNarrowIntDType(uint8_t dt) {
    return dt == TENZZA_DTYPE_I8 || dt == TENZZA_DTYPE_I16 || dt == TENZZA_DTYPE_I32 ||
           dt == TENZZA_DTYPE_U8 || dt == TENZZA_DTYPE_U16 || dt == TENZZA_DTYPE_U32 ||
           dt == TENZZA_DTYPE_BOOL;
}
uint64_t NextPow2U64(uint64_t v) {
    if (v <= 1ULL) return 1ULL;
    --v; v |= v >> 1u; v |= v >> 2u; v |= v >> 4u; v |= v >> 8u; v |= v >> 16u; v |= v >> 32u;
    return v + 1ULL;
}

// ---------------------------------------------------------------------------
// Zero-Include Self-Contained Device Runtime Snippets (CUDA nvrtc + ROCm hipRTC)
// ---------------------------------------------------------------------------

constexpr char kDevHeaderCore[] = R"rtc(
namespace stage {
using uint64_t = unsigned long long; using uint32_t = unsigned int;
using uint16_t = unsigned short; using uint8_t = unsigned char;
using int64_t = long long; using int32_t = int; using int16_t = short; using int8_t = signed char;
using Int = long long; using Word = unsigned long long; using Byte = unsigned char;
struct FlatColArg { const void* data; const void* valid; };
struct CompColArg { const void* d_segs; const Byte* d_payload; const Word* d_valid; const uint32_t* d_rle_prefix; uint32_t num_segs, _pad; };
struct KernelCols { FlatColArg flat[32]; CompColArg comp[12]; const Word* agg_filter[16]; };
struct A0Partial { Word u0, u1, u2, u3; };
struct AggSoaSlotPtrs { Word *u64_a, *u64_b, *u64_c, *u64_d; double *f64_a; };
struct AggSoaDev { AggSoaSlotPtrs ptrs[8]; };
template<class T> struct Cell { T value; bool valid, failed; };
template<class T> __device__ __forceinline__ Cell<T> good(T v) { return {v, true, false}; }
template<class T> __device__ __forceinline__ Cell<T> missing(bool fail = false) { return {T{}, false, fail}; }
template<class T> __device__ __forceinline__ Cell<T> depend(Cell<T> r, bool f) { r.failed |= f; return r; }
__device__ __forceinline__ double asDouble(Word bits) { union { Word raw; double real; } u = {bits}; return u.real; }
__device__ __forceinline__ float asFloat(Word bits) { union { uint32_t raw; float real; } u = {uint32_t(bits)}; return (bits >> 32u) ? float(asDouble(bits)) : u.real; }
__device__ __forceinline__ Word doubleBits(double v) { union { double real; Word raw; } u = {v}; return u.raw; }
__device__ __forceinline__ uint32_t floatBits(float v) { union { float real; uint32_t raw; } u = {v}; return u.raw; }
template<class T> __device__ __forceinline__ int compare(T a, T b) { if (a != a) return (b != b) ? 0 : 1; return (b != b) ? -1 : ((a > b) - (a < b)); }
template<class T> __device__ __forceinline__ T canonical(T v) { if (v != v) return sizeof(T) == 4 ? T(asFloat(0x7fc00000u)) : T(asDouble(0x7ff8000000000000ULL)); return v == 0 ? T(0) : v; }
template<class T> __device__ __forceinline__ constexpr Word upper() { return ~0ULL >> (64 - 8 * sizeof(T) + (T(-1) < 0)); }
template<class T> __device__ __forceinline__ constexpr Int lower() { return T(-1) < 0 ? -Int(upper<T>()) - 1 : 0; }
__device__ __forceinline__ Word magnitude(Int v) { return v < 0 ? 0ULL - Word(v) : Word(v); }
__device__ __forceinline__ Int power10(int n) { Int s = 1; while (n-- > 0) s *= 10; return s; }
__device__ __forceinline__ Word readNarrowSigned(const void* d, int w, Word r) {
    if (w == 1) return Word(Int(static_cast<const int8_t*>(d)[r]));
    if (w == 2) return Word(Int(static_cast<const int16_t*>(d)[r]));
    if (w == 4) return Word(Int(static_cast<const int32_t*>(d)[r]));
    return Word(static_cast<const Int*>(d)[r]);
}
__device__ __forceinline__ bool bitValid(const Word* bits, Word r) { return !bits || (((bits[r >> 6u] >> (r & 63u)) & 1ULL) != 0ULL); }
__device__ __forceinline__ bool byteValid(const Byte* bytes, Word r) { return !bytes || (bytes[r] != 0u); }
__device__ __forceinline__ uint32_t floatOrderKey(float v) {
    uint32_t b = floatBits(v);
    if (((b & 0x7F800000u) == 0x7F800000u) && ((b & 0x007FFFFFu) != 0u)) return 0xFFFFFFFFu;
    if ((b & 0x7FFFFFFFu) == 0u) b = 0u;
    return b ^ ((b & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u);
}
__device__ __forceinline__ Word doubleOrderKey(double v) {
    Word b = doubleBits(v);
    if (((b & 0x7FF0000000000000ULL) == 0x7FF0000000000000ULL) && ((b & 0x000FFFFFFFFFFFFFULL) != 0ULL)) return ~0ULL;
    if ((b & 0x7FFFFFFFFFFFFFFFULL) == 0ULL) b = 0ULL;
    return b ^ ((b & 0x8000000000000000ULL) ? ~0ULL : 0x8000000000000000ULL);
}
template<class T> __device__ __forceinline__ Word encodeOrder64(T v, int dt) {
    if (dt == 8) return Word(floatOrderKey(float(v)));
    if (dt == 9) return doubleOrderKey(double(v));
    if (dt == 10) return (v != 0) ? 1ULL : 0ULL;
    if (dt == 0) return Word(Byte(int8_t(v)) ^ 0x80u);
    if (dt == 1) return Word(uint16_t(int16_t(v)) ^ 0x8000u);
    if (dt == 2) return Word(uint32_t(int32_t(v)) ^ 0x80000000u);
    if (dt == 3) return Word(Int(v)) ^ 0x8000000000000000ULL;
    return Word(v);
}
__device__ __forceinline__ void computeBlockChunk(Word n, Word& beg, Word& end) {
    const Word tiles = (n + 255ULL) >> 8u, per = (tiles + gridDim.x - 1ULL) / gridDim.x;
    beg = (Word(blockIdx.x) * per) << 8u; if (beg > n) beg = n;
    end = beg + (per << 8u); if (end > n) end = n;
}
)rtc";

constexpr char kDevAtomics[] = R"rtc(
__device__ __forceinline__ Word splitMix64(Word x) {
    x += 0x9E3779B97F4A7C15ULL; x = (x ^ (x >> 30u)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27u)) * 0x94D049BB133111EBULL; return x ^ (x >> 31u);
}
__device__ __forceinline__ Word combineHash64(Word s, Word v) { return splitMix64(s ^ (v + 0x9E3779B97F4A7C15ULL + (s << 6u) + (s >> 2u))); }
__device__ __forceinline__ Word atomicAddU64(Word* p, Word v) { return atomicAdd(reinterpret_cast<unsigned long long*>(p), (unsigned long long)v); }
__device__ __forceinline__ Word atomicCasU64(Word* p, Word e, Word d) { return atomicCAS(reinterpret_cast<unsigned long long*>(p), (unsigned long long)e, (unsigned long long)d); }
__device__ __forceinline__ Word atomicOrU64(Word* p, Word v) { return atomicOr(reinterpret_cast<unsigned long long*>(p), (unsigned long long)v); }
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
__device__ __forceinline__ void atomicAddF64(double* p, double v) {
#if (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 600) || defined(__HIP_DEVICE_COMPILE__)
    atomicAdd(p, v);
#else
    auto* u = reinterpret_cast<unsigned long long*>(p); unsigned long long cur = *u, ass;
    do { ass = cur; cur = atomicCAS(u, ass, doubleBits(asDouble(ass) + v)); } while (cur != ass);
#endif
}
__device__ __forceinline__ void atomicAddI192(Word* lo_p, Word* hi_p, Word* ext_p, Word vlo, Int vhi, Word vext) {
    const Word old_lo = atomicAddU64(lo_p, vlo), c0 = ((old_lo + vlo) < old_lo) ? 1ULL : 0ULL, vhi_u = Word(vhi);
    Word c1 = 0ULL;
    if (vhi_u != 0ULL) { const Word oh = atomicAddU64(hi_p, vhi_u); if ((oh + vhi_u) < oh) c1 += 1ULL; }
    if (c0 != 0ULL) { if (atomicAddU64(hi_p, 1ULL) == ~0ULL) c1 += 1ULL; }
    if (vext + c1 != 0ULL) atomicAddU64(ext_p, vext + c1);
}
)rtc";

constexpr char kDevIntArith[] = R"rtc(
template<class T> __device__ __forceinline__ Cell<T> arithmetic(int op, T lhs, T rhs) {
    constexpr Word high = upper<T>(); constexpr Int low = lower<T>();
    Word left = Word(lhs), right = Word(rhs);
    if (op == 6 || op == 27 || op == 28) {
        if (!rhs) return missing<T>();
        if (low < 0 && lhs == T(low) && rhs == T(-1)) return op == 28 ? good(T(0)) : missing<T>(true);
        return good(T(op == 28 ? lhs % rhs : lhs / rhs));
    }
    bool ovf = false;
    if constexpr (T(-1) < 0) {
        if (op == 3) ovf = rhs < 0 ? lhs < low - rhs : lhs > Int(high) - rhs;
        else if (op == 4) ovf = rhs < 0 ? lhs > Int(high) + rhs : lhs < low + rhs;
        else { __int128 p = __int128(lhs) * __int128(rhs); ovf = (p < __int128(low) || p > __int128(high)); }
    } else {
        if (op == 3) ovf = left > high - right;
        else if (op == 4) ovf = left < right;
        else { unsigned __int128 p = (unsigned __int128)(left) * (unsigned __int128)(right); ovf = (p > (unsigned __int128)(high)); }
    }
    return ovf ? missing<T>(true) : good(T(op == 3 ? left + right : op == 4 ? left - right : left * right));
}
)rtc";

constexpr char kDevCasts[] = R"rtc(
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

constexpr char kDevLogicalCasts[] = R"rtc(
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

constexpr char kDevRounding[] = R"rtc(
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

constexpr char kDevDecimal[] = R"rtc(
using Wide = __int128; using Bits = unsigned __int128;
constexpr Bits signBit = Bits(1) << 127;
__device__ __forceinline__ Bits absoluteWide(Wide v) { return v < 0 ? Bits(0) - Bits(v) : Bits(v); }
__device__ __forceinline__ Bits factor10(int n) { Bits s = 1; while (n-- > 0) s *= 10; return s; }
__device__ Bits divModBits(Bits num, Bits den, Bits& rem) {
    if (((num | den) >> 64) == 0) { Word n64 = Word(num), d64 = Word(den); rem = Bits(n64 % d64); return Bits(n64 / d64); }
    Bits q = 0, r = 0;
    for (int bit = 127; bit >= 0; --bit) { r = (r << 1) | ((num >> bit) & Bits(1)); if (r >= den) { r -= den; q |= (Bits(1) << bit); } }
    rem = r; return q;
}
__device__ __forceinline__ Bits divBits(Bits num, Bits den) { Bits r = 0; return divModBits(num, den, r); }
template<class Dest> __device__ __forceinline__ Cell<Dest> narrow(Wide v) {
    return (v < lower<Dest>() || v > Wide(upper<Dest>())) ? missing<Dest>(true) : good(Dest(v));
}
template<class Dest> __device__ __forceinline__ Cell<Dest> fixed(int op, Wide lhs, Wide rhs, int width, int shift) {
    Wide res = 0;
    if (op == 3 || op == 4) {
        res = (op == 3) ? (lhs + rhs) : (lhs - rhs);
    } else if (op == 5) {
        res = lhs * rhs;
    } else {
        Bits l = absoluteWide(lhs), r = absoluteWide(rhs); bool neg = (lhs < 0) != (rhs < 0);
        if (!r) return missing<Dest>();
        if (shift > 0) { if (l && (shift > 38 || l > divBits(signBit - 1, factor10(shift)))) return missing<Dest>(true); if (l) l *= factor10(shift); }
        else if (shift < 0) { if (shift < -38 || r > divBits(signBit - 1, factor10(-shift))) return good(Dest(0)); r *= factor10(-shift); }
        Bits q = divBits(l, r); if (q > signBit - 1 + neg) return missing<Dest>(true);
        res = neg ? Wide(Bits(0) - q) : Wide(q);
    }
    if (width && absoluteWide(res) >= factor10(width)) return missing<Dest>(true);
    return narrow<Dest>(res);
}
template<class Dest> __device__ __forceinline__ Cell<Dest> quantize(Int val, Int d, int w, unsigned sc, unsigned enc, bool near) {
    unsigned tgt = enc ? enc - 1 : d <= 0 ? 0 : d >= Int(sc) ? sc : unsigned(d);
    if (sc > 18u || tgt > 18u) return missing<Dest>(true);
    if (d < 0 && d <= Int(sc) - w) return good(Dest(0));
    int kept = d > Int(sc) ? int(sc) : int(d), drop = int(sc) - kept;
    if (drop > 18) return good(Dest(0));
    Word dv = Word(power10(drop)), mag = magnitude(val), q = mag / dv, rem = mag % dv;
    if (near && drop && rem >= (dv >> 1u)) q += 1ULL;
    Wide res = (val < 0) ? Wide(Bits(0) - Bits(q)) : Wide(Bits(q));
    int sh = int(tgt) - kept;
    if (sh > 0 && res) { if (sh > 18) return missing<Dest>(true); res *= Wide(power10(sh)); }
    else if (sh < 0) { Word rdv = Word(power10(-sh)); Word rq = Word(absoluteWide(res)) / rdv; res = res < 0 ? Wide(Bits(0) - Bits(rq)) : Wide(Bits(rq)); }
    return narrow<Dest>(res);
}
)rtc";

constexpr char kDevCalendar[] = R"rtc(
constexpr Int dayUnit = 86400000000LL, timeMax = 9223372036854775807LL, dateMax = 2147483647LL;
__device__ __forceinline__ Int divideDown(Int v, Int u) { return v / u - (v % u < 0); }
__device__ __forceinline__ Int positiveMod(Int v, Int u) { Int r = v % u; return r < 0 ? r + u : r; }
struct Civil { Int year, month, day; };
__device__ __forceinline__ Civil civil(Int days) {
    Int era = divideDown(days + 719468, 146097), off = days + 719468 - era * 146097;
    Int y = (off - off / 1460 + off / 36524 - off / 146096) / 365, ord = off - (365 * y + y / 4 - y / 100), idx = (5 * ord + 2) / 153;
    return {y + 400 * era + (idx >= 10), idx < 10 ? idx + 3 : idx - 9, ord - (153 * idx + 2) / 5 + 1};
}
__device__ __forceinline__ Int daysFrom(Int y, Int m, Int d) {
    y -= m <= 2; Int era = divideDown(y, 400), off = y - 400 * era;
    return era * 146097 + 365 * off + off / 4 - off / 100 + (153 * (m > 2 ? m - 3 : m + 9) + 2) / 5 + d - 719469;
}
__device__ __forceinline__ Int lengthOfMonth(Int y, Int m) { return daysFrom(y + (m == 12), m == 12 ? 1 : m + 1, 1) - daysFrom(y, m, 1); }
template<class Dest> __device__ __forceinline__ Cell<Dest> makeDate(Int y, Int m, Int d) {
    if (y < -6000000 || y > 6000000 || m < 1 || m > 12 || d < 1 || d > lengthOfMonth(y, m)) return missing<Dest>(true);
    Int days = daysFrom(y, m, d); return magnitude(days) >= Word(dateMax) ? missing<Dest>(true) : good(Dest(days));
}
template<class Dest, class Src> __device__ __forceinline__ Cell<Dest> temporal(int op, Src input, Int months = 0) {
    constexpr bool is_date = (sizeof(Src) == 4); constexpr Int limit = is_date ? dateMax : timeMax;
    Int raw = input, days = is_date ? raw : divideDown(raw, dayUnit), clock = is_date ? 0 : positiveMod(raw, dayUnit);
    if (magnitude(raw) >= Word(limit)) {
        if (op == 18 || op == 20 || (op >= 46 && op <= 54)) return missing<Dest>();
        Int b = sizeof(Dest) == 4 ? dateMax : timeMax;
        return good(Dest(raw > 0 ? b : -b - (raw < -limit && !(op == 83 && is_date && sizeof(Dest) == 8))));
    }
    if (op == 54) return good(Dest(is_date ? double(raw) * 86400.0 : double(raw) / 1e6));
    if (op == 19 || op == 39 || op == 40) { Int u = op == 19 ? 60000000LL : op == 39 ? 1000000LL : 3600000000LL; return good(Dest(Int(is_date ? Word(days) * dayUnit : Word(divideDown(raw, u)) * u))); }
    if (op == 41 || op == 55) return good(Dest(days));
    if (op == 46) return good(Dest(clock / 1000000 % 60));
    if (op == 20) return good(Dest(clock / 60000000 % 60));
    if (op == 47) return good(Dest(clock / 3600000000LL));
    if (op == 51) return good(Dest(positiveMod(days + 4, 7)));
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

constexpr char kDevCompBase[] = R"rtc(
struct FixedCompSegDesc {
    Word row_start; uint32_t row_count; int32_t encoding;
    uint8_t src_width, is_signed, seg_has_null, valid_kind;
    Int const_val, min_val, max_val; Word payload_off;
    uint32_t payload_bytes, aux_off, entry_count, rle_prefix_off;
    Word valid_off; uint32_t valid_bytes, has_minmax;
};
constexpr uint32_t kBpGroupSize = 2048u;
__device__ __forceinline__ uint16_t compU16(const Byte* p) { return uint16_t(p[0]) | uint16_t(uint16_t(p[1]) << 8u); }
__device__ __forceinline__ uint32_t compU32(const Byte* p) { return uint32_t(p[0]) | (uint32_t(p[1]) << 8u) | (uint32_t(p[2]) << 16u) | (uint32_t(p[3]) << 24u); }
__device__ __forceinline__ Word compU64(const Byte* p) { return Word(compU32(p)) | (Word(compU32(p + 4u)) << 32u); }
__device__ __forceinline__ Word compReadRaw(const Byte* p, Byte w) { return w == 1u ? Word(p[0]) : w == 2u ? Word(compU16(p)) : w == 4u ? Word(compU32(p)) : compU64(p); }
__device__ __forceinline__ Word compExtend(Word raw, Byte w, Byte sgn) {
    if (w == 1u) return sgn ? Word(Int(int8_t(raw))) : (raw & 0xFFULL);
    if (w == 2u) return sgn ? Word(Int(int16_t(raw))) : (raw & 0xFFFFULL);
    if (w == 4u) return sgn ? Word(Int(int32_t(raw))) : (raw & 0xFFFFFFFFULL);
    return raw;
}
__device__ __forceinline__ bool compSegValid(const FixedCompSegDesc& seg, const Word* dv, uint32_t lr) {
    if (seg.valid_kind == 0u) return true;
    if (seg.valid_kind == 1u) return false;
    return !dv || (((dv[(seg.valid_off >> 3u) + (lr >> 6u)] >> (lr & 63u)) & 1ULL) != 0ULL);
}
__device__ __forceinline__ uint32_t compFindSeg(const FixedCompSegDesc* segs, uint32_t n, Word row) {
    uint32_t lo = 0u, hi = n;
    while (lo + 1u < hi) { uint32_t m = lo + ((hi - lo) >> 1u); if (segs[m].row_start <= row) lo = m; else hi = m; }
    return lo;
}
__device__ __forceinline__ uint32_t compFindRle(const uint32_t* pre, uint32_t n, uint32_t lr) {
    uint32_t lo = 1u, hi = n;
    while (lo < hi) { uint32_t m = lo + ((hi - lo) >> 1u); if (pre[m] <= lr) lo = m + 1u; else hi = m; }
    return lo > 0u ? lo - 1u : 0u;
}
__device__ __forceinline__ Word compExtractBp(const Byte* pk, uint32_t gi, uint32_t bw) {
    if (bw == 0u) return 0ULL;
    const Byte* sb = pk + Word(gi >> 5u) * 4ULL * bw;
    const uint32_t bp = (gi & 31u) * bw, wi = bp >> 5u, sh = bp & 31u;
    Word v = Word(compU32(sb + wi * 4u)) >> sh;
    if (sh + bw > 32u) v |= Word(compU32(sb + (wi + 1u) * 4u)) << (32u - sh);
    if (sh + bw > 64u) v |= Word(compU32(sb + (wi + 2u) * 4u)) << (64u - sh);
    return bw < 64u ? (v & ((1ULL << bw) - 1ULL)) : v;
}
__device__ __forceinline__ Word compDecodeBpNonDelta(const Byte* sb, Byte mode, uint32_t off, uint32_t gi, Byte w, Byte sgn) {
    const Byte* gp = sb + off;
    if (mode == 2u) return compExtend(compReadRaw(gp, w), w, sgn);
    if (mode == 3u) return compExtend(compReadRaw(gp + w, w) * Word(gi) + compReadRaw(gp, w), w, sgn);
    uint32_t bw = uint32_t(compReadRaw(gp + w, w)); if (bw > uint32_t(w) * 8u) bw = uint32_t(w) * 8u;
    return compExtend(compExtractBp(sb + off + 2u * w, gi, bw) + compReadRaw(gp, w), w, sgn);
}
)rtc";

void EmitCompCacheSupport(string &src, uint32_t num_comp, uint32_t num_dfor, uint32_t dfor_mask, bool cold_noinline) {
    src += kDevCompBase;
    src += "constexpr uint32_t kNumComp = " + to_string(num_comp) + "u;\n";
    if (num_dfor > 0u) {
        src += "constexpr uint32_t kNumDfor = " + to_string(num_dfor) + "u, kDforMask = " +
               to_string(dfor_mask) + "u;\n";
    }
    src += "struct CompCache {\n"
           "    FixedCompSegDesc segs[kNumComp]; Word rle_single[kNumComp];\n"
           "    uint32_t rle_lo[kNumComp], rle_hi[kNumComp], rle_prev_end[kNumComp];\n"
           "    Byte uniform[kNumComp], rle_mode[kNumComp], has_any_rle;\n"
           "    Word cached_start, cached_end, rle_valid_end;\n";
    if (num_dfor > 0u) {
        src += "    Word df_bp_carry[kNumComp], df_vals[kNumDfor][256], df_scan_tmp[256];\n"
               "    uint32_t df_bp_group[kNumComp], df_bp_next_gi[kNumComp];\n"
               "    Byte df_slot[kNumComp], has_any_df_active; Word bp_valid_end, df_row0;\n";
    }
    src += "};\n__device__ __forceinline__ void initCompCache(CompCache& s) {\n"
           "    const uint32_t tid = threadIdx.x;\n"
           "    if (tid < kNumComp) { s.uniform[tid]=0u; s.rle_mode[tid]=0u; s.rle_lo[tid]=0u; s.rle_hi[tid]=0u; s.rle_prev_end[tid]=0u; s.rle_single[tid]=0ULL;\n";
    if (num_dfor > 0u) src += "        s.df_slot[tid]=0xFFu; s.df_bp_group[tid]=0xFFFFFFFFu; s.df_bp_next_gi[tid]=0u; s.df_bp_carry[tid]=0ULL;\n";
    src += "    }\n    if (tid == 0u) { s.has_any_rle=0u; s.cached_start=1ULL; s.cached_end=0ULL; s.rle_valid_end=0ULL;\n";
    if (num_dfor > 0u) src += "        s.has_any_df_active=0u; s.bp_valid_end=0ULL; s.df_row0=0ULL;\n";
    src += "    }\n}\n";
    if (num_dfor > 0u) {
        src += "__device__ __forceinline__ void blockScanU64(Word* a, uint32_t tid) {\n"
               "    __syncthreads(); for (uint32_t o=1u; o<256u; o<<=1u) { Word v=(tid>=o)?a[tid-o]:0ULL; __syncthreads(); a[tid]+=v; __syncthreads(); }\n}\n";
    }
    src += string("__device__ ") + (cold_noinline ? "__noinline__ " : "") +
           "Word refreshCompCache(const CompColArg* cols, Word row0, Word row_last, CompCache& s) {\n"
           "    const bool seg_hit = (row0 >= s.cached_start && row_last < s.cached_end);\n"
           "    const bool rle_ok = (s.has_any_rle == 0u || row_last < s.rle_valid_end);\n";
    src += (num_dfor > 0u)
               ? "    const bool df_ok = (s.has_any_df_active == 0u && row_last < s.bp_valid_end);\n"
               : "    const bool df_ok = true;\n";
    src += "    if (seg_hit && rle_ok && df_ok) {\n"
           "        Word ve = s.cached_end; if (s.has_any_rle && s.rle_valid_end < ve) ve = s.rle_valid_end;\n";
    if (num_dfor > 0u) src += "        if (s.bp_valid_end < ve) ve = s.bp_valid_end;\n";
    src += "        return ve;\n    }\n    __syncthreads(); const uint32_t tid = threadIdx.x;\n"
           "    if (!seg_hit) {\n        if (tid < kNumComp) {\n"
           "            const CompColArg& c = cols[tid]; s.rle_lo[tid]=0u; s.rle_hi[tid]=0u; s.rle_prev_end[tid]=0u; s.rle_mode[tid]=0u;\n";
    if (num_dfor > 0u) src += "            s.df_slot[tid]=0xFFu; s.df_bp_group[tid]=0xFFFFFFFFu; s.df_bp_next_gi[tid]=0u; s.df_bp_carry[tid]=0ULL;\n";
    src += R"rtc(
            if (c.num_segs > 0u) {
                const auto* segs = reinterpret_cast<const FixedCompSegDesc*>(c.d_segs);
                const FixedCompSegDesc seg = segs[compFindSeg(segs, c.num_segs, row0)];
                if (row0 >= seg.row_start && row_last < seg.row_start + Word(seg.row_count)) { s.segs[tid] = seg; s.uniform[tid] = 1u; }
                else { s.uniform[tid] = 0u; }
            } else { s.uniform[tid] = 0u; }
        }
        __syncthreads();
        if (tid == 0u) {
            Word lo = 0ULL, hi = ~0ULL; bool all_u = true, any_rle = false;
            for (uint32_t c = 0u; c < kNumComp; ++c) {
                if (s.uniform[c] == 0u) { all_u = false; continue; }
                if (s.segs[c].encoding == 2 && cols[c].d_rle_prefix && s.segs[c].entry_count > 0u) any_rle = true;
                const Word rs = s.segs[c].row_start, re = rs + Word(s.segs[c].row_count);
                if (rs > lo) lo = rs; if (re < hi) hi = re;
            }
            s.has_any_rle = any_rle ? 1u : 0u; s.rle_valid_end = 0ULL;
)rtc";
    if (num_dfor > 0u) src += "            s.bp_valid_end = 0ULL; s.has_any_df_active = 0u;\n";
    src += R"rtc(
            if (all_u && lo <= row0 && row_last < hi) { s.cached_start = lo; s.cached_end = hi; }
            else { s.cached_start = 1ULL; s.cached_end = 0ULL; }
        }
        __syncthreads();
    }
    if (s.has_any_rle != 0u && (!seg_hit || row_last >= s.rle_valid_end)) {
        if (tid < kNumComp && s.uniform[tid] != 0u) {
            const FixedCompSegDesc& seg = s.segs[tid]; const CompColArg& col = cols[tid];
            if (seg.encoding == 2 && col.d_rle_prefix && seg.entry_count > 0u && row0 >= seg.row_start) {
                const uint32_t nr = seg.entry_count, lr0 = uint32_t(row0 - seg.row_start), lr1 = uint32_t(row_last - seg.row_start);
                const uint32_t* pre = col.d_rle_prefix + seg.rle_prefix_off;
                uint32_t lo = 0u, plo = seg_hit ? s.rle_lo[tid] : 0u;
                if (seg_hit && plo < nr && pre[plo] <= lr0) {
                    if (plo + 1u >= nr || pre[plo + 1u] > lr0) lo = plo;
                    else {
                        uint32_t b = plo, st = 1u; while (b + st < nr && pre[b + st] <= lr0) { b += st; st <<= 1u; }
                        uint32_t l = b + 1u, r = (b + st < nr) ? (b + st) : nr;
                        while (l < r) { uint32_t m = l + ((r - l) >> 1u); if (pre[m] <= lr0) l = m + 1u; else r = m; }
                        lo = l > 0u ? l - 1u : 0u;
                    }
                } else { lo = compFindRle(pre, nr, lr0); }
                if (lo + 1u >= nr || pre[lo + 1u] > lr1) {
                    const Byte* vals = col.d_payload + seg.payload_off + 8u;
                    s.rle_lo[tid] = lo; s.rle_hi[tid] = lo; s.rle_prev_end[tid] = (lo + 1u < nr) ? pre[lo + 1u] : seg.row_count;
                    s.rle_single[tid] = compExtend(compReadRaw(vals + Word(lo) * seg.src_width, seg.src_width), seg.src_width, seg.is_signed);
                    s.rle_mode[tid] = 1u;
                } else {
                    uint32_t l = lo + 1u, r = (lo + (lr1 - lr0 + 1u) < nr) ? (lo + (lr1 - lr0 + 1u) + 1u) : nr;
                    while (l < r) { uint32_t m = l + ((r - l) >> 1u); if (pre[m] <= lr1) l = m + 1u; else r = m; }
                    const uint32_t hi = l > 0u ? l - 1u : lo, ls = pre[lo], he = (hi + 1u < nr) ? pre[hi + 1u] : seg.row_count;
                    s.rle_lo[tid] = lo; s.rle_hi[tid] = hi; s.rle_prev_end[tid] = ls;
                    s.rle_mode[tid] = ((he - ls) == (hi - lo + 1u)) ? 2u : 3u;
                }
            } else { s.rle_mode[tid] = 0u; }
        }
        __syncthreads();
        if (tid == 0u) {
            Word rve = ~0ULL;
            for (uint32_t c = 0u; c < kNumComp; ++c) {
                if (s.uniform[c] == 0u || s.segs[c].encoding != 2) continue;
                if (s.rle_mode[c] != 1u) { rve = 0ULL; break; }
                Word er = s.segs[c].row_start + Word(s.rle_prev_end[c]); if (er < rve) rve = er;
            }
            s.rle_valid_end = rve;
        }
        __syncthreads();
    }
)rtc";
    if (num_dfor > 0u) {
        src += R"rtc(
    if (!seg_hit || s.has_any_df_active != 0u || row_last >= s.bp_valid_end) {
        if (tid < kNumComp) s.df_slot[tid] = 0xFFu;
        __syncthreads();
        uint32_t df_used = 0u, tlen = uint32_t(row_last - row0 + 1ULL); Word bp_end = ~0ULL;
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
    if (s.cached_end <= row_last || s.has_any_df_active != 0u) return 0ULL;
    Word ve = s.cached_end; if (s.has_any_rle && s.rle_valid_end < ve) ve = s.rle_valid_end;
    if (s.bp_valid_end < ve) ve = s.bp_valid_end;
    return ve;
}
)rtc";
    } else {
        src += "    if (s.cached_end <= row_last) return 0ULL;\n"
               "    Word ve = s.cached_end; if (s.has_any_rle && s.rle_valid_end < ve) ve = s.rle_valid_end;\n    return ve;\n}\n";
    }
    src += "struct CompLoadRes { Word val; Byte ok; Byte fb; };\n";
    if (cold_noinline) {
        src += R"rtc(
__device__ __noinline__ CompLoadRes loadCompScalarSlow(const CompColArg* col, uint32_t cidx, Word row, const CompCache* sc) {
    const bool unif = (sc->uniform[cidx] != 0u);
    const FixedCompSegDesc* segp = unif ? &sc->segs[cidx] : nullptr;
    if (!unif) { const auto* segs = reinterpret_cast<const FixedCompSegDesc*>(col->d_segs); segp = &segs[compFindSeg(segs, col->num_segs, row)]; }
    const FixedCompSegDesc& seg = *segp;
    const int32_t enc = seg.encoding;
    if (enc == 1 || seg.valid_kind == 1u) return {0ULL, 0u, 0u};
    const uint32_t lr = uint32_t(row - seg.row_start);
    if (!compSegValid(seg, col->d_valid, lr)) return {0ULL, 0u, 0u};
    if (enc == 0) return {Word(seg.const_val), 1u, 0u};
    const Byte w = seg.src_width, sgn = seg.is_signed;
    if (enc == 4) return {compExtend(compReadRaw(col->d_payload + seg.payload_off + Word(lr) * w, w), w, sgn), 1u, 0u};
    if (enc == 2) {
        const Byte rm = unif ? sc->rle_mode[cidx] : 0u;
        if (rm == 1u) return {sc->rle_single[cidx], 1u, 0u};
        const uint32_t* pre = col->d_rle_prefix + seg.rle_prefix_off; const Byte* vals = col->d_payload + seg.payload_off + 8u;
        uint32_t rk = 0u;
        if (rm == 2u) rk = sc->rle_lo[cidx] + (lr - sc->rle_prev_end[cidx]);
        else if (rm == 3u) {
            uint32_t l = sc->rle_lo[cidx] + 1u, r = sc->rle_hi[cidx] + 1u;
            while (l < r) { uint32_t m = l + ((r - l) >> 1u); if (pre[m] <= lr) l = m + 1u; else r = m; }
            rk = l - 1u;
        } else { rk = compFindRle(pre, seg.entry_count, lr); }
        return {compExtend(compReadRaw(vals + Word(rk) * w, w), w, sgn), 1u, 0u};
    }
    if (enc == 3) {
        const Byte* sb = col->d_payload + seg.payload_off;
        const uint32_t g = lr / kBpGroupSize, gi = lr - g * kBpGroupSize, e = compU32(sb + (seg.aux_off - (g + 1u) * 4u));
        const Byte mode = Byte(e >> 24u); const uint32_t off = e & 0x00FFFFFFu;
        if (mode == 2u || mode == 3u || mode == 5u) return {compDecodeBpNonDelta(sb, mode, off, gi, w, sgn), 1u, 0u};
        if (mode == 4u) {
            const Byte* gp = sb + off; const Word f = compReadRaw(gp, w), d = compReadRaw(gp + 2u * w, w);
            uint32_t bw = uint32_t(compReadRaw(gp + w, w)); if (bw > uint32_t(w) * 8u) bw = uint32_t(w) * 8u;
            const Byte* pk = sb + off + 3u * w; Word acc = d;
            for (uint32_t k = 0u; k <= gi; ++k) acc += f + compExtractBp(pk, k, bw);
            return {compExtend(acc, w, sgn), 1u, 0u};
        }
    }
    return {0ULL, 0u, 1u};
}
__device__ __forceinline__ CompLoadRes loadCompScalar(const CompColArg& col, uint32_t cidx, Word row, const CompCache& sc) {
    if (sc.uniform[cidx] != 0u) {
        const FixedCompSegDesc& seg = sc.segs[cidx];
        const int32_t enc = seg.encoding;
        if (enc == 1 || seg.valid_kind == 1u) return {0ULL, 0u, 0u};
        const uint32_t lr = uint32_t(row - seg.row_start);
        if (!compSegValid(seg, col.d_valid, lr)) return {0ULL, 0u, 0u};
        if (enc == 0) return {Word(seg.const_val), 1u, 0u};
        if (enc == 4) { const Byte w = seg.src_width; return {compExtend(compReadRaw(col.d_payload + seg.payload_off + Word(lr) * w, w), w, seg.is_signed), 1u, 0u}; }
        if (enc == 2 && sc.rle_mode[cidx] == 1u) return {sc.rle_single[cidx], 1u, 0u};
)rtc";
        if (num_dfor > 0u) {
            src += "        if (enc == 3 && sc.df_slot[cidx] < kNumDfor && row >= sc.df_row0 && (row - sc.df_row0) < 256ULL) return {sc.df_vals[sc.df_slot[cidx]][row - sc.df_row0], 1u, 0u};\n";
        }
        src += "    }\n    return loadCompScalarSlow(&col, cidx, row, &sc);\n}\n";
    } else {
        src += R"rtc(
__device__ __forceinline__ CompLoadRes loadCompScalar(const CompColArg& col, uint32_t cidx, Word row, const CompCache& sc) {
    const bool unif = (sc.uniform[cidx] != 0u);
    const FixedCompSegDesc* segp = unif ? &sc.segs[cidx] : nullptr;
    if (!unif) { const auto* segs = reinterpret_cast<const FixedCompSegDesc*>(col.d_segs); segp = &segs[compFindSeg(segs, col.num_segs, row)]; }
    const FixedCompSegDesc& seg = *segp;
    const int32_t enc = seg.encoding;
    if (enc == 1 || seg.valid_kind == 1u) return {0ULL, 0u, 0u};
    const uint32_t lr = uint32_t(row - seg.row_start);
    if (!compSegValid(seg, col.d_valid, lr)) return {0ULL, 0u, 0u};
    if (enc == 0) return {Word(seg.const_val), 1u, 0u};
    const Byte w = seg.src_width, sgn = seg.is_signed;
    if (enc == 4) return {compExtend(compReadRaw(col.d_payload + seg.payload_off + Word(lr) * w, w), w, sgn), 1u, 0u};
    if (enc == 2) {
        const Byte rm = unif ? sc.rle_mode[cidx] : 0u;
        if (rm == 1u) return {sc.rle_single[cidx], 1u, 0u};
        const uint32_t* pre = col.d_rle_prefix + seg.rle_prefix_off; const Byte* vals = col.d_payload + seg.payload_off + 8u;
        uint32_t rk = 0u;
        if (rm == 2u) rk = sc.rle_lo[cidx] + (lr - sc.rle_prev_end[cidx]);
        else if (rm == 3u) {
            uint32_t l = sc.rle_lo[cidx] + 1u, r = sc.rle_hi[cidx] + 1u;
            while (l < r) { uint32_t m = l + ((r - l) >> 1u); if (pre[m] <= lr) l = m + 1u; else r = m; }
            rk = l - 1u;
        } else { rk = compFindRle(pre, seg.entry_count, lr); }
        return {compExtend(compReadRaw(vals + Word(rk) * w, w), w, sgn), 1u, 0u};
    }
    if (enc == 3) {
)rtc";
        if (num_dfor > 0u) {
            src += "        if (sc.df_slot[cidx] < kNumDfor && row >= sc.df_row0 && (row - sc.df_row0) < 256ULL) return {sc.df_vals[sc.df_slot[cidx]][row - sc.df_row0], 1u, 0u};\n";
        }
        src += R"rtc(
        const Byte* sb = col.d_payload + seg.payload_off;
        const uint32_t g = lr / kBpGroupSize, gi = lr - g * kBpGroupSize, e = compU32(sb + (seg.aux_off - (g + 1u) * 4u));
        const Byte mode = Byte(e >> 24u); const uint32_t off = e & 0x00FFFFFFu;
        if (mode == 2u || mode == 3u || mode == 5u) return {compDecodeBpNonDelta(sb, mode, off, gi, w, sgn), 1u, 0u};
        if (mode == 4u) {
            const Byte* gp = sb + off; const Word f = compReadRaw(gp, w), d = compReadRaw(gp + 2u * w, w);
            uint32_t bw = uint32_t(compReadRaw(gp + w, w)); if (bw > uint32_t(w) * 8u) bw = uint32_t(w) * 8u;
            const Byte* pk = sb + off + 3u * w; Word acc = d;
            for (uint32_t k = 0u; k <= gi; ++k) acc += f + compExtractBp(pk, k, bw);
            return {compExtend(acc, w, sgn), 1u, 0u};
        }
    }
    return {0ULL, 0u, 1u};
}
)rtc";
    }
}

// ---------------------------------------------------------------------------
// Per-Stage Expression Emission + CSE Column Loading
// ---------------------------------------------------------------------------

struct ExprEmitFlags { bool int_arith = false, casts = false, logical_casts = false, rounding = false, decimal = false, calendar = false; };

bool EmitExprCode(const FusedExprIR &expr, const string &prefix, const string &indent,
                  ExprEmitFlags &flags, string &code_out, string &res_var_out) {
    struct RegInfo { int dtype = -1; string name; };
    RegInfo regs[kFusedMaxExprRegs];
    for (size_t idx = 0u; idx < expr.instructions.size(); ++idx) {
        const auto &ins = expr.instructions[idx];
        const uint8_t op = ins.opcode, dt = ins.result_type;
        if (!IsFixedScalarDType(dt) || ins.dst_reg >= kFusedMaxExprRegs) return false;
        const string type = kScalarCTypes[dt], code = to_string(op);
        const bool is_flt = (dt == TENZZA_DTYPE_F32 || dt == TENZZA_DTYPE_F64);
        const uint8_t use = expr::RegisterOperands(op, ins.src1_reg, ins.aux_u8);
        const uint8_t ops[3] = {ins.src0_reg, ins.src1_reg, ins.src2_reg};
        string names[3], vals[3], valid, failed; int sdts[3] = {-1, -1, -1};
        for (unsigned p = 0u; p < 3u; ++p) {
            if ((use & (1u << p)) == 0u) continue;
            if (ops[p] >= kFusedMaxExprRegs || regs[ops[p]].name.empty()) return false;
            sdts[p] = regs[ops[p]].dtype; names[p] = regs[ops[p]].name; vals[p] = names[p] + ".value";
            if (!valid.empty()) { valid += " && "; failed += " || "; }
            valid += names[p] + ".valid"; failed += names[p] + ".failed";
        }
        const string &left = vals[0], &right = vals[1], &first = names[0], &second = names[1];
        const string cmp = "compare(" + left + "," + right + ")";
        const string cslot = "d_consts[" + to_string(ins.const_slot) + "]";
        const string null_v = "missing<" + type + ">()", fail_v = "missing<" + type + ">(true)";
        auto mk_good = [&](const string &v) { return "good(static_cast<" + type + ">(" + v + "))"; };
        auto opt_arg = [&](int cap) -> string {
            if (use == 1u) return "Int(" + cslot + ")";
            if (cap && expr::IsUnsignedIntDType(static_cast<uint8_t>(sdts[1])))
                return "Int(" + right + ">" + to_string(cap) + " ? " + to_string(cap) + ":" + right + ")";
            return "Int(" + right + ")";
        };
        string rhs; bool strict = (use != 0u);
        switch (op) {
        case TENZZA_EOP_COLUMN: {
            const string cid = to_string(ins.unified_col_idx);
            rhs = "Cell<" + type + ">{c" + cid + "_v,c" + cid + "_ok,false}";
            break;
        }
        case TENZZA_EOP_CONSTANT:
            if ((ins.flags & 1u) != 0u) rhs = null_v;
            else if (is_flt) rhs = mk_good((dt == TENZZA_DTYPE_F32 ? "asFloat(" : "asDouble(") + cslot + ")");
            else rhs = mk_good(dt == TENZZA_DTYPE_BOOL ? (cslot + "!=0ULL") : cslot);
            break;
        case TENZZA_EOP_REFERENCE: rhs = first; break;
        case TENZZA_EOP_CASE_WHEN:
            strict = false; failed = first + ".failed";
            rhs = "(" + first + ".valid && " + left + ") ? " + second + " : " + names[2];
            break;
        case TENZZA_EOP_COALESCE:
            strict = false; failed = first + ".failed";
            rhs = first + ".valid ? " + first + " : " + second;
            break;
        case TENZZA_EOP_AND:
        case TENZZA_EOP_OR: {
            strict = false; const bool is_or = (op == TENZZA_EOP_OR); const string t = is_or ? "" : "!";
            rhs = "(" + first + ".valid && " + t + left + ") || (" + second + ".valid && " + t + right +
                  ") ? " + mk_good(is_or ? "1" : "0") + " : (" + valid + " ? " + mk_good(is_or ? "0" : "1") + ":" + null_v + ")";
            break;
        }
        case TENZZA_EOP_NOT: rhs = mk_good("!" + left); break;
        case TENZZA_EOP_IS_NULL:
        case TENZZA_EOP_IS_NOT_NULL:
            strict = false; rhs = mk_good(string(op == TENZZA_EOP_IS_NULL ? "!" : "") + first + ".valid"); break;
        case TENZZA_EOP_IS_TRUE: case TENZZA_EOP_IS_FALSE: case TENZZA_EOP_IS_NOT_TRUE: case TENZZA_EOP_IS_NOT_FALSE:
            strict = false;
            rhs = mk_good(string(op >= TENZZA_EOP_IS_NOT_TRUE ? "!(" : "(") + first + ".valid && " +
                          (op == TENZZA_EOP_IS_FALSE || op == TENZZA_EOP_IS_NOT_FALSE ? "!" : "") + left + ")");
            break;
        case TENZZA_EOP_IS_DISTINCT_FROM:
        case TENZZA_EOP_IS_NOT_DISTINCT_FROM:
            strict = false;
            rhs = mk_good(string(op == TENZZA_EOP_IS_DISTINCT_FROM ? "!(" : "(") + first + ".valid==" + second +
                          ".valid && (!" + first + ".valid || " + cmp + "==0))");
            break;
        case TENZZA_EOP_NULLIF:
            strict = false; rhs = "(" + valid + " && " + cmp + "==0) ? " + null_v + " : " + first; break;
        case TENZZA_EOP_GREATEST:
        case TENZZA_EOP_LEAST:
            strict = false;
            rhs = "(!" + first + ".valid || (" + second + ".valid && " + cmp + (op == TENZZA_EOP_GREATEST ? "<0" : ">0") + ")) ? " + second + " : " + first;
            break;
        case TENZZA_EOP_EQUAL: case TENZZA_EOP_NOT_EQUAL: case TENZZA_EOP_LESS_THAN:
        case TENZZA_EOP_LESS_THAN_OR_EQUAL: case TENZZA_EOP_GREATER_THAN: case TENZZA_EOP_GREATER_THAN_OR_EQUAL: {
            static constexpr const char *kT[6] = {"==0", "!=0", "<0", "<=0", ">0", ">=0"};
            rhs = mk_good(cmp + kT[op - TENZZA_EOP_EQUAL]); break;
        }
        case TENZZA_EOP_ADD: case TENZZA_EOP_SUBTRACT: case TENZZA_EOP_MULTIPLY:
        case TENZZA_EOP_DIVIDE: case TENZZA_EOP_INT_DIV: case TENZZA_EOP_MOD:
            if (is_flt) {
                if (op == TENZZA_EOP_DIVIDE) rhs = mk_good("canonical(" + type + "(double(" + left + "))/" + type + "(double(" + right + ")))");
                else if (op == TENZZA_EOP_MOD || op == TENZZA_EOP_INT_DIV)
                    rhs = right + "==0 ? " + null_v + " : " + mk_good(string(dt == TENZZA_DTYPE_F32 ? "fmodf(" : "fmod(") + left + "," + right + ")");
                else rhs = mk_good(left + (op == TENZZA_EOP_ADD ? "+" : op == TENZZA_EOP_SUBTRACT ? "-" : "*") + right);
            } else { flags.int_arith = true; rhs = "arithmetic<" + type + ">(" + code + "," + left + "," + right + ")"; }
            break;
        case TENZZA_EOP_DECIMAL_ADD: case TENZZA_EOP_DECIMAL_SUBTRACT:
        case TENZZA_EOP_DECIMAL_MULTIPLY: case TENZZA_EOP_DECIMAL_DIV: {
            flags.decimal = true; const bool is_div = (op == TENZZA_EOP_DECIMAL_DIV);
            const int act = is_div ? 6 : (3 + int(op - TENZZA_EOP_DECIMAL_ADD));
            const int w = expr::ResolveDecimalWidth(ins.aux_u8, is_div ? 0LL : ins.meta_i64, dt == TENZZA_DTYPE_I32 ? 9 : 18);
            const int64_t sh = is_div ? std::clamp<int64_t>(ins.meta_i64, -39LL, 39LL) : 0LL;
            rhs = "fixed<" + type + ">(" + to_string(act) + ",Wide(" + left + "),Wide(" + right + ")," + to_string(w) + "," + to_string(sh) + ")";
            break;
        }
        case TENZZA_EOP_DECIMAL_ROUND:
        case TENZZA_EOP_DECIMAL_TRUNC: {
            flags.decimal = true;
            int w = ins.aux_u8 ? int(ins.aux_u8) : (dt == TENZZA_DTYPE_I16 ? 4 : dt == TENZZA_DTYPE_I32 ? 9 : 18);
            if (w > 18) w = 18;
            rhs = "quantize<" + type + ">(Wide(" + left + ")," + opt_arg(64) + "," + to_string(w) + "," +
                  to_string(uint32_t(ins.meta_u64)) + "u," + to_string(uint32_t(ins.meta_u64 >> 32u)) + "u," +
                  (op == TENZZA_EOP_DECIMAL_ROUND ? "true" : "false") + ")";
            break;
        }
        case TENZZA_EOP_CAST:
        case TENZZA_EOP_TRY_CAST:
            if ((ins.flags & expr::cast::kLogicalCast) != 0u) {
                flags.casts = true; flags.logical_casts = true;
                rhs = "convertLogical<" + type + ">(" + left + "," + to_string(ins.meta_u64) + "ULL," +
                      to_string(sdts[0]) + "," + to_string(dt) + "," + (op == TENZZA_EOP_TRY_CAST ? "true" : "false") + ")";
            } else if (dt == TENZZA_DTYPE_BOOL) rhs = mk_good(left + "!=0");
            else { flags.casts = true; rhs = "convert<" + type + ">(" + left + (op == TENZZA_EOP_CAST ? ",true)" : ",false)"); }
            break;
        case TENZZA_EOP_NEG:
        case TENZZA_EOP_ABS:
            if (is_flt) rhs = mk_good(op == TENZZA_EOP_NEG ? ("-" + left) : (string(dt == TENZZA_DTYPE_F32 ? "fabsf(" : "fabs(") + left + ")"));
            else if (expr::IsUnsignedIntDType(dt)) { if (op == TENZZA_EOP_NEG) return false; rhs = first; }
            else rhs = left + "==lower<" + type + ">() ? " + fail_v + " : " +
                       mk_good(op == TENZZA_EOP_NEG ? ("-" + left) : ("(" + left + "<0 ? -" + left + ":" + left + ")"));
            break;
        case TENZZA_EOP_FLOOR: case TENZZA_EOP_CEIL: case TENZZA_EOP_TRUNC: case TENZZA_EOP_SQRT:
        case TENZZA_EOP_POW: case TENZZA_EOP_LN: case TENZZA_EOP_LOG10: case TENZZA_EOP_EXP: {
            static constexpr const char *kFns[10] = {"floor","ceil","trunc","","","sqrt","pow","log","log10","exp"};
            string fn = kFns[op - TENZZA_EOP_FLOOR]; if (dt == TENZZA_DTYPE_F32) fn += "f";
            rhs = is_flt ? mk_good(fn + "(" + left + (op == TENZZA_EOP_POW ? ("," + right) : "") + ")") : first;
            if (op == TENZZA_EOP_SQRT) rhs = left + "<0 ? " + fail_v + " : " + rhs;
            if (op == TENZZA_EOP_LN || op == TENZZA_EOP_LOG10) rhs = left + "<=0 ? " + fail_v + " : " + rhs;
            break;
        }
        case TENZZA_EOP_SIGN: rhs = mk_good("(" + left + ">0)-(" + left + "<0)"); break;
        case TENZZA_EOP_ROUND: flags.rounding = true; rhs = mk_good("roundedValue(" + left + "," + opt_arg(400) + ")"); break;
        case TENZZA_EOP_BIT_AND: rhs = mk_good("(" + left + "&" + right + ")"); break;
        case TENZZA_EOP_BIT_OR:  rhs = mk_good("(" + left + "|" + right + ")"); break;
        case TENZZA_EOP_BIT_XOR: rhs = mk_good("(" + left + "^" + right + ")"); break;
        case TENZZA_EOP_BIT_NOT: rhs = mk_good("~" + left); break;
        case TENZZA_EOP_BIT_SHL:
        case TENZZA_EOP_BIT_SHR: {
            const string past = "Word(" + right + ")>=8u*sizeof(" + type + ")";
            rhs = (op == TENZZA_EOP_BIT_SHR)
                      ? mk_good(past + " ? 0 : (" + left + ">>" + right + ")")
                      : ("(" + left + "<0 || " + right + "<0) ? " + fail_v + " : !" + left + " ? " + first +
                         " : (" + past + " || Word(" + left + ")>(upper<" + type + ">()>>" + right + ")) ? " + fail_v +
                         " : " + mk_good("Word(" + left + ")<<" + right));
            break;
        }
        case TENZZA_EOP_EPOCH_MS:
            rhs = (expr::IsUnsignedIntDType(static_cast<uint8_t>(sdts[0])) ? "Word(" : "magnitude(") + left +
                  ")>9223372036854775ULL ? " + fail_v + " : " + mk_good("Int(" + left + ")*1000LL");
            break;
        case TENZZA_EOP_MAKE_DATE:
            flags.calendar = true; rhs = "makeDate<" + type + ">(" + left + "," + right + "," + vals[2] + ")";
            if (sdts[0] == TENZZA_DTYPE_U64) rhs = left + ">6000000ULL ? " + fail_v + " : " + rhs;
            break;
        case TENZZA_EOP_ADD_MONTHS_INTERVAL:
            flags.calendar = true; rhs = "temporal<" + type + ">(" + code + "," + left + "," + opt_arg(0) + ")";
            if (sdts[1] == TENZZA_DTYPE_U64) rhs = right + ">9223372036854775807ULL ? " + fail_v + " : " + rhs;
            break;
        default:
            if (!(op >= TENZZA_EOP_EXTRACT_YEAR && op <= TENZZA_EOP_EXTRACT_MINUTE) &&
                !(op >= TENZZA_EOP_DATE_TRUNC_SECOND && op <= TENZZA_EOP_TIMESTAMP_TO_DATE)) return false;
            flags.calendar = true; rhs = "temporal<" + type + ">(" + code + "," + left + ")";
            break;
        }
        if (strict) rhs = "(" + valid + ") ? (" + rhs + ") : " + null_v;
        if (!failed.empty()) rhs = "depend((" + rhs + "),(" + failed + "))";
        const string rname = prefix + "_r" + to_string(idx);
        code_out += indent + "const auto " + rname + " = " + rhs + ";\n";
        regs[ins.dst_reg] = {int(dt), rname};
    }
    if (expr.output_reg >= kFusedMaxExprRegs || regs[expr.output_reg].name.empty()) return false;
    res_var_out = regs[expr.output_reg].name;
    return true;
}

void EmitColumnLoad(const FusedColDesc &cd, uint32_t cid, const string &indent, string &body) {
    const string id = to_string(cid), type = kScalarCTypes[cd.dtype];
    if (cd.storage_kind == FusedColStorageKind::CompressedFixed) {
        body += indent + "const CompLoadRes c" + id + "_lr = loadCompScalar(d_cols->comp[" +
                to_string(cd.comp_slot) + "]," + to_string(cd.comp_slot) + "u,r,s_comp);\n" +
                indent + "if (c" + id + "_lr.fb) { local_fb = true; local_aborted = true; break; }\n" +
                indent + "const bool c" + id + "_ok = (c" + id + "_lr.ok != 0u); (void)c" + id + "_ok; const Word c" + id + "_raw = c" + id + "_lr.val;\n";
        if (cd.dtype == TENZZA_DTYPE_BOOL) body += indent + "const Byte c" + id + "_v = (c" + id + "_raw != 0ULL) ? 1u : 0u;\n";
        else if (cd.dtype == TENZZA_DTYPE_F32) body += indent + "const float c" + id + "_v = asFloat(c" + id + "_raw);\n";
        else if (cd.dtype == TENZZA_DTYPE_F64) body += indent + "const double c" + id + "_v = asDouble(c" + id + "_raw);\n";
        else body += indent + "const " + type + " c" + id + "_v = static_cast<" + type + ">(c" + id + "_raw);\n";
        return;
    }
    if (cd.has_nulls != 0u) {
        body += indent + "const bool c" + id + "_ok = " +
                (cd.storage_kind == FusedColStorageKind::FlatByteValid
                     ? ("byteValid(static_cast<const Byte*>(d_cols->flat[" + id + "].valid),r)")
                     : ("bitValid(static_cast<const Word*>(d_cols->flat[" + id + "].valid),r)")) +
                "; (void)c" + id + "_ok;\n";
    } else {
        body += indent + "const bool c" + id + "_ok = true; (void)c" + id + "_ok;\n";
    }
    string lexpr = (cd.fixed_width != 0u && cd.dtype != TENZZA_DTYPE_F32 && cd.dtype != TENZZA_DTYPE_F64)
                       ? ("static_cast<" + type + ">(readNarrowSigned(d_cols->flat[" + id + "].data," + to_string(cd.fixed_width) + ",r))")
                       : (cd.dtype == TENZZA_DTYPE_BOOL
                              ? ("static_cast<Byte>(static_cast<const Byte*>(d_cols->flat[" + id + "].data)[r] != 0u)")
                              : ("static_cast<const " + type + "*>(d_cols->flat[" + id + "].data)[r]"));
    if (cd.fixed_width != 0u && cd.dtype == TENZZA_DTYPE_BOOL) lexpr = "static_cast<Byte>((" + lexpr + ") != 0)";
    body += indent + "const " + type + " c" + id + "_v = " +
            (cd.has_nulls ? ("c" + id + "_ok ? (" + lexpr + ") : static_cast<" + type + ">(0)") : lexpr) + ";\n";
}

void EmitFlatPointerHoists(const FusedAggStructuralIR &ir, string &body) {
    for (uint32_t a = 0u; a < ir.num_aggs; ++a)
        if (ir.aggs[a].has_agg_filter != 0u)
            body += "    const Word *__restrict__ af" + to_string(a) + "_bits = d_cols->agg_filter[" + to_string(a) + "];\n";
}

// ---------------------------------------------------------------------------
// Mode A0 Kernel Generator (Ungrouped 1..16 Aggs, Scalar Regs, Zero Spill)
// ---------------------------------------------------------------------------

bool EmitModeA0Kernel(const FusedAggStructuralIR &ir, const string &entry, ExprEmitFlags &flags, string &ksrc) {
    bool share_pass_cnt[kFusedMaxUngroupedAggs]{}, use_has_bit[kFusedMaxUngroupedAggs]{};
    bool need_pass_cnt = false, need_has_mask = false;
    for (uint32_t a = 0u; a < ir.num_aggs; ++a) {
        const auto &ag = ir.aggs[a];
        if (ag.has_agg_filter == 0u && (ag.agg_op == TENZZA_AGG_OP_COUNT_STAR || ag.input_nullable == 0u)) {
            share_pass_cnt[a] = true; need_pass_cnt = true;
        } else if (ag.agg_op == TENZZA_AGG_OP_SUM_I128 || ag.agg_op == TENZZA_AGG_OP_SUM_F64 ||
                   ag.agg_op == TENZZA_AGG_OP_MIN || ag.agg_op == TENZZA_AGG_OP_MAX) {
            use_has_bit[a] = true; need_has_mask = true;
        }
    }

    string body;
    if (ir.num_comp_cols > 0u) {
        body += "    union SharedArena { CompCache comp; A0Partial part[256]; };\n"
                "    __shared__ SharedArena s_arena; CompCache& s_comp = s_arena.comp; A0Partial* s_part = s_arena.part;\n";
    } else {
        body += "    __shared__ A0Partial s_part[256];\n";
    }
    body += "    __shared__ uint32_t s_stop; const uint32_t tid = threadIdx.x;\n";
    if (ir.num_comp_cols > 0u) body += "    initCompCache(s_comp);\n";
    body += "    if (tid == 0u) s_stop = 0u; __syncthreads();\n";
    EmitFlatPointerHoists(ir, body);

    if (need_pass_cnt) body += "    uint32_t pass_cnt = 0u;\n";
    if (need_has_mask) body += "    uint32_t has_mask = 0u;\n";
    for (uint32_t a = 0u; a < ir.num_aggs; ++a) {
        const auto &ag = ir.aggs[a]; const string id = to_string(a);
        const bool need_cnt = !share_pass_cnt[a] && !use_has_bit[a];
        if (ag.agg_op == TENZZA_AGG_OP_COUNT_STAR || ag.agg_op == TENZZA_AGG_OP_COUNT) {
            if (need_cnt) body += "    uint32_t a" + id + "_cnt = 0u;\n";
        } else if (ag.agg_op == TENZZA_AGG_OP_SUM_I128 || (ag.agg_op == TENZZA_AGG_OP_AVG && ag.is_int_avg != 0u)) {
            if (IsNarrowIntDType(ag.input_dtype)) {
                const bool u = expr::IsUnsignedIntDType(ag.input_dtype) || ag.input_dtype == TENZZA_DTYPE_BOOL;
                body += string("    ") + (u ? "Word" : "Int") + " a" + id + "_s = 0;\n";
            } else { body += "    Word a" + id + "_lo = 0ULL, a" + id + "_hi = 0ULL;\n"; }
            if (need_cnt) body += "    uint32_t a" + id + "_cnt = 0u;\n";
        } else if (ag.agg_op == TENZZA_AGG_OP_SUM_F64 || ag.agg_op == TENZZA_AGG_OP_AVG) {
            body += "    double a" + id + "_d = 0.0;\n";
            if (need_cnt) body += "    uint32_t a" + id + "_cnt = 0u;\n";
        } else {
            const bool is_min = (ag.agg_op == TENZZA_AGG_OP_MIN);
            if (ag.input_dtype == TENZZA_DTYPE_F32 || ag.input_dtype == TENZZA_DTYPE_F64)
                body += "    Word a" + id + "_mm = " + string(is_min ? "~0ULL" : "0ULL") + ";\n";
            else {
                const string t = kScalarCTypes[ag.input_dtype];
                body += "    " + t + " a" + id + "_mm = static_cast<" + t + ">(" + (is_min ? "upper<" : "lower<") + t + ">());\n";
            }
            if (need_cnt) body += "    uint32_t a" + id + "_cnt = 0u;\n";
        }
    }
    body += "    bool local_ovf = false, local_fb = false, local_aborted = false;\n"
            "    Word row_begin = 0ULL, row_end = 0ULL; computeBlockChunk(num_rows, row_begin, row_end);\n";
    if (ir.num_comp_cols > 0u) body += "    Word cached_fast_end = 0ULL;\n";
    body += "    uint32_t tile_iter = 0u;\n"
            "    for (Word block_row = row_begin; block_row < row_end; block_row += 256ULL, ++tile_iter) {\n"
            "        if ((tile_iter & 63u) == 0u) {\n"
            "            if (tid == 0u) { uint32_t ab = (d_abort_flag && *reinterpret_cast<const volatile uint32_t*>(d_abort_flag)) ? 1u : 0u;\n"
            "                if (ab | *reinterpret_cast<const volatile uint32_t*>(&d_flags[0]) | *reinterpret_cast<const volatile uint32_t*>(&d_flags[1])) s_stop = 1u; }\n"
            "            __syncthreads(); if (s_stop != 0u) { local_aborted = true; break; }\n        }\n";
    if (ir.has_global_filter_bits != 0u || ir.num_comp_cols > 0u)
        body += "        const Word block_end = (block_row + 256ULL < row_end) ? (block_row + 256ULL) : row_end;\n";
    if (ir.has_global_filter_bits != 0u) {
        body += "        if ((block_row & 63ULL) == 0ULL) { Word any_b = 0ULL;\n"
                "            for (Word w = block_row >> 6u, we = (block_end + 63ULL) >> 6u; w < we; ++w) any_b |= d_global_filter[w];\n"
                "            if (any_b == 0ULL) continue; }\n";
    }
    if (ir.num_comp_cols > 0u)
        body += "        if (block_end > cached_fast_end) cached_fast_end = refreshCompCache(d_cols->comp, block_row, block_end - 1ULL, s_comp);\n";
    body += "        const Word r = block_row + tid;\n        do {\n            if (r >= row_end || local_aborted) break;\n";
    if (ir.has_global_filter_bits != 0u) body += "            if (!bitValid(d_global_filter, r)) break;\n";
    for (uint32_t c = 0u; c < ir.num_cols; ++c)
        if (ir.cols[c].is_filter_col != 0u) EmitColumnLoad(ir.cols[c], c, "            ", body);
    if (ir.has_filter_prog != 0u) {
        string fres; if (!EmitExprCode(ir.filter_expr, "f", "            ", flags, body, fres)) return false;
        body += "            if (" + fres + ".failed) { local_ovf = true; local_aborted = true; break; }\n"
                "            if (!" + fres + ".valid || !" + fres + ".value) break;\n";
    }
    for (uint32_t c = 0u; c < ir.num_cols; ++c)
        if (ir.cols[c].is_filter_col == 0u && ir.cols[c].is_payload_col != 0u) EmitColumnLoad(ir.cols[c], c, "            ", body);
    if (need_pass_cnt) body += "            ++pass_cnt;\n";

    for (uint32_t a = 0u; a < ir.num_aggs; ++a) {
        const auto &ag = ir.aggs[a]; const string id = to_string(a); const bool sh = share_pass_cnt[a];
        const string ind = (ag.has_agg_filter != 0u) ? "                " : "            ";
        if (ag.has_agg_filter != 0u) body += "            if (bitValid(af" + id + "_bits, r)) {\n";
        if (ag.agg_op == TENZZA_AGG_OP_COUNT_STAR) { if (!sh) body += ind + "++a" + id + "_cnt;\n"; }
        else {
            string vexpr, okexpr;
            if (ag.is_expr != 0u) {
                string ares; if (!EmitExprCode(ag.expr, "ag" + id, ind, flags, body, ares)) return false;
                body += ind + "if (" + ares + ".failed) { local_ovf = true; local_aborted = true; break; }\n";
                vexpr = ares + ".value"; okexpr = ares + ".valid";
            } else { vexpr = "c" + to_string(ag.unified_col_idx) + "_v"; okexpr = "c" + to_string(ag.unified_col_idx) + "_ok"; }
            const bool need_ok = (ag.input_nullable != 0u);
            const string ind2 = need_ok ? (ind + "    ") : ind;
            if (need_ok) body += ind + "if (" + okexpr + ") {\n";
            const string bit_m = to_string(1u << a) + "u";
            const string first_cond = sh ? "(pass_cnt == 1u)" : (use_has_bit[a] ? ("((has_mask & " + bit_m + ") == 0u)") : ("(a" + id + "_cnt == 0u)"));
            const string mark_seen = sh ? string() : (use_has_bit[a] ? (ind2 + "has_mask |= " + bit_m + ";\n") : (ind2 + "++a" + id + "_cnt;\n"));
            if (ag.agg_op == TENZZA_AGG_OP_COUNT) { if (!sh) body += ind2 + "++a" + id + "_cnt;\n"; }
            else if (ag.agg_op == TENZZA_AGG_OP_SUM_I128 || (ag.agg_op == TENZZA_AGG_OP_AVG && ag.is_int_avg != 0u)) {
                const bool u = expr::IsUnsignedIntDType(ag.input_dtype) || ag.input_dtype == TENZZA_DTYPE_BOOL;
                if (IsNarrowIntDType(ag.input_dtype)) {
                    body += ind2 + "a" + id + "_s += static_cast<" + string(u ? "Word" : "Int") + ">(" + vexpr + ");\n";
                } else {
                    body += ind2 + "{ const Word uv = static_cast<Word>(" + vexpr + "), pl = a" + id + "_lo; a" + id + "_lo = pl + uv;\n" +
                            ind2 + "  a" + id + "_hi += " + string(u ? "0ULL" : "((static_cast<Int>(uv)<0)?~0ULL:0ULL)") + " + ((a" + id + "_lo < pl)?1ULL:0ULL); }\n";
                }
                body += mark_seen;
            } else if (ag.agg_op == TENZZA_AGG_OP_SUM_F64 || ag.agg_op == TENZZA_AGG_OP_AVG) {
                body += ind2 + "{ const double dv = static_cast<double>(" + vexpr + "); a" + id + "_d = " + first_cond + " ? dv : (a" + id + "_d + dv); }\n";
                body += mark_seen;
            } else {
                const bool is_min = (ag.agg_op == TENZZA_AGG_OP_MIN);
                if (ag.input_dtype == TENZZA_DTYPE_F32 || ag.input_dtype == TENZZA_DTYPE_F64) {
                    body += ind2 + "{ const Word ok = encodeOrder64(" + vexpr + "," + to_string(ag.input_dtype) + "); "
                            "if (" + first_cond + " || (ok " + string(is_min ? "<" : ">") + " a" + id + "_mm)) a" + id + "_mm = ok; }\n";
                } else {
                    body += ind2 + "if (" + first_cond + " || (" + vexpr + string(is_min ? " < " : " > ") + "a" + id + "_mm)) a" + id + "_mm = " + vexpr + ";\n";
                }
                body += mark_seen;
            }
            if (need_ok) body += ind + "}\n";
        }
        if (ag.has_agg_filter != 0u) body += "            }\n";
    }
    body += "        } while (false);\n    }\n"
            "    if (local_ovf) atomicOr(&d_flags[0], 1u);\n    if (local_fb) atomicOr(&d_flags[1], 1u);\n    __syncthreads();\n";

    for (uint32_t a = 0u; a < ir.num_aggs; ++a) {
        const auto &ag = ir.aggs[a]; const string id = to_string(a);
        const string cnt_v = share_pass_cnt[a]
                                 ? "Word(pass_cnt)"
                                 : (use_has_bit[a] ? ("((has_mask & " + to_string(1u << a) + "u) ? 1ULL : 0ULL)")
                                                   : ("Word(a" + id + "_cnt)"));
        body += "    { A0Partial st{0ULL, 0ULL, 0ULL, 0ULL};\n";
        if (ag.agg_op == TENZZA_AGG_OP_COUNT_STAR || ag.agg_op == TENZZA_AGG_OP_COUNT) {
            body += "        st.u0 = " + cnt_v + ";\n";
        } else if (ag.agg_op == TENZZA_AGG_OP_SUM_I128 || (ag.agg_op == TENZZA_AGG_OP_AVG && ag.is_int_avg != 0u)) {
            if (IsNarrowIntDType(ag.input_dtype)) {
                const bool u = expr::IsUnsignedIntDType(ag.input_dtype) || ag.input_dtype == TENZZA_DTYPE_BOOL;
                body += "        st.u0 = static_cast<Word>(a" + id + "_s); st.u1 = " + (u ? "0ULL" : ("(a" + id + "_s < 0) ? ~0ULL : 0ULL")) + ";\n";
            } else { body += "        st.u0 = a" + id + "_lo; st.u1 = a" + id + "_hi;\n"; }
            body += "        st.u2 = (static_cast<Int>(st.u1) < 0) ? ~0ULL : 0ULL; st.u3 = " + cnt_v + ";\n";
        } else if (ag.agg_op == TENZZA_AGG_OP_SUM_F64 || ag.agg_op == TENZZA_AGG_OP_AVG) {
            body += "        st.u0 = doubleBits(a" + id + "_d); st.u3 = " + cnt_v + ";\n";
        } else {
            body += (ag.input_dtype == TENZZA_DTYPE_F32 || ag.input_dtype == TENZZA_DTYPE_F64)
                        ? ("        st.u0 = a" + id + "_mm; st.u3 = " + cnt_v + ";\n")
                        : ("        st.u0 = (" + cnt_v + " != 0ULL) ? encodeOrder64(a" + id + "_mm," + to_string(ag.input_dtype) + ") : 0ULL; st.u3 = " + cnt_v + ";\n");
        }
        body += "        s_part[tid] = st; __syncthreads();\n"
                "        for (uint32_t s = 128u; s > 0u; s >>= 1u) { if (tid < s) {\n"
                "            A0Partial& d = s_part[tid]; const A0Partial& o = s_part[tid + s];\n";
        if (ag.agg_op == TENZZA_AGG_OP_COUNT_STAR || ag.agg_op == TENZZA_AGG_OP_COUNT) {
            body += "            d.u0 += o.u0;\n";
        } else if (ag.agg_op == TENZZA_AGG_OP_SUM_I128 || (ag.agg_op == TENZZA_AGG_OP_AVG && ag.is_int_avg != 0u)) {
            body += "            if (o.u3 != 0ULL) { Word nl = d.u0 + o.u0, c0 = nl < d.u0, nh0 = d.u1 + o.u1, c1a = nh0 < d.u1, nh = nh0 + c0, c1b = nh < nh0;\n"
                    "                d.u0 = nl; d.u1 = nh; d.u2 = d.u2 + o.u2 + c1a + c1b; d.u3 += o.u3; }\n";
        } else if (ag.agg_op == TENZZA_AGG_OP_SUM_F64 || ag.agg_op == TENZZA_AGG_OP_AVG) {
            body += "            if (o.u3 != 0ULL) { d.u0 = (d.u3 == 0ULL) ? o.u0 : doubleBits(asDouble(d.u0) + asDouble(o.u0)); d.u3 += o.u3; }\n";
        } else {
            body += "            if (o.u3 != 0ULL) { if (d.u3 == 0ULL || (o.u0 " + string(ag.agg_op == TENZZA_AGG_OP_MIN ? "<" : ">") + " d.u0)) d.u0 = o.u0; d.u3 += o.u3; }\n";
        }
        body += "        } __syncthreads(); }\n"
                "        if (tid == 0u) d_partials[" + id + "ULL * Word(gridDim.x) + Word(blockIdx.x)] = s_part[0];\n"
                "        __syncthreads(); }\n";
    }
    body += "}\n";
    const int min_blocks = (ir.num_aggs > 8u && (ir.num_dfor_slots > 0u || flags.decimal || flags.logical_casts))
                               ? 2
                               : (ir.num_aggs > 8u ? 3 : 4);
    ksrc = "extern \"C\" __global__ __launch_bounds__(256, " + to_string(min_blocks) + ") void " + entry + "(\n"
           "    const KernelCols *__restrict__ d_cols, const Word *__restrict__ d_consts,\n"
           "    const Word *__restrict__ d_global_filter, Word num_rows,\n"
           "    A0Partial *__restrict__ d_partials, uint32_t *__restrict__ d_flags,\n"
           "    const uint32_t *__restrict__ d_abort_flag) {\n" +
           body;
    return true;
}

// ---------------------------------------------------------------------------
// Mode B1/B2/B3 Grouped Kernel Generator (1..2 Keys, 1..8 Aggs)
// ---------------------------------------------------------------------------

void EmitGlobalHtProbeHelpers(bool key_is_128, bool noinline_probe, string &src) {
    const string q = noinline_probe ? "__noinline__" : "__forceinline__";
    if (!key_is_128) {
        src += "\n__device__ " + q + " uint32_t probeGlobal64(Word* d_keys, uint32_t* d_rep, Word ht_cap, Word key, bool is_null, uint32_t rrow, uint32_t* d_grow) {";
        src += R"rtc(
    if (is_null) { const uint32_t ns = uint32_t(ht_cap + 1ULL); if (*reinterpret_cast<const volatile uint32_t*>(&d_rep[ns]) == 0xFFFFFFFFu) atomicCAS(&d_rep[ns], 0xFFFFFFFFu, rrow); return ns; }
    if (key == ~0ULL) { const uint32_t ss = uint32_t(ht_cap); if (*reinterpret_cast<const volatile uint32_t*>(&d_rep[ss]) == 0xFFFFFFFFu) atomicCAS(&d_rep[ss], 0xFFFFFFFFu, rrow); return ss; }
    const Word mask = ht_cap - 1ULL, max_p = ht_cap < 256ULL ? ht_cap : 256ULL;
    Word sl = splitMix64(key) & mask;
    for (Word st = 0ULL; st < max_p; ++st) {
        const Word cur = *reinterpret_cast<const volatile Word*>(&d_keys[sl]);
        if (cur == key) return uint32_t(sl);
        if (cur == ~0ULL) {
            const Word prev = atomicCasU64(&d_keys[sl], ~0ULL, key);
            if (prev == ~0ULL) { d_rep[sl] = rrow; return uint32_t(sl); }
            if (prev == key) return uint32_t(sl);
        }
        sl = (sl + 1ULL) & mask;
    }
    atomicOr(d_grow, 1u); return 0xFFFFFFFFu;
}
)rtc";
    } else {
        src += R"rtc(
__device__ __forceinline__ Word hashKey128(Word k0, Word k1, uint32_t nm) {
    Word h = combineHash64(combineHash64(0x243F6A8885A308D3ULL ^ Word(nm), splitMix64(k0)), splitMix64(k1));
    return h ? h : 1ULL;
}
)rtc";
        src += "__device__ " + string(noinline_probe ? "__noinline__ " : "") +
               "uint32_t probeGlobal128(Word* d_ent, Word* d_k0, Word* d_k1, Word ht_cap, Word k0, Word k1, uint32_t nm, uint32_t rrow, uint32_t* d_grow) {\n";
        src += R"rtc(
    const Word h = hashKey128(k0, k1, nm), tag_nm = ((h >> 35u) << 2u) | Word(nm & 3u), des_pend = (tag_nm << 33u) | Word(rrow);
    const Word mask = ht_cap - 1ULL, max_p = ht_cap < 256ULL ? ht_cap : 256ULL;
    Word sl = h & mask; uint32_t matched = 0xFFFFFFFFu, retries = 0u; bool done = false;
    for (Word st = 0ULL; st < max_p && !done; ) {
        Word cur = *reinterpret_cast<const volatile Word*>(&d_ent[sl]);
        if (cur == ~0ULL) {
            const Word prev = atomicCasU64(&d_ent[sl], ~0ULL, des_pend);
            if (prev == ~0ULL) { d_k0[sl] = k0; d_k1[sl] = k1; __threadfence(); atomicOrU64(&d_ent[sl], 1ULL << 32u); matched = uint32_t(sl); done = true; }
            else cur = prev;
        }
        if (!done) {
            if ((cur >> 33u) == tag_nm && ((cur & (1ULL << 32u)) == 0ULL)) cur = atomicAddU64(&d_ent[sl], 0ULL);
            if ((cur & (1ULL << 32u)) != 0ULL) {
                if ((cur >> 33u) == tag_nm) {
                    __threadfence();
                    if (*reinterpret_cast<const volatile Word*>(&d_k0[sl]) == k0 && *reinterpret_cast<const volatile Word*>(&d_k1[sl]) == k1) { matched = uint32_t(sl); done = true; }
                }
                if (!done) { sl = (sl + 1ULL) & mask; ++st; retries = 0u; }
            } else if ((cur >> 33u) != tag_nm) { sl = (sl + 1ULL) & mask; ++st; retries = 0u; }
            else if (++retries > 65536u) { atomicOr(d_grow, 1u); return 0xFFFFFFFFu; }
        }
    }
    if (!done) atomicOr(d_grow, 1u);
    return matched;
}
)rtc";
    }
}

void EmitSmemHtHelpers(const FusedAggStructuralIR &ir, string &src) {
    if (ir.smem_cap == 0u) return;
    if (ir.key_is_128 == 0u) {
        src += R"rtc(
__device__ __forceinline__ uint32_t lookupSmem64(Word* rk, uint32_t* rr, uint32_t scap, Word key, bool is_null, uint32_t row) {
    if (is_null) { const uint32_t ls = scap + 1u; if (*reinterpret_cast<const volatile uint32_t*>(&rr[ls]) == 0xFFFFFFFFu) atomicCAS(&rr[ls], 0xFFFFFFFFu, row); return ls; }
    if (key == ~0ULL) { const uint32_t ls = scap; if (*reinterpret_cast<const volatile uint32_t*>(&rr[ls]) == 0xFFFFFFFFu) atomicCAS(&rr[ls], 0xFFFFFFFFu, row); return ls; }
    const uint32_t mask = scap - 1u; uint32_t s = uint32_t(splitMix64(key)) & mask;
    for (uint32_t st = 0u; st < 8u; ++st) {
        const Word cur = *reinterpret_cast<const volatile Word*>(&rk[s]);
        if (cur == key) return s;
        if (cur == ~0ULL) {
            const Word prev = atomicCasU64(&rk[s], ~0ULL, key);
            if (prev == ~0ULL) { rr[s] = row; return s; }
            if (prev == key) return s;
        }
        s = (s + 1u) & mask;
    }
    return 0xFFFFFFFFu;
}
)rtc";
    } else {
        src += R"rtc(
__device__ __forceinline__ uint32_t lookupSmem128(Word* re, Word* rk0, Word* rk1, uint32_t scap, Word k0, Word k1, uint32_t nm, uint32_t row) {
    const Word h = hashKey128(k0, k1, nm), tag_nm = ((h >> 35u) << 2u) | Word(nm & 3u), des_pend = (tag_nm << 33u) | Word(row);
    const uint32_t mask = scap - 1u; uint32_t s = uint32_t(h) & mask;
    for (uint32_t st = 0u; st < 8u; ++st) {
        Word cur = *reinterpret_cast<const volatile Word*>(&re[s]); bool claimed = false;
        if (cur == ~0ULL) {
            const Word prev = atomicCasU64(&re[s], ~0ULL, des_pend);
            if (prev == ~0ULL) { rk0[s] = k0; rk1[s] = k1; __threadfence_block(); atomicOrU64(&re[s], 1ULL << 32u); claimed = true; }
            else cur = prev;
        }
        if (claimed) return s;
        if ((cur >> 33u) == tag_nm) {
            if ((cur & (1ULL << 32u)) == 0ULL) cur = *reinterpret_cast<const volatile Word*>(&re[s]);
            if ((cur & (1ULL << 32u)) != 0ULL) {
                __threadfence_block();
                if (*reinterpret_cast<const volatile Word*>(&rk0[s]) == k0 && *reinterpret_cast<const volatile Word*>(&rk1[s]) == k1) return s;
            } else return 0xFFFFFFFFu;
        }
        s = (s + 1u) & mask;
    }
    return 0xFFFFFFFFu;
}
)rtc";
    }
}

void EmitAccumGlobalOne(const FusedAggItemIR &ag, uint32_t a, const string &sl, const string &ve, const string &ind, string &b) {
    const string ptr = "d_soa->ptrs[" + to_string(a) + "]";
    if (ag.agg_op == TENZZA_AGG_OP_COUNT_STAR || ag.agg_op == TENZZA_AGG_OP_COUNT) {
        b += ind + "atomicAddU64(&" + ptr + ".u64_a[" + sl + "], 1ULL);\n";
    } else if (ag.agg_op == TENZZA_AGG_OP_SUM_I128 || (ag.agg_op == TENZZA_AGG_OP_AVG && ag.is_int_avg != 0u)) {
        const bool u = expr::IsUnsignedIntDType(ag.input_dtype) || ag.input_dtype == TENZZA_DTYPE_BOOL;
        b += ind + "{ const Word lo = " + (u ? ("Word(" + ve + ")") : ("Word(Int(" + ve + "))")) + "; const Int hi = " +
             string(u ? "0LL" : "(Int(lo)<0?-1LL:0LL)") + "; atomicAddI192(&" + ptr + ".u64_a[" + sl + "],&" + ptr + ".u64_b[" +
             sl + "],&" + ptr + ".u64_c[" + sl + "],lo,hi,hi<0?~0ULL:0ULL);\n" + ind +
             (ag.agg_op == TENZZA_AGG_OP_AVG
                  ? ("  atomicAddU64(&" + ptr + ".u64_d[" + sl + "], 1ULL); }\n")
                  : ("  if (*reinterpret_cast<const volatile Word*>(&" + ptr + ".u64_d[" + sl + "]) == 0ULL) atomicAddU64(&" + ptr + ".u64_d[" + sl + "], 1ULL); }\n"));
    } else if (ag.agg_op == TENZZA_AGG_OP_SUM_F64 || ag.agg_op == TENZZA_AGG_OP_AVG) {
        b += ind + "atomicAddF64(&" + ptr + ".f64_a[" + sl + "], double(" + ve + "));\n" + ind +
             (ag.agg_op == TENZZA_AGG_OP_AVG
                  ? ("atomicAddU64(&" + ptr + ".u64_b[" + sl + "], 1ULL);\n")
                  : ("if (*reinterpret_cast<const volatile Word*>(&" + ptr + ".u64_b[" + sl + "]) == 0ULL) atomicAddU64(&" + ptr + ".u64_b[" + sl + "], 1ULL);\n"));
    } else {
        b += ind + "{ " + string(ag.agg_op == TENZZA_AGG_OP_MIN ? "atomicMinU64" : "atomicMaxU64") + "(&" + ptr + ".u64_a[" + sl +
             "], encodeOrder64(" + ve + "," + to_string(ag.input_dtype) + "));\n" + ind +
             "  if (*reinterpret_cast<const volatile Word*>(&" + ptr + ".u64_b[" + sl + "]) == 0ULL) atomicAddU64(&" + ptr + ".u64_b[" + sl + "], 1ULL); }\n";
    }
}

void EmitAccumSmemOne(const FusedAggItemIR &ag, uint32_t total_slots, const string &idx, const string &ve, const string &ind, string &b) {
    const string base = to_string(uint32_t(ag.smem_word_off) * total_slots) + "u", ts = to_string(total_slots) + "u";
    if (ag.agg_op == TENZZA_AGG_OP_COUNT_STAR || ag.agg_op == TENZZA_AGG_OP_COUNT) {
        b += ind + "atomicAddU64(&s_pool[" + base + "+" + idx + "], 1ULL);\n";
    } else if (ag.agg_op == TENZZA_AGG_OP_SUM_I128 || (ag.agg_op == TENZZA_AGG_OP_AVG && ag.is_int_avg != 0u)) {
        const bool u = expr::IsUnsignedIntDType(ag.input_dtype) || ag.input_dtype == TENZZA_DTYPE_BOOL;
        if (ag.smem_mode == 1u || ag.smem_mode == 2u) {
            b += ind + "{ Word sv = " + (u ? ("Word(" + ve + ")") : ("Word(Int(" + ve + "))")) +
                 "; if (sv != 0ULL) atomicAddU64(&s_pool[" + base + "+" + idx + "], sv);";
            if (ag.smem_mode == 1u) {
                b += (ag.agg_op == TENZZA_AGG_OP_AVG)
                         ? (" atomicAddU64(&s_pool[" + base + "+" + ts + "+" + idx + "], 1ULL);")
                         : (" if (*reinterpret_cast<const volatile Word*>(&s_pool[" + base + "+" + ts + "+" + idx + "])==0ULL) atomicAddU64(&s_pool[" + base + "+" + ts + "+" + idx + "], 1ULL);");
            }
            b += " }\n";
        } else {
            b += ind + "{ Word lo = " + (u ? ("Word(" + ve + ")") : ("Word(Int(" + ve + "))")) + "; Int hi = " +
                 string(u ? "0LL" : "(Int(lo)<0?-1LL:0LL)") + "; atomicAddI192(&s_pool[" + base + "+" + idx + "],&s_pool[" +
                 base + "+" + ts + "+" + idx + "],&s_pool[" + base + "+2u*" + ts + "+" + idx + "],lo,hi,hi<0?~0ULL:0ULL); " +
                 (ag.agg_op == TENZZA_AGG_OP_AVG
                      ? ("atomicAddU64(&s_pool[" + base + "+3u*" + ts + "+" + idx + "], 1ULL); }\n")
                      : ("if (*reinterpret_cast<const volatile Word*>(&s_pool[" + base + "+3u*" + ts + "+" + idx + "])==0ULL) atomicAddU64(&s_pool[" + base + "+3u*" + ts + "+" + idx + "], 1ULL); }\n"));
        }
    } else if (ag.agg_op == TENZZA_AGG_OP_SUM_F64 || ag.agg_op == TENZZA_AGG_OP_AVG) {
        b += ind + "atomicAddF64(reinterpret_cast<double*>(&s_pool[" + base + "+" + idx + "]), double(" + ve + "));\n";
        if (ag.smem_mode != 3u) {
            b += ind + (ag.agg_op == TENZZA_AGG_OP_AVG
                            ? ("atomicAddU64(&s_pool[" + base + "+" + ts + "+" + idx + "], 1ULL);\n")
                            : ("if (*reinterpret_cast<const volatile Word*>(&s_pool[" + base + "+" + ts + "+" + idx + "])==0ULL) atomicAddU64(&s_pool[" + base + "+" + ts + "+" + idx + "], 1ULL);\n"));
        }
    } else {
        b += ind + "{ " + string(ag.agg_op == TENZZA_AGG_OP_MIN ? "atomicMinU64" : "atomicMaxU64") + "(&s_pool[" + base + "+" + idx +
             "], encodeOrder64(" + ve + "," + to_string(ag.input_dtype) + ")); if (*reinterpret_cast<const volatile Word*>(&s_pool[" +
             base + "+" + ts + "+" + idx + "])==0ULL) atomicAddU64(&s_pool[" + base + "+" + ts + "+" + idx + "], 1ULL); }\n";
    }
}

bool EmitModeBKernel(const FusedAggStructuralIR &ir, const string &entry, ExprEmitFlags &flags, string &ksrc) {
    const bool use_smem = (ir.mode == FusedAggMode::GroupedB1SmemRep || ir.mode == FusedAggMode::GroupedB2SmemBlock);
    const bool is_b1 = (ir.mode == FusedAggMode::GroupedB1SmemRep), is_128 = (ir.key_is_128 != 0u);
    const uint32_t reps = use_smem ? uint32_t(ir.smem_reps) : 0u, scap = use_smem ? uint32_t(ir.smem_cap) : 0u;
    const uint32_t extra = (!is_128 && use_smem) ? (ir.key_has_nulls ? 2u : 1u) : 0u;
    const uint32_t stride_slots = scap + extra, total_slots = reps * stride_slots;
    const uint32_t pool_words = total_slots * uint32_t(ir.smem_wps);

    uint32_t cstar_mask = 0u; int coal_a = -1;
    if (!use_smem) {
        for (uint32_t a = 0u; a < ir.num_aggs; ++a) {
            if (ir.aggs[a].has_agg_filter != 0u) continue;
            if (ir.aggs[a].agg_op == TENZZA_AGG_OP_COUNT_STAR) cstar_mask |= (1u << a);
            else if (coal_a < 0 && (ir.aggs[a].agg_op == TENZZA_AGG_OP_COUNT || ir.aggs[a].agg_op == TENZZA_AGG_OP_SUM_I128 ||
                                    ir.aggs[a].agg_op == TENZZA_AGG_OP_SUM_F64 || ir.aggs[a].agg_op == TENZZA_AGG_OP_AVG))
                coal_a = int(a);
        }
    }

    string body;
    EmitGlobalHtProbeHelpers(is_128, use_smem, body);
    if (use_smem) EmitSmemHtHelpers(ir, body);
    body += string("extern \"C\" __global__ ") +
            (ir.num_aggs > 8u ? "__launch_bounds__(256, 3)" : "__launch_bounds__(256, 4)") +
            " void " + entry + "(\n"
            "    const KernelCols *__restrict__ d_cols, const Word *__restrict__ d_consts,\n"
            "    const Word *__restrict__ d_global_filter, Word num_rows,\n"
            "    Word *__restrict__ d_ht_k0, Word *__restrict__ d_ht_k1, Word *__restrict__ d_ht_k2,\n"
            "    uint32_t *__restrict__ d_ht_rep, const AggSoaDev *__restrict__ d_soa,\n"
            "    Word ht_cap, uint32_t *__restrict__ d_flags, const uint32_t *__restrict__ d_abort_flag) {\n";
    if (!is_128) body += "    (void)d_ht_k1; (void)d_ht_k2;\n"; else body += "    (void)d_ht_rep;\n";
    if (ir.num_comp_cols > 0u) body += "    __shared__ CompCache s_comp;\n";
    if (use_smem) {
        if (!is_128) body += "    __shared__ Word s_keys[" + to_string(reps * scap) + "]; __shared__ uint32_t s_rep[" + to_string(total_slots) + "];\n";
        else body += "    __shared__ Word s_ent[" + to_string(total_slots) + "], s_k0[" + to_string(total_slots) + "], s_k1[" + to_string(total_slots) + "];\n";
        body += "    __shared__ Word s_pool[" + to_string(pool_words) + "];\n";
    }
    body += "    __shared__ uint32_t s_stop; const uint32_t tid = threadIdx.x;\n";
    if (ir.num_comp_cols > 0u) body += "    initCompCache(s_comp);\n";
    body += "    if (tid == 0u) s_stop = 0u;\n";
    if (use_smem) {
        if (!is_128) {
            body += "    for (uint32_t i = tid; i < " + to_string(reps * scap) + "u; i += 256u) s_keys[i] = ~0ULL;\n"
                    "    for (uint32_t i = tid; i < " + to_string(total_slots) + "u; i += 256u) s_rep[i] = 0xFFFFFFFFu;\n";
        } else {
            body += "    for (uint32_t i = tid; i < " + to_string(total_slots) + "u; i += 256u) s_ent[i] = ~0ULL;\n";
        }
        body += "    for (uint32_t i = tid; i < " + to_string(pool_words) + "u; i += 256u) s_pool[i] = 0ULL;\n";
        for (uint32_t a = 0u; a < ir.num_aggs; ++a)
            if (ir.aggs[a].agg_op == TENZZA_AGG_OP_MIN)
                body += "    for (uint32_t i = tid; i < " + to_string(total_slots) + "u; i += 256u) s_pool[" +
                        to_string(uint32_t(ir.aggs[a].smem_word_off) * total_slots) + "u + i] = ~0ULL;\n";
    }
    body += "    __syncthreads();\n";
    EmitFlatPointerHoists(ir, body);
    if (is_b1) {
        body += "    const uint32_t my_rep = tid >> 6u;\n";
        if (!is_128) body += "    Word* my_skeys = &s_keys[my_rep*" + to_string(scap) + "u]; uint32_t* my_srep = &s_rep[my_rep*" + to_string(stride_slots) + "u];\n";
        else body += "    Word *my_sent = &s_ent[my_rep*" + to_string(scap) + "u], *my_sk0 = &s_k0[my_rep*" + to_string(scap) + "u], *my_sk1 = &s_k1[my_rep*" + to_string(scap) + "u];\n";
    }
    if (!use_smem) {
        body += "    bool has_prev = false; uint32_t prev_slot = 0xFFFFFFFFu;\n";
        body += !is_128 ? "    Word prev_k0 = 0ULL; bool prev_null = false;\n" : "    Word prev_k0 = 0ULL, prev_k1 = 0ULL; uint32_t prev_nm = 0u;\n";
        if (cstar_mask != 0u) body += "    Word r_cstar = 0ULL;\n";
        if (coal_a >= 0) {
            const auto &cag = ir.aggs[coal_a]; body += "    Word r_cnt = 0ULL;\n";
            if (cag.agg_op == TENZZA_AGG_OP_SUM_I128 || (cag.agg_op == TENZZA_AGG_OP_AVG && cag.is_int_avg != 0u)) body += "    Word r_lo = 0ULL; Int r_hi = 0LL;\n";
            else if (cag.agg_op == TENZZA_AGG_OP_SUM_F64 || cag.agg_op == TENZZA_AGG_OP_AVG) body += "    double r_d = 0.0;\n";
        }
        body += "    auto flush_run = [&]() {\n";
        if (cstar_mask != 0u) {
            body += "        if (r_cstar != 0ULL) {\n";
            for (uint32_t a = 0u; a < ir.num_aggs; ++a)
                if ((cstar_mask & (1u << a)) != 0u) body += "            atomicAddU64(&d_soa->ptrs[" + to_string(a) + "].u64_a[prev_slot], r_cstar);\n";
            body += "            r_cstar = 0ULL; }\n";
        }
        if (coal_a >= 0) {
            const auto &cag = ir.aggs[coal_a]; const string cid = to_string(coal_a);
            body += "        if (r_cnt != 0ULL) {\n";
            if (cag.agg_op == TENZZA_AGG_OP_COUNT) body += "            atomicAddU64(&d_soa->ptrs[" + cid + "].u64_a[prev_slot], r_cnt);\n";
            else if (cag.agg_op == TENZZA_AGG_OP_SUM_I128 || (cag.agg_op == TENZZA_AGG_OP_AVG && cag.is_int_avg != 0u))
                body += "            atomicAddI192(&d_soa->ptrs[" + cid + "].u64_a[prev_slot],&d_soa->ptrs[" + cid + "].u64_b[prev_slot],&d_soa->ptrs[" + cid + "].u64_c[prev_slot],r_lo,r_hi,r_hi<0?~0ULL:0ULL);\n"
                        "            atomicAddU64(&d_soa->ptrs[" + cid + "].u64_d[prev_slot], r_cnt); r_lo = 0ULL; r_hi = 0LL;\n";
            else body += "            atomicAddF64(&d_soa->ptrs[" + cid + "].f64_a[prev_slot], r_d); atomicAddU64(&d_soa->ptrs[" + cid + "].u64_b[prev_slot], r_cnt); r_d = 0.0;\n";
            body += "            r_cnt = 0ULL; }\n";
        }
        body += "    };\n";
    }

    body += "    bool local_ovf = false, local_fb = false, local_aborted = false;\n"
            "    Word row_begin = 0ULL, row_end = 0ULL; computeBlockChunk(num_rows, row_begin, row_end);\n";
    if (ir.num_comp_cols > 0u) body += "    Word cached_fast_end = 0ULL;\n";
    body += "    uint32_t tile_iter = 0u;\n"
            "    for (Word block_row = row_begin; block_row < row_end; block_row += 256ULL, ++tile_iter) {\n"
            "        if ((tile_iter & 31u) == 0u) {\n"
            "            if (tid == 0u) { uint32_t ab = (d_abort_flag && *reinterpret_cast<const volatile uint32_t*>(d_abort_flag)) ? 1u : 0u;\n"
            "                if (ab | *reinterpret_cast<const volatile uint32_t*>(&d_flags[0]) | *reinterpret_cast<const volatile uint32_t*>(&d_flags[1]) | *reinterpret_cast<const volatile uint32_t*>(&d_flags[2])) s_stop = 1u; }\n"
            "            __syncthreads(); if (s_stop != 0u) { local_aborted = true; break; }\n        }\n";
    if (ir.has_global_filter_bits != 0u || ir.num_comp_cols > 0u)
        body += "        const Word block_end = (block_row + 256ULL < row_end) ? (block_row + 256ULL) : row_end;\n";
    if (ir.has_global_filter_bits != 0u) {
        body += "        if ((block_row & 63ULL) == 0ULL) { Word any_b = 0ULL;\n"
                "            for (Word w = block_row >> 6u, we = (block_end + 63ULL) >> 6u; w < we; ++w) any_b |= d_global_filter[w];\n"
                "            if (any_b == 0ULL) continue; }\n";
    }
    if (ir.num_comp_cols > 0u)
        body += "        if (block_end > cached_fast_end) cached_fast_end = refreshCompCache(d_cols->comp, block_row, block_end - 1ULL, s_comp);\n";
    body += "        const Word r = block_row + tid;\n        do {\n            if (r >= row_end || local_aborted) break;\n";
    if (ir.has_global_filter_bits != 0u) body += "            if (!bitValid(d_global_filter, r)) break;\n";
    for (uint32_t c = 0u; c < ir.num_cols; ++c)
        if (ir.cols[c].is_filter_col != 0u) EmitColumnLoad(ir.cols[c], c, "            ", body);
    if (ir.has_filter_prog != 0u) {
        string fres; if (!EmitExprCode(ir.filter_expr, "f", "            ", flags, body, fres)) return false;
        body += "            if (" + fres + ".failed) { local_ovf = true; local_aborted = true; break; }\n"
                "            if (!" + fres + ".valid || !" + fres + ".value) break;\n";
    }
    for (uint32_t c = 0u; c < ir.num_cols; ++c)
        if (ir.cols[c].is_filter_col == 0u && ir.cols[c].is_payload_col != 0u) EmitColumnLoad(ir.cols[c], c, "            ", body);

    string kv[2], kok[2];
    for (uint32_t k = 0u; k < ir.num_keys; ++k) {
        if (ir.keys[k].is_expr != 0u) {
            string kres; if (!EmitExprCode(ir.keys[k].expr, "k" + to_string(k), "            ", flags, body, kres)) return false;
            body += "            if (" + kres + ".failed) { local_ovf = true; local_aborted = true; break; }\n";
            kv[k] = kres + ".value"; kok[k] = kres + ".valid";
        } else { kv[k] = "c" + to_string(ir.keys[k].unified_col_idx) + "_v"; kok[k] = "c" + to_string(ir.keys[k].unified_col_idx) + "_ok"; }
    }
    if (!is_128) {
        if (ir.num_keys == 1u)
            body += "            const bool key_null = !" + kok[0] + "; const Word key64 = key_null ? 0ULL : encodeOrder64(" + kv[0] + "," + to_string(ir.keys[0].dtype) + ");\n";
        else
            body += "            const bool key_null = false; const Word key64 = ((encodeOrder64(" + kv[0] + "," + to_string(ir.keys[0].dtype) + ") & 0xFFFFFFFFULL) << 32u) | (encodeOrder64(" + kv[1] + "," + to_string(ir.keys[1].dtype) + ") & 0xFFFFFFFFULL);\n";
    } else {
        body += "            const uint32_t nmask = (" + kok[0] + " ? 0u : 1u) | (" + kok[1] + " ? 0u : 2u);\n"
                "            const Word k0_enc = " + kok[0] + " ? encodeOrder64(" + kv[0] + "," + to_string(ir.keys[0].dtype) + ") : 0ULL;\n"
                "            const Word k1_enc = " + kok[1] + " ? encodeOrder64(" + kv[1] + "," + to_string(ir.keys[1].dtype) + ") : 0ULL;\n";
    }

    if (use_smem) {
        body += "            uint32_t slot = 0xFFFFFFFFu; bool in_smem = true;\n";
        if (!is_128) {
            body += "            const uint32_t ls = lookupSmem64(" + string(is_b1 ? "my_skeys,my_srep," : "s_keys,s_rep,") + to_string(scap) + "u,key64,key_null,uint32_t(r));\n"
                    "            if (ls != 0xFFFFFFFFu) slot = " + (is_b1 ? ("my_rep*" + to_string(stride_slots) + "u + ls") : "ls") + ";\n"
                    "            else { in_smem = false; slot = probeGlobal64(d_ht_k0,d_ht_rep,ht_cap,key64,key_null,uint32_t(r),&d_flags[0]); if (slot == 0xFFFFFFFFu) { local_aborted = true; break; } }\n";
        } else {
            body += "            const uint32_t ls = lookupSmem128(" + string(is_b1 ? "my_sent,my_sk0,my_sk1," : "s_ent,s_k0,s_k1,") + to_string(scap) + "u,k0_enc,k1_enc,nmask,uint32_t(r));\n"
                    "            if (ls != 0xFFFFFFFFu) slot = " + (is_b1 ? ("my_rep*" + to_string(scap) + "u + ls") : "ls") + ";\n"
                    "            else { in_smem = false; slot = probeGlobal128(d_ht_k0,d_ht_k1,d_ht_k2,ht_cap,k0_enc,k1_enc,nmask,uint32_t(r),&d_flags[0]); if (slot == 0xFFFFFFFFu) { local_aborted = true; break; } }\n";
        }
        for (uint32_t a = 0u; a < ir.num_aggs; ++a) {
            const auto &ag = ir.aggs[a]; const string id = to_string(a), ind = ag.has_agg_filter ? "                " : "            ";
            if (ag.has_agg_filter) body += "            if (bitValid(af" + id + "_bits, r)) {\n";
            if (ag.agg_op == TENZZA_AGG_OP_COUNT_STAR) {
                body += ind + "if (in_smem) {\n"; EmitAccumSmemOne(ag, total_slots, "slot", "1ULL", ind + "    ", body);
                body += ind + "} else {\n"; EmitAccumGlobalOne(ag, a, "slot", "1ULL", ind + "    ", body); body += ind + "}\n";
            } else {
                string ve, ok;
                if (ag.is_expr) {
                    string ares; if (!EmitExprCode(ag.expr, "ag" + id, ind, flags, body, ares)) return false;
                    body += ind + "if (" + ares + ".failed) { local_ovf = true; local_aborted = true; break; }\n";
                    ve = ares + ".value"; ok = ares + ".valid";
                } else { ve = "c" + to_string(ag.unified_col_idx) + "_v"; ok = "c" + to_string(ag.unified_col_idx) + "_ok"; }
                const string ind2 = ag.input_nullable ? (ind + "    ") : ind;
                if (ag.input_nullable) body += ind + "if (" + ok + ") {\n";
                body += ind2 + "if (in_smem) {\n"; EmitAccumSmemOne(ag, total_slots, "slot", ve, ind2 + "    ", body);
                body += ind2 + "} else {\n"; EmitAccumGlobalOne(ag, a, "slot", ve, ind2 + "    ", body); body += ind2 + "}\n";
                if (ag.input_nullable) body += ind + "}\n";
            }
            if (ag.has_agg_filter) body += "            }\n";
        }
    } else {
        if (!is_128) {
            body += "            uint32_t gslot = 0xFFFFFFFFu;\n"
                    "            if (has_prev && prev_null == key_null && (key_null || prev_k0 == key64)) gslot = prev_slot;\n"
                    "            else { if (has_prev) flush_run(); gslot = probeGlobal64(d_ht_k0,d_ht_rep,ht_cap,key64,key_null,uint32_t(r),&d_flags[0]);\n"
                    "                if (gslot == 0xFFFFFFFFu) { local_aborted = true; break; } has_prev = true; prev_null = key_null; prev_k0 = key64; prev_slot = gslot; }\n";
        } else {
            body += "            uint32_t gslot = 0xFFFFFFFFu;\n"
                    "            if (has_prev && prev_nm == nmask && prev_k0 == k0_enc && prev_k1 == k1_enc) gslot = prev_slot;\n"
                    "            else { if (has_prev) flush_run(); gslot = probeGlobal128(d_ht_k0,d_ht_k1,d_ht_k2,ht_cap,k0_enc,k1_enc,nmask,uint32_t(r),&d_flags[0]);\n"
                    "                if (gslot == 0xFFFFFFFFu) { local_aborted = true; break; } has_prev = true; prev_nm = nmask; prev_k0 = k0_enc; prev_k1 = k1_enc; prev_slot = gslot; }\n";
        }
        if (cstar_mask != 0u) body += "            ++r_cstar;\n";
        for (uint32_t a = 0u; a < ir.num_aggs; ++a) {
            const auto &ag = ir.aggs[a];
            if (ag.agg_op == TENZZA_AGG_OP_COUNT_STAR && ((cstar_mask & (1u << a)) != 0u)) continue;
            const string id = to_string(a), ind = ag.has_agg_filter ? "                " : "            ";
            if (ag.has_agg_filter) body += "            if (bitValid(af" + id + "_bits, r)) {\n";
            if (ag.agg_op == TENZZA_AGG_OP_COUNT_STAR) { EmitAccumGlobalOne(ag, a, "gslot", "1ULL", ind, body); }
            else {
                string ve, ok;
                if (ag.is_expr) {
                    string ares; if (!EmitExprCode(ag.expr, "ag" + id, ind, flags, body, ares)) return false;
                    body += ind + "if (" + ares + ".failed) { local_ovf = true; local_aborted = true; break; }\n";
                    ve = ares + ".value"; ok = ares + ".valid";
                } else { ve = "c" + to_string(ag.unified_col_idx) + "_v"; ok = "c" + to_string(ag.unified_col_idx) + "_ok"; }
                const string ind2 = ag.input_nullable ? (ind + "    ") : ind;
                if (ag.input_nullable) body += ind + "if (" + ok + ") {\n";
                if (int(a) == coal_a) {
                    if (ag.agg_op == TENZZA_AGG_OP_COUNT) body += ind2 + "++r_cnt;\n";
                    else if (ag.agg_op == TENZZA_AGG_OP_SUM_I128 || (ag.agg_op == TENZZA_AGG_OP_AVG && ag.is_int_avg != 0u)) {
                        const bool u = expr::IsUnsignedIntDType(ag.input_dtype) || ag.input_dtype == TENZZA_DTYPE_BOOL;
                        body += ind2 + "{ Word vlo = " + (u ? ("Word(" + ve + ")") : ("Word(Int(" + ve + "))")) + "; Int vhi = " + string(u ? "0LL" : "(Int(vlo)<0?-1LL:0LL)") + ";\n" +
                                ind2 + "  Word nlo = r_lo + vlo, c0 = nlo < r_lo; Int nhi = Int(Word(r_hi) + Word(vhi) + c0);\n" +
                                ind2 + "  if (((r_hi<0)==(vhi<0)) && ((nhi<0)!=(r_hi<0))) { atomicAddI192(&d_soa->ptrs[" + id + "].u64_a[gslot],&d_soa->ptrs[" + id +
                                "].u64_b[gslot],&d_soa->ptrs[" + id + "].u64_c[gslot],vlo,vhi,vhi<0?~0ULL:0ULL); atomicAddU64(&d_soa->ptrs[" + id + "].u64_d[gslot],1ULL); }\n" +
                                ind2 + "  else { r_lo = nlo; r_hi = nhi; ++r_cnt; } }\n";
                    } else { body += ind2 + "double dv = double(" + ve + "); r_d = (r_cnt == 0ULL) ? dv : (r_d + dv); ++r_cnt;\n"; }
                } else { EmitAccumGlobalOne(ag, a, "gslot", ve, ind2, body); }
                if (ag.input_nullable) body += ind + "}\n";
            }
            if (ag.has_agg_filter) body += "            }\n";
        }
    }
    body += "        } while (false);\n    }\n"
            "    if (local_ovf) atomicOr(&d_flags[1], 1u);\n    if (local_fb) atomicOr(&d_flags[2], 1u);\n";
    if (!use_smem) { body += "    if (!local_aborted && has_prev) flush_run();\n}\n"; ksrc = std::move(body); return true; }

    body += "    __syncthreads();\n"
            "    if ((*reinterpret_cast<const volatile uint32_t*>(&d_flags[0]) | *reinterpret_cast<const volatile uint32_t*>(&d_flags[1]) | *reinterpret_cast<const volatile uint32_t*>(&d_flags[2])) != 0u) return;\n"
            "    for (uint32_t idx = tid; idx < " + to_string(total_slots) + "u; idx += 256u) {\n";
    if (!is_128) {
        body += "        const uint32_t rep = idx / " + to_string(stride_slots) + "u, ls = idx - rep * " + to_string(stride_slots) + "u;\n"
                "        Word key = 0ULL; bool is_null = false; uint32_t rrow = s_rep[idx];\n"
                "        if (ls < " + to_string(scap) + "u) { key = s_keys[rep * " + to_string(scap) + "u + ls]; if (key == ~0ULL) continue; }\n"
                "        else { if (rrow == 0xFFFFFFFFu) continue; if (ls == " + to_string(scap) + "u) key = ~0ULL; else is_null = true; }\n"
                "        const uint32_t gslot = probeGlobal64(d_ht_k0, d_ht_rep, ht_cap, key, is_null, rrow, &d_flags[0]);\n";
    } else {
        body += "        const Word ent = s_ent[idx]; if (ent == ~0ULL) continue;\n"
                "        const uint32_t gslot = probeGlobal128(d_ht_k0, d_ht_k1, d_ht_k2, ht_cap, s_k0[idx], s_k1[idx], uint32_t((ent >> 33u) & 3ULL), uint32_t(ent & 0xFFFFFFFFULL), &d_flags[0]);\n";
    }
    body += "        if (gslot == 0xFFFFFFFFu) continue;\n";
    if (ir.first_unfiltered_cstar >= 0)
        body += "        const Word cstar_cnt = s_pool[" + to_string(uint32_t(ir.aggs[ir.first_unfiltered_cstar].smem_word_off) * total_slots) + "u + idx];\n";
    for (uint32_t a = 0u; a < ir.num_aggs; ++a) {
        const auto &ag = ir.aggs[a];
        const string base = to_string(uint32_t(ag.smem_word_off) * total_slots) + "u", ts = to_string(total_slots) + "u", ptr = "d_soa->ptrs[" + to_string(a) + "]";
        if (ag.agg_op == TENZZA_AGG_OP_COUNT_STAR || ag.agg_op == TENZZA_AGG_OP_COUNT) {
            body += "        { Word c = s_pool[" + base + "+idx]; if (c) atomicAddU64(&" + ptr + ".u64_a[gslot], c); }\n";
        } else if (ag.agg_op == TENZZA_AGG_OP_SUM_I128 || (ag.agg_op == TENZZA_AGG_OP_AVG && ag.is_int_avg != 0u)) {
            const bool u = expr::IsUnsignedIntDType(ag.input_dtype) || ag.input_dtype == TENZZA_DTYPE_BOOL;
            if (ag.smem_mode == 1u || ag.smem_mode == 2u) {
                const string cs = (ag.smem_mode == 2u) ? "cstar_cnt" : ("s_pool[" + base + "+" + ts + "+idx]");
                body += "        { Word c = " + cs + "; if (c) { Word lo = s_pool[" + base + "+idx]; Int hi = " +
                        string(u ? "0LL" : "(Int(lo)<0?-1LL:0LL)") + "; atomicAddI192(&" + ptr + ".u64_a[gslot],&" + ptr +
                        ".u64_b[gslot],&" + ptr + ".u64_c[gslot],lo,hi,hi<0?~0ULL:0ULL); atomicAddU64(&" + ptr + ".u64_d[gslot], c); } }\n";
            } else {
                body += "        { Word c = s_pool[" + base + "+3u*" + ts + "+idx]; if (c) { atomicAddI192(&" + ptr + ".u64_a[gslot],&" + ptr +
                        ".u64_b[gslot],&" + ptr + ".u64_c[gslot],s_pool[" + base + "+idx],Int(s_pool[" + base + "+" + ts + "+idx]),s_pool[" +
                        base + "+2u*" + ts + "+idx]); atomicAddU64(&" + ptr + ".u64_d[gslot], c); } }\n";
            }
        } else if (ag.agg_op == TENZZA_AGG_OP_SUM_F64 || ag.agg_op == TENZZA_AGG_OP_AVG) {
            const string cs = (ag.smem_mode == 3u) ? "cstar_cnt" : ("s_pool[" + base + "+" + ts + "+idx]");
            body += "        { Word c = " + cs + "; if (c) { atomicAddF64(&" + ptr + ".f64_a[gslot], *reinterpret_cast<const double*>(&s_pool[" +
                    base + "+idx])); atomicAddU64(&" + ptr + ".u64_b[gslot], c); } }\n";
        } else {
            body += "        { if (s_pool[" + base + "+" + ts + "+idx]) { " + string(ag.agg_op == TENZZA_AGG_OP_MIN ? "atomicMinU64" : "atomicMaxU64") +
                    "(&" + ptr + ".u64_a[gslot], s_pool[" + base + "+idx]); if (*reinterpret_cast<const volatile Word*>(&" + ptr +
                    ".u64_b[gslot])==0ULL) atomicAddU64(&" + ptr + ".u64_b[gslot], 1ULL); } }\n";
        }
    }
    body += "    }\n}\n";
    ksrc = std::move(body);
    return true;
}

// ---------------------------------------------------------------------------
// Permanent Process-Lifetime Immortal Synchronous Module Cache
// ---------------------------------------------------------------------------

struct CacheKey {
    uint64_t lo = 0ULL, hi = 0ULL; int device = -1; string arch;
    bool operator==(const CacheKey &) const = default;
};
struct CachedEntry { bool ready = false, ok = false; std::shared_ptr<CompiledJitModule> module; };

class FusedAggModuleCache {
public:
    static constexpr size_t kCapacity = 128u;
    std::shared_ptr<CompiledJitModule> AcquireSync(const FusedAggStructuralIR &ir, int device, const string &arch) {
        CacheKey key{ir.sig_lo, ir.sig_hi, device, arch};
        std::shared_ptr<CachedEntry> entry; bool compile_here = false;
        {
            std::unique_lock<std::mutex> lk(mu_);
            if (auto hit = lru_.Get(key)) {
                if (hit->ready) return hit->ok ? hit->module : nullptr;
                entry = std::move(hit);
            } else {
                for (const auto &it : inflight_) if (it.first == key) { entry = it.second; break; }
                if (!entry) { entry = std::make_shared<CachedEntry>(); inflight_.emplace_back(key, entry); compile_here = true; }
            }
            if (!compile_here) { cv_.wait(lk, [&] { return entry->ready; }); return entry->ok ? entry->module : nullptr; }
        }
        std::shared_ptr<CompiledJitModule> compiled;
        try {
            string source, func_name, err;
            if (EmitFusedAggKernelSource(ir, source, func_name, err)) compiled = CompileModule(device, arch, source, func_name);
        } catch (...) { compiled.reset(); }
        {
            std::lock_guard<std::mutex> lk(mu_);
            entry->module = compiled; entry->ok = (compiled != nullptr); entry->ready = true;
            for (auto it = inflight_.begin(); it != inflight_.end(); ++it)
                if (it->second == entry) { inflight_.erase(it); break; }
            (void)lru_.Put(key, entry);
        }
        cv_.notify_all();
        return compiled;
    }
    void Clear() { LruCache<CacheKey, CachedEntry> ret(kCapacity); std::lock_guard<std::mutex> lk(mu_); lru_.Swap(ret); }
private:
    std::mutex mu_; std::condition_variable cv_; LruCache<CacheKey, CachedEntry> lru_{kCapacity};
    std::vector<std::pair<CacheKey, std::shared_ptr<CachedEntry>>> inflight_;
};

FusedAggModuleCache &GlobalFusedAggCache() {
    static FusedAggModuleCache *const inst = new FusedAggModuleCache();
    return *inst;
}

} // namespace

// ---------------------------------------------------------------------------
// Public Internal Host Entrypoints
// ---------------------------------------------------------------------------

bool IsFusedAggJitDisabledByEnv() {
    const char *v = std::getenv("TENZZA_DISABLE_SPECIALIZATIONS");
    if (!v || !*v) return false;
    if (std::strcmp(v, "1") == 0) return true;
    string low;
    for (const char *p = v; *p && low.size() < 8u; ++p) low.push_back(char(std::tolower(static_cast<unsigned char>(*p))));
    return low == "true" || low == "yes" || low == "on";
}

uint64_t FusedAggMinRowsThreshold() {
    const char *v = std::getenv("TENZZA_E5_FUSED_AGG_MIN_ROWS");
    if (!v || !*v) return 500000ULL;
    char *end = nullptr;
    const unsigned long long parsed = std::strtoull(v, &end, 10);
    return (end == v || *end != '\0') ? 500000ULL : uint64_t(parsed);
}

bool LowerExprToFusedIR(const TenzzaExprProgramDesc &prog, uint32_t num_input_cols,
                        bool is_filter_stage, FusedColResolveFn resolve_fn, void *resolve_ctx,
                        FusedAggLiteralPack &literals, FusedExprIR &expr_out) {
    (void)is_filter_stage;
    expr_out = FusedExprIR{};
    if (prog.collation_is_non_binary != 0u || prog.num_instructions == 0u ||
        prog.num_instructions > TENZZA_EXPR_MAX_INSTRUCTIONS || prog.output_reg >= kFusedMaxExprRegs ||
        prog.max_live_regs > kFusedMaxExprRegs || !IsFixedScalarDType(prog.output_dtype) || (prog.flags & 3u) != 0u) {
        return false;
    }
    const uint32_t eff_inputs = (prog.num_inputs > 0u) ? uint32_t(prog.num_inputs) : num_input_cols;
    int reg_dt[kFusedMaxExprRegs];
    for (int &d : reg_dt) d = -1;
    expr_out.instructions.reserve(prog.num_instructions);

    for (uint16_t pc = 0u; pc < prog.num_instructions; ++pc) {
        const TenzzaExprInstr &in = prog.instructions[pc];
        const uint8_t op = in.opcode, dt = in.result_type;
        if (in.dst_reg >= kFusedMaxExprRegs || !IsFixedScalarDType(dt) || op == 0u || op > TENZZA_EOP_DECIMAL128_DIV ||
            op == TENZZA_EOP_STRING_SLICE_LIT || op == TENZZA_EOP_STRING_PRED_REF || op == TENZZA_EOP_STRING_SUBSTR ||
            op == TENZZA_EOP_DECIMAL128_ADD || op == TENZZA_EOP_DECIMAL128_SUB || op == TENZZA_EOP_DECIMAL128_MUL ||
            op == TENZZA_EOP_DECIMAL128_DIV) return false;
        const uint8_t use = expr::RegisterOperands(op, in.src1_reg, in.aux_u8);
        const uint8_t ops[3] = {in.src0_reg, in.src1_reg, in.src2_reg};
        for (unsigned p = 0u; p < 3u; ++p)
            if ((use & (1u << p)) != 0u && (ops[p] >= kFusedMaxExprRegs || reg_dt[ops[p]] < 0)) return false;

        FusedExprInstrIR ir{};
        ir.opcode = op; ir.dst_reg = in.dst_reg; ir.src0_reg = in.src0_reg; ir.src1_reg = in.src1_reg;
        ir.src2_reg = in.src2_reg; ir.result_type = dt; ir.flags = in.flags; ir.aux_u8 = in.aux_u8;

        auto push_const = [&]() -> bool {
            if (literals.words.size() >= 65535u) return false;
            ir.const_slot = uint16_t(literals.words.size());
            literals.words.push_back(static_cast<uint64_t>(in.imm_i64));
            return true;
        };

        switch (op) {
        case TENZZA_EOP_COLUMN: {
            if (in.src0_reg >= eff_inputs || in.src0_reg >= num_input_cols || !resolve_fn) return false;
            uint8_t ucol = 0xFFu;
            if (!resolve_fn(resolve_ctx, in.src0_reg, dt, ucol)) return false;
            ir.unified_col_idx = ucol;
            break;
        }
        case TENZZA_EOP_CONSTANT:
            if ((in.flags & 1u) == 0u && !push_const()) return false;
            break;
        case TENZZA_EOP_REFERENCE:
            if (reg_dt[in.src0_reg] != int(dt)) return false;
            break;
        case TENZZA_EOP_ADD: case TENZZA_EOP_SUBTRACT: case TENZZA_EOP_MULTIPLY:
            if (!expr::IsNumeric64DType(dt) || reg_dt[in.src0_reg] != int(dt) || reg_dt[in.src1_reg] != int(dt)) return false;
            break;
        case TENZZA_EOP_DIVIDE:
            if (!expr::IsNumeric64DType(dt) || !expr::IsNumeric64DType(uint8_t(reg_dt[in.src0_reg])) ||
                !expr::IsNumeric64DType(uint8_t(reg_dt[in.src1_reg])) ||
                (!expr::IsFloatDType(dt) && (reg_dt[in.src0_reg] != int(dt) || reg_dt[in.src1_reg] != int(dt)))) return false;
            break;
        case TENZZA_EOP_INT_DIV: case TENZZA_EOP_MOD:
            if (reg_dt[in.src0_reg] != int(dt) || reg_dt[in.src1_reg] != int(dt) ||
                (!expr::IsIntegerDType(dt) && !(op == TENZZA_EOP_MOD && expr::IsFloatDType(dt)))) return false;
            break;
        case TENZZA_EOP_DECIMAL_ADD: case TENZZA_EOP_DECIMAL_SUBTRACT:
        case TENZZA_EOP_DECIMAL_MULTIPLY: case TENZZA_EOP_DECIMAL_DIV:
            if (reg_dt[in.src0_reg] != int(dt) || reg_dt[in.src1_reg] != int(dt) ||
                !((dt == TENZZA_DTYPE_I32 && in.aux_u8 <= 9u) || (dt == TENZZA_DTYPE_I64 && in.aux_u8 <= 18u))) return false;
            ir.meta_i64 = in.imm_i64;
            break;
        case TENZZA_EOP_DECIMAL_ROUND: case TENZZA_EOP_DECIMAL_TRUNC: {
            if (reg_dt[in.src0_reg] != int(dt) ||
                !((dt == TENZZA_DTYPE_I16 && in.aux_u8 <= 4u) || (dt == TENZZA_DTYPE_I32 && in.aux_u8 <= 9u) ||
                  (dt == TENZZA_DTYPE_I64 && in.aux_u8 <= 18u))) return false;
            const uint32_t in_s = uint32_t(in.imm_u64 & 0xFFFFFFFFULL), out_sp1 = uint32_t(in.imm_u64 >> 32u);
            if (in_s > 18u || (out_sp1 > 0u && (out_sp1 - 1u) > 18u)) return false;
            ir.meta_u64 = in.imm_u64;
            if (use == 1u) { if (!push_const()) return false; }
            else if (!expr::IsIntegerDType(uint8_t(reg_dt[in.src1_reg]))) return false;
            break;
        }
        case TENZZA_EOP_CAST: case TENZZA_EOP_TRY_CAST:
            if (op == TENZZA_EOP_TRY_CAST && in.aux_u8 != 0u) return false;
            if ((in.flags & expr::cast::kLogicalCast) != 0u) {
                if (!expr::cast::ValidSpec(in.imm_u64, uint8_t(reg_dt[in.src0_reg]), dt)) return false;
                const auto sp = expr::cast::Decode(in.imm_u64);
                if (sp.src == expr::cast::INTERVAL_KEY || sp.dst == expr::cast::INTERVAL_KEY) return false;
                ir.meta_u64 = in.imm_u64;
            }
            break;
        case TENZZA_EOP_EQUAL: case TENZZA_EOP_NOT_EQUAL: case TENZZA_EOP_LESS_THAN:
        case TENZZA_EOP_LESS_THAN_OR_EQUAL: case TENZZA_EOP_GREATER_THAN: case TENZZA_EOP_GREATER_THAN_OR_EQUAL:
        case TENZZA_EOP_IS_DISTINCT_FROM: case TENZZA_EOP_IS_NOT_DISTINCT_FROM:
            if (dt != TENZZA_DTYPE_BOOL || reg_dt[in.src0_reg] != reg_dt[in.src1_reg]) return false;
            break;
        case TENZZA_EOP_AND: case TENZZA_EOP_OR:
            if (dt != TENZZA_DTYPE_BOOL || reg_dt[in.src0_reg] != TENZZA_DTYPE_BOOL || reg_dt[in.src1_reg] != TENZZA_DTYPE_BOOL) return false;
            break;
        case TENZZA_EOP_NOT: case TENZZA_EOP_IS_TRUE: case TENZZA_EOP_IS_FALSE:
        case TENZZA_EOP_IS_NOT_TRUE: case TENZZA_EOP_IS_NOT_FALSE:
            if (dt != TENZZA_DTYPE_BOOL || reg_dt[in.src0_reg] != TENZZA_DTYPE_BOOL) return false;
            break;
        case TENZZA_EOP_IS_NULL: case TENZZA_EOP_IS_NOT_NULL:
            if (dt != TENZZA_DTYPE_BOOL) return false;
            break;
        case TENZZA_EOP_CASE_WHEN:
            if (reg_dt[in.src0_reg] != TENZZA_DTYPE_BOOL || reg_dt[in.src1_reg] != int(dt) || reg_dt[in.src2_reg] != int(dt)) return false;
            break;
        case TENZZA_EOP_COALESCE: case TENZZA_EOP_NULLIF: case TENZZA_EOP_GREATEST: case TENZZA_EOP_LEAST:
            if (reg_dt[in.src0_reg] != int(dt) || reg_dt[in.src1_reg] != int(dt)) return false;
            break;
        case TENZZA_EOP_NEG: case TENZZA_EOP_ABS:
            if (!expr::IsNumeric64DType(dt) || reg_dt[in.src0_reg] != int(dt) || (op == TENZZA_EOP_NEG && expr::IsUnsignedIntDType(dt))) return false;
            break;
        case TENZZA_EOP_FLOOR: case TENZZA_EOP_CEIL: case TENZZA_EOP_TRUNC:
            if (!expr::IsNumeric64DType(dt) || reg_dt[in.src0_reg] != int(dt)) return false;
            break;
        case TENZZA_EOP_ROUND:
            if (!expr::IsNumeric64DType(dt) || reg_dt[in.src0_reg] != int(dt)) return false;
            if (use == 1u) { if (!push_const()) return false; }
            else if (!expr::IsIntegerDType(uint8_t(reg_dt[in.src1_reg]))) return false;
            break;
        case TENZZA_EOP_SIGN:
            if (!expr::IsNumeric64DType(uint8_t(reg_dt[in.src0_reg])) ||
                (dt != TENZZA_DTYPE_I8 && dt != TENZZA_DTYPE_I32 && dt != TENZZA_DTYPE_I64)) return false;
            break;
        case TENZZA_EOP_SQRT: case TENZZA_EOP_LN: case TENZZA_EOP_LOG10: case TENZZA_EOP_EXP:
            if (!expr::IsFloatDType(dt) || reg_dt[in.src0_reg] != int(dt)) return false;
            break;
        case TENZZA_EOP_POW:
            if (!expr::IsFloatDType(dt) || reg_dt[in.src0_reg] != int(dt) || reg_dt[in.src1_reg] != int(dt)) return false;
            break;
        case TENZZA_EOP_BIT_AND: case TENZZA_EOP_BIT_OR: case TENZZA_EOP_BIT_XOR:
        case TENZZA_EOP_BIT_SHL: case TENZZA_EOP_BIT_SHR:
            if (!expr::IsIntegerDType(dt) || reg_dt[in.src0_reg] != int(dt) || reg_dt[in.src1_reg] != int(dt)) return false;
            break;
        case TENZZA_EOP_BIT_NOT:
            if (!expr::IsIntegerDType(dt) || reg_dt[in.src0_reg] != int(dt)) return false;
            break;
        case TENZZA_EOP_EPOCH_MS:
            if (!expr::IsIntegerDType(uint8_t(reg_dt[in.src0_reg])) || dt != TENZZA_DTYPE_I64) return false;
            break;
        case TENZZA_EOP_MAKE_DATE:
            if (!expr::IsIntegerDType(uint8_t(reg_dt[in.src0_reg])) || !expr::IsIntegerDType(uint8_t(reg_dt[in.src1_reg])) ||
                !expr::IsIntegerDType(uint8_t(reg_dt[in.src2_reg])) || (dt != TENZZA_DTYPE_I32 && dt != TENZZA_DTYPE_I64)) return false;
            break;
        case TENZZA_EOP_ADD_MONTHS_INTERVAL:
            if ((reg_dt[in.src0_reg] != TENZZA_DTYPE_I32 && reg_dt[in.src0_reg] != TENZZA_DTYPE_I64) ||
                (dt != TENZZA_DTYPE_I32 && dt != TENZZA_DTYPE_I64)) return false;
            if (use == 1u) { if (!push_const()) return false; }
            else if (!expr::IsIntegerDType(uint8_t(reg_dt[in.src1_reg]))) return false;
            break;
        default:
            if ((!(op >= TENZZA_EOP_EXTRACT_YEAR && op <= TENZZA_EOP_EXTRACT_MINUTE) &&
                 !(op >= TENZZA_EOP_DATE_TRUNC_SECOND && op <= TENZZA_EOP_TIMESTAMP_TO_DATE)) ||
                (reg_dt[in.src0_reg] != TENZZA_DTYPE_I32 && reg_dt[in.src0_reg] != TENZZA_DTYPE_I64)) return false;
            break;
        }
        reg_dt[in.dst_reg] = int(dt);
        expr_out.instructions.push_back(ir);
    }
    if (reg_dt[prog.output_reg] != int(prog.output_dtype)) return false;
    expr_out.active = true; expr_out.output_reg = prog.output_reg; expr_out.output_dtype = prog.output_dtype;
    return true;
}

uint64_t EstimateExprStaticDomainBound(const FusedExprIR &expr, const std::vector<FusedColDesc> &cols,
                                       const std::vector<FusedColBounds> &bounds) {
    if (!expr.active) return 0ULL;
    if (expr.output_dtype == TENZZA_DTYPE_BOOL) return 2ULL;
    uint64_t reg_bnd[kFusedMaxExprRegs]{}; int reg_col[kFusedMaxExprRegs], reg_dt[kFusedMaxExprRegs];
    for (uint32_t i = 0u; i < kFusedMaxExprRegs; ++i) { reg_col[i] = -1; reg_dt[i] = -1; }
    auto bspan = [&](int cid, int64_t div_u) -> uint64_t {
        if (cid < 0 || size_t(cid) >= bounds.size() || !bounds[cid].has_bounds) return 0ULL;
        const int64_t lo = bounds[cid].min_val, hi = bounds[cid].max_val;
        if (hi < lo || lo == std::numeric_limits<int64_t>::min() || hi == std::numeric_limits<int64_t>::max()) return 0ULL;
        const uint64_t d = uint64_t(hi) - uint64_t(lo), s = (div_u <= 1LL) ? (d + 1ULL) : (d / uint64_t(div_u) + 2ULL);
        return s <= 65536ULL ? s : 0ULL;
    };
    for (const auto &ins : expr.instructions) {
        uint64_t b = 0ULL; int cs = -1;
        switch (ins.opcode) {
        case TENZZA_EOP_COLUMN:
            cs = int(ins.unified_col_idx); b = bspan(cs, 1LL);
            if (b == 0ULL && ins.unified_col_idx < cols.size()) {
                if (cols[ins.unified_col_idx].dtype == TENZZA_DTYPE_BOOL) b = 2ULL;
                else if (cols[ins.unified_col_idx].dtype == TENZZA_DTYPE_I8 || cols[ins.unified_col_idx].dtype == TENZZA_DTYPE_U8) b = 256ULL;
            }
            break;
        case TENZZA_EOP_CONSTANT: b = 1ULL; break;
        case TENZZA_EOP_REFERENCE: b = reg_bnd[ins.src0_reg]; cs = reg_col[ins.src0_reg]; break;
        case TENZZA_EOP_CASE_WHEN:
            if (reg_bnd[ins.src1_reg] && reg_bnd[ins.src2_reg]) b = std::min<uint64_t>(65537ULL, reg_bnd[ins.src1_reg] + reg_bnd[ins.src2_reg]);
            break;
        case TENZZA_EOP_COALESCE:
            if (reg_bnd[ins.src0_reg] && reg_bnd[ins.src1_reg]) b = std::min<uint64_t>(65537ULL, reg_bnd[ins.src0_reg] + reg_bnd[ins.src1_reg]);
            break;
        case TENZZA_EOP_EXTRACT_QUARTER: b = 4ULL; break;
        case TENZZA_EOP_EXTRACT_DOW:     b = 7ULL; break;
        case TENZZA_EOP_EXTRACT_MONTH:   b = 12ULL; break;
        case TENZZA_EOP_EXTRACT_HOUR:    b = 24ULL; break;
        case TENZZA_EOP_EXTRACT_DAY:     b = 31ULL; break;
        case TENZZA_EOP_EXTRACT_WEEK:    b = 53ULL; break;
        case TENZZA_EOP_EXTRACT_MINUTE: case TENZZA_EOP_EXTRACT_SECOND: b = 60ULL; break;
        case TENZZA_EOP_EXTRACT_DOY:     b = 366ULL; break;
        case TENZZA_EOP_SIGN:            b = 3ULL; break;
        case TENZZA_EOP_DATE_TRUNC_DAY: case TENZZA_EOP_TIMESTAMP_TO_DATE:
            b = bspan(reg_col[ins.src0_reg], reg_dt[ins.src0_reg] == TENZZA_DTYPE_I32 ? 1LL : 86400000000LL); break;
        case TENZZA_EOP_DATE_TRUNC_HOUR:
            b = bspan(reg_col[ins.src0_reg], reg_dt[ins.src0_reg] == TENZZA_DTYPE_I32 ? 1LL : 3600000000LL); break;
        case TENZZA_EOP_DATE_TRUNC_MINUTE:
            b = bspan(reg_col[ins.src0_reg], reg_dt[ins.src0_reg] == TENZZA_DTYPE_I32 ? 1LL : 60000000LL); break;
        case TENZZA_EOP_DATE_TRUNC_WEEK:
            b = bspan(reg_col[ins.src0_reg], reg_dt[ins.src0_reg] == TENZZA_DTYPE_I32 ? 7LL : 7LL * 86400000000LL); break;
        case TENZZA_EOP_DATE_TRUNC_MONTH:
            b = bspan(reg_col[ins.src0_reg], reg_dt[ins.src0_reg] == TENZZA_DTYPE_I32 ? 28LL : 28LL * 86400000000LL); break;
        case TENZZA_EOP_DATE_TRUNC_QUARTER:
            b = bspan(reg_col[ins.src0_reg], reg_dt[ins.src0_reg] == TENZZA_DTYPE_I32 ? 90LL : 90LL * 86400000000LL); break;
        case TENZZA_EOP_DATE_TRUNC_YEAR: case TENZZA_EOP_EXTRACT_YEAR:
            b = bspan(reg_col[ins.src0_reg], reg_dt[ins.src0_reg] == TENZZA_DTYPE_I32 ? 365LL : 365LL * 86400000000LL); break;
        default:
            if (ins.result_type == TENZZA_DTYPE_BOOL) b = 2ULL;
            else if (ins.result_type == TENZZA_DTYPE_I8 || ins.result_type == TENZZA_DTYPE_U8) b = 256ULL;
            break;
        }
        reg_bnd[ins.dst_reg] = b; reg_col[ins.dst_reg] = cs; reg_dt[ins.dst_reg] = int(ins.result_type);
    }
    uint64_t out = reg_bnd[expr.output_reg];
    if (out == 0ULL && (expr.output_dtype == TENZZA_DTYPE_I8 || expr.output_dtype == TENZZA_DTYPE_U8)) out = 256ULL;
    return out;
}

bool PlanFusedGroupedLayout(FusedAggStructuralIR &ir, uint64_t est_ndv) {
    if (ir.num_keys == 0u || ir.num_keys > kFusedMaxGroupedKeys || ir.num_aggs == 0u || ir.num_aggs > kFusedMaxGroupedAggs) return false;
    ir.first_unfiltered_cstar = -1;
    for (uint32_t a = 0u; a < ir.num_aggs; ++a)
        if (ir.aggs[a].agg_op == TENZZA_AGG_OP_COUNT_STAR && ir.aggs[a].has_agg_filter == 0u) { ir.first_unfiltered_cstar = int8_t(a); break; }

    uint32_t wps = 0u;
    for (uint32_t a = 0u; a < ir.num_aggs; ++a) {
        auto &ag = ir.aggs[a]; ag.smem_word_off = uint16_t(wps); ag.smem_mode = 0u; uint32_t w = 1u;
        if (ag.agg_op == TENZZA_AGG_OP_COUNT_STAR || ag.agg_op == TENZZA_AGG_OP_COUNT) w = 1u;
        else if (ag.agg_op == TENZZA_AGG_OP_SUM_I128 || (ag.agg_op == TENZZA_AGG_OP_AVG && ag.is_int_avg != 0u)) {
            if (IsNarrowIntDType(ag.input_dtype)) {
                if (ag.input_nullable == 0u && ag.has_agg_filter == 0u && ir.first_unfiltered_cstar >= 0) { ag.smem_mode = 2u; w = 1u; }
                else { ag.smem_mode = 1u; w = 2u; }
            } else w = 4u;
        } else if (ag.agg_op == TENZZA_AGG_OP_SUM_F64 || ag.agg_op == TENZZA_AGG_OP_AVG) {
            if (ag.input_nullable == 0u && ag.has_agg_filter == 0u && ir.first_unfiltered_cstar >= 0) { ag.smem_mode = 3u; w = 1u; }
            else w = 2u;
        } else w = 2u;
        wps += w;
    }
    ir.smem_wps = uint16_t(wps);

    const uint32_t comp_b = (ir.num_comp_cols == 0u) ? 0u : (uint32_t(ir.num_comp_cols) * 160u + (ir.num_dfor_slots ? (uint32_t(ir.num_dfor_slots) + 1u) * 2048u : 0u) + 256u);
    const uint32_t limit = (ir.num_dfor_slots > 0u) ? 40960u : 32768u;
    const uint32_t avail = (comp_b < limit) ? (limit - comp_b) : 0u;
    const bool is_128 = (ir.key_is_128 != 0u);
    const uint32_t extra = is_128 ? 0u : (ir.key_has_nulls ? 2u : 1u);
    auto ht_b = [&](uint32_t reps, uint32_t cap) -> uint32_t {
        const uint32_t total = reps * (cap + extra);
        const uint64_t mb = is_128 ? (uint64_t(total) * 24ULL) : (uint64_t(reps * cap) * 8ULL + uint64_t(total) * 4ULL);
        const uint64_t pb = uint64_t(total) * uint64_t(wps) * 8ULL;
        return (mb + pb > 0xFFFFFFFFULL) ? 0xFFFFFFFFu : uint32_t(mb + pb);
    };
    if (est_ndv > 0ULL && est_ndv <= 32ULL && ir.num_aggs <= 6u) {
        for (uint32_t cap : {64u, 32u}) {
            if (cap < est_ndv * 2ULL && cap < 64u) continue;
            if (ht_b(4u, cap) <= avail) { ir.mode = FusedAggMode::GroupedB1SmemRep; ir.smem_reps = 4u; ir.smem_cap = uint16_t(cap); return true; }
        }
    }
    if (est_ndv == 0ULL || est_ndv <= 1024ULL) {
        const uint32_t want = (est_ndv == 0ULL) ? 512u : uint32_t(std::min<uint64_t>(1024ULL, NextPow2U64(std::max<uint64_t>(64ULL, est_ndv * 2ULL))));
        for (uint32_t cap = want; cap >= 64u; cap >>= 1u)
            if (ht_b(1u, cap) <= avail) { ir.mode = FusedAggMode::GroupedB2SmemBlock; ir.smem_reps = 1u; ir.smem_cap = uint16_t(cap); return true; }
    }
    ir.mode = FusedAggMode::GroupedB3Coalesced; ir.smem_reps = 0u; ir.smem_cap = 0u;
    return true;
}

void FinalizeFusedAggIRSignature(FusedAggStructuralIR &ir) {
    Fnv128 h;
    auto hexpr = [&](const FusedExprIR &e) {
        h.Byte(e.active ? 1u : 0u);
        if (!e.active) return;
        h.Byte(e.output_reg); h.Byte(e.output_dtype); h.U16(uint16_t(e.instructions.size()));
        for (const auto &i : e.instructions) {
            h.Byte(i.opcode); h.Byte(i.dst_reg); h.Byte(i.src0_reg); h.Byte(i.src1_reg); h.Byte(i.src2_reg);
            h.Byte(i.result_type); h.Byte(i.flags); h.Byte(i.aux_u8); h.U16(i.const_slot); h.Byte(i.unified_col_idx);
            h.U64(uint64_t(i.meta_i64)); h.U64(i.meta_u64);
        }
    };
    h.Byte(uint8_t(ir.mode)); h.Byte(ir.has_global_filter_bits); h.Byte(ir.has_filter_prog);
    h.Byte(ir.num_keys); h.Byte(ir.key_is_128); h.Byte(ir.key_has_nulls); h.Byte(ir.num_aggs);
    h.Byte(ir.num_cols); h.Byte(ir.num_comp_cols); h.Byte(ir.num_dfor_slots); h.Byte(ir.smem_reps);
    h.Byte(uint8_t(ir.first_unfiltered_cstar)); h.U16(ir.smem_cap); h.U16(ir.smem_wps);
    for (const auto &c : ir.cols) {
        h.Byte(uint8_t(c.storage_kind)); h.Byte(c.dtype); h.Byte(c.has_nulls); h.Byte(c.fixed_width);
        h.Byte(c.has_delta_for); h.Byte(c.comp_slot); h.Byte(c.is_filter_col); h.Byte(c.is_payload_col);
    }
    hexpr(ir.filter_expr);
    for (uint32_t k = 0u; k < ir.num_keys; ++k) {
        h.Byte(ir.keys[k].is_expr); h.Byte(ir.keys[k].dtype); h.Byte(ir.keys[k].nullable);
        h.Byte(ir.keys[k].unified_col_idx); hexpr(ir.keys[k].expr);
    }
    for (uint32_t a = 0u; a < ir.num_aggs; ++a) {
        const auto &ag = ir.aggs[a];
        h.Byte(ag.agg_op); h.Byte(ag.input_dtype); h.Byte(ag.is_int_avg); h.Byte(ag.is_expr);
        h.Byte(ag.has_agg_filter); h.Byte(ag.input_nullable); h.Byte(ag.unified_col_idx);
        h.Byte(ag.smem_mode); h.U16(ag.smem_word_off); hexpr(ag.expr);
    }
    h.Finish(ir.sig_lo, ir.sig_hi);
}

bool EmitFusedAggKernelSource(const FusedAggStructuralIR &ir, string &source_out, string &entry_out, string &error_out) {
    source_out.clear(); entry_out.clear(); error_out.clear();
    char sfx[33];
    std::snprintf(sfx, sizeof(sfx), "%016llx%016llx", (unsigned long long)ir.sig_hi, (unsigned long long)ir.sig_lo);
    entry_out = string("tenzza_e5_agg_") + sfx;
    ExprEmitFlags flags{}; string kbody;
    const bool ok = (ir.mode == FusedAggMode::UngroupedA0) ? EmitModeA0Kernel(ir, entry_out, flags, kbody)
                                                           : EmitModeBKernel(ir, entry_out, flags, kbody);
    if (!ok) { error_out = "Unsupported fused-agg JIT IR shape"; return false; }

    source_out.reserve(kbody.size() + 12288u);
    source_out += kDevHeaderCore;
    if (ir.mode != FusedAggMode::UngroupedA0) source_out += kDevAtomics;
    if (flags.int_arith) source_out += kDevIntArith;
    if (flags.casts) source_out += kDevCasts;
    if (flags.logical_casts) source_out += kDevLogicalCasts;
    if (flags.rounding) source_out += kDevRounding;
    if (flags.decimal) source_out += kDevDecimal;
    if (flags.calendar) source_out += kDevCalendar;
    if (ir.num_comp_cols > 0u) {
        uint32_t dfm = 0u;
        for (const auto &c : ir.cols)
            if (c.storage_kind == FusedColStorageKind::CompressedFixed && c.has_delta_for && c.comp_slot < kFusedMaxCompCols)
                dfm |= (1u << c.comp_slot);
        EmitCompCacheSupport(source_out, ir.num_comp_cols, ir.num_dfor_slots, dfm,
                             ir.mode != FusedAggMode::UngroupedA0);
    }
    source_out += kbody;
    source_out += "} // namespace stage\n";
    return true;
}

std::shared_ptr<CompiledJitModule> AcquireFusedAggModuleSync(const FusedAggStructuralIR &ir, int device, const string &arch) {
    return RtcAvailable() ? GlobalFusedAggCache().AcquireSync(ir, device, arch) : nullptr;
}

void ClearFusedAggJitCache() { GlobalFusedAggCache().Clear(); }

} // namespace tenzza::jit
