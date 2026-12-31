// SPDX-License-Identifier: Apache-2.0
// CUDA (NVRTC) and AMD ROCm HIP (hipRTC) dialect backend for modular StageIR JIT.
// Emits minimal, zero-include, wave32/wave64-portable device runtime helpers gated by
// StagePreludeFlags. All GPU -0.0 canonicalizers live strictly in this .cpp (SC-04).

#include "expr/jit_codegen/cuda_hip_dialect.hpp"
#include "expr/jit_codegen/stage_bricks_string_pred.hpp"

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
    const Word old_lo = atomicAddU64(lo_p, vlo), c0 = ((old_lo + vlo) < old_lo) ? 1ULL : 0ULL, vhi_u = Word(vhi);
    Word c1 = 0ULL;
    if (vhi_u != 0ULL) { const Word oh = atomicAddU64(hi_p, vhi_u); if ((oh + vhi_u) < oh) c1 += 1ULL; }
    if (c0 != 0ULL && atomicAddU64(hi_p, 1ULL) == ~0ULL) c1 += 1ULL;
    if (vext + c1 != 0ULL) atomicAddU64(ext_p, vext + c1);
}
__device__ __forceinline__ void atomicAddU64ToI192(Word* lo_p, Word* hi_p, Word* ext_p, Word val) {
    const Word old_lo = atomicAddU64(lo_p, val);
    if ((old_lo + val) < old_lo && atomicAddU64(hi_p, 1ULL) == ~0ULL) atomicAddU64(ext_p, 1ULL);
}
__device__ __forceinline__ void atomicAddNarrow64ToI192(Word* lo_p, Word* hi_p, Word* ext_p, Int val) {
    const Word u = Word(val), old_lo = atomicAddU64(lo_p, u);
    if (val >= 0) { if ((old_lo + u) < old_lo && atomicAddU64(hi_p, 1ULL) == ~0ULL) atomicAddU64(ext_p, 1ULL); }
    else if ((old_lo + u) >= old_lo && atomicAddU64(hi_p, ~0ULL) == 0ULL) atomicAddU64(ext_p, ~0ULL);
}
)rtc";

constexpr char kDevAtomicAcqRel[] = R"rtc(
#if defined(__HIP_DEVICE_COMPILE__) || defined(__HIP_PLATFORM_AMD__)
__device__ __forceinline__ Word loadAcquireU64(const Word* p) { return __hip_atomic_load(p, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT); }
__device__ __forceinline__ void storeReleaseU64(Word* p, Word v) { __hip_atomic_store(p, v, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT); }
__device__ __forceinline__ uint32_t loadAcquireU32(const uint32_t* p) { return __hip_atomic_load(p, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT); }
__device__ __forceinline__ void storeReleaseU32(uint32_t* p, uint32_t v) { __hip_atomic_store(p, v, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT); }
__device__ __forceinline__ Word atomicCasAcquireU64(Word* p, Word cmp, Word val) { unsigned long long e = cmp; __hip_atomic_compare_exchange_strong(reinterpret_cast<unsigned long long*>(p), &e, val, __ATOMIC_ACQUIRE, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); return Word(e); }
__device__ __forceinline__ Word loadAcquireCtaU64(const Word* p) { return __hip_atomic_load(p, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_WORKGROUP); }
__device__ __forceinline__ void storeReleaseCtaU64(Word* p, Word v) { __hip_atomic_store(p, v, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_WORKGROUP); }
__device__ __forceinline__ uint32_t loadAcquireCtaU32(const uint32_t* p) { return __hip_atomic_load(p, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_WORKGROUP); }
__device__ __forceinline__ void storeReleaseCtaU32(uint32_t* p, uint32_t v) { __hip_atomic_store(p, v, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_WORKGROUP); }
__device__ __forceinline__ Word loadRelaxedCtaU64(const Word* p) { return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP); }
__device__ __forceinline__ void storeRelaxedCtaU64(Word* p, Word v) { __hip_atomic_store(p, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP); }
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
__device__ __forceinline__ Word loadAcquireU64(const Word* p) { Word v; asm volatile("ld.acquire.gpu.b64 %0, [%1];" : "=l"(v) : "l"(p) : "memory"); return v; }
__device__ __forceinline__ void storeReleaseU64(Word* p, Word v) { asm volatile("st.release.gpu.b64 [%0], %1;" :: "l"(p), "l"(v) : "memory"); }
__device__ __forceinline__ uint32_t loadAcquireU32(const uint32_t* p) { uint32_t v; asm volatile("ld.acquire.gpu.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
__device__ __forceinline__ void storeReleaseU32(uint32_t* p, uint32_t v) { asm volatile("st.release.gpu.b32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
__device__ __forceinline__ Word atomicCasAcquireU64(Word* p, Word cmp, Word val) { Word r; asm volatile("atom.acquire.gpu.cas.b64 %0, [%1], %2, %3;" : "=l"(r) : "l"(p), "l"(cmp), "l"(val) : "memory"); return r; }
__device__ __forceinline__ Word loadAcquireCtaU64(const Word* p) { Word v; asm volatile("atom.acquire.cta.add.u64 %0, [%1], %2;" : "=l"(v) : "l"(p), "l"(0ULL) : "memory"); return v; }
__device__ __forceinline__ void storeReleaseCtaU64(Word* p, Word v) { Word o; asm volatile("atom.release.cta.exch.b64 %0, [%1], %2;" : "=l"(o) : "l"(p), "l"(v) : "memory"); (void)o; }
__device__ __forceinline__ uint32_t loadAcquireCtaU32(const uint32_t* p) { uint32_t v; asm volatile("atom.acquire.cta.add.u32 %0, [%1], %2;" : "=r"(v) : "l"(p), "r"(0u) : "memory"); return v; }
__device__ __forceinline__ void storeReleaseCtaU32(uint32_t* p, uint32_t v) { uint32_t o; asm volatile("atom.release.cta.exch.b32 %0, [%1], %2;" : "=r"(o) : "l"(p), "r"(v) : "memory"); (void)o; }
__device__ __forceinline__ Word loadRelaxedCtaU64(const Word* p) { Word v; asm volatile("atom.relaxed.cta.add.u64 %0, [%1], %2;" : "=l"(v) : "l"(p), "l"(0ULL) : "memory"); return v; }
__device__ __forceinline__ void storeRelaxedCtaU64(Word* p, Word v) { Word o; asm volatile("atom.relaxed.cta.exch.b64 %0, [%1], %2;" : "=l"(o) : "l"(p), "l"(v) : "memory"); (void)o; }
#else
__device__ __forceinline__ Word loadAcquireU64(const Word* p) { const Word v = atomicAddU64(const_cast<Word*>(p), 0ULL); __threadfence(); return v; }
__device__ __forceinline__ void storeReleaseU64(Word* p, Word v) { __threadfence(); atomicExch(reinterpret_cast<unsigned long long*>(p), (unsigned long long)v); }
__device__ __forceinline__ uint32_t loadAcquireU32(const uint32_t* p) { const uint32_t v = atomicAdd(const_cast<uint32_t*>(p), 0u); __threadfence(); return v; }
__device__ __forceinline__ void storeReleaseU32(uint32_t* p, uint32_t v) { __threadfence(); atomicExch(p, v); }
__device__ __forceinline__ Word atomicCasAcquireU64(Word* p, Word cmp, Word val) { const Word r = atomicCasU64(p, cmp, val); __threadfence(); return r; }
__device__ __forceinline__ Word loadAcquireCtaU64(const Word* p) { const Word v = atomicAddU64(const_cast<Word*>(p), 0ULL); __threadfence_block(); return v; }
__device__ __forceinline__ void storeReleaseCtaU64(Word* p, Word v) { __threadfence_block(); atomicExch(reinterpret_cast<unsigned long long*>(p), (unsigned long long)v); }
__device__ __forceinline__ uint32_t loadAcquireCtaU32(const uint32_t* p) { const uint32_t v = atomicAdd(const_cast<uint32_t*>(p), 0u); __threadfence_block(); return v; }
__device__ __forceinline__ void storeReleaseCtaU32(uint32_t* p, uint32_t v) { __threadfence_block(); atomicExch(p, v); }
__device__ __forceinline__ Word loadRelaxedCtaU64(const Word* p) { return atomicAddU64(const_cast<Word*>(p), 0ULL); }
__device__ __forceinline__ void storeRelaxedCtaU64(Word* p, Word v) { atomicExch(reinterpret_cast<unsigned long long*>(p), (unsigned long long)v); }
#endif
)rtc";

constexpr char kDevShortStr128[] = R"rtc(
struct StageShortStr128 { Word k0, k1; };
struct StageVarcharFlatDesc { const Byte* d_bytes; const uint32_t* d_offs; const uint32_t* d_lens; Word byte_count; };
__device__ __forceinline__ bool packShortStrKey128(const StageVarcharFlatDesc* desc, Word row, bool is_valid, StageShortStr128& out) {
    if (!is_valid) { out = {~0ULL, ~0ULL}; return true; }
    if (!desc || !desc->d_offs) return false;
    const uint32_t off = desc->d_offs[row], len = desc->d_lens ? desc->d_lens[row] : (desc->d_offs[row + 1ULL] - off);
    if (len > 15u || Word(off) + Word(len) > desc->byte_count) { out = {0ULL, 0ULL}; return false; }
    Word hi = 0ULL, lo = Word(len);
    if (len > 0u) {
        const Byte* p = desc->d_bytes + off;
        for (uint32_t i = 0u, nhi = (len < 8u) ? len : 8u; i < nhi; ++i) hi |= Word(p[i]) << (56u - i * 8u);
        for (uint32_t i = 8u; i < len; ++i) lo |= Word(p[i]) << (56u - (i - 8u) * 8u);
    }
    out = {hi, lo}; return true;
}
)rtc";

constexpr char kDevWarpMatch[] = R"rtc(
#if defined(__HIP_DEVICE_COMPILE__) || defined(__HIP_PLATFORM_AMD__)
__device__ __forceinline__ Word warpMatchAnyMask(Word am, Word val) {
    Word eq = 0ULL;
    #pragma unroll 1
    for (uint32_t s = 0u, w = uint32_t(warpSize); s < w; ++s) {
        const Word v = Word(__shfl(static_cast<unsigned long long>(val), static_cast<int>(s)));
        if (((am >> s) & 1ULL) != 0ULL && v == val) eq |= (1ULL << s);
    }
    return eq & am;
}
__device__ __forceinline__ bool warpDedupLeader(bool a, Word v) {
    const Word am = Word(__ballot(a ? 1 : 0)); if (!am) return false;
    const Word pm = warpMatchAnyMask(am, v);
    return a && ((threadIdx.x & (uint32_t(warpSize) - 1u)) == uint32_t(__ffsll(static_cast<long long>(pm)) - 1));
}
__device__ __forceinline__ bool warpDedupLeaderPair(bool a, Word k0, Word k1) {
    const Word am = Word(__ballot(a ? 1 : 0)); if (!am) return false;
    const Word pm = warpMatchAnyMask(am, k0) & warpMatchAnyMask(am, k1);
    return a && ((threadIdx.x & (uint32_t(warpSize) - 1u)) == uint32_t(__ffsll(static_cast<long long>(pm)) - 1));
}
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
__device__ __forceinline__ Word warpMatchAnyMask(Word am, Word val) { return Word(__match_any_sync(uint32_t(am), val)); }
__device__ __forceinline__ bool warpDedupLeader(bool a, Word v) {
    const uint32_t am = __ballot_sync(~0u, a ? 1 : 0); if (!a) return false;
    return (threadIdx.x & 31u) == uint32_t(__ffs(static_cast<int>(uint32_t(warpMatchAnyMask(Word(am), v)))) - 1);
}
__device__ __forceinline__ bool warpDedupLeaderPair(bool a, Word k0, Word k1) {
    const uint32_t am = __ballot_sync(~0u, a ? 1 : 0); if (!a) return false;
    const uint32_t pm = uint32_t(warpMatchAnyMask(Word(am), k0)) & uint32_t(warpMatchAnyMask(Word(am), k1));
    return (threadIdx.x & 31u) == uint32_t(__ffs(static_cast<int>(pm)) - 1);
}
#else
__device__ __forceinline__ Word warpMatchAnyMask(Word am, Word) { (void)am; return 1ULL << (threadIdx.x & 31u); }
__device__ __forceinline__ bool warpDedupLeader(bool a, Word) { return a; }
__device__ __forceinline__ bool warpDedupLeaderPair(bool a, Word, Word) { return a; }
#endif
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

constexpr char kDevInBitset64[] = R"rtc(
struct InBitset64 { Word base, mask; bool ok; };
template<class T> __device__ __forceinline__ InBitset64 buildInBitset(const Word* c, const uint16_t* s, uint32_t n) {
    T lo = static_cast<T>(c[s[0]]), hi = lo;
    for (uint32_t i = 1u; i < n; ++i) { const T v = static_cast<T>(c[s[i]]); if (v < lo) lo = v; if (v > hi) hi = v; }
    const Word wlo = (T(-1) < 0) ? Word(Int(lo)) : Word(lo), whi = (T(-1) < 0) ? Word(Int(hi)) : Word(hi);
    if (whi - wlo >= 64ULL) return {0ULL, 0ULL, false};
    Word m = 0ULL;
    for (uint32_t i = 0u; i < n; ++i) { const T v = static_cast<T>(c[s[i]]); m |= 1ULL << (((T(-1) < 0) ? Word(Int(v)) : Word(v)) - wlo); }
    return {wlo, m, true};
}
__device__ __forceinline__ InBitset64 buildInBitsetS(const Word* c, const uint16_t* s, uint32_t n) { return buildInBitset<Int>(c, s, n); }
__device__ __forceinline__ InBitset64 buildInBitsetU(const Word* c, const uint16_t* s, uint32_t n) { return buildInBitset<Word>(c, s, n); }
__device__ __forceinline__ bool evalInBitset64(const InBitset64& bs, Word val, bool sgn) {
    if (sgn ? (Int(val) < Int(bs.base)) : (val < bs.base)) return false;
    const Word off = val - bs.base;
    return (off < 64ULL) && (((bs.mask >> off) & 1ULL) != 0ULL);
}
template<class T> __device__ __forceinline__ bool evalInSet64(const InBitset64& bs, T val, const Word* c, const uint16_t* s, uint32_t n) {
    if (bs.ok) return evalInBitset64(bs, (T(-1) < 0) ? Word(Int(val)) : Word(val), T(-1) < 0);
    for (uint32_t i = 0u; i < n; ++i) { if (val == static_cast<T>(c[s[i]])) return true; }
    return false;
}
)rtc";

constexpr char kDevFastDiv[] = R"rtc(
struct FastDivU64 { Word d, m_prime; uint8_t shift, flags; };
__device__ __forceinline__ Word mulhiU64(Word a, Word b) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return __umul64hi(a, b);
#else
    return Word((static_cast<unsigned __int128>(a) * static_cast<unsigned __int128>(b)) >> 64u);
#endif
}
__device__ __forceinline__ FastDivU64 makeFastDivU64(Word d, uint8_t fl = 0u) {
    if (d == 0ULL) return {0ULL, 0ULL, 0u, uint8_t(fl | 2u)};
    uint8_t l = 0u; for (Word t = d; t > 1ULL; t >>= 1u) ++l;
    if ((d & (d - 1ULL)) == 0ULL) return {d, 0ULL, l, uint8_t(fl | 1u)};
    Word rem = (l == 63u) ? (0ULL - d) : ((1ULL << (l + 1u)) - d), q = 0ULL;
    #pragma unroll 1
    for (int i = 0; i < 64; ++i) { const bool hi = (rem >> 63u) != 0ULL; rem <<= 1u; q <<= 1u; if (hi || rem >= d) { rem -= d; q |= 1ULL; } }
    return {d, q + 1ULL, l, fl};
}
template<class T> __device__ __forceinline__ FastDivU64 makeFastDivInt(Word raw) {
    const T tv = static_cast<T>(raw);
    if constexpr (T(-1) < 0) { const Int sv = Int(tv); return makeFastDivU64(magnitude(sv), uint8_t((sv < 0 ? 4u : 0u) | (sv == -1LL ? 8u : 0u))); }
    return makeFastDivU64(Word(tv), 0u);
}
__device__ __forceinline__ Word fastDivU64(const FastDivU64& fd, Word n) {
    if ((fd.flags & 1u) != 0u) return n >> fd.shift;
    const Word t = mulhiU64(n, fd.m_prime);
    return (t + ((n - t) >> 1u)) >> fd.shift;
}
template<class T, int Op> __device__ __forceinline__ Cell<T> fastDivModInt(T lhs, const FastDivU64& fd) {
    if ((fd.flags & 2u) != 0u) return missing<T>();
    if constexpr (T(-1) < 0) {
        if (lhs == T(lower<T>()) && (fd.flags & 8u) != 0u) return (Op == 28) ? good(T(0)) : missing<T>(true);
        const Word mn = magnitude(Int(lhs)), mq = fastDivU64(fd, mn);
        if constexpr (Op == 28) { const Word mr = mn - mq * fd.d; return good((lhs < 0) ? T(Int(0ULL - mr)) : T(mr)); }
        return good(((lhs < 0) != ((fd.flags & 4u) != 0u)) ? T(Int(0ULL - mq)) : T(mq));
    } else {
        const Word mq = fastDivU64(fd, Word(lhs));
        return (Op == 28) ? good(T(Word(lhs) - mq * fd.d)) : good(T(mq));
    }
}
)rtc";

constexpr char kDevLaneRefill[] = R"rtc(
struct LaneRefillSmem { uint32_t row_off[512]; uint32_t warp_cnt[8]; uint32_t count; };
__device__ __forceinline__ void initLaneRefill(LaneRefillSmem& lr) { if (threadIdx.x == 0u) lr.count = 0u; }
__device__ __forceinline__ uint32_t laneRefillPush(LaneRefillSmem& lr, bool active, uint32_t row_off_val, uint32_t tid) {
    const uint32_t base = lr.count; uint32_t lane = 0u, wid = 0u, nwarps = 8u, rank = 0u;
#if defined(__HIP_DEVICE_COMPILE__) || defined(__HIP_PLATFORM_AMD__)
    if (warpSize == 64) {
        const Word m = Word(__ballot(active ? 1 : 0)); lane = tid & 63u; wid = tid >> 6u; nwarps = 4u;
        if (lane == 0u) lr.warp_cnt[wid] = uint32_t(__popcll(m));
        rank = uint32_t(__popcll(lane ? (m & ((1ULL << lane) - 1ULL)) : 0ULL));
    } else {
        const uint32_t m = uint32_t(__ballot(active ? 1 : 0)); lane = tid & 31u; wid = tid >> 5u;
        if (lane == 0u) lr.warp_cnt[wid] = uint32_t(__popc(m));
        rank = uint32_t(__popc(lane ? (m & ((1u << lane) - 1u)) : 0u));
    }
#else
    const uint32_t m = __ballot_sync(~0u, active ? 1 : 0); lane = tid & 31u; wid = tid >> 5u;
    if (lane == 0u) lr.warp_cnt[wid] = uint32_t(__popc(m));
    rank = uint32_t(__popc(lane ? (m & ((1u << lane) - 1u)) : 0u));
#endif
    __syncthreads();
    uint32_t woff = 0u, added = 0u;
    for (uint32_t w = 0u; w < nwarps; ++w) { if (w < wid) woff += lr.warp_cnt[w]; added += lr.warp_cnt[w]; }
    if (active) lr.row_off[base + woff + rank] = row_off_val;
    if (tid == 0u) lr.count = base + added;
    __syncthreads();
    return base + added;
}
__device__ __forceinline__ void laneRefillPop(LaneRefillSmem& lr, uint32_t n_take, uint32_t tid) {
    const uint32_t rem = (lr.count > n_take) ? (lr.count - n_take) : 0u;
    if (n_take > 0u && rem > 0u) {
        #pragma unroll 1
        for (uint32_t base = 0u; base < rem; base += 256u) {
            const uint32_t i = base + tid;
            const uint32_t v = (i < rem) ? lr.row_off[n_take + i] : 0u;
            __syncthreads();
            if (i < rem) lr.row_off[i] = v;
            __syncthreads();
        }
    } else {
        __syncthreads();
    }
    if (tid == 0u) lr.count = rem;
    __syncthreads();
}
__device__ __forceinline__ bool laneRefillStep(LaneRefillSmem& lr, bool active, Word row, uint32_t tid, Word& run_r) {
    uint32_t lane = 0u, wid = 0u, nwarps = 8u, rank = 0u;
#if defined(__HIP_DEVICE_COMPILE__) || defined(__HIP_PLATFORM_AMD__)
    if (warpSize == 64) { const Word m = Word(__ballot(active ? 1 : 0)); lane = tid & 63u; wid = tid >> 6u; nwarps = 4u;
        if (lane == 0u) lr.warp_cnt[wid] = uint32_t(__popcll(m)); rank = uint32_t(__popcll(lane ? (m & ((1ULL << lane) - 1ULL)) : 0ULL)); }
    else { const uint32_t m = uint32_t(__ballot(active ? 1 : 0)); lane = tid & 31u; wid = tid >> 5u;
        if (lane == 0u) lr.warp_cnt[wid] = uint32_t(__popc(m)); rank = uint32_t(__popc(lane ? (m & ((1u << lane) - 1u)) : 0u)); }
#else
    const uint32_t m = __ballot_sync(~0u, active ? 1 : 0); lane = tid & 31u; wid = tid >> 5u;
    if (lane == 0u) lr.warp_cnt[wid] = uint32_t(__popc(m)); rank = uint32_t(__popc(lane ? (m & ((1u << lane) - 1u)) : 0u));
#endif
    __syncthreads(); uint32_t woff = 0u, added = 0u;
    for (uint32_t w = 0u; w < nwarps; ++w) { if (w < wid) woff += lr.warp_cnt[w]; added += lr.warp_cnt[w]; }
    __syncthreads();
    if (added >= 192u) { run_r = row; return active; }
    if (added == 0u) return false;
    const uint32_t base = lr.count; if (active) lr.row_off[base + woff + rank] = uint32_t(row);
    const uint32_t ncnt = base + added; __syncthreads(); bool run_now = false;
    if (ncnt >= 256u) { const uint32_t dbase = ncnt - 256u; run_r = Word(lr.row_off[dbase + tid]); run_now = true; if (tid == 0u) lr.count = dbase; }
    else if (tid == 0u) lr.count = ncnt;
    __syncthreads(); return run_now;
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
            const double real = double(val), lim = double(high) + 1.0;
            if (!(real >= double(low) && real < lim)) return missing<Dest>(strict);
            const double rd = nearbyint(real);
            return good(rd == lim ? Dest(low) : Dest(rd));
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
__device__ __forceinline__ bool timestampPair(int src, int dst) {
    if (src == 2) return dst >= 4;
    if (src < 4 || dst < 2) return false;
    if (dst == 2 || dst == 3 || dst == 6) return true;
    if (src == 7) return false;
    if (src == 5) return dst == 7;
    return true;
}
template<class Dest, class Src> __device__ __forceinline__ Cell<Dest> convertLogical(Src raw_v, Word meta, int src_dt, int dst_dt, bool is_try) {
    const int sdom = int(meta & 255u), ddom = int((meta >> 8u) & 255u), sw = int((meta >> 16u) & 255u),
              ss = int((meta >> 24u) & 255u), dw = int((meta >> 32u) & 255u), ds = int((meta >> 40u) & 255u);
    const bool tp = timestampPair(sdom, ddom);
    const bool throws = !is_try || (sdom >= 4 && tp);
    if (sdom == 8) { const Word b = Word(raw_v); return good(Dest(b + (((b & 0xFFFFFFULL) * 1000000ULL) << 24u))); }
    if (sdom >= 2 || ddom >= 2) {
        if (!tp) return missing<Dest>(throws);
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

constexpr char kDevFastDiv128[] = R"rtc(
struct FastDivU128 { Bits d, m_prime, lhs_lim; uint8_t shift, flags; };
__device__ __forceinline__ Bits mulhiU128(Bits a, Bits b) {
    const Word al = Word(a), ah = Word(a >> 64u), bl = Word(b), bh = Word(b >> 64u);
    const Bits p0 = Bits(al) * Bits(bl), p1 = Bits(al) * Bits(bh), p2 = Bits(ah) * Bits(bl), p3 = Bits(ah) * Bits(bh);
    const Bits mid = Bits(Word(p0 >> 64u)) + Bits(Word(p1)) + Bits(Word(p2));
    return p3 + (p1 >> 64u) + (p2 >> 64u) + (mid >> 64u);
}
__device__ __noinline__ FastDivU128 makeFastDivU128(Bits d, uint8_t fl, Bits lhs_lim = Bits(0)) {
    if (d == Bits(0)) return {Bits(0), Bits(0), lhs_lim, 0u, uint8_t(fl | 2u)};
    uint8_t l = 0u; for (Bits t = d; t > Bits(1); t >>= 1u) ++l;
    if ((d & (d - Bits(1))) == Bits(0)) return {d, Bits(0), lhs_lim, l, uint8_t(fl | 1u)};
    Bits rem = (l == 127u) ? (Bits(0) - d) : ((Bits(1) << (l + 1u)) - d), q = 0;
    #pragma unroll 1
    for (int i = 0; i < 128; ++i) { const bool hi = (rem >> 127u) != Bits(0); rem <<= 1u; q <<= 1u; if (hi || rem >= d) { rem -= d; q |= Bits(1); } }
    return {d, q + Bits(1), lhs_lim, l, fl};
}
__device__ __forceinline__ FastDivU128 makeFastDivI128(Wide rhs, int shift = 0) {
    const uint8_t fl = uint8_t((rhs < 0 ? 4u : 0u) | (rhs == Wide(-1) ? 8u : 0u));
    Bits r = absoluteWide(rhs);
    if (r == Bits(0)) return {Bits(0), Bits(0), Bits(0), 0u, uint8_t(fl | 2u)};
    const Bits lim = (shift > 0 && shift <= 38) ? divBits(signBit - 1, factor10(shift)) : Bits(0);
    if (shift < 0) {
        if (shift < -38 || r > divBits(signBit - 1, factor10(-shift))) return {r, Bits(0), Bits(0), 0u, uint8_t(fl | 16u)};
        r *= factor10(-shift);
    }
    return makeFastDivU128(r, fl, lim);
}
__device__ __forceinline__ Bits fastDivU128(const FastDivU128& fd, Bits n) {
    if ((fd.flags & 1u) != 0u) return n >> fd.shift;
    const Bits t = mulhiU128(n, fd.m_prime);
    return (t + ((n - t) >> 1u)) >> fd.shift;
}
__device__ __forceinline__ Cell<Wide> fastInt128DivMod(Wide lhs, const FastDivU128& fd, bool is_mod) {
    if ((fd.flags & 2u) != 0u) return missing<Wide>();
    if (lhs == Wide(signBit) && (fd.flags & 8u) != 0u) return is_mod ? good(Wide(0)) : missing<Wide>(true);
    const Bits l = absoluteWide(lhs), q = fastDivU128(fd, l);
    if (is_mod) { const Bits rem = l - q * fd.d; return good((lhs < 0) ? Wide(Bits(0) - rem) : Wide(rem)); }
    return good(((lhs < 0) != ((fd.flags & 4u) != 0u)) ? Wide(Bits(0) - q) : Wide(q));
}
template<class Dest> __device__ __forceinline__ Cell<Dest> fastFixedDiv(Wide lhs, const FastDivU128& fd, int width, int shift) {
    if ((fd.flags & 2u) != 0u) return missing<Dest>();
    if ((fd.flags & 16u) != 0u) return good(Dest(0));
    Bits left = absoluteWide(lhs);
    const bool negative = (lhs < 0) != ((fd.flags & 4u) != 0u);
    if (shift > 0 && left) { if (shift > 38 || left > fd.lhs_lim) return missing<Dest>(true); left *= factor10(shift); }
    const Bits q = fastDivU128(fd, left);
    if (q > signBit - 1 + negative) return missing<Dest>(true);
    const Bits result = negative ? (Bits(0) - q) : q;
    if (width && absoluteWide(Wide(result)) >= factor10(width)) return missing<Dest>(true);
    return narrow<Dest>(Wide(result));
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
__device__ __forceinline__ uint16_t compU16(const Byte* p) { return ((reinterpret_cast<Word>(p) & 1ULL) == 0ULL) ? *reinterpret_cast<const uint16_t*>(p) : uint16_t(p[0] | (uint16_t(p[1]) << 8u)); }
__device__ __forceinline__ uint32_t compU32(const Byte* p) { return ((reinterpret_cast<Word>(p) & 3ULL) == 0ULL) ? *reinterpret_cast<const uint32_t*>(p) : (uint32_t(p[0]) | (uint32_t(p[1]) << 8u) | (uint32_t(p[2]) << 16u) | (uint32_t(p[3]) << 24u)); }
__device__ __forceinline__ Word compU64(const Byte* p) { return ((reinterpret_cast<Word>(p) & 7ULL) == 0ULL) ? *reinterpret_cast<const Word*>(p) : (Word(compU32(p)) | (Word(compU32(p + 4u)) << 32u)); }
__device__ __forceinline__ Word compReadRaw(const Byte* p, Byte w) { return (w == 1u) ? Word(p[0]) : (w == 2u) ? Word(compU16(p)) : (w == 4u) ? Word(compU32(p)) : compU64(p); }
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
__device__ __forceinline__ Word compExtractBpSmem(const uint32_t* pk, uint32_t sub_off, uint32_t lane, uint32_t bw) {
    if (bw == 0u) return 0ULL;
    const uint32_t* sb = pk + sub_off * bw;
    const uint32_t bp = lane * bw, wi = bp >> 5u, sh = bp & 31u;
    Word v = Word(sb[wi]) >> sh;
    if (sh + bw > 32u) v |= Word(sb[wi + 1u]) << (32u - sh);
    if (sh + bw > 64u) v |= Word(sb[wi + 2u]) << (64u - sh);
    return (bw < 64u) ? (v & ((1ULL << bw) - 1ULL)) : v;
}
)rtc";

constexpr char kDevBlockScanU64[] = R"rtc(
__device__ __forceinline__ void blockScanU64(Word* s, uint32_t tid) {
    __syncthreads();
    #pragma unroll
    for (uint32_t off = 1u; off < 256u; off <<= 1u) { const Word v = (tid >= off) ? (s[tid] + s[tid - off]) : s[tid]; __syncthreads(); s[tid] = v; __syncthreads(); }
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
    const bool need_bp_any = cfg.need_bp || (cfg.num_dfor > 0u);
    if (need_bp_any) src += kDevCompBp;
    if (cfg.num_dfor > 0u && cfg.smem_comp > 0u) src += kDevBlockScanU64;
    if (cfg.need_byte_split) src += kDevCompByteSplit;

    const uint32_t smem_comp = cfg.smem_comp;
    const uint32_t num_dfor = (smem_comp > 0u) ? (cfg.num_dfor <= 4u ? cfg.num_dfor : 4u) : 0u;
    const bool has_dfor = (num_dfor > 0u), has_bp_smem = (need_bp_any && smem_comp > 0u);
    const uint32_t rle_smem_slots =
        (cfg.need_rle && smem_comp > 0u) ? (smem_comp < (has_dfor ? 2u : 3u) ? smem_comp : (has_dfor ? 2u : 3u)) : 0u;

    src += "[[maybe_unused]] constexpr uint32_t kNumComp = " + to_string(smem_comp) + "u;\n";
    if (rle_smem_slots > 0u) src += "constexpr uint32_t kNumRleSmem = " + to_string(rle_smem_slots) + "u, kRleTileCap = " + to_string(has_dfor ? 256u : 512u) + "u;\n";
    if (has_bp_smem) src += "constexpr uint32_t kBpWordsCap = " + to_string(has_dfor ? 512u : 1024u) + "u;\n";
    if (has_dfor) src += "constexpr uint32_t kNumDfor = " + to_string(num_dfor) + "u, kDforMask = " + to_string(cfg.dfor_mask) + "u;\n";
    src += "struct CompCache {\n";
    if (smem_comp > 0u) {
        src += "    FixedCompSegDesc segs[kNumComp]; Byte uniform[kNumComp]; Word cached_start, cached_end;\n";
        if (cfg.need_rle) {
            if (rle_smem_slots > 0u) src += "    Word rle_val[kNumRleSmem][kRleTileCap], rle_row0, rle_row1;\n    uint16_t rle_pre[kNumRleSmem][kRleTileCap]; Byte rle_slot[kNumComp];\n";
            src += "    Word rle_single[kNumComp], rle_valid_end; uint32_t rle_lo[kNumComp], rle_hi[kNumComp], rle_prev_end[kNumComp]; Byte rle_mode[kNumComp];\n";
        }
        if (has_bp_smem) {
            src += "    uint32_t bp_words[kBpWordsCap], bp_grp[kNumComp], bp_off[kNumComp];\n"
                   "    Word bp_frame[kNumComp], bp_param[kNumComp], bp_row0, bp_row1, bp_cache_end;\n"
                   "    uint16_t bp_word_off[kNumComp]; Byte bp_sub0[kNumComp], bp_bw[kNumComp], bp_mode[kNumComp];\n";
        }
        if (has_dfor) {
            src += "    Word df_vals[kNumDfor][256], df_scan_tmp[256], df_bp_carry[kNumDfor], df_row0;\n"
                   "    uint32_t df_bp_group[kNumDfor], df_bp_next_gi[kNumDfor]; Byte df_slot[kNumComp];\n";
        }
    } else {
        src += "    uint32_t _empty;\n";
    }
    src += "};\n";

    if (smem_comp > 0u) {
        src += "__device__ __forceinline__ void initCompCache(CompCache& s) {\n    const uint32_t tid = threadIdx.x;\n    if (tid < kNumComp) {\n        s.uniform[tid] = 0u;\n";
        if (cfg.need_rle) {
            src += "        s.rle_mode[tid] = 0u; s.rle_lo[tid] = 0u; s.rle_hi[tid] = 0u; s.rle_prev_end[tid] = 0u; s.rle_single[tid] = 0ULL;\n";
            if (rle_smem_slots > 0u) src += "        s.rle_slot[tid] = 0xFFu;\n";
        }
        if (has_bp_smem) src += "        s.bp_mode[tid] = 0u; s.bp_grp[tid] = 0xFFFFFFFFu; s.bp_off[tid] = 0u; s.bp_word_off[tid] = 0u; s.bp_sub0[tid] = 0u; s.bp_bw[tid] = 0u; s.bp_frame[tid] = 0ULL; s.bp_param[tid] = 0ULL;\n";
        if (has_dfor) src += "        s.df_slot[tid] = 0xFFu;\n";
        src += "    }\n";
        if (has_dfor) src += "    if (tid < kNumDfor) { s.df_bp_carry[tid] = 0ULL; s.df_bp_group[tid] = 0xFFFFFFFFu; s.df_bp_next_gi[tid] = 0u; }\n";
        src += "    if (tid == 0u) { s.cached_start = 1ULL; s.cached_end = 0ULL;";
        if (cfg.need_rle) src += (rle_smem_slots > 0u) ? " s.rle_valid_end = 0ULL; s.rle_row0 = 1ULL; s.rle_row1 = 0ULL;" : " s.rle_valid_end = 0ULL;";
        if (has_bp_smem) src += " s.bp_row0 = 1ULL; s.bp_row1 = 0ULL; s.bp_cache_end = 0ULL;";
        if (has_dfor) src += " s.df_row0 = 1ULL;";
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

        // Block-uniform SMEM segment + RLE + FOR_BP + parallel O(log 256) DELTA_FOR cache reload.
        src += "__device__ __noinline__ Word refreshCompCache(const CompColArg* cols, Word row0, Word row_last, CompCache& s) {\n"
               "    __syncthreads();\n"
               "    const uint32_t tid = threadIdx.x;\n"
               "    const bool seg_hit = (row0 >= s.cached_start && row_last < s.cached_end);\n";
        if (cfg.need_rle) src += "    const bool rle_need = (!seg_hit || row_last >= s.rle_valid_end);\n";
        if (has_bp_smem) src += "    const bool bp_need = (!seg_hit || row_last >= s.bp_cache_end);\n";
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
                    const uint32_t lr0 = uint32_t(row0 - seg.row_start), lr1 = uint32_t(row_last - seg.row_start);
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
                    } else { lo = compFindRle(pre, nr, lr0); }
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
        if (has_bp_smem) {
            src += "        if (bp_need) {\n            s.bp_mode[tid] = 0u;";
            if (has_dfor) src += " s.df_slot[tid] = 0xFFu;";
            src += "\n            if (s.uniform[tid] != 0u && s.segs[tid].encoding == 3) {\n"
                   "                const FixedCompSegDesc& seg = s.segs[tid];\n"
                   "                const uint32_t g0 = uint32_t(row0 - seg.row_start) / kBpGroupSize, g1 = uint32_t(row_last - seg.row_start) / kBpGroupSize;\n"
                   "                if (g0 == g1 && g0 < seg.entry_count) {\n"
                   "                    const Byte* sb = col.d_payload + seg.payload_off; const uint32_t e0 = compU32(sb + (seg.aux_off - (g0 + 1u) * 4u));\n"
                   "                    const Byte m0 = Byte(e0 >> 24u), w = seg.src_width, sgn = seg.is_signed; const uint32_t off0 = e0 & 0x00FFFFFFu; const Byte* gp = sb + off0;\n"
                   "                    if (m0 == 2u) { s.bp_frame[tid] = compExtend(compReadRaw(gp, w), w, sgn); s.bp_grp[tid] = g0; s.bp_mode[tid] = 2u; }\n"
                   "                    else if (m0 == 3u) { s.bp_frame[tid] = compReadRaw(gp, w); s.bp_param[tid] = compReadRaw(gp + w, w); s.bp_grp[tid] = g0; s.bp_mode[tid] = 3u; }\n"
                   "                    else if (m0 == 5u) {\n"
                   "                        const Word f = compReadRaw(gp, w); uint32_t bw = uint32_t(compReadRaw(gp + w, w)); if (bw > uint32_t(w) * 8u) bw = uint32_t(w) * 8u;\n"
                   "                        s.bp_grp[tid] = g0; if (bw == 0u) { s.bp_frame[tid] = compExtend(f, w, sgn); s.bp_mode[tid] = 2u; }\n"
                   "                        else { s.bp_frame[tid] = f; s.bp_bw[tid] = Byte(bw); s.bp_off[tid] = off0 + 2u * uint32_t(w); s.bp_mode[tid] = 6u; }\n"
                   "                    }\n";
            if (has_dfor) {
                src += "                    else if (m0 == 4u && ((kDforMask & (1u << tid)) != 0u)) {\n"
                       "                        uint32_t bw = uint32_t(compReadRaw(gp + w, w)); if (bw > uint32_t(w) * 8u) bw = uint32_t(w) * 8u;\n"
                       "                        s.bp_frame[tid] = compReadRaw(gp, w); s.bp_param[tid] = compReadRaw(gp + 2u * w, w); s.bp_bw[tid] = Byte(bw); s.bp_grp[tid] = g0; s.bp_off[tid] = off0 + 3u * uint32_t(w); s.bp_mode[tid] = 4u;\n"
                       "                    }\n";
            }
            src += "                }\n            }\n        }\n";
        }
        src += "    }\n";
        if (has_dfor) src += "    if (!seg_hit && tid < kNumDfor) s.df_bp_group[tid] = 0xFFFFFFFFu;\n";
        src += "    __syncthreads();\n"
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
        if (has_bp_smem) {
            src += "    Word bp_end = bp_need ? ~0ULL : s.bp_cache_end;\n    if (bp_need) {\n        uint32_t bp_used = 0u, bp_loaded_mask = 0u;\n";
            if (has_dfor) src += "        uint32_t df_used = 0u; const uint32_t tlen = (row_last >= row0) ? uint32_t(row_last - row0 + 1ULL) : 0u;\n";
            src += "        #pragma unroll 1\n        for (uint32_t c = 0u; c < kNumComp; ++c) {\n"
                   "            if (s.uniform[c] == 0u || s.segs[c].encoding != 3) continue;\n"
                   "            const FixedCompSegDesc& seg = s.segs[c]; const Byte bm = s.bp_mode[c];\n"
                   "            const Word ge0 = seg.row_start + Word(s.bp_grp[c] + 1u) * Word(kBpGroupSize);\n"
                   "            const Word ge = (ge0 < seg.row_start + Word(seg.row_count)) ? ge0 : (seg.row_start + Word(seg.row_count));\n"
                   "            if (bm == 2u || bm == 3u) { if (ge < bp_end) bp_end = ge; }\n"
                   "            else if (bm == 6u) {\n"
                   "                const uint32_t g0 = s.bp_grp[c], gi0 = uint32_t(row0 - seg.row_start) - g0 * kBpGroupSize, gi1 = uint32_t(row_last - seg.row_start) - g0 * kBpGroupSize;\n"
                   "                const uint32_t sub0 = gi0 >> 5u, bw = uint32_t(s.bp_bw[c]), nw = ((gi1 >> 5u) - sub0 + 1u) * bw;\n"
                   "                if (nw <= (kBpWordsCap - bp_used)) {\n"
                   "                    const Byte* srcp = cols[c].d_payload + seg.payload_off + s.bp_off[c] + Word(sub0) * 4ULL * bw;\n"
                   "                    const bool al4 = ((reinterpret_cast<Word>(srcp) & 3ULL) == 0ULL);\n"
                   "                    #pragma unroll 1\n                    for (uint32_t i = tid; i < nw; i += 256u) s.bp_words[bp_used + i] = al4 ? reinterpret_cast<const uint32_t*>(srcp)[i] : compU32(srcp + i * 4u);\n"
                   "                    if (tid == 0u) { s.bp_word_off[c] = uint16_t(bp_used); s.bp_sub0[c] = Byte(sub0); }\n"
                   "                    bp_loaded_mask |= (1u << c); bp_used += nw; bp_end = 0ULL;\n"
                   "                } else if (ge < bp_end) bp_end = ge;\n"
                   "            }";
            if (has_dfor) {
                src += " else if (bm == 4u) {\n                bp_end = 0ULL;\n"
                       "                if (tlen > 0u && tlen <= 256u && df_used < kNumDfor) {\n"
                       "                    const uint32_t slot = df_used++, g0 = s.bp_grp[c], df_tag = (c << 24u) | (g0 & 0x00FFFFFFu), gi0 = uint32_t(row0 - seg.row_start) - g0 * kBpGroupSize, gi_end = gi0 + tlen, bw = uint32_t(s.bp_bw[c]);\n"
                       "                    const Byte* pk = cols[c].d_payload + seg.payload_off + s.bp_off[c]; const Word f = s.bp_frame[c]; const Byte w = seg.src_width, sgn = seg.is_signed;\n"
                       "                    const bool chit = (seg_hit && s.df_bp_group[slot] == df_tag && s.df_bp_next_gi[slot] == gi0);\n"
                       "                    Word carry = chit ? s.df_bp_carry[slot] : s.bp_param[c];\n"
                       "                    #pragma unroll 1\n"
                       "                    for (uint32_t cur = chit ? gi0 : 0u; cur < gi_end; cur += 256u) {\n"
                       "                        const uint32_t step = (cur + 256u < gi_end) ? 256u : (gi_end - cur);\n"
                       "                        s.df_scan_tmp[tid] = (tid < step) ? (f + compExtractBp(pk, cur + tid, bw)) : 0ULL;\n"
                       "                        blockScanU64(s.df_scan_tmp, tid);\n"
                       "                        const uint32_t kgi = cur + tid;\n"
                       "                        if (tid < step && kgi >= gi0 && kgi < gi_end) s.df_vals[slot][kgi - gi0] = compExtend(carry + s.df_scan_tmp[tid], w, sgn);\n"
                       "                        carry += s.df_scan_tmp[step - 1u]; __syncthreads();\n"
                       "                    }\n"
                       "                    if (tid == 0u) { s.df_bp_carry[slot] = carry; s.df_bp_group[slot] = df_tag; s.df_bp_next_gi[slot] = gi_end; s.df_slot[c] = Byte(slot); }\n"
                       "                }\n            }";
            }
            src += " else { bp_end = 0ULL; }\n        }\n        __syncthreads();\n"
                   "        if (tid < kNumComp && ((bp_loaded_mask & (1u << tid)) != 0u)) s.bp_mode[tid] = 5u;\n"
                   "        if (tid == 0u) { s.bp_row0 = row0; s.bp_row1 = row_last; s.bp_cache_end = bp_end;";
            if (has_dfor) src += " s.df_row0 = row0;";
            src += " }\n    }\n";
        }
        src += "    __syncthreads();\n    Word ve = (new_cend <= row_last) ? 0ULL : new_cend;\n";
        if (cfg.need_rle) src += "    if (rve < ve) ve = rve;\n";
        if (has_bp_smem) src += "    if (bp_end < ve) ve = bp_end;\n";
        if (cfg.emit_const_tile) {
            src += "    bool all_c = cvalid;\n    #pragma unroll 1\n    for (uint32_t c = 0u; c < kNumComp && all_c; ++c) {\n"
                   "        const FixedCompSegDesc& sg = s.segs[c];\n"
                   "        if (sg.valid_kind == 2u) { all_c = false; break; }\n"
                   "        if (sg.encoding == 0 || sg.encoding == 1) continue;\n";
            if (cfg.need_rle) src += "        if (sg.encoding == 2 && s.rle_mode[c] == 1u) continue;\n";
            if (has_bp_smem) src += "        if (sg.encoding == 3 && s.bp_mode[c] == 2u) continue;\n";
            src += "        all_c = false;\n    }\n    return (ve & 0x7FFFFFFFFFFFFFFFULL) | (all_c ? 0x8000000000000000ULL : 0ULL);\n}\n";
        } else {
            src += "    return ve;\n}\n";
        }
    }

    // L1/global-safe decoder: handles non-uniform segments, excess compressed cols (cidx >= 12), and INDEXED_GATHER.
    src += "struct CompLoadRes { Word val; Byte ok; Byte fb; };\n"
           "__device__ __noinline__ CompLoadRes loadCompScalarSlow(const CompColArg* col, uint32_t cidx, Word row, const CompCache* sc) {\n";
    src += (smem_comp > 0u)
               ? "    const bool unif = (sc != nullptr && cidx < kNumComp && sc->uniform[cidx] != 0u);\n    const FixedCompSegDesc* segp = unif ? &sc->segs[cidx] : nullptr;\n"
               : "    (void)cidx; (void)sc; const bool unif = false; const FixedCompSegDesc* segp = nullptr;\n";
    src += "    if (!unif) {\n        if (!col || col->num_segs == 0u || !col->d_segs) return {0ULL, 0u, 0u};\n"
           "        const auto* segs = reinterpret_cast<const FixedCompSegDesc*>(col->d_segs); segp = &segs[compFindSeg(segs, col->num_segs, row)];\n    }\n"
           "    const FixedCompSegDesc& seg = *segp;\n"
           "    if (row < seg.row_start || row >= seg.row_start + Word(seg.row_count) || seg.encoding == 1 || seg.valid_kind == 1u) return {0ULL, 0u, 0u};\n"
           "    const int32_t enc = seg.encoding; const uint32_t lr = uint32_t(row - seg.row_start);\n";
    if (cfg.need_null) src += "    if (!compSegValid(seg, col->d_valid, lr)) return {0ULL, 0u, 0u};\n";
    if (cfg.need_const) src += "    if (enc == 0) return {Word(seg.const_val), 1u, 0u};\n";
    if (cfg.need_uncomp || cfg.need_rle || need_bp_any || cfg.need_byte_split) src += "    const Byte w = seg.src_width, sgn = seg.is_signed; Word raw = 0ULL; bool got = false;\n";
    if (cfg.need_uncomp) src += "    if (enc == 4) { raw = compReadRaw(col->d_payload + seg.payload_off + Word(lr) * w, w); got = true; }\n";
    if (cfg.need_rle) {
        src += "    if (enc == 2) {\n";
        if (smem_comp > 0u) {
            src += "        const Byte rm = unif ? sc->rle_mode[cidx] : 0u; if (rm == 1u) return {sc->rle_single[cidx], 1u, 0u};\n";
            if (rle_smem_slots > 0u) src += "        if (unif && sc->rle_slot[cidx] < kNumRleSmem && row >= sc->rle_row0 && row <= sc->rle_row1) return {compLookupRleSmem(*sc, cidx, sc->rle_slot[cidx], row), 1u, 0u};\n";
        }
        src += "        const uint32_t* pre = col->d_rle_prefix + seg.rle_prefix_off; const Byte* vals = col->d_payload + seg.payload_off + 8u; uint32_t rk = 0u;\n";
        if (smem_comp > 0u) {
            src += "        if (rm == 2u) rk = sc->rle_lo[cidx] + (lr - sc->rle_prev_end[cidx]);\n"
                   "        else if (rm == 3u) {\n            uint32_t l = sc->rle_lo[cidx] + 1u, r = sc->rle_hi[cidx] + 1u;\n            #pragma unroll 1\n"
                   "            while (l < r) { uint32_t m = l + ((r - l) >> 1u); if (pre[m] <= lr) l = m + 1u; else r = m; } rk = l - 1u;\n        }\n"
                   "        else rk = compFindRle(pre, seg.entry_count, lr);\n";
        } else { src += "        rk = compFindRle(pre, seg.entry_count, lr);\n"; }
        src += "        raw = compReadRaw(vals + Word(rk) * w, w); got = true;\n    }\n";
    }
    if (need_bp_any) {
        src += "    if (enc == 3) {\n";
        if (has_dfor) src += "        if (unif && sc->df_slot[cidx] < kNumDfor && row >= sc->df_row0 && (row - sc->df_row0) < 256ULL) return {sc->df_vals[sc->df_slot[cidx]][uint32_t(row - sc->df_row0)], 1u, 0u};\n";
        src += "        const Byte* sb = col->d_payload + seg.payload_off; const uint32_t g = lr / kBpGroupSize, gi = lr - g * kBpGroupSize;\n"
               "        const uint32_t e = compU32(sb + (seg.aux_off - (g + 1u) * 4u)); const Byte mode = Byte(e >> 24u); const Byte* gp = sb + (e & 0x00FFFFFFu);\n"
               "        if (mode == 2u || mode == 3u || mode == 5u) {\n"
               "            const Word f = compReadRaw(gp, w); if (mode == 2u) raw = f;\n"
               "            else { const Word p1 = compReadRaw(gp + w, w); if (mode == 3u) raw = p1 * Word(gi) + f; else { uint32_t bw = uint32_t(p1); if (bw > uint32_t(w) * 8u) bw = uint32_t(w) * 8u; raw = compExtractBp(gp + 2u * w, gi, bw) + f; } }\n"
               "            got = true;\n        }\n";
        if (cfg.need_dfor_slow || has_dfor) {
            src += "        else if (mode == 4u) {\n            const Word f = compReadRaw(gp, w); Word acc = compReadRaw(gp + 2u * w, w); uint32_t bw = uint32_t(compReadRaw(gp + w, w)); if (bw > uint32_t(w) * 8u) bw = uint32_t(w) * 8u;\n"
                   "            #pragma unroll 1\n            for (uint32_t k = 0u; k <= gi; ++k) acc += f + compExtractBp(gp + 3u * w, k, bw);\n            raw = acc; got = true;\n        }\n";
        }
        src += "    }\n";
    }
    if (cfg.need_byte_split) src += "    if (enc == 5) { bool bs_ok = false; const Word bs_val = compDecodeByteSplit(col->d_payload + seg.payload_off, lr, w, sgn, bs_ok); if (bs_ok) return {bs_val, 1u, 0u}; }\n";
    if (cfg.need_uncomp || cfg.need_rle || need_bp_any) src += "    if (got) return {compExtend(raw, w, sgn), 1u, 0u};\n";
    src += "    return {0ULL, 0u, 1u};\n}\n";

    if (smem_comp > 0u) {
        src += "__device__ __forceinline__ CompLoadRes loadCompScalar(const CompColArg& col, uint32_t cidx, Word row, const CompCache& sc) {\n"
               "    if (sc.uniform[cidx] != 0u) {\n        const FixedCompSegDesc& seg = sc.segs[cidx]; const int32_t enc = seg.encoding;\n"
               "        if (enc == 1 || seg.valid_kind == 1u) return {0ULL, 0u, 0u};\n";
        if (cfg.need_null || cfg.need_uncomp || has_bp_smem || cfg.need_byte_split) src += "        const uint32_t lr = uint32_t(row - seg.row_start);\n";
        if (cfg.need_null) src += "        if (!compSegValid(seg, col.d_valid, lr)) return {0ULL, 0u, 0u};\n";
        if (cfg.need_const) src += "        if (enc == 0) return {Word(seg.const_val), 1u, 0u};\n";
        if (cfg.need_uncomp) src += "        if (enc == 4) { const Byte w = seg.src_width; return {compExtend(compReadRaw(col.d_payload + seg.payload_off + Word(lr) * w, w), w, seg.is_signed), 1u, 0u}; }\n";
        if (cfg.need_rle) {
            src += "        if (enc == 2) {\n            if (sc.rle_mode[cidx] == 1u) return {sc.rle_single[cidx], 1u, 0u};\n";
            if (rle_smem_slots > 0u) src += "            const Byte rsl = sc.rle_slot[cidx]; if (rsl < kNumRleSmem && row >= sc.rle_row0 && row <= sc.rle_row1) return {compLookupRleSmem(sc, cidx, rsl, row), 1u, 0u};\n";
            src += "        }\n";
        }
        if (has_bp_smem) {
            src += "        if (enc == 3) {\n";
            if (has_dfor) src += "            const Byte dfs = sc.df_slot[cidx]; if (dfs < kNumDfor && row >= sc.df_row0 && (row - sc.df_row0) < 256ULL) return {sc.df_vals[dfs][uint32_t(row - sc.df_row0)], 1u, 0u};\n";
            src += "            const Byte bm = sc.bp_mode[cidx];\n"
                   "            if (bm == 5u && row >= sc.bp_row0 && row <= sc.bp_row1) { const uint32_t gi = lr - sc.bp_grp[cidx] * kBpGroupSize; return {compExtend(compExtractBpSmem(sc.bp_words + sc.bp_word_off[cidx], (gi >> 5u) - uint32_t(sc.bp_sub0[cidx]), gi & 31u, sc.bp_bw[cidx]) + sc.bp_frame[cidx], seg.src_width, seg.is_signed), 1u, 0u}; }\n"
                   "            if (bm == 2u) return {sc.bp_frame[cidx], 1u, 0u};\n"
                   "            if (bm == 3u) return {compExtend(sc.bp_param[cidx] * Word(lr - sc.bp_grp[cidx] * kBpGroupSize) + sc.bp_frame[cidx], seg.src_width, seg.is_signed), 1u, 0u};\n"
                   "            if (bm == 6u) return {compExtend(compExtractBp(col.d_payload + seg.payload_off + sc.bp_off[cidx], lr - sc.bp_grp[cidx] * kBpGroupSize, sc.bp_bw[cidx]) + sc.bp_frame[cidx], seg.src_width, seg.is_signed), 1u, 0u};\n"
                   "        }\n";
        }
        src += "    }\n    return loadCompScalarSlow(&col, cidx, row, &sc);\n}\n";
    }
}

StagePreludeFlags ResolveTransitiveFlags(const StagePreludeFlags &in) {
    StagePreludeFlags f = in;
    if (f.fast_div128) { f.decimal = true; }
    if (f.fast_div) { f.limits = true; f.magnitude = true; f.cell = true; }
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
    if (f.atomic_i192 || f.atomic_acqrel) { f.atomic_u64 = true; }
    if (f.inline_dict_str_pred) { f.cell = true; }
    if (f.inline_flat_str_pred) { f.cell = true; f.bit_valid = true; }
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
    out += indent + "    __syncthreads();\n";
    out += indent + "}\n";
    out += "#else\n";
    out += indent + "{\n";
    out += indent + "    const uint32_t _wb_m = __ballot_sync(~0u, " + pred_expr + ");\n";
    out += indent + "    if ((" + tid_expr + " & 31u) == 0u) (" + s_wmask_expr + ")[" + tid_expr + " >> 5u] = _wb_m;\n";
    out += indent + "    __syncthreads();\n";
    out += indent + "    const uint32_t _wb_pair = (" + tid_expr + " >> 6u) * 2u;\n";
    out += indent + "    " + dst_word_var + " = Word((" + s_wmask_expr + ")[_wb_pair]) | (Word((" + s_wmask_expr + ")[_wb_pair + 1u]) << 32u);\n";
    out += indent + "    __syncthreads();\n";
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
    if (f.atomic_acqrel) out += kDevAtomicAcqRel;
    if (f.short_str128) out += kDevShortStr128;
    if (f.warp_match) out += kDevWarpMatch;
    if (f.block_chunk) out += kDevBlockChunk;
    if (f.pack_bits_256) out += kDevPackBits256;
    if (f.in_bitset) out += kDevInBitset64;
    if (f.fast_div) out += kDevFastDiv;
    if (f.lane_refill) out += kDevLaneRefill;
    if (f.int_arith) out += kDevIntArith;
    if (f.casts) out += kDevCasts;
    if (f.logical_casts) out += kDevLogicalCasts;
    if (f.rounding) out += kDevRounding;
    if (f.decimal) out += kDevDecimal;
    if (f.fast_div128) out += kDevFastDiv128;
    if (f.calendar) out += kDevCalendar;
    if (f.inline_str_pred_struct || f.inline_dict_str_pred || f.inline_flat_str_pred) EmitInlineStrPredDevStruct(out);
    if (f.inline_dict_str_pred) DictBitmapPredBrick::EmitDeviceHelpers(out);
    if (f.inline_flat_str_pred) FlatShortStrPredBrick::EmitDeviceHelpers(out);
    if (f.comp_cache) EmitCompCacheSupport(out, f.comp_cfg);
}

void CudaHipDialect::EmitEpilogue(std::string &out) const {
    out += "} // namespace stage\n";
}

void EmitCudaHipProbeDeviceHelpers(std::string &out) {
    out += R"rtc(struct alignas(16) StageHashSlot16 { Word key_or_hash; uint32_t row_id; uint32_t next; };
struct StageProbeHT {
    const StageHashSlot16* d_slots; const uint32_t* d_dup_next; const Word* d_dup_key;
    Word ht_mask; Word build_rows; const uint32_t* d_dict_remap; const uint32_t* d_build_has_null;
    Int min_key; uint32_t dict_remap_len; uint32_t max_chain_inline;
    uint8_t dir_bkt; uint8_t inline_key_mode; uint8_t build_has_null; uint8_t key_is_signed; uint32_t _pad;
};
__device__ __forceinline__ Word stageProbeHashKey64(Word k) { const Word h = combineHash64(0x243F6A8885A308D3ULL, splitMix64(k)); return h ? h : 1ULL; }
__device__ __forceinline__ bool stageProbeBuildHasNull(const StageProbeHT& ht) { return ht.build_has_null || (ht.d_build_has_null && *ht.d_build_has_null); }
__device__ __forceinline__ uint32_t stageProbeDictLutUnique(const StageProbeHT& ht, uint32_t code) { return (ht.build_rows && ht.d_dict_remap && code < ht.dict_remap_len) ? ht.d_dict_remap[code] : 0xFFFFFFFFu; }
__device__ __forceinline__ uint32_t stageProbeDictLut(const StageProbeHT& ht, uint32_t code, uint32_t& snext) {
    snext = 0xFFFFFFFFu; const uint32_t h = stageProbeDictLutUnique(ht, code);
    if (h != 0xFFFFFFFFu && ht.d_dup_next) snext = ht.d_dup_next[h]; return h;
}
__device__ __forceinline__ uint32_t stageProbeLookup(const StageProbeHT& ht, Word k, uint32_t& snext) {
    snext = 0xFFFFFFFFu; if (!ht.build_rows || !ht.d_slots) return 0xFFFFFFFFu;
    if (ht.dir_bkt == 1u) {
        if (ht.key_is_signed ? (Int(k) < ht.min_key) : (k < Word(ht.min_key))) return 0xFFFFFFFFu;
        const Word idx = k - Word(ht.min_key); if (idx > ht.ht_mask) return 0xFFFFFFFFu;
        const StageHashSlot16 s = ht.d_slots[idx]; snext = s.next; return s.row_id;
    }
    if (ht.inline_key_mode != 1u && ht.inline_key_mode != 2u) return 0xFFFFFFFFu;
    const Word h = stageProbeHashKey64(k);
    if (ht.dir_bkt == 2u) {
        if (!ht.d_dup_key) return 0xFFFFFFFFu;
        const StageHashSlot16 s = ht.d_slots[h & ht.ht_mask]; snext = s.next;
        return (s.row_id != 0xFFFFFFFFu && s.next == 0xFFFFFFFFu && s.key_or_hash != k) ? 0xFFFFFFFFu : s.row_id;
    }
    if (ht.dir_bkt != 0u) return 0xFFFFFFFFu;
    if (ht.inline_key_mode == 2u && k == 0ULL) { const StageHashSlot16 z = ht.d_slots[ht.ht_mask + 1ULL]; snext = z.next; return z.row_id; }
    const Word tag = (ht.inline_key_mode == 1u) ? (0x100000000ULL | (k & 0xFFFFFFFFULL)) : k;
    #pragma unroll 1
    for (Word pos = h & ht.ht_mask;; pos = (pos + 1ULL) & ht.ht_mask) {
        const StageHashSlot16 s = ht.d_slots[pos];
        if (!s.key_or_hash) return 0xFFFFFFFFu;
        if (s.key_or_hash == tag) { snext = s.next; return s.row_id; }
    }
}
__device__ __forceinline__ bool stageProbeCandMatch(const StageProbeHT& ht, uint32_t cur, Word k) {
    if (ht.dir_bkt == 2u) return ht.d_dup_key && (ht.inline_key_mode == 1u || ht.inline_key_mode == 2u) && ht.d_dup_key[cur] == k;
    return (ht.dir_bkt == 1u && ht.d_dup_key) ? (ht.d_dup_key[cur] == k) : true;
}
__device__ __forceinline__ uint32_t stageProbeLookupUnique(const StageProbeHT& ht, Word k) {
    uint32_t sn = 0xFFFFFFFFu; const uint32_t hd = stageProbeLookup(ht, k, sn);
    if (hd == 0xFFFFFFFFu || ht.dir_bkt != 2u) return hd;
    if (!ht.d_dup_key || (ht.inline_key_mode != 1u && ht.inline_key_mode != 2u)) return 0xFFFFFFFFu;
    #pragma unroll 1
    for (uint32_t cur = hd; cur != 0xFFFFFFFFu; cur = (cur == hd) ? sn : (ht.d_dup_next ? ht.d_dup_next[cur] : 0xFFFFFFFFu))
        if (ht.d_dup_key[cur] == k) return cur;
    return 0xFFFFFFFFu;
}
)rtc";
}

} // namespace tenzza::jit
