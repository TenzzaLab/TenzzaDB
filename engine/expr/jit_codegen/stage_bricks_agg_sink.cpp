// SPDX-License-Identifier: Apache-2.0
// Pure host C++20/C++23 Aggregation Sink Bricks for Modular StageIR JIT:
//   - ComputeStageKeyPackPlan (1..8 keys into 64b/128b/192b, DictCodeU32, ShortStrKey128, float, 1-key I128)
//   - PlanStageDirectSmem / PlanStageSmemHash (8x/4x/1x replicated dynamic SMEM up to 2048 slots)
//   - UngroupedReduceSink, SmemHashAggSink, GlobalHashAggSink, DirectArrayAggSink
// Zero CUDA/HIP/Metal runtime headers. All -0.0/NaN/acq-rel/warp-match helpers come from CudaHipDialect.

#include "expr/jit_codegen/stage_bricks_agg_sink.hpp"
#include "expr/jit_codegen/stage_bricks_probe.hpp"
#include "expr/jit_codegen/stage_bricks_string_pred.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace tenzza::jit {
namespace {

using std::string;
using std::to_string;

constexpr bool IsSignedIntDType(int32_t dt) noexcept { return dt >= TENZZA_DTYPE_I8 && dt <= TENZZA_DTYPE_I64; }
constexpr bool IsUnsignedIntDType(int32_t dt) noexcept { return dt >= TENZZA_DTYPE_U8 && dt <= TENZZA_DTYPE_U64; }
constexpr bool IsFloatDType(int32_t dt) noexcept { return dt == TENZZA_DTYPE_F32 || dt == TENZZA_DTYPE_F64; }
constexpr bool IsIntLikeDType(int32_t dt) noexcept { return IsSignedIntDType(dt) || IsUnsignedIntDType(dt) || dt == TENZZA_DTYPE_BOOL; }
constexpr bool IsNarrowIntDType(int32_t dt) noexcept { return (dt >= TENZZA_DTYPE_I8 && dt <= TENZZA_DTYPE_I32) || (dt >= TENZZA_DTYPE_U8 && dt <= TENZZA_DTYPE_U32) || dt == TENZZA_DTYPE_BOOL; }
constexpr bool IsNumericOrI128DType(int32_t dt) noexcept { return IsIntLikeDType(dt) || IsFloatDType(dt) || dt == TENZZA_DTYPE_I128; }
bool HasExplicitSipClause(const StageIR &ir) noexcept { for (const auto &f : ir.filters) if (static_cast<StageFilterKind>(f.kind) == StageFilterKind::SIP_BLOOM) return true; return false; }

constexpr bool IsNormalizedIntSumOrAvg(int32_t norm_op, int32_t val_dtype) noexcept {
    return norm_op == TENZZA_AGG_OP_SUM_I128 ||
           (norm_op == TENZZA_AGG_OP_AVG && (IsIntLikeDType(val_dtype) || val_dtype == TENZZA_DTYPE_I128));
}

int32_t NormalizeAggOp(int32_t op) noexcept {
    if (op == TENZZA_AGG_OP_SUM_CHECKED_I128) return TENZZA_AGG_OP_SUM_I128;
    if (op == TENZZA_AGG_OP_AVG_CHECKED_I128) return TENZZA_AGG_OP_AVG;
    return op;
}

bool IsCheckedI128Item(const StageAggItemSpec &item) noexcept {
    return item.checked_i128 != 0u || item.agg_op == TENZZA_AGG_OP_SUM_CHECKED_I128 ||
           item.agg_op == TENZZA_AGG_OP_AVG_CHECKED_I128;
}

uint32_t NextPow2U32(uint32_t v) noexcept {
    if (v <= 1u) return 1u;
    --v; v |= v >> 1u; v |= v >> 2u; v |= v >> 4u; v |= v >> 8u; v |= v >> 16u;
    return v + 1u;
}

uint32_t ComputeAggMinBlocks(const StageIR &ir, uint32_t num_comp, uint32_t num_dfor, uint32_t num_aggs) noexcept {
    bool has_wide = false;
    for (const auto &e : ir.col_loads.entries) if (e.dtype == TENZZA_DTYPE_I128) { has_wide = true; break; }
    for (uint32_t a = 0u; a < num_aggs && !has_wide; ++a)
        if (ir.sink.aggs[a].val_dtype == TENZZA_DTYPE_I128 || ir.sink.aggs[a].out_dtype == TENZZA_DTYPE_I128) has_wide = true;
    return (ir.col_loads.Size() > 12u || num_comp > 8u || (num_dfor > 0u && num_comp > 4u) || has_wide || num_aggs > 6u) ? 2u : 4u;
}

uint8_t KeyNativeBits(int32_t dt, uint8_t is_dict, uint8_t is_short_str) noexcept {
    if (is_short_str != 0u) return (dt == TENZZA_DTYPE_VARCHAR) ? 128u : 0u;
    if (is_dict != 0u) return (dt == TENZZA_DTYPE_U32 || dt == TENZZA_DTYPE_VARCHAR) ? 32u : 0u;
    switch (dt) {
    case TENZZA_DTYPE_BOOL: return 1u;
    case TENZZA_DTYPE_I8: case TENZZA_DTYPE_U8: return 8u;
    case TENZZA_DTYPE_I16: case TENZZA_DTYPE_U16: return 16u;
    case TENZZA_DTYPE_I32: case TENZZA_DTYPE_U32: case TENZZA_DTYPE_F32: return 32u;
    case TENZZA_DTYPE_I64: case TENZZA_DTYPE_U64: case TENZZA_DTYPE_F64: return 64u;
    case TENZZA_DTYPE_I128: return 128u;
    default: return 0u;
    }
}

bool ValidateAggItem(const StageAggItemSpec &item, uint32_t idx, string &error_out) {
    if (item.val_transform != TENZZA_AGG_VAL_IDENTITY) { error_out = "AggSink: unsupported val_transform #" + to_string(idx); return false; }
    const int32_t op = item.agg_op;
    if (IsCheckedI128Item(item) && (!IsNormalizedIntSumOrAvg(NormalizeAggOp(op), item.val_dtype) || item.val_dtype != TENZZA_DTYPE_I128)) {
        error_out = "AggSink: checked I128 requires SUM/AVG on I128 #" + to_string(idx); return false;
    }
    if (op == TENZZA_AGG_OP_COUNT_STAR) return true;
    if (item.has_val == 0u || item.val_reg >= kStageMaxRegs) { error_out = "AggSink: missing val_reg #" + to_string(idx); return false; }
    switch (op) {
    case TENZZA_AGG_OP_COUNT:
        if (!IsNumericOrI128DType(item.val_dtype) && item.val_dtype != TENZZA_DTYPE_VARCHAR) { error_out = "AggSink: bad COUNT dtype"; return false; }
        return true;
    case TENZZA_AGG_OP_COUNT_DISTINCT:
        if (!IsIntLikeDType(item.val_dtype) && !IsFloatDType(item.val_dtype) && item.val_dtype != TENZZA_DTYPE_VARCHAR) { error_out = "AggSink: bad COUNT_DISTINCT dtype"; return false; }
        return true;
    case TENZZA_AGG_OP_SUM_I128: case TENZZA_AGG_OP_SUM_CHECKED_I128: case TENZZA_AGG_OP_AVG_CHECKED_I128:
        if (!IsIntLikeDType(item.val_dtype) && item.val_dtype != TENZZA_DTYPE_I128) { error_out = "AggSink: int/I128 required"; return false; }
        return true;
    case TENZZA_AGG_OP_SUM_F64: case TENZZA_AGG_OP_AVG: case TENZZA_AGG_OP_MIN: case TENZZA_AGG_OP_MAX:
        if (!IsNumericOrI128DType(item.val_dtype)) { error_out = "AggSink: bad agg dtype"; return false; }
        return true;
    default:
        error_out = "AggSink: unsupported agg_op " + to_string(op); return false;
    }
}

uint32_t SmemWordsForAgg(const StageAggItemSpec &item) noexcept {
    const int32_t op = NormalizeAggOp(item.agg_op);
    if (op == TENZZA_AGG_OP_COUNT_DISTINCT) return 0u;
    if (op == TENZZA_AGG_OP_COUNT_STAR || op == TENZZA_AGG_OP_COUNT) return 1u;
    if (IsNormalizedIntSumOrAvg(op, item.val_dtype)) return 4u;
    if (op == TENZZA_AGG_OP_SUM_F64 || op == TENZZA_AGG_OP_AVG) return 2u;
    return (item.val_dtype == TENZZA_DTYPE_I128) ? 4u : 2u;
}

struct GroupedAggAnalysis {
    bool need_f32_ord = false, need_f64_ord = false, need_mm128 = false, any_checked_i128 = false, any_distinct = false;
    uint32_t smem_wps = 0u;
    std::array<uint32_t, kStageMaxGroupedAggs> smem_offs{};
};

void AnalyzeGroupedAggs(BrickEmitContext &ctx, GroupedAggAnalysis &out) {
    const auto &sink = ctx.ir.sink;
    for (uint32_t a = 0u; a < sink.num_aggs; ++a) {
        const auto &ag = sink.aggs[a];
        const int32_t op = NormalizeAggOp(ag.agg_op);
        out.smem_offs[a] = out.smem_wps; out.smem_wps += SmemWordsForAgg(ag);
        if (IsCheckedI128Item(ag)) out.any_checked_i128 = true;
        if (ag.has_filter_mask != 0u) ctx.flags.bit_valid = true;
        if (ag.val_dtype == TENZZA_DTYPE_I128) ctx.flags.wide = true;
        if (op == TENZZA_AGG_OP_COUNT_DISTINCT) {
            out.any_distinct = true; ctx.flags.warp_match = ctx.flags.atomic_acqrel = ctx.flags.hash64 = true;
            if (ag.val_dtype == TENZZA_DTYPE_F32) { ctx.flags.order_key_f32 = true; out.need_f32_ord = true; }
            if (ag.val_dtype == TENZZA_DTYPE_F64) { ctx.flags.order_key_f64 = true; out.need_f64_ord = true; }
        } else if (IsNormalizedIntSumOrAvg(op, ag.val_dtype)) { ctx.flags.atomic_i192 = true; }
        else if (op == TENZZA_AGG_OP_SUM_F64 || op == TENZZA_AGG_OP_AVG) { ctx.flags.atomic_f64 = true; }
        else if (op == TENZZA_AGG_OP_MIN || op == TENZZA_AGG_OP_MAX) {
            if (ag.val_dtype == TENZZA_DTYPE_I128) { out.need_mm128 = true; ctx.flags.atomic_acqrel = true; }
            else {
                ctx.flags.atomic_minmax = true;
                if (ag.val_dtype == TENZZA_DTYPE_F32) { ctx.flags.order_key_f32 = true; out.need_f32_ord = true; }
                if (ag.val_dtype == TENZZA_DTYPE_F64) { ctx.flags.order_key_f64 = true; out.need_f64_ord = true; }
            }
        }
    }
}

void EmitSoaStructs(string &out) {
    out += "struct StageAggSoaSlotPtrs { Word *u64_a, *u64_b, *u64_c, *u64_d; double *f64_a; };\n"
           "struct StageAggSoaDev { StageAggSoaSlotPtrs ptrs[16]; };\n";
}

void EmitOrderHelpers(bool need_f32, bool need_f64, string &out) {
    out += "template<class T> __device__ __forceinline__ Word encodeOrder64(T v, int dt) {\n";
    if (need_f32) out += "    if (dt == 8) return Word(floatOrderKey(float(v)));\n";
    if (need_f64) out += "    if (dt == 9) return doubleOrderKey(double(v));\n";
    out += "    if (dt == 10) return (v != 0) ? 1ULL : 0ULL;\n"
           "    if (dt == 0) return Word(Byte(int8_t(v)) ^ 0x80u); if (dt == 1) return Word(uint16_t(int16_t(v)) ^ 0x8000u);\n"
           "    if (dt == 2) return Word(uint32_t(int32_t(v)) ^ 0x80000000u); if (dt == 3) return Word(Int(v)) ^ 0x8000000000000000ULL;\n"
           "    return Word(v);\n}\ntemplate<class T> __device__ __forceinline__ Word encodeMinMaxOrder64(T v, int dt) {\n";
    if (need_f32) out += "    if (dt == 8) return Word(floatMinMaxOrderKey(float(v)));\n";
    if (need_f64) out += "    if (dt == 9) return doubleMinMaxOrderKey(double(v));\n";
    out += "    return encodeOrder64(v, dt);\n}\n";
}

void EmitInsertDistinctHelper(string &out) {
    out += R"rtc(__device__ __noinline__ bool insertDistinctPair(Word* d_meta, Word* d_vals, Word dcap, uint32_t gslot, Word val_ord, uint32_t* d_fb) {
    if (!d_meta || !d_vals || !dcap || (dcap & (dcap - 1ULL))) { if (d_fb) atomicOr(d_fb, 2u); return false; }
    const Word h = combineHash64(splitMix64(Word(gslot) + 1ULL), splitMix64(val_ord)), pend = (((h >> 33u) & 0x7FFFFFFFULL) << 33u) | Word(gslot), pub = pend | (1ULL << 32u), mask = dcap - 1ULL, max_p = (dcap < 256ULL) ? dcap : 256ULL;
    Word sl = h & mask; uint32_t retries = 0u; bool done = false, inserted = false;
    #pragma unroll 1
    for (Word st = 0ULL; st < max_p && !done; ) {
        Word cur = loadAcquireU64(&d_meta[sl]);
        if (cur == ~0ULL) {
            if (atomicCasU64(&d_meta[sl], ~0ULL, pend) == ~0ULL) { d_vals[sl] = val_ord; storeReleaseU64(&d_meta[sl], pub); inserted = true; done = true; }
            else cur = loadAcquireU64(&d_meta[sl]);
        }
        if (!done) {
            if ((cur & ~(1ULL << 32u)) == pend) {
                if (cur & (1ULL << 32u)) { if (d_vals[sl] == val_ord) { done = true; } else { sl = (sl + 1ULL) & mask; ++st; retries = 0u; } }
                else if (++retries > 65536u) { if (d_fb) atomicOr(d_fb, 2u); done = true; }
            } else { sl = (sl + 1ULL) & mask; ++st; retries = 0u; }
        }
    }
    if (!done && d_fb) atomicOr(d_fb, 2u);
    return inserted;
}
)rtc";
}

void EmitAtomicMinMaxI128Helper(string &out) {
    out += R"rtc(__device__ __noinline__ void atomicMinMaxI128(Word* p_hi, Word* p_lo, Word* p_lock, Word* p_cnt, Word vlo, Int vhi, bool is_min) {
    const Word ord_hi = Word(vhi) ^ 0x8000000000000000ULL;
    if (loadAcquireU64(p_cnt) != 0ULL) { const Word cur_hi = loadAcquireU64(p_hi); if (is_min ? (ord_hi > cur_hi) : (ord_hi < cur_hi)) return; }
    bool pending = true;
#if defined(__HIP_DEVICE_COMPILE__) || defined(__HIP_PLATFORM_AMD__)
    const uint32_t lane = threadIdx.x & (uint32_t(warpSize) - 1u);
    while (unsigned long long m = __ballot(pending ? 1 : 0)) { const uint32_t winner = uint32_t(__ffsll(static_cast<long long>(m)) - 1);
#else
    const uint32_t lane = threadIdx.x & 31u;
    while (uint32_t m = __ballot_sync(__activemask(), pending ? 1 : 0)) { const uint32_t winner = uint32_t(__ffs(static_cast<int>(m)) - 1);
#endif
        if (lane == winner) {
            while (atomicCasAcquireU64(p_lock, 0ULL, 1ULL) != 0ULL) {}
            const Word cnt = *p_cnt, cur_hi = *p_hi, cur_lo = *p_lo;
            if (!cnt || (is_min ? (ord_hi < cur_hi || (ord_hi == cur_hi && vlo < cur_lo)) : (ord_hi > cur_hi || (ord_hi == cur_hi && vlo > cur_lo)))) {
                *p_hi = ord_hi; *p_lo = vlo; if (!cnt) storeReleaseU64(p_cnt, 1ULL);
            }
            storeReleaseU64(p_lock, 0ULL); pending = false;
        }
    }
}
)rtc";
}

void EmitGroupedProbesOnly(uint8_t key_words, bool need_smem, string &out) {
    if (key_words == 1u) {
        out += R"rtc(__device__ __noinline__ uint32_t probeGlobal64(Word* d_keys, uint32_t* d_rep, Word ht_cap, uint32_t extra_slots, Word key, bool is_null, uint32_t rrow, uint32_t* d_fb) {
    const uint32_t safe_r = (rrow >= 0xFFFFFFFEu) ? 0xFFFFFFFDu : rrow;
    if (is_null) { if (extra_slots < 2u) { if (d_fb) atomicOr(d_fb, 2u); return 0xFFFFFFFFu; } const uint32_t ns = uint32_t(ht_cap + 1ULL); if (*reinterpret_cast<const volatile uint32_t*>(&d_rep[ns]) == 0xFFFFFFFFu) atomicCAS(&d_rep[ns], 0xFFFFFFFFu, safe_r); return ns; }
    if (key == ~0ULL) { if (extra_slots < 1u) { if (d_fb) atomicOr(d_fb, 2u); return 0xFFFFFFFFu; } const uint32_t ss = uint32_t(ht_cap); if (*reinterpret_cast<const volatile uint32_t*>(&d_rep[ss]) == 0xFFFFFFFFu) atomicCAS(&d_rep[ss], 0xFFFFFFFFu, safe_r); return ss; }
    if (!ht_cap || (ht_cap & (ht_cap - 1ULL))) { if (d_fb) atomicOr(d_fb, 2u); return 0xFFFFFFFFu; }
    const Word mask = ht_cap - 1ULL, max_p = (ht_cap < 256ULL) ? ht_cap : 256ULL; Word sl = splitMix64(key) & mask;
    #pragma unroll 1
    for (Word st = 0ULL; st < max_p; ++st) {
        const Word cur = *reinterpret_cast<const volatile Word*>(&d_keys[sl]);
        if (cur == key) return uint32_t(sl);
        if (cur == ~0ULL) { const Word prev = atomicCasU64(&d_keys[sl], ~0ULL, key); if (prev == ~0ULL) { d_rep[sl] = safe_r; return uint32_t(sl); } if (prev == key) return uint32_t(sl); }
        sl = (sl + 1ULL) & mask;
    }
    if (d_fb) atomicOr(d_fb, 1u); return 0xFFFFFFFFu;
}
)rtc";
        if (need_smem) out += R"rtc(__device__ __forceinline__ uint32_t lookupSmem64(Word* rk, uint32_t* rr, uint32_t scap, uint32_t extra, Word key, bool is_null, uint32_t row) {
    const uint32_t safe_r = (row >= 0xFFFFFFFEu) ? 0xFFFFFFFDu : row;
    if (is_null) { if (extra < 2u) return 0xFFFFFFFFu; const uint32_t ls = scap + 1u; atomicCAS(&rr[ls], 0xFFFFFFFFu, safe_r); return ls; }
    if (key == ~0ULL) { if (extra < 1u) return 0xFFFFFFFFu; const uint32_t ls = scap; atomicCAS(&rr[ls], 0xFFFFFFFFu, safe_r); return ls; }
    const uint32_t mask = scap - 1u, max_p = (scap < 16u) ? scap : 16u; uint32_t s = uint32_t(splitMix64(key)) & mask;
    #pragma unroll 1
    for (uint32_t st = 0u; st < max_p; ++st) {
        const Word cur = atomicAddU64(&rk[s], 0ULL);
        if (cur == key) return s;
        if (cur == ~0ULL) { const Word prev = atomicCasU64(&rk[s], ~0ULL, key); if (prev == ~0ULL) { rr[s] = safe_r; return s; } if (prev == key) return s; }
        s = (s + 1u) & mask;
    }
    return 0xFFFFFFFFu;
}
)rtc";
    } else if (key_words == 2u) {
        out += R"rtc(__device__ __forceinline__ Word hashKey128(Word k0, Word k1, uint32_t nm) { const Word h = combineHash64(combineHash64(0x243F6A8885A308D3ULL ^ Word(nm), splitMix64(k0)), splitMix64(k1)); return h ? h : 1ULL; }
__device__ __noinline__ uint32_t probeGlobal128(Word* d_ent, Word* d_k0, Word* d_k1, Word ht_cap, Word k0, Word k1, uint32_t nm, uint32_t rrow, uint32_t* d_fb) {
    if (!ht_cap || (ht_cap & (ht_cap - 1ULL))) { if (d_fb) atomicOr(d_fb, 2u); return 0xFFFFFFFFu; }
    const Word h = hashKey128(k0, k1, nm), tag_nm = (((h >> 42u) & 0x3FFFFFULL) << 8u) | Word(nm & 0xFFu), des_pend = (tag_nm << 33u) | Word(rrow), mask = ht_cap - 1ULL, max_p = (ht_cap < 256ULL) ? ht_cap : 256ULL;
    Word sl = h & mask; uint32_t matched = 0xFFFFFFFFu, retries = 0u; bool done = false;
    #pragma unroll 1
    for (Word st = 0ULL; st < max_p && !done; ) {
        Word cur = loadAcquireU64(&d_ent[sl]);
        if (cur == ~0ULL) {
            if (atomicCasU64(&d_ent[sl], ~0ULL, des_pend) == ~0ULL) { d_k0[sl] = k0; d_k1[sl] = k1; storeReleaseU64(&d_ent[sl], des_pend | (1ULL << 32u)); matched = uint32_t(sl); done = true; }
            else cur = loadAcquireU64(&d_ent[sl]);
        }
        if (!done) {
            if ((cur >> 33u) == tag_nm) {
                if (cur & (1ULL << 32u)) { if (d_k0[sl] == k0 && d_k1[sl] == k1) { matched = uint32_t(sl); done = true; } else { sl = (sl + 1ULL) & mask; ++st; retries = 0u; } }
                else if (++retries > 65536u) { if (d_fb) atomicOr(d_fb, 2u); return 0xFFFFFFFFu; }
            } else { sl = (sl + 1ULL) & mask; ++st; retries = 0u; }
        }
    }
    if (!done && d_fb) atomicOr(d_fb, 1u); return matched;
}
)rtc";
        if (need_smem) out += R"rtc(__device__ __forceinline__ uint32_t lookupSmem128(Word* re, Word* rk0, Word* rk1, uint32_t scap, Word k0, Word k1, uint32_t nm, uint32_t row) {
    const Word h = hashKey128(k0, k1, nm), tag_nm = (((h >> 42u) & 0x3FFFFFULL) << 8u) | Word(nm & 0xFFu), des_pend = (tag_nm << 33u) | Word(row);
    const uint32_t mask = scap - 1u, max_p = (scap < 16u) ? scap : 16u; uint32_t s = uint32_t(h) & mask;
    #pragma unroll 1
    for (uint32_t st = 0u; st < max_p; ++st) {
        Word cur = loadAcquireCtaU64(&re[s]); bool claimed = false;
        if (cur == ~0ULL) { const Word prev = atomicCasU64(&re[s], ~0ULL, des_pend); if (prev == ~0ULL) { storeRelaxedCtaU64(&rk0[s], k0); storeRelaxedCtaU64(&rk1[s], k1); storeReleaseCtaU64(&re[s], des_pend | (1ULL << 32u)); claimed = true; } else cur = loadAcquireCtaU64(&re[s]); }
        if (claimed) return s;
        if ((cur >> 33u) == tag_nm) { if (!(cur & (1ULL << 32u))) cur = loadAcquireCtaU64(&re[s]); if (cur & (1ULL << 32u)) { if (loadRelaxedCtaU64(&rk0[s]) == k0 && loadRelaxedCtaU64(&rk1[s]) == k1) return s; } else return 0xFFFFFFFFu; }
        s = (s + 1u) & mask;
    }
    return 0xFFFFFFFFu;
}
)rtc";
    } else {
        out += R"rtc(__device__ __forceinline__ Word hashKey192(Word k0, Word k1, Word k2) { const Word h = combineHash64(combineHash64(splitMix64(k0), splitMix64(k1)), splitMix64(k2)); return h ? h : 1ULL; }
__device__ __noinline__ uint32_t probeGlobal192(Word* d_k0, Word* d_k1, Word* d_k2, uint32_t* d_rep, Word ht_cap, Word k0, Word k1, Word k2, uint32_t rrow, uint32_t* d_fb) {
    if (!ht_cap || (ht_cap & (ht_cap - 1ULL))) { if (d_fb) atomicOr(d_fb, 2u); return 0xFFFFFFFFu; }
    const uint32_t safe_r = (rrow >= 0xFFFFFFFEu) ? 0xFFFFFFFDu : rrow;
    const Word h = hashKey192(k0, k1, k2), mask = ht_cap - 1ULL, max_p = (ht_cap < 256ULL) ? ht_cap : 256ULL;
    Word sl = h & mask; uint32_t matched = 0xFFFFFFFFu, retries = 0u; bool done = false;
    #pragma unroll 1
    for (Word st = 0ULL; st < max_p && !done; ) {
        uint32_t cur = loadAcquireU32(&d_rep[sl]);
        if (cur == 0xFFFFFFFFu) {
            if (atomicCAS(&d_rep[sl], 0xFFFFFFFFu, 0xFFFFFFFEu) == 0xFFFFFFFFu) { d_k0[sl] = k0; d_k1[sl] = k1; d_k2[sl] = k2; storeReleaseU32(&d_rep[sl], safe_r); matched = uint32_t(sl); done = true; }
            else cur = loadAcquireU32(&d_rep[sl]);
        }
        if (!done) {
            if (cur < 0xFFFFFFFEu) { if (d_k0[sl] == k0 && d_k1[sl] == k1 && d_k2[sl] == k2) { matched = uint32_t(sl); done = true; } else { sl = (sl + 1ULL) & mask; ++st; retries = 0u; } }
            else if (++retries > 65536u) { if (d_fb) atomicOr(d_fb, 2u); return 0xFFFFFFFFu; }
        }
    }
    if (!done && d_fb) atomicOr(d_fb, 1u); return matched;
}
)rtc";
        if (need_smem) out += R"rtc(__device__ __forceinline__ uint32_t lookupSmem192(uint32_t* rr, Word* rk0, Word* rk1, Word* rk2, uint32_t scap, Word k0, Word k1, Word k2, uint32_t row) {
    const uint32_t safe_r = (row >= 0xFFFFFFFEu) ? 0xFFFFFFFDu : row, mask = scap - 1u, max_p = (scap < 16u) ? scap : 16u; uint32_t s = uint32_t(hashKey192(k0, k1, k2)) & mask;
    #pragma unroll 1
    for (uint32_t st = 0u; st < max_p; ++st) {
        uint32_t cur = loadAcquireCtaU32(&rr[s]); bool claimed = false;
        if (cur == 0xFFFFFFFFu) { const uint32_t prev = atomicCAS(&rr[s], 0xFFFFFFFFu, 0xFFFFFFFEu); if (prev == 0xFFFFFFFFu) { storeRelaxedCtaU64(&rk0[s], k0); storeRelaxedCtaU64(&rk1[s], k1); storeRelaxedCtaU64(&rk2[s], k2); storeReleaseCtaU32(&rr[s], safe_r); claimed = true; } else cur = loadAcquireCtaU32(&rr[s]); }
        if (claimed) return s;
        if (cur == 0xFFFFFFFEu) cur = loadAcquireCtaU32(&rr[s]);
        if (cur < 0xFFFFFFFEu) { if (loadRelaxedCtaU64(&rk0[s]) == k0 && loadRelaxedCtaU64(&rk1[s]) == k1 && loadRelaxedCtaU64(&rk2[s]) == k2) return s; } else return 0xFFFFFFFFu;
        s = (s + 1u) & mask;
    }
    return 0xFFFFFFFFu;
}
)rtc";
    }
}

void EmitGroupedStructsAndProbes(uint8_t key_words, bool need_smem, string &out) {
    EmitSoaStructs(out);
    EmitGroupedProbesOnly(key_words, need_smem, out);
}

void EmitReduceA0Helpers(bool need_cnt, bool need_i128, bool need_f64, bool need_mm, bool need_mm128, string &helpers) {
    auto add_red = [&](const char *sig, const char *init, const char *body) {
        helpers += string("__device__ __noinline__ void ") + sig + " { const uint32_t tid = threadIdx.x; sp[tid] = " + init + "; __syncthreads();\n    #pragma unroll 1\n"
                   "    for (uint32_t s = 128u; s > 0u; s >>= 1u) { if (tid < s) { StageA0Partial& d = sp[tid]; const StageA0Partial& o = sp[tid + s]; " + body + " } __syncthreads(); }\n"
                   "    if (tid == 0u) *out = sp[0]; __syncthreads(); }\n";
    };
    if (need_cnt) add_red("reduceA0Count(StageA0Partial* sp, Word v, StageA0Partial* out)", "{v, 0ULL, 0ULL, 0ULL}", "d.u0 += o.u0;");
    if (need_i128) add_red("reduceA0I128(StageA0Partial* sp, Word u0, Word u1, Word u2, Word u3, StageA0Partial* out)", "{u0, u1, u2, u3}", "if (o.u3) { const Word nl = d.u0 + o.u0, c0 = (nl < d.u0) ? 1ULL : 0ULL, nh0 = d.u1 + o.u1, c1a = (nh0 < d.u1) ? 1ULL : 0ULL, nh = nh0 + c0, c1b = (nh < nh0) ? 1ULL : 0ULL; d.u0 = nl; d.u1 = nh; d.u2 += o.u2 + c1a + c1b; d.u3 += o.u3; }");
    if (need_f64) add_red("reduceA0F64(StageA0Partial* sp, Word u0, Word u3, StageA0Partial* out)", "{u0, 0ULL, 0ULL, u3}", "if (o.u3) { d.u0 = d.u3 ? doubleBits(asDouble(d.u0) + asDouble(o.u0)) : o.u0; d.u3 += o.u3; }");
    if (need_mm) add_red("reduceA0MinMax(StageA0Partial* sp, Word u0, Word u3, bool is_min, StageA0Partial* out)", "{u0, 0ULL, 0ULL, u3}", "if (o.u3) { if (!d.u3 || (is_min ? (o.u0 < d.u0) : (o.u0 > d.u0))) d.u0 = o.u0; d.u3 += o.u3; }");
    if (need_mm128) add_red("reduceA0MinMaxI128(StageA0Partial* sp, Word lo, Word hi, Word u3, bool is_min, StageA0Partial* out)", "{lo, hi, 0ULL, u3}", "if (o.u3) { if (!d.u3 || (is_min ? (Int(o.u1) < Int(d.u1) || (o.u1 == d.u1 && o.u0 < d.u0)) : (Int(o.u1) > Int(d.u1) || (o.u1 == d.u1 && o.u0 > d.u0)))) { d.u0 = o.u0; d.u1 = o.u1; } d.u3 += o.u3; }");
}

void EmitPlaceBitsInWords(const string &fv, uint32_t off, uint32_t bits, const string &ind, string &out) {
    const uint32_t wi = off / 64u, bo = off % 64u;
    if (bo + bits <= 64u) out += ind + "k" + to_string(wi) + "_enc |= " + (bo == 0u ? fv : ("(" + fv + " << " + to_string(bo) + "u)")) + ";\n";
    else out += ind + "{ const Word _fv = " + fv + "; k" + to_string(wi) + "_enc |= (_fv << " + to_string(bo) + "u); k" + to_string(wi + 1u) + "_enc |= (_fv >> " + to_string(64u - bo) + "u); }\n";
}

void EmitKeyPackCode(const StageSinkSpec &sink, const StageKeyPackPlan &plan, const string &ind, string &out) {
    auto key_ok = [&](uint32_t k) -> string {
        const string rn = "r" + to_string(sink.key_regs[k]);
        return (plan.fields[k].is_dict_code != 0u) ? ("(" + rn + ".valid && (uint32_t(" + rn + ".value) != 0xFFFFFFFFu))") : (rn + ".valid");
    };
    auto field_raw = [&](uint32_t k) -> string {
        const auto &f = plan.fields[k]; const string rv = "r" + to_string(sink.key_regs[k]) + ".value";
        string raw = (f.is_dict_code != 0u) ? ("Word(uint32_t(" + rv + "))")
            : (f.has_bias != 0u ? ("(" + string(IsSignedIntDType(f.dtype) ? "Word(Int(" : "Word(") + rv + (IsSignedIntDType(f.dtype) ? "))" : ")") + " - " + to_string(f.bias_u64) + "ULL)")
                                : ("encodeOrder64(" + rv + ", " + to_string(f.dtype) + ")"));
        return (f.val_bits < 64u) ? ("(" + raw + " & " + to_string((1ULL << f.val_bits) - 1ULL) + "ULL)") : raw;
    };
    if (plan.key_words == 1u) {
        if (plan.single_direct != 0u) { out += ind + "const bool key_null = !" + key_ok(0u) + "; const Word key64 = key_null ? 0ULL : " + field_raw(0u) + ";\n"; return; }
        out += ind + "const bool key_null = false; Word k0_enc = 0ULL;\n";
        for (uint32_t k = 0u; k < plan.num_keys; ++k) {
            const auto &f = plan.fields[k];
            const string sh = (f.bit_offset == 0u) ? field_raw(k) : ("(" + field_raw(k) + " << " + to_string(f.bit_offset) + "u)");
            out += ind + (f.has_null_bit ? ("if (" + key_ok(k) + ") k0_enc |= " + sh + " | (1ULL << " + to_string(f.null_bit_pos) + "u);\n") : ("k0_enc |= " + sh + ";\n"));
        }
        out += ind + "const Word key64 = k0_enc;\n"; return;
    }
    if (plan.key_words == 2u) {
        out += ind + "uint32_t nmask = 0u; Word k0_enc = 0ULL, k1_enc = 0ULL;\n";
        const string r0 = "r" + to_string(sink.key_regs[0]);
        if (plan.num_keys == 1u && plan.fields[0].is_short_str128 != 0u) { out += ind + "if (" + r0 + ".valid) { k0_enc = " + r0 + ".value.k0; k1_enc = " + r0 + ".value.k1; } else nmask = 1u;\n"; return; }
        if (plan.num_keys == 1u && plan.fields[0].dtype == TENZZA_DTYPE_I128) { out += ind + "if (" + r0 + ".valid) { const Bits _kb = Bits(" + r0 + ".value); k0_enc = Word(_kb); k1_enc = Word(_kb >> 64u); } else nmask = 1u;\n"; return; }
        for (uint32_t k = 0u; k < plan.num_keys; ++k) { out += ind + "if (" + key_ok(k) + ") {\n"; EmitPlaceBitsInWords(field_raw(k), plan.fields[k].bit_offset, plan.fields[k].val_bits, ind + "    ", out); out += ind + "} else nmask |= " + to_string(1u << k) + "u;\n"; }
        return;
    }
    out += ind + "Word k0_enc = 0ULL, k1_enc = 0ULL, k2_enc = 0ULL;\n";
    for (uint32_t k = 0u; k < plan.num_keys; ++k) {
        const auto &f = plan.fields[k];
        if (f.has_null_bit != 0u) { out += ind + "if (" + key_ok(k) + ") {\n"; EmitPlaceBitsInWords(field_raw(k), f.bit_offset, f.val_bits, ind + "    ", out); out += ind + "    k" + to_string(f.null_bit_pos / 64u) + "_enc |= (1ULL << " + to_string(f.null_bit_pos % 64u) + "u);\n" + ind + "}\n"; }
        else { out += ind + "if (!" + key_ok(k) + ") { local_fb = true; local_aborted = true; active = false; break; }\n"; EmitPlaceBitsInWords(field_raw(k), f.bit_offset, f.val_bits, ind, out); }
    }
}

string SumCntUpdExpr(const string &cp, bool exact_cnt, bool to_smem, const string &cnt_val = "1ULL") {
    if (exact_cnt) return "atomicAddU64(" + cp + ", " + cnt_val + ");";
    if (to_smem) return "atomicOrU64(" + cp + ", 1ULL);";
    return "if (*reinterpret_cast<const volatile Word*>(" + cp + ") == 0ULL) atomicAddU64(" + cp + ", 1ULL);";
}

void EmitSoaAggUpdateOne(const StageAggItemSpec &item, uint32_t a, bool to_smem, uint32_t smem_word_off,
                         const string &tot_expr, const string &slot_expr, const string &val_expr,
                         const string &ind, string &out, const string &soa_prefix = "d_soa->ptrs[") {
    const int32_t op = NormalizeAggOp(item.agg_op);
    if (op == TENZZA_AGG_OP_COUNT_DISTINCT) { out += ind + "cd" + to_string(a) + "_ok = true; cd" + to_string(a) + "_val = encodeOrder64(" + val_expr + ", " + to_string(item.val_dtype) + ");\n"; return; }
    const string ptr = soa_prefix + to_string(a) + "u]";
    auto aw = [&](uint32_t wi, const char *gf) -> string {
        return to_smem ? ("&s_pool[" + to_string(smem_word_off + wi) + "u * " + tot_expr + " + " + slot_expr + "]")
                       : ("&" + ptr + "." + gf + "[" + slot_expr + "]");
    };
    if (op == TENZZA_AGG_OP_COUNT_STAR || op == TENZZA_AGG_OP_COUNT) { out += ind + "atomicAddU64(" + aw(0u, "u64_a") + ", 1ULL);\n"; return; }
    if (IsNormalizedIntSumOrAvg(op, item.val_dtype)) {
        const string cu = SumCntUpdExpr(aw(3u, "u64_d"), op == TENZZA_AGG_OP_AVG, to_smem);
        if (item.val_dtype == TENZZA_DTYPE_I128)
            out += ind + "{ const Bits _vb = Bits(" + val_expr + "); const Int _hi = Int(Word(_vb >> 64u)); atomicAddI192(" + aw(0u, "u64_a") + ", " + aw(1u, "u64_b") + ", " + aw(2u, "u64_c") + ", Word(_vb), _hi, (_hi < 0) ? ~0ULL : 0ULL); " + cu + " }\n";
        else if (IsUnsignedIntDType(item.val_dtype) || item.val_dtype == TENZZA_DTYPE_BOOL)
            out += ind + "{ atomicAddU64ToI192(" + aw(0u, "u64_a") + ", " + aw(1u, "u64_b") + ", " + aw(2u, "u64_c") + ", Word(" + val_expr + ")); " + cu + " }\n";
        else
            out += ind + "{ atomicAddNarrow64ToI192(" + aw(0u, "u64_a") + ", " + aw(1u, "u64_b") + ", " + aw(2u, "u64_c") + ", Int(" + val_expr + ")); " + cu + " }\n";
        return;
    }
    if (op == TENZZA_AGG_OP_SUM_F64 || op == TENZZA_AGG_OP_AVG) {
        const string dv = (item.val_dtype == TENZZA_DTYPE_I128) ? ("wideToDouble(" + val_expr + ")") : ("static_cast<double>(" + val_expr + ")");
        const string fp = to_smem ? ("reinterpret_cast<double*>(&s_pool[" + to_string(smem_word_off) + "u * " + tot_expr + " + " + slot_expr + "])") : ("&" + ptr + ".f64_a[" + slot_expr + "]");
        out += ind + "atomicAddF64(" + fp + ", " + dv + "); " + SumCntUpdExpr(aw(1u, "u64_b"), op == TENZZA_AGG_OP_AVG, to_smem) + "\n"; return;
    }
    const bool is_min = (op == TENZZA_AGG_OP_MIN);
    if (item.val_dtype == TENZZA_DTYPE_I128)
        out += ind + "{ const Bits _vb = Bits(" + val_expr + "); atomicMinMaxI128(" + aw(0u, "u64_a") + ", " + aw(1u, "u64_b") + ", " + aw(2u, "u64_c") + ", " + aw(3u, "u64_d") + ", Word(_vb), Int(Word(_vb >> 64u)), " + string(is_min ? "true" : "false") + "); }\n";
    else if (to_smem)
        out += ind + "{ " + string(is_min ? "atomicMin" : "atomicMax") + "(reinterpret_cast<unsigned long long*>(" + aw(0u, "u64_a") + "), (unsigned long long)encodeMinMaxOrder64(" + val_expr + ", " + to_string(item.val_dtype) + ")); atomicOrU64(" + aw(1u, "u64_b") + ", 1ULL); }\n";
    else
        out += ind + "{ " + string(is_min ? "atomicMinU64(" : "atomicMaxU64(") + aw(0u, "u64_a") + ", encodeMinMaxOrder64(" + val_expr + ", " + to_string(item.val_dtype) + ")); " + SumCntUpdExpr(aw(1u, "u64_b"), false, false) + " }\n";
}

// Unified thread-local register accumulator shared by UngroupedReduceSink, MultiSink, and Coalescer.
void EmitRegAggDecls(const StageSinkSpec &sink, bool is_coal, string &out, const string &pfx = "") {
    for (uint32_t a = 0u; a < sink.num_aggs; ++a) {
        const auto &ag = sink.aggs[a]; const int32_t op = NormalizeAggOp(ag.agg_op); const string id = to_string(a);
        if (is_coal && op == TENZZA_AGG_OP_COUNT_DISTINCT) continue;
        const string c = is_coal ? ("coal_c" + id) : (pfx + "a" + id + "_cnt");
        const string p = is_coal ? ("coal_") : (pfx + "a" + id + "_"), s = is_coal ? id : string();
        out += "    Word " + c + " = 0ULL;\n";
        if (IsNormalizedIntSumOrAvg(op, ag.val_dtype)) {
            if (IsNarrowIntDType(ag.val_dtype))
                out += string("    ") + ((IsUnsignedIntDType(ag.val_dtype) || ag.val_dtype == TENZZA_DTYPE_BOOL) ? "Word " : "Int ") + p + "s" + s + " = 0;\n";
            else if (ag.val_dtype == TENZZA_DTYPE_I128)
                out += "    Word " + p + "lo" + s + " = 0ULL, " + p + "hi" + s + " = 0ULL, " + p + "ext" + s + " = 0ULL;\n";
            else out += "    Word " + p + "lo" + s + " = 0ULL, " + p + "hi" + s + " = 0ULL;\n";
        } else if (op == TENZZA_AGG_OP_SUM_F64 || op == TENZZA_AGG_OP_AVG) out += "    double " + p + "d" + s + " = 0.0;\n";
        else if (op == TENZZA_AGG_OP_MIN || op == TENZZA_AGG_OP_MAX) {
            out += (ag.val_dtype == TENZZA_DTYPE_I128) ? ("    Word " + p + "lo" + s + " = 0ULL, " + p + "hi" + s + " = 0ULL;\n")
                                                       : ("    Word " + p + (is_coal ? "m" : "mm") + s + " = " + string(op == TENZZA_AGG_OP_MIN ? "~0ULL" : "0ULL") + ";\n");
        }
    }
}

void EmitRegAggAccumOne(const StageAggItemSpec &ag, uint32_t a, bool is_coal, bool check_i128,
                        const string &ve, const string &ind, string &out, const string &pfx = "") {
    const int32_t op = NormalizeAggOp(ag.agg_op); const string id = to_string(a);
    const string c = is_coal ? ("coal_c" + id) : (pfx + "a" + id + "_cnt");
    const string p = is_coal ? ("coal_") : (pfx + "a" + id + "_"), s = is_coal ? id : string();
    if (op == TENZZA_AGG_OP_COUNT_STAR || op == TENZZA_AGG_OP_COUNT) { out += ind + "++" + c + ";\n"; return; }
    if (op == TENZZA_AGG_OP_COUNT_DISTINCT) { out += ind + "cd" + id + "_ok = true; cd" + id + "_val = encodeOrder64(" + ve + ", " + to_string(ag.val_dtype) + ");\n"; return; }
    if (IsNormalizedIntSumOrAvg(op, ag.val_dtype)) {
        const bool is_u = IsUnsignedIntDType(ag.val_dtype) || ag.val_dtype == TENZZA_DTYPE_BOOL;
        if (IsNarrowIntDType(ag.val_dtype)) {
            out += ind + p + "s" + s + " += static_cast<" + string(is_u ? "Word" : "Int") + ">(" + ve + "); ++" + c + ";\n";
        } else if (ag.val_dtype == TENZZA_DTYPE_I128) {
            const string lo = p + "lo" + s, hi = p + "hi" + s, ex = p + "ext" + s;
            out += ind + "{ const Bits _vb = Bits(" + ve + "); const Word _vlo = Word(_vb), _vhi = Word(_vb >> 64u), _vext = (Int(_vhi) < 0) ? ~0ULL : 0ULL;\n";
            if (check_i128 && IsCheckedI128Item(ag)) out += ind + "  if ((Int(_vhi) < 0 ? ~_vhi : _vhi) >= safe_i128_hi) { local_fb = true; local_aborted = true; active = false; break; }\n";
            out += ind + "  const Word _nl = " + lo + " + _vlo, _c0 = (_nl < " + lo + ") ? 1ULL : 0ULL, _nh0 = " + hi + " + _vhi, _c1a = (_nh0 < " + hi + ") ? 1ULL : 0ULL, _nh = _nh0 + _c0, _c1b = (_nh < _nh0) ? 1ULL : 0ULL;\n" +
                   ind + "  " + lo + " = _nl; " + hi + " = _nh; " + ex + " += _vext + _c1a + _c1b; ++" + c + "; }\n";
        } else {
            const string lo = p + "lo" + s, hi = p + "hi" + s;
            out += ind + "{ const Word _vlo = " + (is_u ? ("Word(" + ve + ")") : ("Word(Int(" + ve + "))")) + ", _nl = " + lo + " + _vlo; " +
                   hi + " += " + string(is_u ? "" : "((Int(_vlo) < 0) ? ~0ULL : 0ULL) + ") + "((_nl < " + lo + ") ? 1ULL : 0ULL); " + lo + " = _nl; ++" + c + "; }\n";
        }
    } else if (op == TENZZA_AGG_OP_SUM_F64 || op == TENZZA_AGG_OP_AVG) {
        const string dv = (ag.val_dtype == TENZZA_DTYPE_I128) ? ("wideToDouble(" + ve + ")") : ("static_cast<double>(" + ve + ")");
        const string d = p + "d" + s;
        out += ind + "{ const double _dv = " + dv + "; " + d + " = (" + c + " == 0ULL) ? _dv : (" + d + " + _dv); ++" + c + "; }\n";
    } else if (ag.val_dtype == TENZZA_DTYPE_I128) {
        const bool is_min = (op == TENZZA_AGG_OP_MIN); const string lo = p + "lo" + s, hi = p + "hi" + s;
        out += ind + "{ const Bits _vb = Bits(" + ve + "); const Word _lo = Word(_vb), _hi = Word(_vb >> 64u); if (" + c + " == 0ULL || (" + string(is_min ? "Int(_hi) < Int(" : "Int(_hi) > Int(") + hi + ") || (_hi == " + hi + " && _lo " + string(is_min ? "<" : ">") + " " + lo + "))) { " + lo + " = _lo; " + hi + " = _hi; } ++" + c + "; }\n";
    } else {
        const string m = p + (is_coal ? "m" : "mm") + s;
        out += ind + "{ const Word _ok = encodeMinMaxOrder64(" + ve + ", " + to_string(ag.val_dtype) + "); if (" + c + " == 0ULL || (_ok " + string(op == TENZZA_AGG_OP_MIN ? "<" : ">") + " " + m + ")) " + m + " = _ok; ++" + c + "; }\n";
    }
}

void EmitCoalescerFlushAggs(const StageSinkSpec &sink, const GroupedAggAnalysis &ga, bool to_smem,
                            const string &slot_expr, const string &tot_expr, const string &ind, string &out) {
    for (uint32_t a = 0u; a < sink.num_aggs; ++a) {
        const auto &ag = sink.aggs[a]; const int32_t op = NormalizeAggOp(ag.agg_op);
        if (op == TENZZA_AGG_OP_COUNT_DISTINCT) continue;
        const string id = to_string(a), ptr = "d_soa->ptrs[" + id + "u]";
        auto aw = [&](uint32_t wi, const char *gf) -> string {
            return to_smem ? ("&s_pool[" + to_string(ga.smem_offs[a] + wi) + "u * " + tot_expr + " + " + slot_expr + "]")
                           : ("&" + ptr + "." + gf + "[" + slot_expr + "]");
        };
        out += ind + "if (coal_c" + id + " != 0ULL) { ";
        if (op == TENZZA_AGG_OP_COUNT_STAR || op == TENZZA_AGG_OP_COUNT) out += "atomicAddU64(" + aw(0u, "u64_a") + ", coal_c" + id + "); ";
        else if (IsNormalizedIntSumOrAvg(op, ag.val_dtype)) {
            if (IsNarrowIntDType(ag.val_dtype)) {
                const bool is_u = IsUnsignedIntDType(ag.val_dtype) || ag.val_dtype == TENZZA_DTYPE_BOOL;
                out += string(is_u ? "atomicAddU64ToI192(" : "atomicAddNarrow64ToI192(") + aw(0u, "u64_a") + ", " + aw(1u, "u64_b") + ", " + aw(2u, "u64_c") + ", coal_s" + id + "); " +
                       SumCntUpdExpr(aw(3u, "u64_d"), op == TENZZA_AGG_OP_AVG, to_smem, "coal_c" + id) + " coal_s" + id + " = 0; ";
            } else if (ag.val_dtype == TENZZA_DTYPE_I128) {
                out += "if (coal_hi" + id + " == ((Int(coal_lo" + id + ") < 0) ? ~0ULL : 0ULL) && coal_ext" + id + " == coal_hi" + id + ") atomicAddNarrow64ToI192(" + aw(0u, "u64_a") + ", " + aw(1u, "u64_b") + ", " + aw(2u, "u64_c") + ", Int(coal_lo" + id + ")); "
                       "else atomicAddI192(" + aw(0u, "u64_a") + ", " + aw(1u, "u64_b") + ", " + aw(2u, "u64_c") + ", coal_lo" + id + ", Int(coal_hi" + id + "), coal_ext" + id + "); " +
                       SumCntUpdExpr(aw(3u, "u64_d"), op == TENZZA_AGG_OP_AVG, to_smem, "coal_c" + id) + " coal_lo" + id + " = coal_hi" + id + " = coal_ext" + id + " = 0ULL; ";
            } else {
                out += "atomicAddI192(" + aw(0u, "u64_a") + ", " + aw(1u, "u64_b") + ", " + aw(2u, "u64_c") + ", coal_lo" + id + ", Int(coal_hi" + id + "), (Int(coal_hi" + id + ") < 0) ? ~0ULL : 0ULL); " +
                       SumCntUpdExpr(aw(3u, "u64_d"), op == TENZZA_AGG_OP_AVG, to_smem, "coal_c" + id) + " coal_lo" + id + " = coal_hi" + id + " = 0ULL; ";
            }
        } else if (op == TENZZA_AGG_OP_SUM_F64 || op == TENZZA_AGG_OP_AVG) {
            const string fp = to_smem ? ("reinterpret_cast<double*>(&s_pool[" + to_string(ga.smem_offs[a]) + "u * " + tot_expr + " + " + slot_expr + "])") : ("&" + ptr + ".f64_a[" + slot_expr + "]");
            out += "atomicAddF64(" + fp + ", coal_d" + id + "); " + SumCntUpdExpr(aw(1u, "u64_b"), op == TENZZA_AGG_OP_AVG, to_smem, "coal_c" + id) + " coal_d" + id + " = 0.0; ";
        } else {
            const bool is_min = (op == TENZZA_AGG_OP_MIN);
            out += to_smem ? (string(is_min ? "atomicMin" : "atomicMax") + "(reinterpret_cast<unsigned long long*>(" + aw(0u, "u64_a") + "), (unsigned long long)coal_m" + id + "); atomicOrU64(" + aw(1u, "u64_b") + ", 1ULL); ")
                           : (string(is_min ? "atomicMinU64(" : "atomicMaxU64(") + aw(0u, "u64_a") + ", coal_m" + id + "); " + SumCntUpdExpr(aw(1u, "u64_b"), false, false) + " ");
            out += "coal_m" + id + " = " + string(is_min ? "~0ULL" : "0ULL") + "; ";
        }
        out += "coal_c" + id + " = 0ULL; }\n";
    }
}

void EmitSmemStopBarrier(const BrickEmitContext &ctx, string &out) {
    const string bar = ctx.dialect.BlockBarrier();
    out += "        " + bar + "\n        if (local_ovf || local_fb || local_aborted) " + ctx.dialect.AtomicOrU32("&s_stop", "1u") + ";\n"
           "        if (tid == 0u) { uint32_t st = (d_abort_flag && *reinterpret_cast<const volatile uint32_t*>(d_abort_flag)) ? 1u : 0u; if (d_flags) st |= *reinterpret_cast<const volatile uint32_t*>(&d_flags[0]) | *reinterpret_cast<const volatile uint32_t*>(&d_flags[1]); if (st) " + ctx.dialect.AtomicOrU32("&s_stop", "1u") + "; }\n        " + bar + "\n";
}

void EmitSmemAggFlushOne(const StageSinkSpec &sink, const GroupedAggAnalysis &ga, bool cross_rep, string &out) {
    for (uint32_t a = 0u; a < sink.num_aggs; ++a) {
        const auto &ag = sink.aggs[a]; const int32_t op = NormalizeAggOp(ag.agg_op);
        const string ptr = "d_soa->ptrs[" + to_string(a) + "u]"; const uint32_t off = ga.smem_offs[a];
        auto sp = [&](uint32_t w) { return "s_pool[" + to_string(off + w) + "u * tot + " + string(cross_rep ? "rp * stride + s]" : "idx]"); };
        if (op == TENZZA_AGG_OP_COUNT_STAR || op == TENZZA_AGG_OP_COUNT) {
            out += cross_rep ? ("                { Word _c = 0ULL; for (uint32_t rp = 0u; rp < smem_replicas; ++rp) _c += " + sp(0u) + "; if (_c) atomicAddU64(&" + ptr + ".u64_a[gslot], _c); }\n")
                             : ("                { const Word _c = " + sp(0u) + "; if (_c) atomicAddU64(&" + ptr + ".u64_a[gslot], _c); }\n");
        } else if (IsNormalizedIntSumOrAvg(op, ag.val_dtype)) {
            if (cross_rep) {
                out += "                { Word _lo = 0ULL, _hi = 0ULL, _ex = 0ULL, _c = 0ULL; for (uint32_t rp = 0u; rp < smem_replicas; ++rp) { const Word _rc = " + sp(3u) + "; if (_rc) { const Word _nl = _lo + " + sp(0u) + ", _c0 = (_nl < _lo) ? 1ULL : 0ULL, _nh0 = _hi + " + sp(1u) + ", _c1a = (_nh0 < _hi) ? 1ULL : 0ULL, _nh = _nh0 + _c0, _c1b = (_nh < _nh0) ? 1ULL : 0ULL; _lo = _nl; _hi = _nh; _ex += " + sp(2u) + " + _c1a + _c1b; _c += _rc; } } if (_c) { if (_hi == ((Int(_lo) < 0) ? ~0ULL : 0ULL) && _ex == _hi) atomicAddNarrow64ToI192(&" + ptr + ".u64_a[gslot], &" + ptr + ".u64_b[gslot], &" + ptr + ".u64_c[gslot], Int(_lo)); else atomicAddI192(&" + ptr + ".u64_a[gslot], &" + ptr + ".u64_b[gslot], &" + ptr + ".u64_c[gslot], _lo, Int(_hi), _ex); " + SumCntUpdExpr("&" + ptr + ".u64_d[gslot]", op == TENZZA_AGG_OP_AVG, false, "_c") + " } }\n";
            } else {
                out += "                { const Word _c = " + sp(3u) + "; if (_c) { atomicAddI192(&" + ptr + ".u64_a[gslot], &" + ptr + ".u64_b[gslot], &" + ptr + ".u64_c[gslot], " + sp(0u) + ", Int(" + sp(1u) + "), " + sp(2u) + "); " + SumCntUpdExpr("&" + ptr + ".u64_d[gslot]", op == TENZZA_AGG_OP_AVG, false, "_c") + " } }\n";
            }
        } else if (op == TENZZA_AGG_OP_SUM_F64 || op == TENZZA_AGG_OP_AVG) {
            out += cross_rep ? ("                { double _d = 0.0; Word _c = 0ULL; for (uint32_t rp = 0u; rp < smem_replicas; ++rp) { const Word _rc = " + sp(1u) + "; if (_rc) { const double _rd = *reinterpret_cast<const double*>(&" + sp(0u) + "); _d = (_c == 0ULL) ? _rd : (_d + _rd); _c += _rc; } } if (_c) { atomicAddF64(&" + ptr + ".f64_a[gslot], _d); " + SumCntUpdExpr("&" + ptr + ".u64_b[gslot]", op == TENZZA_AGG_OP_AVG, false, "_c") + " } }\n")
                             : ("                { const Word _c = " + sp(1u) + "; if (_c) { atomicAddF64(&" + ptr + ".f64_a[gslot], *reinterpret_cast<const double*>(&" + sp(0u) + ")); " + SumCntUpdExpr("&" + ptr + ".u64_b[gslot]", op == TENZZA_AGG_OP_AVG, false, "_c") + " } }\n");
        } else if (ag.val_dtype == TENZZA_DTYPE_I128) {
            out += "                { if (" + sp(3u) + ") atomicMinMaxI128(&" + ptr + ".u64_a[gslot], &" + ptr + ".u64_b[gslot], &" + ptr + ".u64_c[gslot], &" + ptr + ".u64_d[gslot], " + sp(1u) + ", Int(" + sp(0u) + " ^ 0x8000000000000000ULL), " + string(op == TENZZA_AGG_OP_MIN ? "true" : "false") + "); }\n";
        } else {
            const bool is_min = (op == TENZZA_AGG_OP_MIN);
            out += cross_rep ? ("                { Word _m = " + string(is_min ? "~0ULL" : "0ULL") + ", _c = 0ULL; for (uint32_t rp = 0u; rp < smem_replicas; ++rp) { if (" + sp(1u) + ") { const Word _rm = " + sp(0u) + "; if (!_c || (_rm " + string(is_min ? "<" : ">") + " _m)) _m = _rm; _c = 1ULL; } } if (_c) { " + string(is_min ? "atomicMinU64(&" : "atomicMaxU64(&") + ptr + ".u64_a[gslot], _m); " + SumCntUpdExpr("&" + ptr + ".u64_b[gslot]", false, false) + " } }\n")
                             : ("                { if (" + sp(1u) + ") { " + string(is_min ? "atomicMinU64(&" : "atomicMaxU64(&") + ptr + ".u64_a[gslot], " + sp(0u) + "); " + SumCntUpdExpr("&" + ptr + ".u64_b[gslot]", false, false) + " } }\n");
        }
    }
}

void EmitCommonTilePrologue(const BrickEmitContext &ctx, bool has_in_filt, bool can_const_tile, string &out) {
    const bool use_1024 = (ctx.flags.comp_cfg.num_dfor == 0u);
    const string bar = ctx.dialect.BlockBarrier(), ts = use_1024 ? "1024ULL" : "256ULL", am = use_1024 ? "15u" : "63u";
    out += "        if ((tile_iter & " + am + ") == 0u) { " + bar + " if (tid == 0u) { uint32_t ab = (d_abort_flag && *reinterpret_cast<const volatile uint32_t*>(d_abort_flag)) ? 1u : 0u; if (d_flags) ab |= *reinterpret_cast<const volatile uint32_t*>(&d_flags[0]) | *reinterpret_cast<const volatile uint32_t*>(&d_flags[1]); if (ab) s_stop = 1u; } " + bar + " if (s_stop) { local_aborted = true; break; } }\n";
    if (has_in_filt || ctx.use_comp_cache) out += "        const Word block_end = (block_row + " + ts + " < row_end) ? (block_row + " + ts + ") : row_end;\n";
    if (has_in_filt) out += "        if (d_in_filter) { const Word w0 = block_row >> 6u, we = (block_end + 63ULL) >> 6u; Word any_b = 0ULL;\n            #pragma unroll 1\n            for (Word w = w0; w < we; ++w) any_b |= d_in_filter[w]; if (!any_b) continue; }\n";
    if (ctx.use_comp_cache) {
        out += can_const_tile
            ? "        if (block_end > cached_fast_end) { const Word _cr = refreshCompCache(d_cols->d_comp, block_row, block_end - 1ULL, s_comp); cached_all_const = ((_cr & 0x8000000000000000ULL) != 0ULL); cached_fast_end = _cr & 0x7FFFFFFFFFFFFFFFULL; }\n"
            : "        if (block_end > cached_fast_end) cached_fast_end = refreshCompCache(d_cols->d_comp, block_row, block_end - 1ULL, s_comp);\n";
    }
}

void EmitAggFilterHoists(const StageSinkSpec &sink, string &out) {
    for (uint32_t a = 0u; a < sink.num_aggs; ++a)
        if (sink.aggs[a].has_filter_mask != 0u)
            out += "    const Word* __restrict__ af" + to_string(a) + "_bits = (d_cols && d_cols->d_agg_filter && " + to_string(sink.aggs[a].filter_mask_idx) + "u < d_cols->num_agg_filters) ? d_cols->d_agg_filter[" + to_string(sink.aggs[a].filter_mask_idx) + "u] : nullptr;\n";
}

bool EmitNonFilteredAggCones(BrickEmitContext &ctx, bool check_i128, const string &ind, string &out, string &error_out) {
    const auto &sink = ctx.ir.sink;
    for (uint32_t a = 0u; a < sink.num_aggs; ++a) {
        const auto &ag = sink.aggs[a];
        if (ag.has_filter_mask != 0u || ag.agg_op == TENZZA_AGG_OP_COUNT_STAR) continue;
        if (!ComputeBrick::EmitExprCone(ctx, ag.val_reg, ind, out)) { error_out = ctx.error; return false; }
        const string rn = "r" + to_string(ag.val_reg);
        out += ind + "if (" + rn + ".failed) { local_ovf = true; local_aborted = true; active = false; break; }\n";
        if (check_i128 && IsCheckedI128Item(ag))
            out += ind + "if (" + rn + ".valid) { const Word _vhi = Word(Bits(" + rn + ".value) >> 64u); if ((Int(_vhi) < 0 ? ~_vhi : _vhi) >= safe_i128_hi) { local_fb = true; local_aborted = true; active = false; break; } }\n";
    }
    return true;
}

bool EmitGroupedAggUpdates(BrickEmitContext &ctx, bool to_smem, bool to_coal,
                           const std::array<uint32_t, kStageMaxGroupedAggs> &smem_offs,
                           const string &tot_expr, const string &slot_var,
                           const string &ind, string &out, string &error_out) {
    const auto &sink = ctx.ir.sink;
    for (uint32_t a = 0u; a < sink.num_aggs; ++a) {
        const auto &ag = sink.aggs[a]; const bool filtered = (ag.has_filter_mask != 0u);
        const string ind1 = filtered ? (ind + "    ") : ind;
        std::vector<bool> saved_cols, saved_regs;
        if (filtered) {
            saved_cols = ctx.col_loaded; saved_regs = ctx.reg_emitted;
            out += ind + "if (bitValid(af" + to_string(a) + "_bits, r)) {\n";
            if (ag.agg_op != TENZZA_AGG_OP_COUNT_STAR) {
                if (!ComputeBrick::EmitExprCone(ctx, ag.val_reg, ind1, out)) { error_out = ctx.error; return false; }
                out += ind1 + "if (r" + to_string(ag.val_reg) + ".failed) { local_ovf = true; local_aborted = true; active = false; break; }\n";
            }
        }
        const bool has_val = (ag.agg_op != TENZZA_AGG_OP_COUNT_STAR);
        const string rn = has_val ? ("r" + to_string(ag.val_reg)) : string(), ind2 = has_val ? (ind1 + "    ") : ind1;
        if (has_val) out += ind1 + "if (" + rn + ".valid) {\n";
        const string ve = has_val ? (rn + ".value") : string("1ULL");
        if (filtered && IsCheckedI128Item(ag))
            out += ind2 + "{ const Word _vhi = Word(Bits(" + ve + ") >> 64u); if ((Int(_vhi) < 0 ? ~_vhi : _vhi) >= safe_i128_hi) { local_fb = true; local_aborted = true; active = false; break; } }\n";
        if (to_coal) EmitRegAggAccumOne(ag, a, true, false, ve, ind2, out);
        else EmitSoaAggUpdateOne(ag, a, to_smem, smem_offs[a], tot_expr, slot_var, ve, ind2, out);
        if (has_val) out += ind1 + "}\n";
        if (filtered) { out += ind + "}\n"; ctx.col_loaded = std::move(saved_cols); ctx.reg_emitted = std::move(saved_regs); }
    }
    return true;
}

void EmitDistinctTileDecls(const StageSinkSpec &sink, bool grouped, string &out) {
    if (grouped) out += "        uint32_t cd_slot = 0xFFFFFFFFu;\n";
    for (uint32_t a = 0u; a < sink.num_aggs; ++a)
        if (sink.aggs[a].agg_op == TENZZA_AGG_OP_COUNT_DISTINCT) out += "        bool cd" + to_string(a) + "_ok = false; Word cd" + to_string(a) + "_val = 0ULL;\n";
}

void EmitDistinctTileWarpFlush(const StageSinkSpec &sink, bool grouped, string &out) {
    const string fb_ptr = "(d_flags ? &d_flags[1] : nullptr)";
    for (uint32_t a = 0u; a < sink.num_aggs; ++a) {
        if (sink.aggs[a].agg_op != TENZZA_AGG_OP_COUNT_DISTINCT) continue;
        const string id = to_string(a), ptr = string(grouped ? "d_soa->ptrs[" : "d_distinct_soa->ptrs[") + id + "u]";
        if (grouped)
            out += "        if (warpDedupLeaderPair(cd" + id + "_ok && !local_aborted, Word(cd_slot), cd" + id + "_val) && insertDistinctPair(" + ptr + ".u64_b, " + ptr + ".u64_c, " + ptr + ".u64_d[0], cd_slot, cd" + id + "_val, " + fb_ptr + ")) atomicAddU64(&" + ptr + ".u64_a[cd_slot], 1ULL);\n";
        else
            out += "        if (warpDedupLeader(cd" + id + "_ok && !local_aborted, cd" + id + "_val) && insertDistinctPair(" + ptr + ".u64_b, " + ptr + ".u64_c, " + ptr + ".u64_d[0], 0u, cd" + id + "_val, " + fb_ptr + ")) ++a" + id + "_cnt;\n";
    }
}

void EmitSmemPoolInit(const StageSinkSpec &sink, const GroupedAggAnalysis &ga, const string &tot_expr, const string &ind, string &out) {
    for (uint32_t a = 0u; a < sink.num_aggs; ++a) {
        const auto &ag = sink.aggs[a]; const bool is_min64 = (NormalizeAggOp(ag.agg_op) == TENZZA_AGG_OP_MIN && ag.val_dtype != TENZZA_DTYPE_I128);
        for (uint32_t w = 0u; w < SmemWordsForAgg(ag); ++w)
            out += ind + "for (uint32_t i = tid; i < " + tot_expr + "; i += 256u) s_pool[" + to_string(ga.smem_offs[a] + w) + "u * " + tot_expr + " + i] = " + string((is_min64 && w == 0u) ? "~0ULL" : "0ULL") + ";\n";
    }
}

string AssembleAggKernel(const BrickEmitContext &ctx, const string &helpers, const std::vector<string> &params,
                         const string &voids, const string &decls, const string &block_setup,
                         const string &tile_setup, const string &row_body, const string &block_finalize) {
    const bool use_1024 = (ctx.flags.comp_cfg.num_dfor == 0u);
    string k = helpers + ctx.dialect.KernelEntryHeader(ctx.entry_name, ctx.block_threads, ComputeAggMinBlocks(ctx.ir, ctx.num_comp_cols, ctx.flags.comp_cfg.num_dfor, ctx.ir.sink.num_aggs), params);
    if (!ctx.ir.inline_str_preds.empty()) k += "    (void)d_inline_spreds;\n";
    k += voids + decls + block_setup + "    uint32_t tile_iter = 0u;\n    for (Word block_row = row_begin; block_row < row_end; block_row += " + string(use_1024 ? "1024ULL" : "256ULL") + ", ++tile_iter) {\n" + tile_setup + row_body + "    }\n" + block_finalize + "}\n";
    return k;
}

bool PackMultiKeyFieldsIntoWords(const StageSinkSpec &sink, const uint8_t vbits[kStageMaxKeys],
                                 uint32_t num_words, bool pack_null_bits, StageKeyPackPlan &plan_out) {
    uint32_t order[kStageMaxKeys]{}, used[3] = {0u, 0u, 0u};
    uint8_t placed[kStageMaxKeys]{}, placed_null[kStageMaxKeys]{};
    for (uint32_t k = 0u; k < sink.num_keys; ++k) order[k] = k;
    std::stable_sort(order, order + sink.num_keys, [&](uint32_t a, uint32_t b) { return vbits[a] > vbits[b]; });
    bool ffd_ok = true;
    for (uint32_t i = 0u; i < sink.num_keys && ffd_ok; ++i) {
        const uint32_t k = order[i]; bool ok = false;
        for (uint32_t w = 0u; w < num_words && !ok; ++w) if (used[w] + vbits[k] <= 64u) { placed[k] = static_cast<uint8_t>(w * 64u + used[w]); used[w] += vbits[k]; ok = true; }
        ffd_ok = ok;
    }
    for (uint32_t k = 0u; k < sink.num_keys && ffd_ok && pack_null_bits; ++k) {
        bool ok = false;
        for (uint32_t w = 0u; w < num_words && !ok; ++w) if (used[w] < 64u) { placed_null[k] = static_cast<uint8_t>(w * 64u + used[w]++); ok = true; }
        ffd_ok = ok;
    }
    if (!ffd_ok) {
        uint8_t bit = 0u;
        for (uint32_t k = 0u; k < sink.num_keys; ++k) { placed[k] = bit; bit = static_cast<uint8_t>(bit + vbits[k]); if (pack_null_bits) placed_null[k] = bit++; }
    }
    for (uint32_t k = 0u; k < sink.num_keys; ++k) {
        auto &f = plan_out.fields[k];
        f.dtype = sink.key_dtypes[k]; f.val_bits = vbits[k]; f.bit_offset = placed[k];
        f.has_null_bit = pack_null_bits ? 1u : 0u; f.null_bit_pos = pack_null_bits ? placed_null[k] : 0u;
        f.is_dict_code = (sink.key_is_dict_u32[k] != 0u) ? 1u : 0u; f.requires_rep_gather = IsFloatDType(f.dtype) ? 1u : 0u;
    }
    return true;
}

void EmitDirectSlotCompute(const string &kr, int32_t kdt, bool is_dict, const string &pfx,
                           const string &slot_var, bool can_smem, const string &ind, string &out) {
    const string min_e = pfx + "direct_min_key", rng_e = pfx + "direct_range", cap_e = pfx + "ht_cap", ex_e = pfx + "extra_slots";
    const string null_sl = can_smem ? ("(smem_replicas > 0u) ? (uint32_t(" + rng_e + ") + 1u) : uint32_t(" + cap_e + " + 1ULL)") : ("uint32_t(" + cap_e + " + 1ULL)");
    const string sent_sl = can_smem ? ("(smem_replicas > 0u) ? uint32_t(" + rng_e + ") : uint32_t(" + cap_e + ")") : ("uint32_t(" + cap_e + ")");
    out += ind + "const bool k_ok = " + (is_dict ? (kr + ".valid && (uint32_t(" + kr + ".value) != 0xFFFFFFFFu)") : (kr + ".valid")) + ";\n" +
           ind + "const uint32_t safe_r = (r >= 0xFFFFFFFEULL) ? 0xFFFFFFFDu : uint32_t(r); uint32_t " + slot_var + " = 0u; Word _enc_k = 0ULL;\n" +
           ind + "if (!k_ok) {\n" + ind + "    if (" + ex_e + " < 2u || " + cap_e + " >= 0xFFFFFFFEULL) { local_fb = true; local_aborted = true; active = false; break; }\n" +
           ind + "    " + slot_var + " = " + null_sl + ";\n" + ind + "} else {\n";
    if (IsSignedIntDType(kdt) && !is_dict)
        out += ind + "    const Int _sv = Int(" + kr + ".value), _min_s = Int(" + min_e + "); if (_sv < _min_s) { local_fb = true; local_aborted = true; active = false; break; }\n" +
               ind + "    const Word _off = Word(_sv) - Word(_min_s);\n";
    else
        out += ind + "    const Word _uv = " + (is_dict ? ("Word(uint32_t(" + kr + ".value))") : (kdt == TENZZA_DTYPE_BOOL ? ("Word(" + kr + ".value != 0)") : ("Word(" + kr + ".value)"))) +
               "; if (_uv < " + min_e + ") { local_fb = true; local_aborted = true; active = false; break; }\n" + ind + "    const Word _off = _uv - " + min_e + ";\n";
    out += ind + "    _enc_k = " + (is_dict ? ("Word(uint32_t(" + kr + ".value))") : ("encodeOrder64(" + kr + ".value, " + to_string(kdt) + ")")) + ";\n" +
           ind + "    if (_off >= " + rng_e + " || _off >= " + cap_e + " || _off > 0xFFFFFFFEULL) { local_fb = true; local_aborted = true; active = false; break; }\n" +
           ind + "    if (_enc_k == ~0ULL) { if (" + ex_e + " < 1u || " + cap_e + " >= 0xFFFFFFFFULL) { local_fb = true; local_aborted = true; active = false; break; } " + slot_var + " = " + sent_sl + "; } else " + slot_var + " = uint32_t(_off);\n" +
           ind + "}\n";
}

void EmitUngroupedReduceCalls(const BrickEmitContext &ctx, const string &var_pfx, const string &part_expr, const string &ind, string &out) {
    const auto &sink = ctx.ir.sink;
    for (uint32_t a = 0u; a < sink.num_aggs; ++a) {
        const auto &ag = sink.aggs[a]; const int32_t op = NormalizeAggOp(ag.agg_op); const string id = to_string(a), v = var_pfx + "a" + id + "_";
        const string out_p = "&" + part_expr + "[" + id + "ULL * Word(" + ctx.dialect.GridDimX() + ") + Word(" + ctx.dialect.BlockIdxX() + ")]";
        if (op == TENZZA_AGG_OP_COUNT_STAR || op == TENZZA_AGG_OP_COUNT || op == TENZZA_AGG_OP_COUNT_DISTINCT) out += ind + "reduceA0Count(s_part, " + v + "cnt, " + out_p + ");\n";
        else if (IsNormalizedIntSumOrAvg(op, ag.val_dtype)) {
            if (IsNarrowIntDType(ag.val_dtype)) {
                const bool is_u = IsUnsignedIntDType(ag.val_dtype) || ag.val_dtype == TENZZA_DTYPE_BOOL;
                out += ind + "{ const Word _u0 = static_cast<Word>(" + v + "s), _u1 = " + (is_u ? string("0ULL") : ("(" + v + "s < 0) ? ~0ULL : 0ULL")) + "; reduceA0I128(s_part, _u0, _u1, (Int(_u1) < 0) ? ~0ULL : 0ULL, " + v + "cnt, " + out_p + "); }\n";
            } else if (ag.val_dtype == TENZZA_DTYPE_I128) out += ind + "reduceA0I128(s_part, " + v + "lo, " + v + "hi, " + v + "ext, " + v + "cnt, " + out_p + ");\n";
            else out += ind + "reduceA0I128(s_part, " + v + "lo, " + v + "hi, (Int(" + v + "hi) < 0) ? ~0ULL : 0ULL, " + v + "cnt, " + out_p + ");\n";
        } else if (op == TENZZA_AGG_OP_SUM_F64 || op == TENZZA_AGG_OP_AVG) out += ind + "reduceA0F64(s_part, doubleBits(" + v + "d), " + v + "cnt, " + out_p + ");\n";
        else if (ag.val_dtype == TENZZA_DTYPE_I128) out += ind + "reduceA0MinMaxI128(s_part, " + v + "lo, " + v + "hi, " + v + "cnt, " + string(op == TENZZA_AGG_OP_MIN ? "true" : "false") + ", " + out_p + ");\n";
        else out += ind + "reduceA0MinMax(s_part, " + v + "mm, " + v + "cnt, " + string(op == TENZZA_AGG_OP_MIN ? "true" : "false") + ", " + out_p + ");\n";
    }
}

bool EmitDirectArrayAggSink(BrickEmitContext &ctx, uint32_t &approx_smem_bytes_out, string &error_out) {
    const StageIR &ir = ctx.ir; const auto &sink = ir.sink;
    if (sink.num_keys != 1u) { error_out = "DirectArrayAggSink: requires 1 grouped key"; return false; }
    if (sink.num_aggs > kStageMaxGroupedAggs) { error_out = "DirectArrayAggSink: num_aggs exceeds 16"; return false; }
    const int32_t kdt = sink.key_dtypes[0]; const bool is_dict = (sink.key_is_dict_u32[0] != 0u);
    if (is_dict ? (kdt != TENZZA_DTYPE_U32 && kdt != TENZZA_DTYPE_VARCHAR) : !IsIntLikeDType(kdt)) { error_out = "DirectArrayAggSink: requires int/DictCodeU32 key"; return false; }
    for (uint32_t a = 0u; a < sink.num_aggs; ++a) if (!ValidateAggItem(sink.aggs[a], a, error_out)) return false;

    const bool has_in_filt = (ir.has_input_filter_bitmask != 0u || sink.has_global_filter_bitmask != 0u);
    ctx.flags.block_chunk = ctx.flags.atomic_u64 = true; if (has_in_filt) ctx.flags.bit_valid = true;
    GroupedAggAnalysis ga{}; AnalyzeGroupedAggs(ctx, ga);
    const bool can_smem = (!ga.any_distinct && !ga.need_mm128), use_coal = (can_smem && sink.num_aggs > 0u && sink.num_aggs <= 8u);

    uint32_t smem_bytes = 4u; string in_decls, in_setup, in_reg_loads;
    if (!FilterBrick::EmitBlockSetup(ctx, in_decls, in_setup, in_reg_loads, &smem_bytes)) { error_out = ctx.error; return false; }

    string helpers; EmitOrderHelpers(ga.need_f32_ord, ga.need_f64_ord, helpers);
    if (ga.need_mm128) EmitAtomicMinMaxI128Helper(helpers);
    if (ga.any_distinct) EmitInsertDistinctHelper(helpers);
    EmitSoaStructs(helpers);
    ProbeBrick::EmitHelpersIfNeeded(ctx, helpers);

    string decls, block_setup, tile_setup, row_body, block_finalize;
    if (ctx.use_comp_cache) { decls += "    " + ctx.dialect.SharedDecl("CompCache", "s_comp") + "\n"; smem_bytes += EstimateStageCompCacheSmemBytes(ctx.flags.comp_cfg); }
    decls += "    " + ctx.dialect.SharedDecl("uint32_t", "s_stop") + "\n" + in_decls + (can_smem ? "    extern __shared__ Word s_dyn[];\n" : "");
    block_setup += "    const uint32_t tid = " + ctx.dialect.ThreadIdxX() + ";\n" + (ctx.use_comp_cache ? "    initCompCache(s_comp);\n" : "") + "    if (tid == 0u) s_stop = 0u;\n";
    if (can_smem) {
        block_setup += "    const uint32_t stride = uint32_t(direct_range) + extra_slots, tot = smem_replicas * stride, my_rep = (smem_replicas > 1u) ? (tid & (smem_replicas - 1u)) : 0u;\n"
                       "    Word* s_k0 = s_dyn; uint32_t* s_rep = reinterpret_cast<uint32_t*>(s_dyn + stride); Word* s_pool = s_dyn + stride + ((stride + 1u) >> 1u);\n"
                       "    (void)tot; (void)my_rep; (void)s_pool;\n    if (smem_replicas > 0u) {\n        for (uint32_t i = tid; i < stride; i += 256u) s_rep[i] = 0xFFFFFFFFu;\n";
        EmitSmemPoolInit(sink, ga, "tot", "        ", block_setup);
        block_setup += "    }\n";
    }
    block_setup += in_setup + "    " + ctx.dialect.BlockBarrier() + "\n" + in_reg_loads;
    EmitAggFilterHoists(sink, block_setup);
    block_setup += "    bool local_ovf = false, local_fb = false, local_aborted = false;\n";
    if (ga.any_checked_i128) block_setup += "    const Word safe_i128_hi = (num_rows > 0ULL) ? (0x7FFFFFFFFFFFFFFFULL / num_rows) : 0ULL;\n";
    if (use_coal) { block_setup += "    uint32_t last_slot = 0xFFFFFFFFu, last_row = 0xFFFFFFFFu; Word last_ek = 0ULL;\n"; EmitRegAggDecls(sink, true, block_setup); }
    const bool use_1024 = (ctx.flags.comp_cfg.num_dfor == 0u);
    block_setup += "    Word row_begin = 0ULL, row_end = 0ULL; computeBlockChunk(num_rows, " + string(use_1024 ? "1024ULL" : "256ULL") + ", row_begin, row_end);\n" + string(ctx.use_comp_cache ? "    Word cached_fast_end = 0ULL;\n" : "");
    EmitCommonTilePrologue(ctx, has_in_filt, false, tile_setup);

    auto emit_dir_coal_flush = [&](const string &ind, string &dst) {
        dst += ind + "if (smem_replicas > 0u) {\n" + ind + "    if (atomicCAS(&s_rep[last_slot], 0xFFFFFFFFu, last_row) == 0xFFFFFFFFu && last_slot < uint32_t(direct_range)) s_k0[last_slot] = last_ek;\n" + ind + "    const uint32_t _rs = my_rep * stride + last_slot;\n";
        EmitCoalescerFlushAggs(sink, ga, true, "_rs", "tot", ind + "    ", dst);
        dst += ind + "} else {\n" + ind + "    if (*reinterpret_cast<const volatile uint32_t*>(&d_ht_rep[last_slot]) == 0xFFFFFFFFu && atomicCAS(&d_ht_rep[last_slot], 0xFFFFFFFFu, last_row) == 0xFFFFFFFFu && last_slot < uint32_t(ht_cap)) d_ht_k0[last_slot] = last_ek;\n";
        EmitCoalescerFlushAggs(sink, ga, false, "last_slot", "0u", ind + "    ", dst);
        dst += ind + "}\n";
    };

    ctx.row_var = "r"; ctx.in_row_do_loop = true;
    row_body += use_1024 ? "        #pragma unroll 1\n        for (uint32_t u = 0u; u < 4u; ++u) {\n        const Word r = block_row + Word(u) * 256ULL + tid; bool active = (r < row_end) && !local_aborted;\n"
                         : "        const Word r = block_row + tid; bool active = (r < row_end) && !local_aborted;\n";
    if (ga.any_distinct) EmitDistinctTileDecls(sink, true, row_body);
    row_body += "        do {\n            if (!active) break;\n";
    if (!ProbeBrick::EmitFiltersAndProbes(ctx, has_in_filt, !ga.any_distinct && !ga.any_checked_i128, "active", "            ", row_body, error_out,
            [&](BrickEmitContext &bctx, const string &, const string &ind, string &rb, string &err) -> bool {
        if (!ComputeBrick::EmitExprCone(bctx, sink.key_regs[0], ind, rb)) { err = bctx.error; return false; }
        const string kr = "r" + to_string(sink.key_regs[0]);
        rb += ind + "if (" + kr + ".failed) { local_ovf = true; local_aborted = true; active = false; break; }\n";
        EmitDirectSlotCompute(kr, kdt, is_dict, "", "slot", can_smem, ind, rb);
        if (!EmitNonFilteredAggCones(bctx, true, ind, rb, err)) return false;
        if (ga.any_distinct) rb += ind + "cd_slot = slot;\n";
        if (use_coal) {
            rb += ind + "if (slot != last_slot) { if (last_slot != 0xFFFFFFFFu) {\n"; emit_dir_coal_flush(ind + "    ", rb);
            rb += ind + "} last_slot = slot; last_row = safe_r; last_ek = _enc_k; }\n";
            if (!EmitGroupedAggUpdates(bctx, false, true, ga.smem_offs, "tot", "slot", ind, rb, err)) return false;
        } else if (can_smem) {
            rb += ind + "if (smem_replicas > 0u) { if (atomicCAS(&s_rep[slot], 0xFFFFFFFFu, safe_r) == 0xFFFFFFFFu && slot < uint32_t(direct_range)) s_k0[slot] = _enc_k; const uint32_t rslot = my_rep * stride + slot;\n";
            auto sc = bctx.col_loaded, sr = bctx.reg_emitted;
            if (!EmitGroupedAggUpdates(bctx, true, false, ga.smem_offs, "tot", "rslot", ind + "    ", rb, err)) return false;
            bctx.col_loaded = std::move(sc); bctx.reg_emitted = std::move(sr);
            rb += ind + "} else { if (*reinterpret_cast<const volatile uint32_t*>(&d_ht_rep[slot]) == 0xFFFFFFFFu && atomicCAS(&d_ht_rep[slot], 0xFFFFFFFFu, safe_r) == 0xFFFFFFFFu && slot < uint32_t(ht_cap)) d_ht_k0[slot] = _enc_k;\n";
            if (!EmitGroupedAggUpdates(bctx, false, false, ga.smem_offs, "0u", "slot", ind + "    ", rb, err)) return false;
            rb += ind + "}\n";
        } else {
            rb += ind + "if (*reinterpret_cast<const volatile uint32_t*>(&d_ht_rep[slot]) == 0xFFFFFFFFu && atomicCAS(&d_ht_rep[slot], 0xFFFFFFFFu, safe_r) == 0xFFFFFFFFu && slot < uint32_t(ht_cap)) d_ht_k0[slot] = _enc_k;\n";
            if (!EmitGroupedAggUpdates(bctx, false, false, ga.smem_offs, "0u", "slot", ind, rb, err)) return false;
        }
        return true;
    })) return false;
    row_body += "        } while (false);\n";
    if (ga.any_distinct) EmitDistinctTileWarpFlush(sink, true, row_body);
    if (use_1024) row_body += "        }\n";
    ctx.in_row_do_loop = false;

    if (use_coal) { block_finalize += "    if (!local_aborted && last_slot != 0xFFFFFFFFu) {\n"; emit_dir_coal_flush("        ", block_finalize); block_finalize += "    }\n"; }
    block_finalize += "    if (d_flags) { if (local_ovf) " + ctx.dialect.AtomicOrU32("&d_flags[0]", "1u") + "; if (local_fb) " + ctx.dialect.AtomicOrU32("&d_flags[1]", "1u") + "; }\n";
    if (can_smem) {
        block_finalize += "    if (smem_replicas > 0u) {\n"; EmitSmemStopBarrier(ctx, block_finalize);
        block_finalize += "        if (s_stop == 0u) {\n            #pragma unroll 1\n            for (uint32_t s = tid; s < stride; s += 256u) {\n"
                          "                const uint32_t frow = s_rep[s]; if (frow == 0xFFFFFFFFu) continue;\n"
                          "                const uint32_t gslot = (s < uint32_t(direct_range)) ? s : ((s == uint32_t(direct_range)) ? uint32_t(ht_cap) : uint32_t(ht_cap + 1ULL));\n"
                          "                if (*reinterpret_cast<const volatile uint32_t*>(&d_ht_rep[gslot]) == 0xFFFFFFFFu && atomicCAS(&d_ht_rep[gslot], 0xFFFFFFFFu, frow) == 0xFFFFFFFFu && s < uint32_t(direct_range)) d_ht_k0[gslot] = s_k0[s];\n";
        EmitSmemAggFlushOne(sink, ga, true, block_finalize);
        block_finalize += "            }\n        }\n    }\n";
    }
    std::vector<string> params = {
        ctx.dialect.ConstPtr("StageKernelCols") + " d_cols", ctx.dialect.ConstPtr("Word") + " d_consts",
        ctx.dialect.ConstPtr("Word") + " d_in_filter", "Word num_rows", ctx.dialect.GlobalPtr("Word") + " d_ht_k0",
        ctx.dialect.GlobalPtr("uint32_t") + " d_ht_rep", ctx.dialect.ConstPtr("StageAggSoaDev") + " d_soa",
        "Word ht_cap", "uint32_t extra_slots", "Word direct_min_key", "Word direct_range",
        ctx.dialect.GlobalPtr("uint32_t") + " d_flags", ctx.dialect.ConstPtr("uint32_t") + " d_abort_flag",
        ctx.dialect.ConstPtr("Byte") + " d_string_preds", "uint32_t smem_replicas"
    };
    ProbeBrick::AppendKernelParamIfNeeded(ctx, params);
    AppendInlineStrPredParamIfNeeded(ctx, params);
    string voids = "    (void)d_consts;\n";
    if (!ir.col_loads.Size()) voids += "    (void)d_cols;\n";
    if (!has_in_filt) voids += "    (void)d_in_filter;\n";
    if (!sink.num_aggs) voids += "    (void)d_soa;\n";
    if (!ir.num_string_preds) voids += "    (void)d_string_preds;\n";
    if (!can_smem) voids += "    (void)smem_replicas;\n";
    ctx.sections.custom_kernel_body = AssembleAggKernel(ctx, helpers, params, voids, decls, block_setup, tile_setup, row_body, block_finalize);
    approx_smem_bytes_out = smem_bytes;
    return true;
}

bool EmitHashAggSink(BrickEmitContext &ctx, bool use_smem, uint32_t &approx_smem_bytes_out, string &error_out) {
    const StageIR &ir = ctx.ir; const auto &sink = ir.sink;
    if (sink.num_aggs > kStageMaxGroupedAggs) { error_out = "HashAggSink: num_aggs exceeds 16"; return false; }
    StageKeyPackPlan plan{}; if (!ComputeStageKeyPackPlan(sink, plan, error_out)) return false;
    for (uint32_t a = 0u; a < sink.num_aggs; ++a) if (!ValidateAggItem(sink.aggs[a], a, error_out)) return false;

    const bool has_in_filt = (ir.has_input_filter_bitmask != 0u || sink.has_global_filter_bitmask != 0u);
    ctx.flags.block_chunk = ctx.flags.hash64 = ctx.flags.atomic_u64 = true;
    if (plan.key_words >= 2u) ctx.flags.atomic_acqrel = true;
    if (has_in_filt) ctx.flags.bit_valid = true;

    GroupedAggAnalysis ga{};
    for (uint32_t k = 0u; k < plan.num_keys; ++k) {
        const int32_t kdt = plan.fields[k].dtype;
        if (kdt == TENZZA_DTYPE_I128) ctx.flags.wide = true;
        if (plan.fields[k].is_short_str128 != 0u) ctx.flags.short_str128 = true;
        if (kdt == TENZZA_DTYPE_F32) { ctx.flags.order_key_f32 = true; ga.need_f32_ord = true; }
        if (kdt == TENZZA_DTYPE_F64) { ctx.flags.order_key_f64 = true; ga.need_f64_ord = true; }
    }
    AnalyzeGroupedAggs(ctx, ga);
    if (use_smem && ga.any_distinct) { error_out = "SmemHashAggSink: COUNT_DISTINCT requires GLOBAL_HASH"; return false; }
    const bool use_coal = (use_smem && sink.num_aggs > 0u && sink.num_aggs <= 8u && !ga.need_mm128);
    const bool use_hh_coal = (!use_smem && sink.num_aggs > 0u && sink.num_aggs <= 8u && !ga.need_mm128);

    uint32_t fixed_smem = 4u; string in_decls, in_setup, in_reg_loads;
    if (!FilterBrick::EmitBlockSetup(ctx, in_decls, in_setup, in_reg_loads, &fixed_smem)) { error_out = ctx.error; return false; }
    if (ctx.use_comp_cache) fixed_smem += EstimateStageCompCacheSmemBytes(ctx.flags.comp_cfg);

    uint32_t smem_ht_bytes = 0u;
    const uint32_t smem_extra = (plan.key_words == 1u) ? static_cast<uint32_t>(plan.extra_slots) : 0u;
    if (use_smem) {
        StageSmemHashPlan sp = PlanStageSmemHash(sink, plan, 16u, (36864u > fixed_smem) ? (36864u - fixed_smem) : 0u);
        if (!sp.replicas) sp = PlanStageSmemHash(sink, plan, 16u, (98304u > fixed_smem) ? (98304u - fixed_smem) : 0u);
        if (!sp.replicas) sp = PlanStageSmemHash(sink, plan, 16u, (229376u > fixed_smem) ? (229376u - fixed_smem) : 0u);
        if (!sp.replicas) { error_out = "SmemHashAggSink: SMEM budget exceeded"; return false; }
        smem_ht_bytes = sp.dyn_smem_bytes;
    }

    string helpers; EmitOrderHelpers(ga.need_f32_ord, ga.need_f64_ord, helpers);
    if (ga.need_mm128) EmitAtomicMinMaxI128Helper(helpers);
    if (ga.any_distinct) EmitInsertDistinctHelper(helpers);
    if (use_hh_coal) {
        bool hc = false, hi = false, hf = false, hm = false;
        for (uint32_t a = 0u; a < sink.num_aggs; ++a) {
            const int32_t op = NormalizeAggOp(sink.aggs[a].agg_op);
            if (op == TENZZA_AGG_OP_COUNT_STAR || op == TENZZA_AGG_OP_COUNT) hc = true;
            else if (IsNormalizedIntSumOrAvg(op, sink.aggs[a].val_dtype)) hi = true;
            else if (op == TENZZA_AGG_OP_SUM_F64 || op == TENZZA_AGG_OP_AVG) hf = true;
            else if (op == TENZZA_AGG_OP_MIN || op == TENZZA_AGG_OP_MAX) hm = true;
        }
        helpers += "struct StageA0Partial { Word u0, u1, u2, u3; };\n";
        EmitReduceA0Helpers(hc, hi, hf, hm, false, helpers);
    }
    EmitGroupedStructsAndProbes(plan.key_words, use_smem, helpers);
    ProbeBrick::EmitHelpersIfNeeded(ctx, helpers);

    string decls, block_setup, tile_setup, row_body, block_finalize;
    if (use_hh_coal) {
        if (ctx.use_comp_cache) {
            decls += "    union SharedArena { CompCache comp; StageA0Partial part[256]; };\n    " + ctx.dialect.SharedDecl("SharedArena", "s_arena") + "\n    CompCache& s_comp = s_arena.comp; StageA0Partial* s_part = s_arena.part;\n";
            const uint32_t cb = EstimateStageCompCacheSmemBytes(ctx.flags.comp_cfg);
            if (8192u > cb) fixed_smem += (8192u - cb);
        } else {
            decls += "    " + ctx.dialect.SharedDecl("StageA0Partial", "s_part", "[256]") + "\n";
            fixed_smem += 8192u;
        }
        decls += "    " + ctx.dialect.SharedDecl("StageA0Partial", "s_hh_out") + "\n    " + ctx.dialect.SharedDecl("uint32_t", "s_hh_slot") +
                 " " + ctx.dialect.SharedDecl("uint32_t", "s_hh_hits") + " " + ctx.dialect.SharedDecl("uint32_t", "s_hh_owner") +
                 " " + ctx.dialect.SharedDecl("uint32_t", "s_hh_pinned") + "\n    " +
                 ctx.dialect.SharedDecl("Word", "s_hh_k0") +
                 string(plan.key_words == 1u ? (" " + ctx.dialect.SharedDecl("uint32_t", "s_hh_kn"))
                     : (plan.key_words == 2u ? (" " + ctx.dialect.SharedDecl("Word", "s_hh_k1") + " " + ctx.dialect.SharedDecl("uint32_t", "s_hh_nm"))
                                             : (" " + ctx.dialect.SharedDecl("Word", "s_hh_k1") + " " + ctx.dialect.SharedDecl("Word", "s_hh_k2")))) + "\n";
        fixed_smem += 72u;
    } else if (ctx.use_comp_cache) decls += "    " + ctx.dialect.SharedDecl("CompCache", "s_comp") + "\n";
    if (use_smem) decls += "    extern __shared__ Word s_dyn[];\n";
    decls += "    " + ctx.dialect.SharedDecl("uint32_t", "s_stop") + "\n" + in_decls;
    block_setup += "    const uint32_t tid = " + ctx.dialect.ThreadIdxX() + ";\n" + (ctx.use_comp_cache ? "    initCompCache(s_comp);\n" : "") + "    if (tid == 0u) { s_stop = 0u;" + string(use_hh_coal ? " s_hh_pinned = 0u; s_hh_slot = 0xFFFFFFFFu;" : "") + " }\n";
    if (use_smem) {
        block_setup += "    const uint32_t stride = smem_cap + " + to_string(smem_extra) + "u, tot = smem_replicas * stride, my_rep = (smem_replicas > 1u) ? (tid & (smem_replicas - 1u)) : 0u;\n";
        if (plan.key_words == 1u)
            block_setup += "    Word* s_keys = s_dyn; uint32_t* s_rep = reinterpret_cast<uint32_t*>(s_dyn + smem_replicas * smem_cap); Word* s_pool = s_dyn + smem_replicas * smem_cap + ((tot + 1u) >> 1u);\n    if (smem_replicas > 0u) { for (uint32_t i = tid; i < smem_replicas * smem_cap; i += 256u) s_keys[i] = ~0ULL; for (uint32_t i = tid; i < tot; i += 256u) s_rep[i] = 0xFFFFFFFFu;\n";
        else if (plan.key_words == 2u)
            block_setup += "    Word* s_ent = s_dyn; Word* s_k0 = s_ent + tot; Word* s_k1 = s_k0 + tot; Word* s_pool = s_k1 + tot;\n    if (smem_replicas > 0u) { for (uint32_t i = tid; i < tot; i += 256u) s_ent[i] = ~0ULL;\n";
        else
            block_setup += "    Word* s_k0 = s_dyn; Word* s_k1 = s_k0 + tot; Word* s_k2 = s_k1 + tot; uint32_t* s_rep = reinterpret_cast<uint32_t*>(s_k2 + tot); Word* s_pool = s_k2 + tot + ((tot + 1u) >> 1u);\n    if (smem_replicas > 0u) { for (uint32_t i = tid; i < tot; i += 256u) s_rep[i] = 0xFFFFFFFFu;\n";
        EmitSmemPoolInit(sink, ga, "tot", "        ", block_setup);
        block_setup += "    }\n    (void)s_pool;\n";
    }
    block_setup += in_setup + "    " + ctx.dialect.BlockBarrier() + "\n" + in_reg_loads;
    EmitAggFilterHoists(sink, block_setup);
    block_setup += "    bool local_ovf = false, local_fb = false, local_aborted = false;\n";
    if (ga.any_checked_i128) block_setup += "    const Word safe_i128_hi = (num_rows > 0ULL) ? (0x7FFFFFFFFFFFFFFFULL / num_rows) : 0ULL;\n";
    if (use_coal || use_hh_coal) {
        block_setup += "    uint32_t last_slot = 0xFFFFFFFFu;\n" +
                       string(plan.key_words == 1u ? "    Word last_k0 = 0ULL; bool last_kn = false;\n" : (plan.key_words == 2u ? "    Word last_k0 = 0ULL, last_k1 = 0ULL; uint32_t last_nm = 0u;\n" : "    Word last_k0 = 0ULL, last_k1 = 0ULL, last_k2 = 0ULL;\n"));
        EmitRegAggDecls(sink, true, block_setup);
    }
    const bool use_1024 = (ctx.flags.comp_cfg.num_dfor == 0u);
    block_setup += "    Word row_begin = 0ULL, row_end = 0ULL; computeBlockChunk(num_rows, " + string(use_1024 ? "1024ULL" : "256ULL") + ", row_begin, row_end);\n" + string(ctx.use_comp_cache ? "    Word cached_fast_end = 0ULL;\n" : "");
    EmitCommonTilePrologue(ctx, has_in_filt, false, tile_setup);

    ctx.row_var = "r"; ctx.in_row_do_loop = true;
    row_body += use_1024 ? "        #pragma unroll 1\n        for (uint32_t u = 0u; u < 4u; ++u) {\n        const Word r = block_row + Word(u) * 256ULL + tid; bool active = (r < row_end) && !local_aborted;\n"
                         : "        const Word r = block_row + tid; bool active = (r < row_end) && !local_aborted;\n";
    if (ga.any_distinct) EmitDistinctTileDecls(sink, true, row_body);
    if (use_hh_coal) {
        row_body += "        uint32_t _cur_slot = 0xFFFFFFFFu; " +
                    string(plan.key_words == 1u ? "Word _ck0 = 0ULL; bool _ckn = false;\n" : (plan.key_words == 2u ? "Word _ck0 = 0ULL, _ck1 = 0ULL; uint32_t _cnm = 0u;\n" : "Word _ck0 = 0ULL, _ck1 = 0ULL, _ck2 = 0ULL;\n"));
    }
    row_body += "        do {\n            if (!active) break;\n";
    const string fb_ptr = "(d_flags ? &d_flags[1] : nullptr)";
    const string same_k = (plan.key_words == 1u) ? "key64 == last_k0 && key_null == last_kn" : (plan.key_words == 2u ? "k0_enc == last_k0 && k1_enc == last_k1 && nmask == last_nm" : "k0_enc == last_k0 && k1_enc == last_k1 && k2_enc == last_k2");
    const string save_k = (plan.key_words == 1u) ? "last_k0 = key64; last_kn = key_null;" : (plan.key_words == 2u ? "last_k0 = k0_enc; last_k1 = k1_enc; last_nm = nmask;" : "last_k0 = k0_enc; last_k1 = k1_enc; last_k2 = k2_enc;");
    const string gprobe = (plan.key_words == 1u) ? ("probeGlobal64(d_ht_k0, d_ht_rep, ht_cap, extra_slots, key64, key_null, uint32_t(r), " + fb_ptr + ")")
        : (plan.key_words == 2u ? ("probeGlobal128(d_ht_k0, d_ht_k1, d_ht_k2, ht_cap, k0_enc, k1_enc, nmask, uint32_t(r), " + fb_ptr + ")")
                                : ("probeGlobal192(d_ht_k0, d_ht_k1, d_ht_k2, d_ht_rep, ht_cap, k0_enc, k1_enc, k2_enc, uint32_t(r), " + fb_ptr + ")"));
    if (!ProbeBrick::EmitFiltersAndProbes(ctx, has_in_filt, !ga.any_distinct && !ga.any_checked_i128, "active", "            ", row_body, error_out,
            [&](BrickEmitContext &bctx, const string &, const string &ind, string &rb, string &err) -> bool {
        for (uint32_t k = 0u; k < plan.num_keys; ++k) {
            if (!ComputeBrick::EmitExprCone(bctx, sink.key_regs[k], ind, rb)) { err = bctx.error; return false; }
            rb += ind + "if (r" + to_string(sink.key_regs[k]) + ".failed) { local_ovf = true; local_aborted = true; active = false; break; }\n";
        }
        EmitKeyPackCode(sink, plan, ind, rb);
        if (!EmitNonFilteredAggCones(bctx, true, ind, rb, err)) return false;
        if (use_smem) {
            const string sprobe = (plan.key_words == 1u) ? ("lookupSmem64(s_keys + my_rep * smem_cap, s_rep + my_rep * stride, smem_cap, " + to_string(smem_extra) + "u, key64, key_null, uint32_t(r))")
                : (plan.key_words == 2u ? ("lookupSmem128(s_ent + my_rep * stride, s_k0 + my_rep * stride, s_k1 + my_rep * stride, smem_cap, k0_enc, k1_enc, nmask, uint32_t(r))")
                                        : ("lookupSmem192(s_rep + my_rep * stride, s_k0 + my_rep * stride, s_k1 + my_rep * stride, s_k2 + my_rep * stride, smem_cap, k0_enc, k1_enc, k2_enc, uint32_t(r))"));
            if (use_coal) {
                rb += ind + "bool in_smem = false; uint32_t gslot = 0xFFFFFFFFu;\n" + ind + "if (smem_replicas > 0u) {\n" +
                      ind + "    if (last_slot != 0xFFFFFFFFu && " + same_k + ") in_smem = true;\n" +
                      ind + "    else { const uint32_t lslot = " + sprobe + "; if (lslot != 0xFFFFFFFFu) { if (last_slot != 0xFFFFFFFFu) { const uint32_t _rs = my_rep * stride + last_slot;\n";
                EmitCoalescerFlushAggs(sink, ga, true, "_rs", "tot", ind + "        ", rb);
                rb += ind + "    } last_slot = lslot; " + save_k + " in_smem = true; } }\n" + ind + "}\n" + ind + "if (in_smem) {\n";
            } else {
                rb += ind + "const uint32_t lslot = (smem_replicas > 0u) ? " + sprobe + " : 0xFFFFFFFFu;\n" + ind + "if (lslot != 0xFFFFFFFFu) { const uint32_t smem_slot = my_rep * stride + lslot;\n";
            }
            auto sc = bctx.col_loaded, sr = bctx.reg_emitted;
            if (!EmitGroupedAggUpdates(bctx, true, use_coal, ga.smem_offs, "tot", use_coal ? "last_slot" : "smem_slot", ind + "    ", rb, err)) return false;
            bctx.col_loaded = std::move(sc); bctx.reg_emitted = std::move(sr);
            rb += ind + "} else { " + string(use_coal ? "" : "const uint32_t ") + "gslot = " + gprobe + "; if (gslot == 0xFFFFFFFFu) { local_aborted = true; active = false; break; }\n";
            if (!EmitGroupedAggUpdates(bctx, false, false, ga.smem_offs, "0u", "gslot", ind + "    ", rb, err)) return false;
            rb += ind + "}\n";
        } else if (use_hh_coal) {
            const string save_ck = (plan.key_words == 1u) ? "_ck0 = key64; _ckn = key_null;" : (plan.key_words == 2u ? "_ck0 = k0_enc; _ck1 = k1_enc; _cnm = nmask;" : "_ck0 = k0_enc; _ck1 = k1_enc; _ck2 = k2_enc;");
            rb += ind + "if (last_slot != 0xFFFFFFFFu && " + same_k + ") {\n" + ind + "    _cur_slot = last_slot;\n";
            if (ga.any_distinct) rb += ind + "    cd_slot = last_slot;\n";
            auto sc = bctx.col_loaded, sr = bctx.reg_emitted;
            if (!EmitGroupedAggUpdates(bctx, false, true, ga.smem_offs, "0u", "last_slot", ind + "    ", rb, err)) return false;
            bctx.col_loaded = std::move(sc); bctx.reg_emitted = std::move(sr);
            rb += ind + "} else {\n" + ind + "    const uint32_t gslot = " + gprobe + "; if (gslot == 0xFFFFFFFFu) { local_aborted = true; active = false; break; }\n" +
                  ind + "    _cur_slot = gslot; " + save_ck + "\n";
            if (ga.any_distinct) rb += ind + "    cd_slot = gslot;\n";
            if (!EmitGroupedAggUpdates(bctx, false, false, ga.smem_offs, "0u", "gslot", ind + "    ", rb, err)) return false;
            rb += ind + "}\n";
        } else {
            rb += ind + "const uint32_t gslot = " + gprobe + "; if (gslot == 0xFFFFFFFFu) { local_aborted = true; active = false; break; }\n";
            if (ga.any_distinct) rb += ind + "cd_slot = gslot;\n";
            if (!EmitGroupedAggUpdates(bctx, false, false, ga.smem_offs, "0u", "gslot", ind, rb, err)) return false;
        }
        return true;
    })) return false;
    row_body += "        } while (false);\n";
    if (use_hh_coal) {
        const string bar = ctx.dialect.BlockBarrier();
        const string samp_cond = use_1024 ? "(tile_iter < 4u || ((tile_iter & 15u) == 0u && u == 0u))" : "(tile_iter < 16u || (tile_iter & 15u) == 0u)";
        const string rot_expr = use_1024 ? "(((tile_iter << 2u) + u) * 17u) & 255u" : "(tile_iter * 17u) & 255u";
        const string st_sk = (plan.key_words == 1u) ? "s_hh_k0 = _ck0; s_hh_kn = _ckn ? 1u : 0u;" : (plan.key_words == 2u ? "s_hh_k0 = _ck0; s_hh_k1 = _ck1; s_hh_nm = _cnm;" : "s_hh_k0 = _ck0; s_hh_k1 = _ck1; s_hh_k2 = _ck2;");
        const string ld_lk = (plan.key_words == 1u) ? "last_k0 = s_hh_k0; last_kn = (s_hh_kn != 0u);" : (plan.key_words == 2u ? "last_k0 = s_hh_k0; last_k1 = s_hh_k1; last_nm = s_hh_nm;" : "last_k0 = s_hh_k0; last_k1 = s_hh_k1; last_k2 = s_hh_k2;");
        row_body += "        if (s_hh_pinned == 0u && " + samp_cond + ") {\n"
                    "            " + bar + " const uint32_t _rot = " + rot_expr + ";\n"
                    "            if (tid == 0u) { s_hh_slot = 0xFFFFFFFFu; s_hh_hits = 0u; s_hh_owner = 0xFFFFFFFFu; }\n            " + bar + "\n"
                    "            if (_cur_slot != 0xFFFFFFFFu) atomicMin(&s_hh_owner, (tid + _rot) & 255u);\n            " + bar + "\n"
                    "            if (s_hh_owner != 0xFFFFFFFFu && tid == ((s_hh_owner - _rot) & 255u)) { s_hh_slot = _cur_slot; " + st_sk + " }\n            " + bar + "\n"
                    "            const uint32_t _cand = s_hh_slot; if (_cand != 0xFFFFFFFFu && _cur_slot == _cand) atomicAdd(&s_hh_hits, 1u);\n            " + bar + "\n"
                    "            if (_cand != 0xFFFFFFFFu && s_hh_hits >= 16u) { last_slot = _cand; " + ld_lk + " if (tid == 0u) s_hh_pinned = 1u; }\n            " + bar + "\n"
                    "        }\n";
    }
    if (ga.any_distinct) EmitDistinctTileWarpFlush(sink, true, row_body);
    if (use_1024) row_body += "        }\n";
    ctx.in_row_do_loop = false;

    if (use_coal) {
        block_finalize += "    if (!local_aborted && smem_replicas > 0u && last_slot != 0xFFFFFFFFu) { const uint32_t _rs = my_rep * stride + last_slot;\n";
        EmitCoalescerFlushAggs(sink, ga, true, "_rs", "tot", "        ", block_finalize);
        block_finalize += "    }\n";
    }
    if (use_hh_coal) {
        const string bar = ctx.dialect.BlockBarrier();
        block_finalize += "    " + bar + " if (s_hh_pinned != 0u) {\n        const uint32_t _hs = s_hh_slot; const bool _m = !local_aborted;\n";
        for (uint32_t a = 0u; a < sink.num_aggs; ++a) {
            const auto &ag = sink.aggs[a]; const int32_t op = NormalizeAggOp(ag.agg_op);
            if (op == TENZZA_AGG_OP_COUNT_DISTINCT) continue;
            const string id = to_string(a), ptr = "d_soa->ptrs[" + id + "u]";
            if (op == TENZZA_AGG_OP_COUNT_STAR || op == TENZZA_AGG_OP_COUNT) {
                block_finalize += "        reduceA0Count(s_part, _m ? coal_c" + id + " : 0ULL, &s_hh_out); if (tid == 0u && s_hh_out.u0) atomicAddU64(&" + ptr + ".u64_a[_hs], s_hh_out.u0);\n";
            } else if (IsNormalizedIntSumOrAvg(op, ag.val_dtype)) {
                const bool is_u = IsUnsignedIntDType(ag.val_dtype) || ag.val_dtype == TENZZA_DTYPE_BOOL;
                if (IsNarrowIntDType(ag.val_dtype))
                    block_finalize += "        { const Word _lo = _m ? static_cast<Word>(coal_s" + id + ") : 0ULL, _hi = " + string(is_u ? "0ULL" : ("(_m && coal_s" + id + " < 0) ? ~0ULL : 0ULL")) + "; reduceA0I128(s_part, _lo, _hi, (Int(_hi) < 0) ? ~0ULL : 0ULL, _m ? coal_c" + id + " : 0ULL, &s_hh_out); }\n";
                else if (ag.val_dtype == TENZZA_DTYPE_I128)
                    block_finalize += "        reduceA0I128(s_part, _m ? coal_lo" + id + " : 0ULL, _m ? coal_hi" + id + " : 0ULL, _m ? coal_ext" + id + " : 0ULL, _m ? coal_c" + id + " : 0ULL, &s_hh_out);\n";
                else
                    block_finalize += "        { const Word _hi = _m ? coal_hi" + id + " : 0ULL; reduceA0I128(s_part, _m ? coal_lo" + id + " : 0ULL, _hi, " + string(is_u ? "0ULL" : "((Int(_hi) < 0) ? ~0ULL : 0ULL)") + ", _m ? coal_c" + id + " : 0ULL, &s_hh_out); }\n";
                block_finalize += "        if (tid == 0u && s_hh_out.u3) { if (s_hh_out.u1 == ((Int(s_hh_out.u0) < 0) ? ~0ULL : 0ULL) && s_hh_out.u2 == s_hh_out.u1) atomicAddNarrow64ToI192(&" + ptr + ".u64_a[_hs], &" + ptr + ".u64_b[_hs], &" + ptr + ".u64_c[_hs], Int(s_hh_out.u0)); else atomicAddI192(&" + ptr + ".u64_a[_hs], &" + ptr + ".u64_b[_hs], &" + ptr + ".u64_c[_hs], s_hh_out.u0, Int(s_hh_out.u1), s_hh_out.u2); " + SumCntUpdExpr("&" + ptr + ".u64_d[_hs]", op == TENZZA_AGG_OP_AVG, false, "s_hh_out.u3") + " }\n";
            } else if (op == TENZZA_AGG_OP_SUM_F64 || op == TENZZA_AGG_OP_AVG) {
                block_finalize += "        reduceA0F64(s_part, _m ? doubleBits(coal_d" + id + ") : 0ULL, _m ? coal_c" + id + " : 0ULL, &s_hh_out); if (tid == 0u && s_hh_out.u3) { atomicAddF64(&" + ptr + ".f64_a[_hs], asDouble(s_hh_out.u0)); " + SumCntUpdExpr("&" + ptr + ".u64_b[_hs]", op == TENZZA_AGG_OP_AVG, false, "s_hh_out.u3") + " }\n";
            } else {
                const bool is_min = (op == TENZZA_AGG_OP_MIN);
                block_finalize += "        reduceA0MinMax(s_part, _m ? coal_m" + id + " : " + string(is_min ? "~0ULL" : "0ULL") + ", _m ? coal_c" + id + " : 0ULL, " + string(is_min ? "true" : "false") + ", &s_hh_out); if (tid == 0u && s_hh_out.u3) { " + string(is_min ? "atomicMinU64(&" : "atomicMaxU64(&") + ptr + ".u64_a[_hs], s_hh_out.u0); " + SumCntUpdExpr("&" + ptr + ".u64_b[_hs]", false, false) + " }\n";
            }
        }
        block_finalize += "    }\n";
    }
    block_finalize += "    if (d_flags) { if (local_ovf) " + ctx.dialect.AtomicOrU32("&d_flags[0]", "1u") + "; if (local_fb) " + ctx.dialect.AtomicOrU32("&d_flags[1]", "2u") + "; }\n";
    if (use_smem) {
        block_finalize += "    if (smem_replicas > 0u) {\n"; EmitSmemStopBarrier(ctx, block_finalize);
        block_finalize += "        if (s_stop == 0u) {\n            #pragma unroll 1\n            for (uint32_t idx = tid; idx < tot; idx += 256u) {\n";
        if (plan.key_words == 1u)
            block_finalize += "                const uint32_t rp = idx / stride, ls = idx - rp * stride; Word fkey = 0ULL; bool fnull = false; uint32_t frow = s_rep[idx];\n"
                              "                if (ls < smem_cap) { fkey = s_keys[rp * smem_cap + ls]; if (fkey == ~0ULL) continue; } else { if (frow == 0xFFFFFFFFu) continue; if (ls == smem_cap) fkey = ~0ULL; else fnull = true; }\n"
                              "                const uint32_t gslot = probeGlobal64(d_ht_k0, d_ht_rep, ht_cap, extra_slots, fkey, fnull, frow, " + fb_ptr + ");\n";
        else if (plan.key_words == 2u)
            block_finalize += "                const Word ent = s_ent[idx]; if (ent == ~0ULL) continue;\n                const uint32_t gslot = probeGlobal128(d_ht_k0, d_ht_k1, d_ht_k2, ht_cap, s_k0[idx], s_k1[idx], uint32_t((ent >> 33u) & 0xFFULL), uint32_t(ent & 0xFFFFFFFFULL), " + fb_ptr + ");\n";
        else
            block_finalize += "                const uint32_t frow = s_rep[idx]; if (frow >= 0xFFFFFFFEu) continue;\n                const uint32_t gslot = probeGlobal192(d_ht_k0, d_ht_k1, d_ht_k2, d_ht_rep, ht_cap, s_k0[idx], s_k1[idx], s_k2[idx], frow, " + fb_ptr + ");\n";
        block_finalize += "                if (gslot == 0xFFFFFFFFu) continue;\n";
        EmitSmemAggFlushOne(sink, ga, false, block_finalize);
        block_finalize += "            }\n        }\n    }\n";
    }
    std::vector<string> params = {
        ctx.dialect.ConstPtr("StageKernelCols") + " d_cols", ctx.dialect.ConstPtr("Word") + " d_consts",
        ctx.dialect.ConstPtr("Word") + " d_in_filter", "Word num_rows", ctx.dialect.GlobalPtr("Word") + " d_ht_k0",
        ctx.dialect.GlobalPtr("Word") + " d_ht_k1", ctx.dialect.GlobalPtr("Word") + " d_ht_k2",
        ctx.dialect.GlobalPtr("uint32_t") + " d_ht_rep", ctx.dialect.ConstPtr("StageAggSoaDev") + " d_soa",
        "Word ht_cap", "uint32_t extra_slots", ctx.dialect.GlobalPtr("uint32_t") + " d_flags",
        ctx.dialect.ConstPtr("uint32_t") + " d_abort_flag", ctx.dialect.ConstPtr("Byte") + " d_string_preds"
    };
    if (use_smem) { params.push_back("uint32_t smem_replicas"); params.push_back("uint32_t smem_cap"); }
    ProbeBrick::AppendKernelParamIfNeeded(ctx, params);
    AppendInlineStrPredParamIfNeeded(ctx, params);
    string voids = "    (void)d_consts;\n";
    if (!ir.col_loads.Size()) voids += "    (void)d_cols;\n";
    if (!has_in_filt) voids += "    (void)d_in_filter;\n";
    if (plan.key_words == 1u) voids += "    (void)d_ht_k1; (void)d_ht_k2;\n";
    else if (plan.key_words == 2u) voids += "    (void)d_ht_rep; (void)extra_slots;\n";
    else voids += "    (void)extra_slots;\n";
    if (!sink.num_aggs) voids += "    (void)d_soa;\n";
    if (!ir.num_string_preds) voids += "    (void)d_string_preds;\n";
    ctx.sections.custom_kernel_body = AssembleAggKernel(ctx, helpers, params, voids, decls, block_setup, tile_setup, row_body, block_finalize);
    approx_smem_bytes_out = fixed_smem + smem_ht_bytes;
    return true;
}

} // namespace

uint32_t StageAggSmemWords(const StageSinkSpec &sink) noexcept {
    uint32_t wps = 0u;
    for (uint32_t a = 0u; a < sink.num_aggs; ++a) {
        if (sink.aggs[a].agg_op == TENZZA_AGG_OP_COUNT_DISTINCT) return 0u;
        wps += SmemWordsForAgg(sink.aggs[a]);
    }
    return wps;
}

StageDirectSmemPlan PlanStageDirectSmem(const StageSinkSpec &sink, uint64_t direct_range,
                                        uint32_t extra_slots, uint32_t max_dyn_smem_bytes) noexcept {
    if (!direct_range || direct_range > 2048ULL || max_dyn_smem_bytes < 64u) return {};
    for (uint32_t a = 0u; a < sink.num_aggs; ++a) {
        const int32_t op = NormalizeAggOp(sink.aggs[a].agg_op);
        if (op == TENZZA_AGG_OP_COUNT_DISTINCT || ((op == TENZZA_AGG_OP_MIN || op == TENZZA_AGG_OP_MAX) && sink.aggs[a].val_dtype == TENZZA_DTYPE_I128)) return {};
    }
    const uint32_t wps = StageAggSmemWords(sink), stride = static_cast<uint32_t>(direct_range) + extra_slots;
    const uint64_t hdr = static_cast<uint64_t>(stride) + static_cast<uint64_t>((stride + 1u) >> 1u);
    for (uint32_t reps : {8u, 4u, 1u}) {
        const uint64_t bytes = (((hdr + static_cast<uint64_t>(reps) * stride * wps) * 8ULL) + 15ULL) & ~15ULL;
        if (bytes <= max_dyn_smem_bytes) return {reps, stride, static_cast<uint32_t>(bytes)};
    }
    return {};
}

StageSmemHashPlan PlanStageSmemHash(const StageSinkSpec &sink, const StageKeyPackPlan &kp,
                                    uint64_t est_ndv, uint32_t max_dyn_smem_bytes) noexcept {
    if (max_dyn_smem_bytes < 256u) return {};
    for (uint32_t a = 0u; a < sink.num_aggs; ++a) if (sink.aggs[a].agg_op == TENZZA_AGG_OP_COUNT_DISTINCT) return {};
    const uint32_t wps = StageAggSmemWords(sink), smem_extra = (kp.key_words == 1u) ? static_cast<uint32_t>(kp.extra_slots) : 0u;
    auto bytes_for = [&](uint32_t reps, uint32_t cap) -> uint64_t {
        const uint64_t stride = static_cast<uint64_t>(cap) + smem_extra, tot = static_cast<uint64_t>(reps) * stride;
        const uint64_t kw = (kp.key_words == 1u) ? (static_cast<uint64_t>(reps) * cap + ((tot + 1ULL) >> 1u))
            : (kp.key_words == 2u ? (3ULL * tot) : (3ULL * tot + ((tot + 1ULL) >> 1u)));
        return (((kw + tot * wps) * 8ULL) + 15ULL) & ~15ULL;
    };
    if (est_ndv > 0ULL && est_ndv <= 64ULL) {
        const uint32_t min_c = std::max<uint32_t>(16u, NextPow2U32(static_cast<uint32_t>(est_ndv)));
        const uint32_t want_c = std::min<uint32_t>(128u, std::max<uint32_t>(16u, NextPow2U32(static_cast<uint32_t>(est_ndv * 2ULL))));
        for (uint32_t reps : {8u, 4u}) {
            for (uint32_t cap = want_c; cap >= min_c; cap >>= 1u) {
                const uint64_t nb = bytes_for(reps, cap);
                if (nb <= max_dyn_smem_bytes) return {reps, cap, cap + smem_extra, static_cast<uint32_t>(nb)};
                if (cap == 16u) break;
            }
        }
    }
    const uint32_t want_c = (est_ndv == 0ULL) ? 256u : std::clamp<uint32_t>(NextPow2U32(static_cast<uint32_t>(std::min<uint64_t>(est_ndv * 2ULL, 2048ULL))), 64u, 2048u);
    for (uint32_t cap = want_c; cap >= 16u; cap >>= 1u) {
        const uint64_t nb = bytes_for(1u, cap);
        if (nb <= max_dyn_smem_bytes) return {1u, cap, cap + smem_extra, static_cast<uint32_t>(nb)};
        if (cap == 16u) break;
    }
    return {};
}

bool ComputeStageKeyPackPlan(const StageSinkSpec &sink, StageKeyPackPlan &plan_out, std::string &error_out) {
    plan_out = StageKeyPackPlan{}; error_out.clear();
    if (!sink.num_keys || sink.num_keys > kStageMaxKeys) { error_out = "ComputeStageKeyPackPlan: num_keys must be 1..8"; return false; }
    plan_out.num_keys = sink.num_keys;
    auto finalize_compat = [&]() -> uint8_t {
        if (plan_out.key_words > 2u) return 0u;
        for (uint32_t k = 0u; k < plan_out.num_keys; ++k)
            if (plan_out.fields[k].dtype == TENZZA_DTYPE_I128 || plan_out.fields[k].is_short_str128 != 0u || plan_out.fields[k].requires_rep_gather != 0u) return 0u;
        return 1u;
    };
    if (sink.num_keys == 1u) {
        const int32_t dt = sink.key_dtypes[0]; const uint8_t id = sink.key_is_dict_u32[0] != 0u, is = sink.key_is_short_str128[0] != 0u, nb = KeyNativeBits(dt, id, is);
        if (!nb) { error_out = "ComputeStageKeyPackPlan: unsupported single-key dtype"; return false; }
        auto &f0 = plan_out.fields[0]; f0.dtype = dt; f0.is_dict_code = id; f0.is_short_str128 = is; f0.requires_rep_gather = IsFloatDType(dt) ? 1u : 0u;
        plan_out.key_has_nulls = 1u;
        if (nb == 128u) { plan_out.key_words = 2u; plan_out.key_is_128 = 1u; plan_out.total_bits = 128u; f0.val_bits = 128u; }
        else { plan_out.key_words = 1u; plan_out.single_direct = 1u; plan_out.extra_slots = 2u; plan_out.total_bits = 64u; f0.val_bits = 64u; f0.single_direct = 1u; }
        plan_out.fused_finalize_compat = finalize_compat(); return true;
    }
    uint8_t vbits[kStageMaxKeys]{}; uint32_t sum_v = 0u, sum_n = 0u;
    for (uint32_t k = 0u; k < sink.num_keys; ++k) {
        const uint8_t nb = KeyNativeBits(sink.key_dtypes[k], sink.key_is_dict_u32[k] != 0u, sink.key_is_short_str128[k] != 0u);
        if (!nb || nb > 64u) { error_out = "ComputeStageKeyPackPlan: unsupported multi-key dtype #" + to_string(k); return false; }
        vbits[k] = nb; sum_v += nb; sum_n += nb + 1u;
    }
    if (sum_v > 192u) { error_out = "ComputeStageKeyPackPlan: multi-key exceeds 192b"; return false; }
    if (sum_n <= 64u) {
        plan_out.key_words = 1u; plan_out.key_has_nulls = 1u; plan_out.extra_slots = 1u; plan_out.total_bits = static_cast<uint16_t>(sum_n);
        uint8_t bit = 0u;
        for (uint32_t k = 0u; k < sink.num_keys; ++k) {
            auto &f = plan_out.fields[k]; f.dtype = sink.key_dtypes[k]; f.val_bits = vbits[k]; f.bit_offset = bit; bit = static_cast<uint8_t>(bit + vbits[k]);
            f.has_null_bit = 1u; f.null_bit_pos = bit++; f.is_dict_code = sink.key_is_dict_u32[k] != 0u; f.requires_rep_gather = IsFloatDType(f.dtype) ? 1u : 0u;
        }
    } else if (sum_v <= 128u) {
        plan_out.key_words = 2u; plan_out.key_is_128 = 1u; plan_out.key_has_nulls = 1u; plan_out.total_bits = static_cast<uint16_t>(sum_v);
        PackMultiKeyFieldsIntoWords(sink, vbits, 2u, false, plan_out);
    } else {
        const bool pn = (sum_n <= 192u); plan_out.key_words = 3u; plan_out.key_has_nulls = pn ? 1u : 0u; plan_out.total_bits = static_cast<uint16_t>(pn ? sum_n : sum_v);
        PackMultiKeyFieldsIntoWords(sink, vbits, 3u, pn, plan_out);
    }
    plan_out.fused_finalize_compat = finalize_compat(); return true;
}

bool EmitUngroupedReduceSink(BrickEmitContext &ctx, uint32_t &approx_smem_bytes_out, std::string &error_out) {
    if (ctx.dialect.Kind() != DialectKind::CUDA_HIP) { error_out = "UngroupedReduceSink: requires CUDA_HIP"; return false; }
    const StageIR &ir = ctx.ir; const auto &sink = ir.sink;
    if (sink.kind != StageKind::AGG_UNGROUPED || sink.agg_mode != StageAggMode::UNGROUPED_A0 || sink.num_keys != 0u) { error_out = "UngroupedReduceSink: invalid mode/keys"; return false; }
    if (!sink.num_aggs || sink.num_aggs > kStageMaxAggs) { error_out = "UngroupedReduceSink: num_aggs must be 1..16"; return false; }
    for (uint32_t a = 0u; a < sink.num_aggs; ++a) if (!ValidateAggItem(sink.aggs[a], a, error_out)) return false;

    const bool has_in_filt = (ir.has_input_filter_bitmask != 0u || sink.has_global_filter_bitmask != 0u);
    ctx.flags.block_chunk = true; if (has_in_filt) ctx.flags.bit_valid = true;
    bool need_cnt = false, need_i128 = false, need_f64 = false, need_mm = false, need_mm128 = false, need_f32 = false, need_f64o = false, any_chk = false, any_cd = false;
    for (uint32_t a = 0u; a < sink.num_aggs; ++a) {
        const auto &ag = sink.aggs[a]; const int32_t op = NormalizeAggOp(ag.agg_op);
        if (IsCheckedI128Item(ag)) any_chk = true;
        if (ag.has_filter_mask != 0u) ctx.flags.bit_valid = true;
        if (ag.val_dtype == TENZZA_DTYPE_I128) ctx.flags.wide = true;
        if (op == TENZZA_AGG_OP_COUNT_STAR || op == TENZZA_AGG_OP_COUNT) need_cnt = true;
        else if (op == TENZZA_AGG_OP_COUNT_DISTINCT) {
            need_cnt = any_cd = true; ctx.flags.warp_match = ctx.flags.atomic_acqrel = ctx.flags.hash64 = true;
            if (ag.val_dtype == TENZZA_DTYPE_F32) { ctx.flags.order_key_f32 = true; need_f32 = true; }
            if (ag.val_dtype == TENZZA_DTYPE_F64) { ctx.flags.order_key_f64 = true; need_f64o = true; }
        } else if (IsNormalizedIntSumOrAvg(op, ag.val_dtype)) need_i128 = true;
        else if (op == TENZZA_AGG_OP_SUM_F64 || op == TENZZA_AGG_OP_AVG) { ctx.flags.float_bits = true; need_f64 = true; }
        else if (ag.val_dtype == TENZZA_DTYPE_I128) need_mm128 = true;
        else { need_mm = true; if (ag.val_dtype == TENZZA_DTYPE_F32) { ctx.flags.order_key_f32 = true; need_f32 = true; } if (ag.val_dtype == TENZZA_DTYPE_F64) { ctx.flags.order_key_f64 = true; need_f64o = true; } }
    }

    uint32_t smem_bytes = 4u; string in_decls, in_setup, in_reg_loads;
    if (!FilterBrick::EmitBlockSetup(ctx, in_decls, in_setup, in_reg_loads, &smem_bytes)) { error_out = ctx.error; return false; }

    string helpers = "struct StageA0Partial { Word u0, u1, u2, u3; };\n";
    if (need_mm || any_cd) EmitOrderHelpers(need_f32, need_f64o, helpers);
    if (any_cd) { EmitSoaStructs(helpers); EmitInsertDistinctHelper(helpers); }
    EmitReduceA0Helpers(need_cnt, need_i128, need_f64, need_mm, need_mm128, helpers);
    ProbeBrick::EmitHelpersIfNeeded(ctx, helpers);

    string decls, block_setup, tile_setup, row_body, block_finalize;
    const bool use_1024 = (ctx.flags.comp_cfg.num_dfor == 0u);
    bool can_const_tile = ctx.use_comp_cache && use_1024 && (ctx.num_comp_cols == ctx.smem_comp_cols) && !has_in_filt && !any_cd &&
                          !ir.num_string_preds && ir.inline_str_preds.empty() && ir.probes.empty() && !ir.col_loads.entries.empty() &&
                          ir.col_loads.Size() <= 2u;
    for (const auto &e : ir.col_loads.entries) if (e.source_kind != StageSourceKind::FIXED_COMP_REF) can_const_tile = false;
    for (uint32_t a = 0u; a < sink.num_aggs; ++a) if (sink.aggs[a].has_filter_mask != 0u) can_const_tile = false;
    const bool use_refill = use_1024 && !can_const_tile && !any_cd && ir.probes.empty() &&
                            (has_in_filt || !ir.filters.empty()) && sink.num_aggs >= 3u;
    if (can_const_tile) ctx.flags.comp_cfg.emit_const_tile = true;
    if (use_refill) ctx.flags.lane_refill = true;
    if (ctx.use_comp_cache && use_refill) {
        decls += "    struct ScanSmem { CompCache comp; LaneRefillSmem refill; };\n    union SharedArena { ScanSmem scan; StageA0Partial part[256]; };\n    " + ctx.dialect.SharedDecl("SharedArena", "s_arena") + "\n    CompCache& s_comp = s_arena.scan.comp; LaneRefillSmem& s_refill = s_arena.scan.refill; StageA0Partial* s_part = s_arena.part;\n";
        const uint32_t sb = EstimateStageCompCacheSmemBytes(ctx.flags.comp_cfg) + 2084u; smem_bytes += (sb > 8192u) ? sb : 8192u;
    } else if (ctx.use_comp_cache) {
        decls += "    union SharedArena { CompCache comp; StageA0Partial part[256]; };\n    " + ctx.dialect.SharedDecl("SharedArena", "s_arena") + "\n    CompCache& s_comp = s_arena.comp; StageA0Partial* s_part = s_arena.part;\n";
        const uint32_t cb = EstimateStageCompCacheSmemBytes(ctx.flags.comp_cfg); smem_bytes += (cb > 8192u) ? cb : 8192u;
    } else if (use_refill) {
        decls += "    union SharedArena { LaneRefillSmem refill; StageA0Partial part[256]; };\n    " + ctx.dialect.SharedDecl("SharedArena", "s_arena") + "\n    LaneRefillSmem& s_refill = s_arena.refill; StageA0Partial* s_part = s_arena.part;\n";
        smem_bytes += 8192u;
    } else { decls += "    " + ctx.dialect.SharedDecl("StageA0Partial", "s_part", "[256]") + "\n"; smem_bytes += 8192u; }
    decls += "    " + ctx.dialect.SharedDecl("uint32_t", "s_stop") + "\n" + in_decls;

    block_setup += "    const uint32_t tid = " + ctx.dialect.ThreadIdxX() + ";\n" + (ctx.use_comp_cache ? "    initCompCache(s_comp);\n" : "") + (use_refill ? "    initLaneRefill(s_refill);\n" : "") + "    if (tid == 0u) s_stop = 0u;\n" + in_setup + "    " + ctx.dialect.BlockBarrier() + "\n" + in_reg_loads;
    EmitAggFilterHoists(sink, block_setup);
    EmitRegAggDecls(sink, false, block_setup);
    block_setup += "    bool local_ovf = false, local_fb = false, local_aborted = false;\n";
    if (any_chk) block_setup += "    const Word safe_i128_hi = (num_rows > 0ULL) ? (0x7FFFFFFFFFFFFFFFULL / num_rows) : 0ULL;\n";
    auto emit_a0_payload = [&](BrickEmitContext &bctx, const string &ind, string &rb, string &err) -> bool {
        if (!EmitNonFilteredAggCones(bctx, false, ind, rb, err)) return false;
        for (uint32_t a = 0u; a < sink.num_aggs; ++a) {
            const auto &ag = sink.aggs[a]; const int32_t op = NormalizeAggOp(ag.agg_op);
            const string id = to_string(a), ind1 = (ag.has_filter_mask != 0u) ? (ind + "    ") : ind;
            std::vector<bool> sc, sr;
            if (ag.has_filter_mask != 0u) {
                sc = bctx.col_loaded; sr = bctx.reg_emitted;
                rb += ind + "if (bitValid(af" + id + "_bits, " + bctx.row_var + ")) {\n";
                if (op != TENZZA_AGG_OP_COUNT_STAR) {
                    if (!ComputeBrick::EmitExprCone(bctx, ag.val_reg, ind1, rb)) { err = bctx.error; return false; }
                    rb += ind1 + "if (r" + to_string(ag.val_reg) + ".failed) { local_ovf = true; local_aborted = true; active = false; break; }\n";
                }
            }
            if (op == TENZZA_AGG_OP_COUNT_STAR) rb += ind1 + "++a" + id + "_cnt;\n";
            else {
                const string rn = "r" + to_string(ag.val_reg);
                rb += ind1 + "if (" + rn + ".valid) {\n";
                EmitRegAggAccumOne(ag, a, false, true, rn + ".value", ind1 + "    ", rb);
                rb += ind1 + "}\n";
            }
            if (ag.has_filter_mask != 0u) { rb += ind + "}\n"; bctx.col_loaded = std::move(sc); bctx.reg_emitted = std::move(sr); }
        }
        return true;
    };
    if (use_refill) {
        BrickEmitContext pctx(ir, ctx.dialect);
        pctx.flags = ctx.flags; pctx.use_comp_cache = ctx.use_comp_cache; pctx.smem_comp_cols = ctx.smem_comp_cols;
        pctx.in_list_bitset_ready = ctx.in_list_bitset_ready; pctx.ssa_bitset_hoisted = ctx.ssa_bitset_hoisted;
        pctx.const_div_hoisted = ctx.const_div_hoisted; pctx.row_var = "dr"; pctx.in_row_do_loop = true;
        string pbody;
        if (!emit_a0_payload(pctx, "        ", pbody, error_out)) return false;
        ctx.flags = pctx.flags;
        block_setup += "    auto consume_row = [&](Word dr) {\n        bool active = true;\n        do {\n" + pbody + "        } while (false);\n    };\n"
                       "    auto flush_refill = [&]() {\n        const uint32_t cnt = s_refill.count; if (cnt == 0u) return;\n"
                       "        const Word dr = (tid < cnt) ? Word(s_refill.row_off[tid]) : 0ULL; __syncthreads();\n"
                       "        if (tid == 0u) s_refill.count = 0u; __syncthreads();\n        if (tid < cnt && !local_aborted) consume_row(dr);\n    };\n";
    }
    block_setup += "    Word row_begin = 0ULL, row_end = 0ULL; computeBlockChunk(num_rows, " + string(use_1024 ? "1024ULL" : "256ULL") + ", row_begin, row_end);\n" +
                   string(ctx.use_comp_cache ? "    Word cached_fast_end = 0ULL;\n" : "") + string(can_const_tile ? "    bool cached_all_const = false;\n" : "");
    EmitCommonTilePrologue(ctx, has_in_filt, can_const_tile, tile_setup);
    if (use_refill && ctx.use_comp_cache) {
        const std::size_t rp = tile_setup.find("cached_fast_end = refreshCompCache");
        if (rp != string::npos) tile_setup.replace(rp, 34u, "{ flush_refill(); cached_fast_end = refreshCompCache") , tile_setup.replace(tile_setup.find("s_comp);", rp) + 8u, 0u, " }");
    }

    ctx.row_var = "r"; ctx.in_row_do_loop = true;
    row_body += use_1024 ? "        #pragma unroll 1\n        for (uint32_t u = 0u; u < 4u; ++u) {\n        const Word r = block_row + Word(u) * 256ULL + tid; bool active = (r < row_end) && !local_aborted;\n"
                         : "        const Word r = block_row + tid; bool active = (r < row_end) && !local_aborted;\n";
    if (any_cd) EmitDistinctTileDecls(sink, false, row_body);
    row_body += "        do {\n            if (!active) break;\n";
    if (!ProbeBrick::EmitFiltersAndProbes(ctx, has_in_filt, !any_cd && !any_chk, "active", "            ", row_body, error_out,
            [&](BrickEmitContext &bctx, const string &, const string &ind, string &rb, string &err) -> bool {
        return use_refill ? true : emit_a0_payload(bctx, ind, rb, err);
    })) return false;
    row_body += "        } while (false);\n";
    if (use_refill) {
        row_body += "        { Word _dr = r; if (laneRefillStep(s_refill, active, r, tid, _dr) && !local_aborted) consume_row(_dr); }\n";
    }
    if (any_cd) EmitDistinctTileWarpFlush(sink, false, row_body);
    if (use_1024) row_body += "        }\n";
    ctx.in_row_do_loop = false;
    if (can_const_tile) {
        BrickEmitContext cctx(ir, ctx.dialect);
        cctx.flags = ctx.flags; cctx.use_comp_cache = ctx.use_comp_cache; cctx.smem_comp_cols = ctx.smem_comp_cols;
        cctx.in_list_bitset_ready = ctx.in_list_bitset_ready; cctx.ssa_bitset_hoisted = ctx.ssa_bitset_hoisted;
        cctx.const_div_hoisted = ctx.const_div_hoisted; cctx.force_const_tile = true; cctx.in_row_do_loop = true; cctx.row_var = "block_row";
        string cb;
        if (ir.sip_bloom.enabled != 0u && !HasExplicitSipClause(ir) && !FilterBrick::EmitSipBloom(cctx, "active", "                ", cb)) { error_out = cctx.error; return false; }
        for (std::size_t fi = 0u; fi < ir.filters.size(); ++fi) if (!FilterBrick::EmitFilterClause(cctx, fi, "active", "                ", cb)) { error_out = cctx.error; return false; }
        if (!EmitNonFilteredAggCones(cctx, false, "                ", cb, error_out)) return false;
        cb += "                const Word _nt = block_end - block_row, _my_n = (_nt >> 8u) + ((Word(tid) < (_nt & 255ULL)) ? 1ULL : 0ULL);\n                if (_my_n != 0ULL) {\n";
        for (uint32_t a = 0u; a < sink.num_aggs; ++a) {
            const auto &ag = sink.aggs[a]; const int32_t op = NormalizeAggOp(ag.agg_op); const string id = to_string(a);
            if (op == TENZZA_AGG_OP_COUNT_STAR) { cb += "                    a" + id + "_cnt += _my_n;\n"; continue; }
            const string rn = "r" + to_string(ag.val_reg), ve = rn + ".value";
            cb += "                    if (" + rn + ".valid) {\n";
            if (op == TENZZA_AGG_OP_COUNT) cb += "                        a" + id + "_cnt += _my_n;\n";
            else if (IsNormalizedIntSumOrAvg(op, ag.val_dtype) && IsNarrowIntDType(ag.val_dtype)) {
                const string ty = (IsUnsignedIntDType(ag.val_dtype) || ag.val_dtype == TENZZA_DTYPE_BOOL) ? "Word" : "Int";
                cb += "                        a" + id + "_s += static_cast<" + ty + ">(" + ve + ") * static_cast<" + ty + ">(_my_n); a" + id + "_cnt += _my_n;\n";
            } else if (op == TENZZA_AGG_OP_MIN || op == TENZZA_AGG_OP_MAX) {
                EmitRegAggAccumOne(ag, a, false, false, ve, "                        ", cb);
                cb += "                        a" + id + "_cnt += (_my_n - 1ULL);\n";
            } else {
                cb += "                        for (Word _ci = 0ULL; _ci < _my_n; ++_ci) {\n";
                EmitRegAggAccumOne(ag, a, false, true, ve, "                            ", cb);
                cb += "                        }\n                        if (local_aborted) break;\n";
            }
            cb += "                    }\n";
        }
        cb += "                }\n";
        tile_setup += "        if (cached_all_const) {\n            bool active = !local_aborted;\n            do {\n                if (!active) break;\n" + cb + "            } while (false);\n            continue;\n        }\n";
    }

    if (use_refill) block_finalize += "    if (s_stop == 0u) flush_refill();\n";
    block_finalize += "    if (d_flags) { if (local_ovf) " + ctx.dialect.AtomicOrU32("&d_flags[0]", "1u") + "; if (local_fb) " + ctx.dialect.AtomicOrU32("&d_flags[1]", "1u") + "; }\n    " + ctx.dialect.BlockBarrier() + "\n";
    EmitUngroupedReduceCalls(ctx, "", "d_partials", "    ", block_finalize);
    std::vector<string> params = {
        ctx.dialect.ConstPtr("StageKernelCols") + " d_cols", ctx.dialect.ConstPtr("Word") + " d_consts",
        ctx.dialect.ConstPtr("Word") + " d_in_filter", "Word num_rows", ctx.dialect.GlobalPtr("StageA0Partial") + " d_partials",
        ctx.dialect.GlobalPtr("uint32_t") + " d_flags", ctx.dialect.ConstPtr("uint32_t") + " d_abort_flag",
        ctx.dialect.ConstPtr("Byte") + " d_string_preds"
    };
    if (any_cd) params.push_back(ctx.dialect.ConstPtr("StageAggSoaDev") + " d_distinct_soa");
    ProbeBrick::AppendKernelParamIfNeeded(ctx, params);
    AppendInlineStrPredParamIfNeeded(ctx, params);
    string voids = "    (void)d_consts;\n";
    if (!ir.col_loads.Size()) voids += "    (void)d_cols;\n";
    if (!has_in_filt) voids += "    (void)d_in_filter;\n";
    if (!ir.num_string_preds) voids += "    (void)d_string_preds;\n";
    ctx.sections.custom_kernel_body = AssembleAggKernel(ctx, helpers, params, voids, decls, block_setup, tile_setup, row_body, block_finalize);
    approx_smem_bytes_out = smem_bytes;
    return true;
}

bool EmitGroupedAggSink(BrickEmitContext &ctx, uint32_t &approx_smem_bytes_out, std::string &error_out) {
    if (ctx.dialect.Kind() != DialectKind::CUDA_HIP) { error_out = "GroupedAggSink: requires CUDA_HIP"; return false; }
    if (ctx.ir.sink.kind != StageKind::AGG_GROUPED) { error_out = "GroupedAggSink: requires AGG_GROUPED"; return false; }
    switch (ctx.ir.sink.agg_mode) {
    case StageAggMode::SMEM_HASH:    return EmitHashAggSink(ctx, true, approx_smem_bytes_out, error_out);
    case StageAggMode::GLOBAL_HASH:  return EmitHashAggSink(ctx, false, approx_smem_bytes_out, error_out);
    case StageAggMode::DIRECT_ARRAY: return EmitDirectArrayAggSink(ctx, approx_smem_bytes_out, error_out);
    default: error_out = "GroupedAggSink: unsupported StageAggMode"; return false;
    }
}

bool EmitMultiSink(BrickEmitContext &ctx, uint32_t &approx_smem_bytes_out, std::string &error_out) {
    if (ctx.dialect.Kind() != DialectKind::CUDA_HIP) { error_out = "MultiSink: requires CUDA_HIP"; return false; }
    const StageIR &ir = ctx.ir; const auto &sink = ir.sink;
    if (sink.kind != StageKind::MULTI_SINK || sink.num_sub_sinks < 2u || sink.num_sub_sinks > kStageMaxMultiSinks) {
        error_out = "MultiSink: requires MULTI_SINK with 2..8 sub-sinks"; return false;
    }
    if (!sink.num_aggs || sink.num_aggs > kStageMaxGroupedAggs) { error_out = "MultiSink: num_aggs must be 1..16"; return false; }
    for (uint32_t a = 0u; a < sink.num_aggs; ++a) {
        if (!ValidateAggItem(sink.aggs[a], a, error_out)) return false;
        if (sink.aggs[a].agg_op == TENZZA_AGG_OP_COUNT_DISTINCT) { error_out = "MultiSink: COUNT_DISTINCT unsupported"; return false; }
    }

    std::array<StageSinkSpec, kStageMaxMultiSinks> sub_specs{};
    std::array<StageKeyPackPlan, kStageMaxMultiSinks> sub_kps{};
    bool any_ung = false, any_dir = false, any_hash = false, need_kw[4] = {};
    uint8_t union_k = 0u;
    GroupedAggAnalysis ga{};
    for (uint8_t si = 0u; si < sink.num_sub_sinks; ++si) {
        const auto &sub = sink.sub_sinks[si];
        if (sub.key_mask == 0u) {
            if (sub.agg_mode != StageAggMode::UNGROUPED_A0) { error_out = "MultiSink: ungrouped sub-sink requires UNGROUPED_A0"; return false; }
            any_ung = true; continue;
        }
        if (sub.agg_mode == StageAggMode::UNGROUPED_A0) { error_out = "MultiSink: grouped sub-sink cannot use UNGROUPED_A0"; return false; }
        auto &ss = sub_specs[si]; ss.kind = StageKind::AGG_GROUPED; ss.agg_mode = sub.agg_mode;
        for (uint8_t k = 0u; k < sink.num_keys; ++k) if (sub.key_mask & (1u << k)) {
            const uint8_t dk = ss.num_keys++;
            ss.key_regs[dk] = sink.key_regs[k]; ss.key_dtypes[dk] = sink.key_dtypes[k];
            ss.key_is_dict_u32[dk] = sink.key_is_dict_u32[k]; ss.key_is_short_str128[dk] = sink.key_is_short_str128[k];
        }
        union_k |= sub.key_mask;
        if (sub.agg_mode == StageAggMode::DIRECT_ARRAY) {
            const int32_t kdt = ss.key_dtypes[0]; const bool id = (ss.key_is_dict_u32[0] != 0u);
            if (ss.num_keys != 1u || ss.key_is_short_str128[0] != 0u || (id ? (kdt != TENZZA_DTYPE_U32 && kdt != TENZZA_DTYPE_VARCHAR) : !IsIntLikeDType(kdt))) {
                error_out = "MultiSink: DIRECT_ARRAY sub-sink requires 1 int/DictCodeU32 key"; return false;
            }
            any_dir = true;
        } else if (sub.agg_mode == StageAggMode::GLOBAL_HASH) {
            if (!ComputeStageKeyPackPlan(ss, sub_kps[si], error_out)) return false;
            need_kw[sub_kps[si].key_words] = true; any_hash = true;
            for (uint32_t k = 0u; k < sub_kps[si].num_keys; ++k) {
                const auto &f = sub_kps[si].fields[k];
                if (f.dtype == TENZZA_DTYPE_I128) ctx.flags.wide = true;
                if (f.is_short_str128 != 0u) ctx.flags.short_str128 = true;
                if (f.dtype == TENZZA_DTYPE_F32) ctx.flags.order_key_f32 = ga.need_f32_ord = true;
                if (f.dtype == TENZZA_DTYPE_F64) ctx.flags.order_key_f64 = ga.need_f64_ord = true;
            }
        } else {
            error_out = "MultiSink: sub-sink agg_mode must be UNGROUPED_A0, DIRECT_ARRAY, or GLOBAL_HASH";
            return false;
        }
    }

    const bool has_in_filt = (ir.has_input_filter_bitmask != 0u || sink.has_global_filter_bitmask != 0u);
    ctx.flags.block_chunk = true; ctx.flags.bit_valid |= has_in_filt;
    ctx.flags.atomic_u64 |= (any_dir || any_hash); ctx.flags.hash64 |= any_hash;
    ctx.flags.atomic_acqrel |= (need_kw[2] || need_kw[3]);
    AnalyzeGroupedAggs(ctx, ga);
    bool u_cnt = false, u_i128 = false, u_f64 = false, u_mm = false, u_mm128 = false;
    for (uint32_t a = 0u; a < sink.num_aggs; ++a) {
        const auto &ag = sink.aggs[a]; const int32_t op = NormalizeAggOp(ag.agg_op);
        if (op == TENZZA_AGG_OP_COUNT_STAR || op == TENZZA_AGG_OP_COUNT) u_cnt = true;
        else if (IsNormalizedIntSumOrAvg(op, ag.val_dtype)) u_i128 = true;
        else if (op == TENZZA_AGG_OP_SUM_F64 || op == TENZZA_AGG_OP_AVG) { u_f64 = true; ctx.flags.float_bits |= any_ung; }
        else (ag.val_dtype == TENZZA_DTYPE_I128 ? u_mm128 : u_mm) = true;
    }

    uint32_t smem_bytes = 4u; string in_decls, in_setup, in_reg_loads;
    if (!FilterBrick::EmitBlockSetup(ctx, in_decls, in_setup, in_reg_loads, &smem_bytes)) { error_out = ctx.error; return false; }

    string helpers = "struct StageA0Partial { Word u0, u1, u2, u3; };\n";
    EmitSoaStructs(helpers);
    helpers += "struct StageMultiSubSinkDev { Word *d_ht_k0, *d_ht_k1, *d_ht_k2; uint32_t *d_ht_rep; const StageAggSoaDev *d_soa; StageA0Partial *d_partials; Word ht_cap, direct_min_key, direct_range; uint32_t extra_slots, _pad; };\n"
               "struct StageMultiSinkDev { StageMultiSubSinkDev sinks[8]; };\n";
    if (any_dir || any_hash || (any_ung && u_mm)) EmitOrderHelpers(ga.need_f32_ord, ga.need_f64_ord, helpers);
    if ((any_dir || any_hash) && ga.need_mm128) EmitAtomicMinMaxI128Helper(helpers);
    for (uint8_t kw = 1u; kw <= 3u; ++kw) if (need_kw[kw]) EmitGroupedProbesOnly(kw, false, helpers);
    if (any_ung) EmitReduceA0Helpers(u_cnt, u_i128, u_f64, u_mm, u_mm128, helpers);
    ProbeBrick::EmitHelpersIfNeeded(ctx, helpers);

    string decls, block_setup, tile_setup, row_body, block_finalize;
    if (ctx.use_comp_cache && any_ung) {
        decls += "    union SharedArena { CompCache comp; StageA0Partial part[256]; };\n    " + ctx.dialect.SharedDecl("SharedArena", "s_arena") + "\n    CompCache& s_comp = s_arena.comp; StageA0Partial* s_part = s_arena.part;\n";
        smem_bytes += std::max<uint32_t>(EstimateStageCompCacheSmemBytes(ctx.flags.comp_cfg), 8192u);
    } else {
        if (ctx.use_comp_cache) { decls += "    " + ctx.dialect.SharedDecl("CompCache", "s_comp") + "\n"; smem_bytes += EstimateStageCompCacheSmemBytes(ctx.flags.comp_cfg); }
        if (any_ung) { decls += "    " + ctx.dialect.SharedDecl("StageA0Partial", "s_part", "[256]") + "\n"; smem_bytes += 8192u; }
    }
    decls += "    " + ctx.dialect.SharedDecl("uint32_t", "s_stop") + "\n" + in_decls;

    block_setup += "    const uint32_t tid = " + ctx.dialect.ThreadIdxX() + ";\n" + (ctx.use_comp_cache ? "    initCompCache(s_comp);\n" : "") + "    if (tid == 0u) s_stop = 0u;\n" + in_setup + "    " + ctx.dialect.BlockBarrier() + "\n" + in_reg_loads;
    EmitAggFilterHoists(sink, block_setup);
    for (uint8_t si = 0u; si < sink.num_sub_sinks; ++si) if (!sink.sub_sinks[si].key_mask) EmitRegAggDecls(sink, false, block_setup, "ms" + to_string(si) + "_");
    block_setup += "    bool local_ovf = false, local_fb = false, local_aborted = false;\n";
    if (ga.any_checked_i128) block_setup += "    const Word safe_i128_hi = (num_rows > 0ULL) ? (0x7FFFFFFFFFFFFFFFULL / num_rows) : 0ULL;\n";
    const bool use_1024 = (ctx.flags.comp_cfg.num_dfor == 0u);
    block_setup += "    Word row_begin = 0ULL, row_end = 0ULL; computeBlockChunk(num_rows, " + string(use_1024 ? "1024ULL" : "256ULL") + ", row_begin, row_end);\n" + string(ctx.use_comp_cache ? "    Word cached_fast_end = 0ULL;\n" : "");
    EmitCommonTilePrologue(ctx, has_in_filt, false, tile_setup);

    ctx.row_var = "r"; ctx.in_row_do_loop = true;
    row_body += use_1024 ? "        #pragma unroll 1\n        for (uint32_t u = 0u; u < 4u; ++u) {\n        const Word r = block_row + Word(u) * 256ULL + tid; bool active = (r < row_end) && !local_aborted;\n        do {\n            if (!active) break;\n"
                         : "        const Word r = block_row + tid; bool active = (r < row_end) && !local_aborted;\n        do {\n            if (!active) break;\n";
    if (!ProbeBrick::EmitFiltersAndProbes(ctx, has_in_filt, !ga.any_checked_i128, "active", "            ", row_body, error_out,
            [&](BrickEmitContext &bctx, const string &, const string &ind, string &rb, string &err) -> bool {
        for (uint8_t k = 0u; k < sink.num_keys; ++k) if (union_k & (1u << k)) {
            if (!ComputeBrick::EmitExprCone(bctx, sink.key_regs[k], ind, rb)) { err = bctx.error; return false; }
            rb += ind + "if (r" + to_string(sink.key_regs[k]) + ".failed) { local_ovf = true; local_aborted = true; active = false; break; }\n";
        }
        if (!EmitNonFilteredAggCones(bctx, true, ind, rb, err)) return false;
        for (uint32_t a = 0u; a < sink.num_aggs; ++a) if (sink.aggs[a].has_filter_mask) {
            const auto &ag = sink.aggs[a]; const string id = to_string(a);
            rb += ind + "const bool af" + id + "_ok = bitValid(af" + id + "_bits, r);\n";
            if (ag.agg_op != TENZZA_AGG_OP_COUNT_STAR) {
                const string ty = (ag.val_dtype == TENZZA_DTYPE_VARCHAR) ? "uint32_t" : bctx.dialect.ScalarTypeName(ag.val_dtype);
                rb += ind + "Cell<" + ty + "> af" + id + "_v = missing<" + ty + ">();\n" + ind + "if (af" + id + "_ok) {\n";
                auto sc = bctx.col_loaded, sr = bctx.reg_emitted;
                if (!ComputeBrick::EmitExprCone(bctx, ag.val_reg, ind + "    ", rb)) { err = bctx.error; return false; }
                bctx.col_loaded = std::move(sc); bctx.reg_emitted = std::move(sr);
                const string rn = "r" + to_string(ag.val_reg);
                rb += ind + "    if (" + rn + ".failed) { local_ovf = true; local_aborted = true; active = false; break; }\n";
                if (IsCheckedI128Item(ag)) rb += ind + "    if (" + rn + ".valid) { const Word _vhi = Word(Bits(" + rn + ".value) >> 64u); if ((Int(_vhi) < 0 ? ~_vhi : _vhi) >= safe_i128_hi) { local_fb = true; local_aborted = true; active = false; break; } }\n";
                rb += ind + "    af" + id + "_v = " + rn + ";\n" + ind + "}\n";
            }
        }
        const string fb_ptr = "(d_flags ? &d_flags[1] : nullptr)";
        auto emit_ms_aggs = [&](uint8_t si, bool is_ung, const string &slot_var, const string &aind) {
            const string pfx = "ms" + to_string(si) + "_", soa_p = "ms.d_soa->ptrs[";
            for (uint32_t a = 0u; a < sink.num_aggs; ++a) {
                const auto &ag = sink.aggs[a]; const bool filt = (ag.has_filter_mask != 0u), hv = (ag.agg_op != TENZZA_AGG_OP_COUNT_STAR);
                const string id = to_string(a), src = filt ? ("af" + id + "_v") : ("r" + to_string(ag.val_reg));
                string cond; if (filt) cond += "af" + id + "_ok"; if (hv) cond += (cond.empty() ? "" : " && ") + src + ".valid";
                const string ind2 = cond.empty() ? aind : (aind + "    "), ve = hv ? (src + ".value") : string("1ULL");
                if (!cond.empty()) rb += aind + "if (" + cond + ") {\n";
                if (is_ung) EmitRegAggAccumOne(ag, a, false, false, ve, ind2, rb, pfx);
                else EmitSoaAggUpdateOne(ag, a, false, 0u, "0u", slot_var, ve, ind2, rb, soa_p);
                if (!cond.empty()) rb += aind + "}\n";
            }
        };
        for (uint8_t si = 0u; si < sink.num_sub_sinks; ++si) {
            const auto &sub = sink.sub_sinks[si]; const string sis = to_string(si);
            if (!sub.key_mask) { emit_ms_aggs(si, true, "", ind); continue; }
            rb += ind + "{\n" + ind + "    const StageMultiSubSinkDev& ms = d_msink->sinks[" + sis + "u];\n";
            if (sub.agg_mode == StageAggMode::DIRECT_ARRAY) {
                const auto &ss = sub_specs[si];
                EmitDirectSlotCompute("r" + to_string(ss.key_regs[0]), ss.key_dtypes[0], ss.key_is_dict_u32[0] != 0u, "ms.", "gslot", false, ind + "    ", rb);
                rb += ind + "    if (*reinterpret_cast<const volatile uint32_t*>(&ms.d_ht_rep[gslot]) == 0xFFFFFFFFu && atomicCAS(&ms.d_ht_rep[gslot], 0xFFFFFFFFu, safe_r) == 0xFFFFFFFFu && gslot < uint32_t(ms.ht_cap)) ms.d_ht_k0[gslot] = _enc_k;\n";
            } else {
                const auto &kp = sub_kps[si]; EmitKeyPackCode(sub_specs[si], kp, ind + "    ", rb);
                const string gp = (kp.key_words == 1u) ? ("probeGlobal64(ms.d_ht_k0, ms.d_ht_rep, ms.ht_cap, ms.extra_slots, key64, key_null, uint32_t(r), " + fb_ptr + ")")
                    : (kp.key_words == 2u ? ("probeGlobal128(ms.d_ht_k0, ms.d_ht_k1, ms.d_ht_k2, ms.ht_cap, k0_enc, k1_enc, nmask, uint32_t(r), " + fb_ptr + ")")
                                          : ("probeGlobal192(ms.d_ht_k0, ms.d_ht_k1, ms.d_ht_k2, ms.d_ht_rep, ms.ht_cap, k0_enc, k1_enc, k2_enc, uint32_t(r), " + fb_ptr + ")"));
                rb += ind + "    const uint32_t gslot = " + gp + "; if (gslot == 0xFFFFFFFFu) { local_aborted = true; active = false; break; }\n";
            }
            emit_ms_aggs(si, false, "gslot", ind + "    ");
            rb += ind + "}\n";
        }
        return true;
    })) return false;
    row_body += "        } while (false);\n";
    if (use_1024) row_body += "        }\n";
    ctx.in_row_do_loop = false;

    block_finalize += "    if (d_flags) { if (local_ovf) " + ctx.dialect.AtomicOrU32("&d_flags[0]", "1u") + "; if (local_fb) " + ctx.dialect.AtomicOrU32("&d_flags[1]", "2u") + "; }\n";
    if (any_ung) {
        block_finalize += "    " + ctx.dialect.BlockBarrier() + "\n";
        for (uint8_t si = 0u; si < sink.num_sub_sinks; ++si) if (!sink.sub_sinks[si].key_mask) {
            const string sis = to_string(si);
            block_finalize += "    if (d_msink->sinks[" + sis + "u].d_partials) {\n";
            EmitUngroupedReduceCalls(ctx, "ms" + sis + "_", "d_msink->sinks[" + sis + "u].d_partials", "        ", block_finalize);
            block_finalize += "    }\n";
        }
    }

    std::vector<string> params = {
        ctx.dialect.ConstPtr("StageKernelCols") + " d_cols", ctx.dialect.ConstPtr("Word") + " d_consts",
        ctx.dialect.ConstPtr("Word") + " d_in_filter", "Word num_rows", ctx.dialect.ConstPtr("StageMultiSinkDev") + " d_msink",
        ctx.dialect.GlobalPtr("uint32_t") + " d_flags", ctx.dialect.ConstPtr("uint32_t") + " d_abort_flag", ctx.dialect.ConstPtr("Byte") + " d_string_preds"
    };
    ProbeBrick::AppendKernelParamIfNeeded(ctx, params);
    string voids = "    (void)d_consts;\n";
    if (!ir.col_loads.Size()) voids += "    (void)d_cols;\n";
    if (!has_in_filt) voids += "    (void)d_in_filter;\n";
    if (!ir.num_string_preds) voids += "    (void)d_string_preds;\n";
    ctx.sections.custom_kernel_body = AssembleAggKernel(ctx, helpers, params, voids, decls, block_setup, tile_setup, row_body, block_finalize);
    approx_smem_bytes_out = smem_bytes;
    return true;
}

void RegisterAggStageSinkEmitters(StageEmitter &emitter) {
    emitter.RegisterSinkEmitter(StageKind::AGG_UNGROUPED, EmitUngroupedReduceSink);
    emitter.RegisterSinkEmitter(StageKind::AGG_GROUPED, EmitGroupedAggSink);
    emitter.RegisterSinkEmitter(StageKind::MULTI_SINK, EmitMultiSink);
}

} // namespace tenzza::jit
