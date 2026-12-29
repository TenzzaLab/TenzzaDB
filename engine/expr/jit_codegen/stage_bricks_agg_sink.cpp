// SPDX-License-Identifier: Apache-2.0
// Pure host C++20/C++23 Aggregation Sink Bricks for Modular StageIR JIT:
//   - ComputeStageKeyPackPlan (1..8 keys into 64b/128b/192b, DictCodeU32, float, 1-key I128)
//   - UngroupedReduceSink (AGG_UNGROUPED / UNGROUPED_A0)
//   - SmemHashAggSink     (AGG_GROUPED   / SMEM_HASH)
//   - GlobalHashAggSink   (AGG_GROUPED   / GLOBAL_HASH)
//   - DirectArrayAggSink  (AGG_GROUPED   / DIRECT_ARRAY)
// Zero CUDA/HIP/Metal runtime headers. All -0.0/NaN order helpers come from CudaHipDialect.

#include "expr/jit_codegen/stage_bricks_agg_sink.hpp"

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
constexpr bool IsNumericOrI128DType(int32_t dt) noexcept { return IsIntLikeDType(dt) || IsFloatDType(dt) || dt == TENZZA_DTYPE_I128; }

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

uint32_t EstimateCompCacheSmemBytes(const StageCompEmitConfig &cfg) noexcept {
    if (cfg.smem_comp == 0u) return 0u;
    uint32_t bytes = cfg.smem_comp * 96u + 32u;
    if (cfg.need_rle) bytes += ((cfg.smem_comp < 3u) ? cfg.smem_comp : 3u) * 512u * 10u + cfg.smem_comp * 24u + 32u;
    return bytes;
}

uint32_t ComputeAggMinBlocks(const StageIR &ir, uint32_t num_comp, uint32_t num_aggs) noexcept {
    bool has_wide = false;
    for (const auto &e : ir.col_loads.entries) {
        if (e.dtype == TENZZA_DTYPE_I128) { has_wide = true; break; }
    }
    for (uint32_t a = 0u; a < num_aggs && !has_wide; ++a) {
        if (ir.sink.aggs[a].val_dtype == TENZZA_DTYPE_I128 || ir.sink.aggs[a].out_dtype == TENZZA_DTYPE_I128) has_wide = true;
    }
    return (ir.col_loads.Size() > 8u || num_comp > 4u || has_wide || num_aggs > 6u) ? 2u : 4u;
}

bool HasExplicitSipClause(const StageIR &ir) noexcept {
    for (const auto &f : ir.filters) {
        if (static_cast<StageFilterKind>(f.kind) == StageFilterKind::SIP_BLOOM) return true;
    }
    return false;
}

uint8_t KeyNativeBits(int32_t dt, uint8_t is_dict) noexcept {
    if (is_dict != 0u) return (dt == TENZZA_DTYPE_U32 || dt == TENZZA_DTYPE_VARCHAR) ? 32u : 0u;
    switch (dt) {
    case TENZZA_DTYPE_BOOL: return 1u;
    case TENZZA_DTYPE_I8:  case TENZZA_DTYPE_U8:  return 8u;
    case TENZZA_DTYPE_I16: case TENZZA_DTYPE_U16: return 16u;
    case TENZZA_DTYPE_I32: case TENZZA_DTYPE_U32: case TENZZA_DTYPE_F32: return 32u;
    case TENZZA_DTYPE_I64: case TENZZA_DTYPE_U64: case TENZZA_DTYPE_F64: return 64u;
    case TENZZA_DTYPE_I128: return 128u;
    default: return 0u;
    }
}

bool ValidateAggItem(const StageAggItemSpec &item, uint32_t idx, string &error_out) {
    if (item.val_transform != TENZZA_AGG_VAL_IDENTITY) {
        error_out = "AggSink: unsupported val_transform on agg #" + to_string(idx);
        return false;
    }
    const int32_t op = item.agg_op;
    if (IsCheckedI128Item(item)) {
        const int32_t norm_op = NormalizeAggOp(op);
        if (!IsNormalizedIntSumOrAvg(norm_op, item.val_dtype) || item.val_dtype != TENZZA_DTYPE_I128) {
            error_out = "AggSink: checked I128 agg requires SUM/AVG on I128 val_dtype on agg #" + to_string(idx);
            return false;
        }
    }
    if (op == TENZZA_AGG_OP_COUNT_STAR) return true;
    if (item.has_val == 0u || item.val_reg >= kStageMaxRegs) {
        error_out = "AggSink: missing val_reg on agg #" + to_string(idx);
        return false;
    }
    switch (op) {
    case TENZZA_AGG_OP_COUNT:
        if (!IsNumericOrI128DType(item.val_dtype) && item.val_dtype != TENZZA_DTYPE_VARCHAR) {
            error_out = "AggSink: unsupported COUNT val_dtype on agg #" + to_string(idx);
            return false;
        }
        return true;
    case TENZZA_AGG_OP_SUM_I128:
    case TENZZA_AGG_OP_SUM_CHECKED_I128:
    case TENZZA_AGG_OP_AVG_CHECKED_I128:
        if (!IsIntLikeDType(item.val_dtype) && item.val_dtype != TENZZA_DTYPE_I128) {
            error_out = "AggSink: integer/I128 val_dtype required on agg #" + to_string(idx);
            return false;
        }
        return true;
    case TENZZA_AGG_OP_SUM_F64:
    case TENZZA_AGG_OP_AVG:
    case TENZZA_AGG_OP_MIN:
    case TENZZA_AGG_OP_MAX:
        if (!IsNumericOrI128DType(item.val_dtype)) {
            error_out = "AggSink: unsupported val_dtype on agg #" + to_string(idx);
            return false;
        }
        return true;
    default:
        error_out = "AggSink: unsupported agg_op " + to_string(op) + " on agg #" + to_string(idx);
        return false;
    }
}

uint32_t SmemWordsForAgg(const StageAggItemSpec &item) noexcept {
    const int32_t op = NormalizeAggOp(item.agg_op);
    if (op == TENZZA_AGG_OP_COUNT_STAR || op == TENZZA_AGG_OP_COUNT) return 1u;
    if (IsNormalizedIntSumOrAvg(op, item.val_dtype)) return 4u;
    if (op == TENZZA_AGG_OP_SUM_F64 || op == TENZZA_AGG_OP_AVG) return 2u;
    return (item.val_dtype == TENZZA_DTYPE_I128) ? 4u : 2u;
}

struct GroupedAggAnalysis {
    bool need_f32_ord = false;
    bool need_f64_ord = false;
    bool need_mm128 = false;
    bool any_checked_i128 = false;
    uint32_t smem_wps = 0u;
    std::array<uint32_t, kStageMaxGroupedAggs> smem_offs{};
};

void AnalyzeGroupedAggs(BrickEmitContext &ctx, GroupedAggAnalysis &out) {
    const auto &sink = ctx.ir.sink;
    for (uint32_t a = 0u; a < sink.num_aggs; ++a) {
        const auto &ag = sink.aggs[a];
        const int32_t op = NormalizeAggOp(ag.agg_op);
        out.smem_offs[a] = out.smem_wps;
        out.smem_wps += SmemWordsForAgg(ag);
        if (IsCheckedI128Item(ag)) out.any_checked_i128 = true;
        if (ag.has_filter_mask != 0u) ctx.flags.bit_valid = true;
        if (ag.val_dtype == TENZZA_DTYPE_I128) ctx.flags.wide = true;
        if (IsNormalizedIntSumOrAvg(op, ag.val_dtype)) {
            ctx.flags.atomic_i192 = true;
        } else if (op == TENZZA_AGG_OP_SUM_F64 || op == TENZZA_AGG_OP_AVG) {
            ctx.flags.atomic_f64 = true;
        } else if (op == TENZZA_AGG_OP_MIN || op == TENZZA_AGG_OP_MAX) {
            if (ag.val_dtype == TENZZA_DTYPE_I128) {
                out.need_mm128 = true;
            } else {
                ctx.flags.atomic_minmax = true;
                if (ag.val_dtype == TENZZA_DTYPE_F32) { ctx.flags.order_key_f32 = true; out.need_f32_ord = true; }
                if (ag.val_dtype == TENZZA_DTYPE_F64) { ctx.flags.order_key_f64 = true; out.need_f64_ord = true; }
            }
        }
    }
}

void EmitOrderHelpers(bool need_f32, bool need_f64, string &out) {
    out += "template<class T> __device__ __forceinline__ Word encodeOrder64(T v, int dt) {\n";
    if (need_f32) out += "    if (dt == 8) return Word(floatOrderKey(float(v)));\n";
    if (need_f64) out += "    if (dt == 9) return doubleOrderKey(double(v));\n";
    out += "    if (dt == 10) return (v != 0) ? 1ULL : 0ULL;\n"
           "    if (dt == 0) return Word(Byte(int8_t(v)) ^ 0x80u);\n"
           "    if (dt == 1) return Word(uint16_t(int16_t(v)) ^ 0x8000u);\n"
           "    if (dt == 2) return Word(uint32_t(int32_t(v)) ^ 0x80000000u);\n"
           "    if (dt == 3) return Word(Int(v)) ^ 0x8000000000000000ULL;\n"
           "    return Word(v);\n}\n"
           "template<class T> __device__ __forceinline__ Word encodeMinMaxOrder64(T v, int dt) {\n";
    if (need_f32) out += "    if (dt == 8) return Word(floatMinMaxOrderKey(float(v)));\n";
    if (need_f64) out += "    if (dt == 9) return doubleMinMaxOrderKey(double(v));\n";
    out += "    return encodeOrder64(v, dt);\n}\n";
}

void EmitAtomicMinMaxI128Helper(string &out) {
    out += R"rtc(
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
#else
    const uint32_t lane = threadIdx.x & 31u;
    while (uint32_t m = __ballot_sync(__activemask(), pending ? 1 : 0)) {
        const uint32_t winner = uint32_t(__ffs(static_cast<int>(m)) - 1);
#endif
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
                if (cnt == 0ULL) { __threadfence(); *reinterpret_cast<volatile Word*>(p_cnt) = 1ULL; }
                __threadfence();
            }
            atomicExch(reinterpret_cast<unsigned long long*>(p_lock), 0ULL);
            pending = false;
        }
    }
}
)rtc";
}

void EmitGroupedStructsAndProbes(uint8_t key_words, bool need_smem, uint32_t smem_max_probe, string &out) {
    out += "struct StageAggSoaSlotPtrs { Word *u64_a, *u64_b, *u64_c, *u64_d; double *f64_a; };\n"
           "struct StageAggSoaDev { StageAggSoaSlotPtrs ptrs[8]; };\n";
    if (key_words == 1u) {
        out += R"rtc(
__device__ __noinline__ uint32_t probeGlobal64(Word* d_keys, uint32_t* d_rep, Word ht_cap, uint32_t extra_slots, Word key, bool is_null, uint32_t rrow, uint32_t* d_fb) {
    const uint32_t safe_r = (rrow >= 0xFFFFFFFEu) ? 0xFFFFFFFDu : rrow;
    if (is_null) {
        if (extra_slots < 2u) { if (d_fb) atomicOr(d_fb, 1u); return 0xFFFFFFFFu; }
        const uint32_t ns = uint32_t(ht_cap + 1ULL);
        if (*reinterpret_cast<const volatile uint32_t*>(&d_rep[ns]) == 0xFFFFFFFFu) atomicCAS(&d_rep[ns], 0xFFFFFFFFu, safe_r);
        return ns;
    }
    if (key == ~0ULL) {
        if (extra_slots < 1u) { if (d_fb) atomicOr(d_fb, 1u); return 0xFFFFFFFFu; }
        const uint32_t ss = uint32_t(ht_cap);
        if (*reinterpret_cast<const volatile uint32_t*>(&d_rep[ss]) == 0xFFFFFFFFu) atomicCAS(&d_rep[ss], 0xFFFFFFFFu, safe_r);
        return ss;
    }
    if (ht_cap == 0ULL || (ht_cap & (ht_cap - 1ULL)) != 0ULL) { if (d_fb) atomicOr(d_fb, 1u); return 0xFFFFFFFFu; }
    const Word mask = ht_cap - 1ULL, max_p = (ht_cap < 256ULL) ? ht_cap : 256ULL;
    Word sl = splitMix64(key) & mask;
    #pragma unroll 1
    for (Word st = 0ULL; st < max_p; ++st) {
        const Word cur = *reinterpret_cast<const volatile Word*>(&d_keys[sl]);
        if (cur == key) return uint32_t(sl);
        if (cur == ~0ULL) {
            const Word prev = atomicCasU64(&d_keys[sl], ~0ULL, key);
            if (prev == ~0ULL) { d_rep[sl] = safe_r; return uint32_t(sl); }
            if (prev == key) return uint32_t(sl);
        }
        sl = (sl + 1ULL) & mask;
    }
    if (d_fb) atomicOr(d_fb, 1u);
    return 0xFFFFFFFFu;
}
)rtc";
        if (need_smem) {
            out += "__device__ __forceinline__ uint32_t lookupSmem64(Word* rk, uint32_t* rr, uint32_t scap, uint32_t extra, Word key, bool is_null, uint32_t row) {\n"
                   "    const uint32_t safe_r = (row >= 0xFFFFFFFEu) ? 0xFFFFFFFDu : row;\n"
                   "    if (is_null) { if (extra < 2u) return 0xFFFFFFFFu; const uint32_t ls = scap + 1u; if (*reinterpret_cast<const volatile uint32_t*>(&rr[ls]) == 0xFFFFFFFFu) atomicCAS(&rr[ls], 0xFFFFFFFFu, safe_r); return ls; }\n"
                   "    if (key == ~0ULL) { if (extra < 1u) return 0xFFFFFFFFu; const uint32_t ls = scap; if (*reinterpret_cast<const volatile uint32_t*>(&rr[ls]) == 0xFFFFFFFFu) atomicCAS(&rr[ls], 0xFFFFFFFFu, safe_r); return ls; }\n"
                   "    const uint32_t mask = scap - 1u; uint32_t s = uint32_t(splitMix64(key)) & mask;\n"
                   "    #pragma unroll 1\n    for (uint32_t st = 0u; st < " + to_string(smem_max_probe) + "u; ++st) {\n"
                   "        const Word cur = *reinterpret_cast<const volatile Word*>(&rk[s]);\n"
                   "        if (cur == key) return s;\n"
                   "        if (cur == ~0ULL) { const Word prev = atomicCasU64(&rk[s], ~0ULL, key); if (prev == ~0ULL) { rr[s] = safe_r; return s; } if (prev == key) return s; }\n"
                   "        s = (s + 1u) & mask;\n    }\n    return 0xFFFFFFFFu;\n}\n";
        }
    } else if (key_words == 2u) {
        out += R"rtc(
__device__ __forceinline__ Word hashKey128(Word k0, Word k1, uint32_t nm) {
    const Word h = combineHash64(combineHash64(0x243F6A8885A308D3ULL ^ Word(nm), splitMix64(k0)), splitMix64(k1));
    return h ? h : 1ULL;
}
__device__ __noinline__ uint32_t probeGlobal128(Word* d_ent, Word* d_k0, Word* d_k1, Word ht_cap, Word k0, Word k1, uint32_t nm, uint32_t rrow, uint32_t* d_fb) {
    if (ht_cap == 0ULL || (ht_cap & (ht_cap - 1ULL)) != 0ULL) { if (d_fb) atomicOr(d_fb, 1u); return 0xFFFFFFFFu; }
    const Word h = hashKey128(k0, k1, nm), tag_nm = (((h >> 42u) & 0x3FFFFFULL) << 8u) | Word(nm & 0xFFu), des_pend = (tag_nm << 33u) | Word(rrow);
    const Word mask = ht_cap - 1ULL, max_p = (ht_cap < 256ULL) ? ht_cap : 256ULL;
    Word sl = h & mask; uint32_t matched = 0xFFFFFFFFu, retries = 0u; bool done = false;
    #pragma unroll 1
    for (Word st = 0ULL; st < max_p && !done; ) {
        Word cur = *reinterpret_cast<const volatile Word*>(&d_ent[sl]);
        if (cur == ~0ULL) {
            const Word prev = atomicCasU64(&d_ent[sl], ~0ULL, des_pend);
            if (prev == ~0ULL) { *reinterpret_cast<volatile Word*>(&d_k0[sl]) = k0; *reinterpret_cast<volatile Word*>(&d_k1[sl]) = k1; __threadfence(); atomicOrU64(&d_ent[sl], 1ULL << 32u); matched = uint32_t(sl); done = true; }
            else cur = prev;
        }
        if (!done) {
            if ((cur >> 33u) == tag_nm && ((cur & (1ULL << 32u)) == 0ULL)) cur = atomicAddU64(&d_ent[sl], 0ULL);
            if ((cur & (1ULL << 32u)) != 0ULL) {
                if ((cur >> 33u) == tag_nm) { __threadfence(); if (*reinterpret_cast<const volatile Word*>(&d_k0[sl]) == k0 && *reinterpret_cast<const volatile Word*>(&d_k1[sl]) == k1) { matched = uint32_t(sl); done = true; } }
                if (!done) { sl = (sl + 1ULL) & mask; ++st; retries = 0u; }
            } else if ((cur >> 33u) != tag_nm) { sl = (sl + 1ULL) & mask; ++st; retries = 0u; }
            else if (++retries > 65536u) { if (d_fb) atomicOr(d_fb, 1u); return 0xFFFFFFFFu; }
        }
    }
    if (!done && d_fb) atomicOr(d_fb, 1u);
    return matched;
}
)rtc";
        if (need_smem) {
            out += "__device__ __forceinline__ uint32_t lookupSmem128(Word* re, Word* rk0, Word* rk1, uint32_t scap, Word k0, Word k1, uint32_t nm, uint32_t row) {\n"
                   "    const Word h = hashKey128(k0, k1, nm), tag_nm = (((h >> 42u) & 0x3FFFFFULL) << 8u) | Word(nm & 0xFFu), des_pend = (tag_nm << 33u) | Word(row);\n"
                   "    const uint32_t mask = scap - 1u; uint32_t s = uint32_t(h) & mask;\n"
                   "    #pragma unroll 1\n    for (uint32_t st = 0u; st < " + to_string(smem_max_probe) + "u; ++st) {\n"
                   "        Word cur = *reinterpret_cast<const volatile Word*>(&re[s]); bool claimed = false;\n"
                   "        if (cur == ~0ULL) { const Word prev = atomicCasU64(&re[s], ~0ULL, des_pend); if (prev == ~0ULL) { *reinterpret_cast<volatile Word*>(&rk0[s]) = k0; *reinterpret_cast<volatile Word*>(&rk1[s]) = k1; __threadfence_block(); atomicOrU64(&re[s], 1ULL << 32u); claimed = true; } else cur = prev; }\n"
                   "        if (claimed) return s;\n"
                   "        if ((cur >> 33u) == tag_nm) { if ((cur & (1ULL << 32u)) == 0ULL) cur = *reinterpret_cast<const volatile Word*>(&re[s]); if ((cur & (1ULL << 32u)) != 0ULL) { __threadfence_block(); if (*reinterpret_cast<const volatile Word*>(&rk0[s]) == k0 && *reinterpret_cast<const volatile Word*>(&rk1[s]) == k1) return s; } else return 0xFFFFFFFFu; }\n"
                   "        s = (s + 1u) & mask;\n    }\n    return 0xFFFFFFFFu;\n}\n";
        }
    } else {
        out += R"rtc(
__device__ __forceinline__ Word hashKey192(Word k0, Word k1, Word k2) {
    const Word h = combineHash64(combineHash64(splitMix64(k0), splitMix64(k1)), splitMix64(k2));
    return h ? h : 1ULL;
}
__device__ __noinline__ uint32_t probeGlobal192(Word* d_k0, Word* d_k1, Word* d_k2, uint32_t* d_rep, Word ht_cap, Word k0, Word k1, Word k2, uint32_t rrow, uint32_t* d_fb) {
    if (ht_cap == 0ULL || (ht_cap & (ht_cap - 1ULL)) != 0ULL) { if (d_fb) atomicOr(d_fb, 1u); return 0xFFFFFFFFu; }
    const uint32_t safe_r = (rrow >= 0xFFFFFFFEu) ? 0xFFFFFFFDu : rrow;
    const Word h = hashKey192(k0, k1, k2), mask = ht_cap - 1ULL, max_p = (ht_cap < 256ULL) ? ht_cap : 256ULL;
    Word sl = h & mask; uint32_t matched = 0xFFFFFFFFu, retries = 0u; bool done = false;
    #pragma unroll 1
    for (Word st = 0ULL; st < max_p && !done; ) {
        uint32_t cur = *reinterpret_cast<const volatile uint32_t*>(&d_rep[sl]);
        if (cur == 0xFFFFFFFFu) {
            const uint32_t prev = atomicCAS(&d_rep[sl], 0xFFFFFFFFu, 0xFFFFFFFEu);
            if (prev == 0xFFFFFFFFu) { *reinterpret_cast<volatile Word*>(&d_k0[sl]) = k0; *reinterpret_cast<volatile Word*>(&d_k1[sl]) = k1; *reinterpret_cast<volatile Word*>(&d_k2[sl]) = k2; __threadfence(); atomicExch(&d_rep[sl], safe_r); matched = uint32_t(sl); done = true; }
            else cur = prev;
        }
        if (!done) {
            if (cur == 0xFFFFFFFEu) cur = atomicAdd(&d_rep[sl], 0u);
            if (cur < 0xFFFFFFFEu) {
                __threadfence();
                if (*reinterpret_cast<const volatile Word*>(&d_k0[sl]) == k0 && *reinterpret_cast<const volatile Word*>(&d_k1[sl]) == k1 && *reinterpret_cast<const volatile Word*>(&d_k2[sl]) == k2) { matched = uint32_t(sl); done = true; }
                else { sl = (sl + 1ULL) & mask; ++st; retries = 0u; }
            } else if (++retries > 65536u) { if (d_fb) atomicOr(d_fb, 1u); return 0xFFFFFFFFu; }
        }
    }
    if (!done && d_fb) atomicOr(d_fb, 1u);
    return matched;
}
)rtc";
        if (need_smem) {
            out += "__device__ __forceinline__ uint32_t lookupSmem192(uint32_t* rr, Word* rk0, Word* rk1, Word* rk2, uint32_t scap, Word k0, Word k1, Word k2, uint32_t row) {\n"
                   "    const uint32_t safe_r = (row >= 0xFFFFFFFEu) ? 0xFFFFFFFDu : row, mask = scap - 1u;\n"
                   "    uint32_t s = uint32_t(hashKey192(k0, k1, k2)) & mask;\n"
                   "    #pragma unroll 1\n    for (uint32_t st = 0u; st < " + to_string(smem_max_probe) + "u; ++st) {\n"
                   "        uint32_t cur = *reinterpret_cast<const volatile uint32_t*>(&rr[s]); bool claimed = false;\n"
                   "        if (cur == 0xFFFFFFFFu) { const uint32_t prev = atomicCAS(&rr[s], 0xFFFFFFFFu, 0xFFFFFFFEu); if (prev == 0xFFFFFFFFu) { *reinterpret_cast<volatile Word*>(&rk0[s]) = k0; *reinterpret_cast<volatile Word*>(&rk1[s]) = k1; *reinterpret_cast<volatile Word*>(&rk2[s]) = k2; __threadfence_block(); atomicExch(&rr[s], safe_r); claimed = true; } else cur = prev; }\n"
                   "        if (claimed) return s;\n"
                   "        if (cur == 0xFFFFFFFEu) cur = *reinterpret_cast<const volatile uint32_t*>(&rr[s]);\n"
                   "        if (cur < 0xFFFFFFFEu) { __threadfence_block(); if (*reinterpret_cast<const volatile Word*>(&rk0[s]) == k0 && *reinterpret_cast<const volatile Word*>(&rk1[s]) == k1 && *reinterpret_cast<const volatile Word*>(&rk2[s]) == k2) return s; } else return 0xFFFFFFFFu;\n"
                   "        s = (s + 1u) & mask;\n    }\n    return 0xFFFFFFFFu;\n}\n";
        }
    }
}

void EmitPlaceBitsInWords(const string &fv, uint32_t off, uint32_t bits, const string &ind, string &out) {
    const uint32_t wi = off / 64u, bo = off % 64u;
    if (bo + bits <= 64u) {
        out += ind + "k" + to_string(wi) + "_enc |= " + (bo == 0u ? fv : ("(" + fv + " << " + to_string(bo) + "u)")) + ";\n";
    } else {
        out += ind + "{ const Word _fv = " + fv + "; k" + to_string(wi) + "_enc |= (_fv << " + to_string(bo) +
               "u); k" + to_string(wi + 1u) + "_enc |= (_fv >> " + to_string(64u - bo) + "u); }\n";
    }
}

void EmitKeyPackCode(const StageSinkSpec &sink, const StageKeyPackPlan &plan, const string &ind, string &out) {
    auto key_ok = [&](uint32_t k) -> string {
        const string rn = "r" + to_string(sink.key_regs[k]);
        return (plan.fields[k].is_dict_code != 0u) ? ("(" + rn + ".valid && (uint32_t(" + rn + ".value) != 0xFFFFFFFFu))") : (rn + ".valid");
    };
    auto field_raw = [&](uint32_t k) -> string {
        const auto &f = plan.fields[k];
        const string rv = "r" + to_string(sink.key_regs[k]) + ".value";
        string raw = (f.is_dict_code != 0u)
                         ? ("Word(uint32_t(" + rv + "))")
                         : (f.has_bias != 0u
                                ? ("(" + string(IsSignedIntDType(f.dtype) ? "Word(Int(" : "Word(") + rv + (IsSignedIntDType(f.dtype) ? "))" : ")") + " - " + to_string(f.bias_u64) + "ULL)")
                                : ("encodeOrder64(" + rv + ", " + to_string(f.dtype) + ")"));
        if (f.val_bits < 64u) raw = "(" + raw + " & " + to_string((1ULL << f.val_bits) - 1ULL) + "ULL)";
        return raw;
    };

    if (plan.key_words == 1u) {
        if (plan.single_direct != 0u) {
            out += ind + "const bool key_null = !" + key_ok(0u) + ";\n" +
                   ind + "const Word key64 = key_null ? 0ULL : " + field_raw(0u) + ";\n";
            return;
        }
        out += ind + "const bool key_null = false; Word k0_enc = 0ULL;\n";
        for (uint32_t k = 0u; k < plan.num_keys; ++k) {
            const auto &f = plan.fields[k];
            const string sh = (f.bit_offset == 0u) ? field_raw(k) : ("(" + field_raw(k) + " << " + to_string(f.bit_offset) + "u)");
            if (f.has_null_bit != 0u) out += ind + "if (" + key_ok(k) + ") k0_enc |= " + sh + " | (1ULL << " + to_string(f.null_bit_pos) + "u);\n";
            else out += ind + "k0_enc |= " + sh + ";\n";
        }
        out += ind + "const Word key64 = k0_enc;\n";
        return;
    }
    if (plan.key_words == 2u) {
        out += ind + "uint32_t nmask = 0u; Word k0_enc = 0ULL, k1_enc = 0ULL;\n";
        if (plan.num_keys == 1u && plan.fields[0].dtype == TENZZA_DTYPE_I128) {
            const string rn = "r" + to_string(sink.key_regs[0]);
            out += ind + "if (" + rn + ".valid) { const Bits _kb = Bits(" + rn + ".value); k0_enc = Word(_kb); k1_enc = Word(_kb >> 64u); } else { nmask = 1u; }\n";
            return;
        }
        for (uint32_t k = 0u; k < plan.num_keys; ++k) {
            out += ind + "if (" + key_ok(k) + ") {\n";
            EmitPlaceBitsInWords(field_raw(k), plan.fields[k].bit_offset, plan.fields[k].val_bits, ind + "    ", out);
            out += ind + "} else { nmask |= " + to_string(1u << k) + "u; }\n";
        }
        return;
    }
    out += ind + "Word k0_enc = 0ULL, k1_enc = 0ULL, k2_enc = 0ULL;\n";
    for (uint32_t k = 0u; k < plan.num_keys; ++k) {
        const auto &f = plan.fields[k];
        if (f.has_null_bit != 0u) {
            out += ind + "if (" + key_ok(k) + ") {\n";
            EmitPlaceBitsInWords(field_raw(k), f.bit_offset, f.val_bits, ind + "    ", out);
            out += ind + "    k" + to_string(f.null_bit_pos / 64u) + "_enc |= (1ULL << " + to_string(f.null_bit_pos % 64u) + "u);\n" + ind + "}\n";
        } else {
            out += ind + "if (!" + key_ok(k) + ") { local_fb = true; local_aborted = true; active = false; break; }\n";
            EmitPlaceBitsInWords(field_raw(k), f.bit_offset, f.val_bits, ind, out);
        }
    }
}

// Single DRY SoA aggregate update emitter shared by SmemHashAggSink, GlobalHashAggSink, DirectArrayAggSink.
void EmitSoaAggUpdateOne(const StageAggItemSpec &item, uint32_t a, bool to_smem,
                         uint32_t smem_word_off, uint32_t total_smem_slots,
                         const string &slot_expr, const string &val_expr,
                         const string &ind, string &out) {
    const int32_t op = NormalizeAggOp(item.agg_op);
    const string ptr = "d_soa->ptrs[" + to_string(a) + "u]";
    auto aw = [&](uint32_t wi, const char *gf) -> string {
        return to_smem ? ("&s_pool[" + to_string((smem_word_off + wi) * total_smem_slots) + "u + " + slot_expr + "]")
                       : ("&" + ptr + "." + gf + "[" + slot_expr + "]");
    };
    if (op == TENZZA_AGG_OP_COUNT_STAR || op == TENZZA_AGG_OP_COUNT) {
        out += ind + "atomicAddU64(" + aw(0u, "u64_a") + ", 1ULL);\n";
        return;
    }
    if (IsNormalizedIntSumOrAvg(op, item.val_dtype)) {
        if (item.val_dtype == TENZZA_DTYPE_I128) {
            out += ind + "{ const Bits _vb = Bits(" + val_expr + "); const Word _lo = Word(_vb); const Int _hi = Int(Word(_vb >> 64u));\n";
        } else {
            const bool is_u = IsUnsignedIntDType(item.val_dtype) || item.val_dtype == TENZZA_DTYPE_BOOL;
            out += ind + "{ const Word _lo = " + (is_u ? ("Word(" + val_expr + ")") : ("Word(Int(" + val_expr + "))")) +
                   "; const Int _hi = " + string(is_u ? "0LL" : "(Int(_lo) < 0 ? -1LL : 0LL)") + ";\n";
        }
        out += ind + "  atomicAddI192(" + aw(0u, "u64_a") + ", " + aw(1u, "u64_b") + ", " + aw(2u, "u64_c") +
               ", _lo, _hi, (_hi < 0) ? ~0ULL : 0ULL); atomicAddU64(" + aw(3u, "u64_d") + ", 1ULL); }\n";
        return;
    }
    if (op == TENZZA_AGG_OP_SUM_F64 || op == TENZZA_AGG_OP_AVG) {
        const string dv = (item.val_dtype == TENZZA_DTYPE_I128) ? ("wideToDouble(" + val_expr + ")") : ("static_cast<double>(" + val_expr + ")");
        const string fp = to_smem ? ("reinterpret_cast<double*>(&s_pool[" + to_string(smem_word_off * total_smem_slots) + "u + " + slot_expr + "])")
                                  : ("&" + ptr + ".f64_a[" + slot_expr + "]");
        out += ind + "atomicAddF64(" + fp + ", " + dv + "); atomicAddU64(" + aw(1u, "u64_b") + ", 1ULL);\n";
        return;
    }
    const bool is_min = (op == TENZZA_AGG_OP_MIN);
    if (item.val_dtype == TENZZA_DTYPE_I128) {
        out += ind + "{ const Bits _vb = Bits(" + val_expr + "); atomicMinMaxI128(" + aw(0u, "u64_a") + ", " +
               aw(1u, "u64_b") + ", " + aw(2u, "u64_c") + ", " + aw(3u, "u64_d") + ", Word(_vb), Int(Word(_vb >> 64u)), " +
               string(is_min ? "true" : "false") + "); }\n";
    } else {
        const string cp = aw(1u, "u64_b");
        out += ind + "{ " + string(is_min ? "atomicMinU64(" : "atomicMaxU64(") + aw(0u, "u64_a") +
               ", encodeMinMaxOrder64(" + val_expr + ", " + to_string(item.val_dtype) +
               ")); if (*reinterpret_cast<const volatile Word*>(" + cp + ") == 0ULL) atomicAddU64(" + cp + ", 1ULL); }\n";
    }
}

void EmitCommonTilePrologue(const BrickEmitContext &ctx, bool has_in_filt, string &out) {
    const string bar = ctx.dialect.BlockBarrier();
    out += "        if ((tile_iter & 15u) == 0u) {\n            " + bar + "\n"
           "            if (tid == 0u) {\n"
           "                uint32_t ab = (d_abort_flag && *reinterpret_cast<const volatile uint32_t*>(d_abort_flag)) ? 1u : 0u;\n"
           "                if (d_flags) ab |= *reinterpret_cast<const volatile uint32_t*>(&d_flags[0]) | *reinterpret_cast<const volatile uint32_t*>(&d_flags[1]);\n"
           "                if (ab != 0u) s_stop = 1u;\n            }\n            " + bar + "\n"
           "            if (s_stop != 0u) { local_aborted = true; break; }\n        }\n"
           "        const Word block_end = (block_row + 256ULL < row_end) ? (block_row + 256ULL) : row_end;\n";
    if (has_in_filt) {
        out += "        if (d_in_filter) {\n"
               "            const Word w0 = block_row >> 6u, we = (block_end + 63ULL) >> 6u; Word any_b = 0ULL;\n"
               "            #pragma unroll 1\n            for (Word w = w0; w < we; ++w) any_b |= d_in_filter[w];\n"
               "            if (any_b == 0ULL) continue;\n        }\n";
    }
    if (ctx.use_comp_cache) {
        out += "        if (block_end > cached_fast_end) cached_fast_end = refreshCompCache(d_cols->d_comp, block_row, block_end - 1ULL, s_comp);\n";
    }
}

bool EmitRowFilters(BrickEmitContext &ctx, bool has_in_filt, const string &ind, string &out, string &error_out) {
    if (has_in_filt) out += ind + "if (d_in_filter && !bitValid(d_in_filter, r)) { active = false; break; }\n";
    if (ctx.ir.sip_bloom.enabled != 0u && !HasExplicitSipClause(ctx.ir)) {
        if (!FilterBrick::EmitSipBloom(ctx, "active", ind, out)) { error_out = ctx.error; return false; }
    }
    for (std::size_t fi = 0u; fi < ctx.ir.filters.size(); ++fi) {
        if (!FilterBrick::EmitFilterClause(ctx, fi, "active", ind, out)) { error_out = ctx.error; return false; }
    }
    return true;
}

void EmitAggFilterHoists(const StageSinkSpec &sink, string &out) {
    for (uint32_t a = 0u; a < sink.num_aggs; ++a) {
        if (sink.aggs[a].has_filter_mask != 0u) {
            const string idx = to_string(sink.aggs[a].filter_mask_idx);
            out += "    const Word* __restrict__ af" + to_string(a) +
                   "_bits = (d_cols && d_cols->d_agg_filter && " + idx +
                   "u < d_cols->num_agg_filters) ? d_cols->d_agg_filter[" + idx + "u] : nullptr;\n";
        }
    }
}

bool EmitGroupedAggUpdates(BrickEmitContext &ctx, bool has_smem_path,
                           const std::array<uint32_t, kStageMaxGroupedAggs> &smem_offs,
                           uint32_t total_smem_slots, const string &smem_slot_var,
                           const string &global_slot_var, const string &ind,
                           string &out, string &error_out) {
    const auto &sink = ctx.ir.sink;
    for (uint32_t a = 0u; a < sink.num_aggs; ++a) {
        const auto &ag = sink.aggs[a];
        if (ag.has_filter_mask != 0u || ag.agg_op == TENZZA_AGG_OP_COUNT_STAR) continue;
        if (!ComputeBrick::EmitExprCone(ctx, ag.val_reg, ind, out)) { error_out = ctx.error; return false; }
        out += ind + "if (r" + to_string(ag.val_reg) + ".failed) { local_ovf = true; local_aborted = true; active = false; break; }\n";
    }
    for (uint32_t a = 0u; a < sink.num_aggs; ++a) {
        const auto &ag = sink.aggs[a];
        const bool filtered = (ag.has_filter_mask != 0u);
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
        const string rn = has_val ? ("r" + to_string(ag.val_reg)) : string();
        const string ind2 = has_val ? (ind1 + "    ") : ind1;
        if (has_val) out += ind1 + "if (" + rn + ".valid) {\n";
        const string ve = has_val ? (rn + ".value") : string("1ULL");
        if (IsCheckedI128Item(ag)) {
            out += ind2 + "{ const Word _vhi = Word(Bits(" + ve + ") >> 64u); if ((Int(_vhi) < 0 ? ~_vhi : _vhi) >= safe_i128_hi) { local_fb = true; local_aborted = true; active = false; break; } }\n";
        }
        if (has_smem_path) {
            out += ind2 + "if (in_smem) {\n";
            EmitSoaAggUpdateOne(ag, a, true, smem_offs[a], total_smem_slots, smem_slot_var, ve, ind2 + "    ", out);
            out += ind2 + "} else {\n";
            EmitSoaAggUpdateOne(ag, a, false, 0u, 0u, global_slot_var, ve, ind2 + "    ", out);
            out += ind2 + "}\n";
        } else {
            EmitSoaAggUpdateOne(ag, a, false, 0u, 0u, global_slot_var, ve, ind2, out);
        }
        if (has_val) out += ind1 + "}\n";
        if (filtered) { out += ind + "}\n"; ctx.col_loaded = std::move(saved_cols); ctx.reg_emitted = std::move(saved_regs); }
    }
    return true;
}

string AssembleAggKernel(const BrickEmitContext &ctx, const string &helpers,
                         const std::vector<string> &params, const string &unused_voids,
                         const string &decls, const string &block_setup,
                         const string &tile_setup, const string &row_body,
                         const string &block_finalize) {
    const uint32_t min_blocks = ComputeAggMinBlocks(ctx.ir, ctx.num_comp_cols, ctx.ir.sink.num_aggs);
    string k = helpers + ctx.dialect.KernelEntryHeader(ctx.entry_name, ctx.block_threads, min_blocks, params);
    k += unused_voids + decls + block_setup;
    k += "    uint32_t tile_iter = 0u;\n"
         "    for (Word block_row = row_begin; block_row < row_end; block_row += 256ULL, ++tile_iter) {\n";
    k += tile_setup + row_body + "    }\n" + block_finalize + "}\n";
    return k;
}

bool PackMultiKeyFieldsIntoWords(const StageSinkSpec &sink, const uint8_t vbits[kStageMaxKeys],
                                 uint32_t num_words, bool pack_null_bits, StageKeyPackPlan &plan_out) {
    uint32_t order[kStageMaxKeys]{};
    for (uint32_t k = 0u; k < sink.num_keys; ++k) order[k] = k;
    std::stable_sort(order, order + sink.num_keys, [&](uint32_t a, uint32_t b) { return vbits[a] > vbits[b]; });
    uint32_t used[3] = {0u, 0u, 0u};
    uint8_t placed[kStageMaxKeys]{}, placed_null[kStageMaxKeys]{};
    bool ffd_ok = true;
    for (uint32_t i = 0u; i < sink.num_keys && ffd_ok; ++i) {
        const uint32_t k = order[i];
        bool placed_k = false;
        for (uint32_t w = 0u; w < num_words; ++w) {
            if (used[w] + vbits[k] <= 64u) { placed[k] = static_cast<uint8_t>(w * 64u + used[w]); used[w] += vbits[k]; placed_k = true; break; }
        }
        if (!placed_k) ffd_ok = false;
    }
    if (ffd_ok && pack_null_bits) {
        for (uint32_t k = 0u; k < sink.num_keys && ffd_ok; ++k) {
            bool placed_n = false;
            for (uint32_t w = 0u; w < num_words; ++w) {
                if (used[w] < 64u) { placed_null[k] = static_cast<uint8_t>(w * 64u + used[w]); ++used[w]; placed_n = true; break; }
            }
            if (!placed_n) ffd_ok = false;
        }
    }
    if (!ffd_ok) {
        uint8_t bit = 0u;
        for (uint32_t k = 0u; k < sink.num_keys; ++k) {
            placed[k] = bit; bit = static_cast<uint8_t>(bit + vbits[k]);
            if (pack_null_bits) placed_null[k] = bit++;
        }
    }
    for (uint32_t k = 0u; k < sink.num_keys; ++k) {
        auto &f = plan_out.fields[k];
        f.dtype = sink.key_dtypes[k]; f.val_bits = vbits[k]; f.bit_offset = placed[k];
        f.has_null_bit = pack_null_bits ? 1u : 0u; f.null_bit_pos = pack_null_bits ? placed_null[k] : 0u;
        f.is_dict_code = (sink.key_is_dict_u32[k] != 0u) ? 1u : 0u;
        f.requires_rep_gather = IsFloatDType(f.dtype) ? 1u : 0u;
    }
    return true;
}

bool EmitDirectArrayAggSink(BrickEmitContext &ctx, uint32_t &approx_smem_bytes_out, string &error_out) {
    const StageIR &ir = ctx.ir;
    const auto &sink = ir.sink;
    if (sink.num_keys != 1u) { error_out = "DirectArrayAggSink: requires exactly 1 grouped key"; return false; }
    if (sink.num_aggs > kStageMaxGroupedAggs) { error_out = "DirectArrayAggSink: num_aggs exceeds 8"; return false; }
    const int32_t kdt = sink.key_dtypes[0];
    const bool is_dict = (sink.key_is_dict_u32[0] != 0u);
    if (is_dict ? (kdt != TENZZA_DTYPE_U32 && kdt != TENZZA_DTYPE_VARCHAR) : !IsIntLikeDType(kdt)) {
        error_out = "DirectArrayAggSink: requires bounded integer or DictCodeU32 key";
        return false;
    }
    for (uint32_t a = 0u; a < sink.num_aggs; ++a) if (!ValidateAggItem(sink.aggs[a], a, error_out)) return false;

    const bool has_in_filt = (ir.has_input_filter_bitmask != 0u || sink.has_global_filter_bitmask != 0u);
    ctx.flags.block_chunk = true; ctx.flags.atomic_u64 = true;
    if (has_in_filt) ctx.flags.bit_valid = true;
    GroupedAggAnalysis ga{};
    AnalyzeGroupedAggs(ctx, ga);

    uint32_t smem_bytes = 4u;
    string in_decls, in_setup, in_reg_loads;
    if (!FilterBrick::EmitBlockSetup(ctx, in_decls, in_setup, in_reg_loads, &smem_bytes)) { error_out = ctx.error; return false; }

    string helpers;
    EmitOrderHelpers(ga.need_f32_ord, ga.need_f64_ord, helpers);
    if (ga.need_mm128) EmitAtomicMinMaxI128Helper(helpers);
    helpers += "struct StageAggSoaSlotPtrs { Word *u64_a, *u64_b, *u64_c, *u64_d; double *f64_a; };\n"
               "struct StageAggSoaDev { StageAggSoaSlotPtrs ptrs[8]; };\n";

    string decls, block_setup, tile_setup, row_body, block_finalize;
    if (ctx.use_comp_cache) { decls += "    " + ctx.dialect.SharedDecl("CompCache", "s_comp") + "\n"; smem_bytes += EstimateCompCacheSmemBytes(ctx.flags.comp_cfg); }
    decls += "    " + ctx.dialect.SharedDecl("uint32_t", "s_stop") + "\n" + in_decls;

    block_setup += "    const uint32_t tid = " + ctx.dialect.ThreadIdxX() + ";\n";
    if (ctx.use_comp_cache) block_setup += "    initCompCache(s_comp);\n";
    block_setup += "    if (tid == 0u) s_stop = 0u;\n" + in_setup + "    " + ctx.dialect.BlockBarrier() + "\n" + in_reg_loads;
    EmitAggFilterHoists(sink, block_setup);
    block_setup += "    bool local_ovf = false, local_fb = false, local_aborted = false;\n";
    if (ga.any_checked_i128) {
        block_setup += "    const Word safe_i128_hi = (num_rows > 0ULL) ? (0x7FFFFFFFFFFFFFFFULL / num_rows) : 0ULL;\n";
    }
    block_setup += "    Word row_begin = 0ULL, row_end = 0ULL; computeBlockChunk(num_rows, 256ULL, row_begin, row_end);\n";
    if (ctx.use_comp_cache) block_setup += "    Word cached_fast_end = 0ULL;\n";
    EmitCommonTilePrologue(ctx, has_in_filt, tile_setup);

    ctx.row_var = "r"; ctx.in_row_do_loop = true;
    row_body += "        const Word r = block_row + tid; bool active = (r < row_end) && !local_aborted;\n"
                "        do {\n            if (!active) break;\n";
    if (!EmitRowFilters(ctx, has_in_filt, "            ", row_body, error_out)) return false;
    if (!ComputeBrick::EmitExprCone(ctx, sink.key_regs[0], "            ", row_body)) { error_out = ctx.error; return false; }
    const string kr = "r" + to_string(sink.key_regs[0]);
    row_body += "            if (" + kr + ".failed) { local_ovf = true; local_aborted = true; active = false; break; }\n";
    row_body += "            const bool k_ok = " + (is_dict ? (kr + ".valid && (uint32_t(" + kr + ".value) != 0xFFFFFFFFu)") : (kr + ".valid")) + ";\n";
    row_body += "            const uint32_t safe_r = (r >= 0xFFFFFFFEULL) ? 0xFFFFFFFDu : uint32_t(r);\n"
                "            uint32_t slot = 0u;\n"
                "            if (!k_ok) {\n"
                "                if (extra_slots < 2u || ht_cap >= 0xFFFFFFFEULL) { local_fb = true; local_aborted = true; active = false; break; }\n"
                "                slot = uint32_t(ht_cap + 1ULL);\n"
                "                if (*reinterpret_cast<const volatile uint32_t*>(&d_ht_rep[slot]) == 0xFFFFFFFFu) atomicCAS(&d_ht_rep[slot], 0xFFFFFFFFu, safe_r);\n"
                "            } else {\n";
    if (IsSignedIntDType(kdt) && !is_dict) {
        row_body += "                const Int _sv = Int(" + kr + ".value), _min_s = Int(direct_min_key);\n"
                    "                if (_sv < _min_s) { local_fb = true; local_aborted = true; active = false; break; }\n"
                    "                const Word _off = Word(_sv) - Word(_min_s);\n";
    } else {
        const string uv_expr = is_dict ? ("Word(uint32_t(" + kr + ".value))")
                                       : ((kdt == TENZZA_DTYPE_BOOL) ? ("Word(" + kr + ".value != 0)") : ("Word(" + kr + ".value)"));
        row_body += "                const Word _uv = " + uv_expr + ";\n"
                    "                if (_uv < direct_min_key) { local_fb = true; local_aborted = true; active = false; break; }\n"
                    "                const Word _off = _uv - direct_min_key;\n";
    }
    const string enc_k = is_dict ? ("Word(uint32_t(" + kr + ".value))") : ("encodeOrder64(" + kr + ".value, " + to_string(kdt) + ")");
    row_body += "                const Word _enc_k = " + enc_k + ";\n"
                "                if (_off >= direct_range || _off >= ht_cap || _off > 0xFFFFFFFEULL) { local_fb = true; local_aborted = true; active = false; break; }\n"
                "                if (_enc_k == ~0ULL) {\n"
                "                    if (extra_slots < 1u || ht_cap >= 0xFFFFFFFFULL) { local_fb = true; local_aborted = true; active = false; break; }\n"
                "                    slot = uint32_t(ht_cap);\n"
                "                    if (*reinterpret_cast<const volatile uint32_t*>(&d_ht_rep[slot]) == 0xFFFFFFFFu) atomicCAS(&d_ht_rep[slot], 0xFFFFFFFFu, safe_r);\n"
                "                } else {\n"
                "                    slot = uint32_t(_off);\n"
                "                    if (*reinterpret_cast<const volatile uint32_t*>(&d_ht_rep[slot]) == 0xFFFFFFFFu) {\n"
                "                        if (atomicCAS(&d_ht_rep[slot], 0xFFFFFFFFu, safe_r) == 0xFFFFFFFFu) d_ht_k0[slot] = _enc_k;\n"
                "                    }\n"
                "                }\n            }\n";
    if (!EmitGroupedAggUpdates(ctx, false, ga.smem_offs, 0u, "", "slot", "            ", row_body, error_out)) return false;
    row_body += "        } while (false);\n";
    ctx.in_row_do_loop = false;

    block_finalize = "    if (d_flags) { if (local_ovf) " + ctx.dialect.AtomicOrU32("&d_flags[0]", "1u") +
                     "; if (local_fb) " + ctx.dialect.AtomicOrU32("&d_flags[1]", "1u") + "; }\n";
    std::vector<string> params = {
        ctx.dialect.ConstPtr("StageKernelCols") + " d_cols", ctx.dialect.ConstPtr("Word") + " d_consts",
        ctx.dialect.ConstPtr("Word") + " d_in_filter", "Word num_rows",
        ctx.dialect.GlobalPtr("Word") + " d_ht_k0", ctx.dialect.GlobalPtr("uint32_t") + " d_ht_rep",
        ctx.dialect.ConstPtr("StageAggSoaDev") + " d_soa", "Word ht_cap", "uint32_t extra_slots",
        "Word direct_min_key", "Word direct_range",
        ctx.dialect.GlobalPtr("uint32_t") + " d_flags", ctx.dialect.ConstPtr("uint32_t") + " d_abort_flag",
        ctx.dialect.ConstPtr("Byte") + " d_string_preds"
    };
    string voids = "    (void)d_consts;\n";
    if (ir.col_loads.Size() == 0u) voids += "    (void)d_cols;\n";
    if (!has_in_filt) voids += "    (void)d_in_filter;\n";
    if (sink.num_aggs == 0u) voids += "    (void)d_soa;\n";
    if (ir.num_string_preds == 0u) voids += "    (void)d_string_preds;\n";

    ctx.sections.custom_kernel_body = AssembleAggKernel(ctx, helpers, params, voids, decls, block_setup, tile_setup, row_body, block_finalize);
    approx_smem_bytes_out = smem_bytes;
    return true;
}

bool EmitHashAggSink(BrickEmitContext &ctx, bool use_smem, uint32_t &approx_smem_bytes_out, string &error_out) {
    const StageIR &ir = ctx.ir;
    const auto &sink = ir.sink;
    if (sink.num_aggs > kStageMaxGroupedAggs) { error_out = "HashAggSink: num_aggs exceeds 8"; return false; }
    StageKeyPackPlan plan{};
    if (!ComputeStageKeyPackPlan(sink, plan, error_out)) return false;
    for (uint32_t a = 0u; a < sink.num_aggs; ++a) if (!ValidateAggItem(sink.aggs[a], a, error_out)) return false;

    const bool has_in_filt = (ir.has_input_filter_bitmask != 0u || sink.has_global_filter_bitmask != 0u);
    ctx.flags.block_chunk = true; ctx.flags.hash64 = true; ctx.flags.atomic_u64 = true;
    if (has_in_filt) ctx.flags.bit_valid = true;

    GroupedAggAnalysis ga{};
    for (uint32_t k = 0u; k < plan.num_keys; ++k) {
        const int32_t kdt = plan.fields[k].dtype;
        if (kdt == TENZZA_DTYPE_I128) ctx.flags.wide = true;
        if (kdt == TENZZA_DTYPE_F32) { ctx.flags.order_key_f32 = true; ga.need_f32_ord = true; }
        if (kdt == TENZZA_DTYPE_F64) { ctx.flags.order_key_f64 = true; ga.need_f64_ord = true; }
    }
    AnalyzeGroupedAggs(ctx, ga);

    uint32_t fixed_smem = 4u;
    string in_decls, in_setup, in_reg_loads;
    if (!FilterBrick::EmitBlockSetup(ctx, in_decls, in_setup, in_reg_loads, &fixed_smem)) { error_out = ctx.error; return false; }
    if (ctx.use_comp_cache) fixed_smem += EstimateCompCacheSmemBytes(ctx.flags.comp_cfg);

    uint32_t smem_cap = 0u, total_smem_slots = 0u, smem_ht_bytes = 0u;
    const uint32_t smem_extra = (plan.key_words == 1u) ? static_cast<uint32_t>(plan.extra_slots) : 0u;
    if (use_smem) {
        constexpr uint32_t kBudgetBytes = 36864u;
        const uint32_t key_bps = (plan.key_words == 1u) ? 12u : (plan.key_words == 2u ? 24u : 28u);
        for (uint32_t cand : {256u, 128u, 64u, 32u, 16u}) {
            const uint32_t ts = cand + smem_extra;
            const uint64_t kb = (plan.key_words == 1u) ? (uint64_t(cand) * 8ULL + uint64_t(ts) * 4ULL) : (uint64_t(ts) * key_bps);
            const uint64_t pb = uint64_t(ts) * uint64_t(ga.smem_wps) * 8ULL;
            if (fixed_smem + kb + pb <= kBudgetBytes) { smem_cap = cand; total_smem_slots = ts; smem_ht_bytes = static_cast<uint32_t>(kb + pb); break; }
        }
        if (smem_cap == 0u) { error_out = "SmemHashAggSink: SMEM budget exceeded for requested layout"; return false; }
    }

    string helpers;
    EmitOrderHelpers(ga.need_f32_ord, ga.need_f64_ord, helpers);
    if (ga.need_mm128) EmitAtomicMinMaxI128Helper(helpers);
    EmitGroupedStructsAndProbes(plan.key_words, use_smem, (smem_cap < 16u) ? smem_cap : 16u, helpers);

    const uint32_t pool_words = total_smem_slots * ga.smem_wps;
    string decls, block_setup, tile_setup, row_body, block_finalize;
    if (ctx.use_comp_cache) decls += "    " + ctx.dialect.SharedDecl("CompCache", "s_comp") + "\n";
    if (use_smem) {
        const string ts_s = "[" + to_string(total_smem_slots) + "]";
        if (plan.key_words == 1u) {
            decls += "    " + ctx.dialect.SharedDecl("Word", "s_keys", "[" + to_string(smem_cap) + "]") + "\n"
                     "    " + ctx.dialect.SharedDecl("uint32_t", "s_rep", ts_s) + "\n";
        } else if (plan.key_words == 2u) {
            decls += "    " + ctx.dialect.SharedDecl("Word", "s_ent", ts_s) + "\n"
                     "    " + ctx.dialect.SharedDecl("Word", "s_k0", ts_s) + "\n"
                     "    " + ctx.dialect.SharedDecl("Word", "s_k1", ts_s) + "\n";
        } else {
            decls += "    " + ctx.dialect.SharedDecl("Word", "s_k0", ts_s) + "\n"
                     "    " + ctx.dialect.SharedDecl("Word", "s_k1", ts_s) + "\n"
                     "    " + ctx.dialect.SharedDecl("Word", "s_k2", ts_s) + "\n"
                     "    " + ctx.dialect.SharedDecl("uint32_t", "s_rep", ts_s) + "\n";
        }
        if (pool_words > 0u) decls += "    " + ctx.dialect.SharedDecl("Word", "s_pool", "[" + to_string(pool_words) + "]") + "\n";
    }
    decls += "    " + ctx.dialect.SharedDecl("uint32_t", "s_stop") + "\n" + in_decls;

    block_setup += "    const uint32_t tid = " + ctx.dialect.ThreadIdxX() + ";\n";
    if (ctx.use_comp_cache) block_setup += "    initCompCache(s_comp);\n";
    block_setup += "    if (tid == 0u) s_stop = 0u;\n";
    if (use_smem) {
        if (plan.key_words == 1u) {
            block_setup += "    for (uint32_t i = tid; i < " + to_string(smem_cap) + "u; i += 256u) s_keys[i] = ~0ULL;\n"
                           "    for (uint32_t i = tid; i < " + to_string(total_smem_slots) + "u; i += 256u) s_rep[i] = 0xFFFFFFFFu;\n";
        } else if (plan.key_words == 2u) {
            block_setup += "    for (uint32_t i = tid; i < " + to_string(total_smem_slots) + "u; i += 256u) s_ent[i] = ~0ULL;\n";
        } else {
            block_setup += "    for (uint32_t i = tid; i < " + to_string(total_smem_slots) + "u; i += 256u) s_rep[i] = 0xFFFFFFFFu;\n";
        }
        for (uint32_t a = 0u; a < sink.num_aggs; ++a) {
            const auto &ag = sink.aggs[a];
            const bool is_min64 = (NormalizeAggOp(ag.agg_op) == TENZZA_AGG_OP_MIN && ag.val_dtype != TENZZA_DTYPE_I128);
            for (uint32_t w = 0u; w < SmemWordsForAgg(ag); ++w) {
                block_setup += "    for (uint32_t i = tid; i < " + to_string(total_smem_slots) + "u; i += 256u) s_pool[" +
                               to_string((ga.smem_offs[a] + w) * total_smem_slots) + "u + i] = " + string((is_min64 && w == 0u) ? "~0ULL" : "0ULL") + ";\n";
            }
        }
    }
    block_setup += in_setup + "    " + ctx.dialect.BlockBarrier() + "\n" + in_reg_loads;
    EmitAggFilterHoists(sink, block_setup);
    block_setup += "    bool local_ovf = false, local_fb = false, local_aborted = false;\n";
    if (ga.any_checked_i128) {
        block_setup += "    const Word safe_i128_hi = (num_rows > 0ULL) ? (0x7FFFFFFFFFFFFFFFULL / num_rows) : 0ULL;\n";
    }
    block_setup += "    Word row_begin = 0ULL, row_end = 0ULL; computeBlockChunk(num_rows, 256ULL, row_begin, row_end);\n";
    if (ctx.use_comp_cache) block_setup += "    Word cached_fast_end = 0ULL;\n";
    EmitCommonTilePrologue(ctx, has_in_filt, tile_setup);

    ctx.row_var = "r"; ctx.in_row_do_loop = true;
    row_body += "        const Word r = block_row + tid; bool active = (r < row_end) && !local_aborted;\n"
                "        do {\n            if (!active) break;\n";
    if (!EmitRowFilters(ctx, has_in_filt, "            ", row_body, error_out)) return false;
    for (uint32_t k = 0u; k < plan.num_keys; ++k) {
        if (!ComputeBrick::EmitExprCone(ctx, sink.key_regs[k], "            ", row_body)) { error_out = ctx.error; return false; }
        row_body += "            if (r" + to_string(sink.key_regs[k]) + ".failed) { local_ovf = true; local_aborted = true; active = false; break; }\n";
    }
    EmitKeyPackCode(sink, plan, "            ", row_body);

    const string fb_ptr = "(d_flags ? &d_flags[1] : nullptr)";
    const string gprobe = (plan.key_words == 1u)
                              ? ("probeGlobal64(d_ht_k0, d_ht_rep, ht_cap, extra_slots, key64, key_null, uint32_t(r), " + fb_ptr + ")")
                              : (plan.key_words == 2u
                                     ? ("probeGlobal128(d_ht_k0, d_ht_k1, d_ht_k2, ht_cap, k0_enc, k1_enc, nmask, uint32_t(r), " + fb_ptr + ")")
                                     : ("probeGlobal192(d_ht_k0, d_ht_k1, d_ht_k2, d_ht_rep, ht_cap, k0_enc, k1_enc, k2_enc, uint32_t(r), " + fb_ptr + ")"));
    if (use_smem) {
        const string sprobe = (plan.key_words == 1u)
                                  ? ("lookupSmem64(s_keys, s_rep, " + to_string(smem_cap) + "u, " + to_string(smem_extra) + "u, key64, key_null, uint32_t(r))")
                                  : (plan.key_words == 2u
                                         ? ("lookupSmem128(s_ent, s_k0, s_k1, " + to_string(smem_cap) + "u, k0_enc, k1_enc, nmask, uint32_t(r))")
                                         : ("lookupSmem192(s_rep, s_k0, s_k1, s_k2, " + to_string(smem_cap) + "u, k0_enc, k1_enc, k2_enc, uint32_t(r))"));
        row_body += "            const uint32_t smem_slot = " + sprobe + ";\n"
                    "            const bool in_smem = (smem_slot != 0xFFFFFFFFu);\n"
                    "            uint32_t gslot = 0xFFFFFFFFu;\n"
                    "            if (!in_smem) {\n"
                    "                gslot = " + gprobe + ";\n"
                    "                if (gslot == 0xFFFFFFFFu) { local_fb = true; local_aborted = true; active = false; break; }\n"
                    "            }\n";
    } else {
        row_body += "            const uint32_t gslot = " + gprobe + ";\n"
                    "            if (gslot == 0xFFFFFFFFu) { local_fb = true; local_aborted = true; active = false; break; }\n";
    }
    if (!EmitGroupedAggUpdates(ctx, use_smem, ga.smem_offs, total_smem_slots, "smem_slot", "gslot", "            ", row_body, error_out)) return false;
    row_body += "        } while (false);\n";
    ctx.in_row_do_loop = false;

    block_finalize += "    if (d_flags) { if (local_ovf) " + ctx.dialect.AtomicOrU32("&d_flags[0]", "1u") +
                      "; if (local_fb) " + ctx.dialect.AtomicOrU32("&d_flags[1]", "1u") + "; }\n";
    if (use_smem) {
        const string bar = ctx.dialect.BlockBarrier();
        block_finalize += "    " + bar + "\n"
                          "    if (local_ovf || local_fb || local_aborted) " + ctx.dialect.AtomicOrU32("&s_stop", "1u") + ";\n"
                          "    if (tid == 0u) {\n"
                          "        uint32_t st = (d_abort_flag && *reinterpret_cast<const volatile uint32_t*>(d_abort_flag)) ? 1u : 0u;\n"
                          "        if (d_flags) st |= *reinterpret_cast<const volatile uint32_t*>(&d_flags[0]) | *reinterpret_cast<const volatile uint32_t*>(&d_flags[1]);\n"
                          "        if (st != 0u) " + ctx.dialect.AtomicOrU32("&s_stop", "1u") + ";\n"
                          "    }\n    " + bar + "\n    if (s_stop == 0u) {\n        #pragma unroll 1\n"
                          "        for (uint32_t idx = tid; idx < " + to_string(total_smem_slots) + "u; idx += 256u) {\n";
        if (plan.key_words == 1u) {
            block_finalize += "            Word fkey = 0ULL; bool fnull = false; uint32_t frow = s_rep[idx];\n"
                              "            if (idx < " + to_string(smem_cap) + "u) { fkey = s_keys[idx]; if (fkey == ~0ULL) continue; }\n"
                              "            else { if (frow == 0xFFFFFFFFu) continue; if (idx == " + to_string(smem_cap) + "u) fkey = ~0ULL; else fnull = true; }\n"
                              "            const uint32_t gslot = probeGlobal64(d_ht_k0, d_ht_rep, ht_cap, extra_slots, fkey, fnull, frow, " + fb_ptr + ");\n";
        } else if (plan.key_words == 2u) {
            block_finalize += "            const Word ent = s_ent[idx]; if (ent == ~0ULL) continue;\n"
                              "            const uint32_t gslot = probeGlobal128(d_ht_k0, d_ht_k1, d_ht_k2, ht_cap, s_k0[idx], s_k1[idx], uint32_t((ent >> 33u) & 0xFFULL), uint32_t(ent & 0xFFFFFFFFULL), " + fb_ptr + ");\n";
        } else {
            block_finalize += "            const uint32_t frow = s_rep[idx]; if (frow >= 0xFFFFFFFEu) continue;\n"
                              "            const uint32_t gslot = probeGlobal192(d_ht_k0, d_ht_k1, d_ht_k2, d_ht_rep, ht_cap, s_k0[idx], s_k1[idx], s_k2[idx], frow, " + fb_ptr + ");\n";
        }
        block_finalize += "            if (gslot == 0xFFFFFFFFu) continue;\n";
        for (uint32_t a = 0u; a < sink.num_aggs; ++a) {
            const auto &ag = sink.aggs[a];
            const int32_t op = NormalizeAggOp(ag.agg_op);
            const string ptr = "d_soa->ptrs[" + to_string(a) + "u]";
            const uint32_t off = ga.smem_offs[a];
            auto sp = [&](uint32_t w) { return "s_pool[" + to_string((off + w) * total_smem_slots) + "u + idx]"; };
            if (op == TENZZA_AGG_OP_COUNT_STAR || op == TENZZA_AGG_OP_COUNT) {
                block_finalize += "            { const Word _c = " + sp(0u) + "; if (_c != 0ULL) atomicAddU64(&" + ptr + ".u64_a[gslot], _c); }\n";
            } else if (IsNormalizedIntSumOrAvg(op, ag.val_dtype)) {
                block_finalize += "            { const Word _c = " + sp(3u) + "; if (_c != 0ULL) { atomicAddI192(&" + ptr + ".u64_a[gslot], &" + ptr + ".u64_b[gslot], &" + ptr + ".u64_c[gslot], " + sp(0u) + ", Int(" + sp(1u) + "), " + sp(2u) + "); atomicAddU64(&" + ptr + ".u64_d[gslot], _c); } }\n";
            } else if (op == TENZZA_AGG_OP_SUM_F64 || op == TENZZA_AGG_OP_AVG) {
                block_finalize += "            { const Word _c = " + sp(1u) + "; if (_c != 0ULL) { atomicAddF64(&" + ptr + ".f64_a[gslot], *reinterpret_cast<const double*>(&" + sp(0u) + ")); atomicAddU64(&" + ptr + ".u64_b[gslot], _c); } }\n";
            } else if (ag.val_dtype == TENZZA_DTYPE_I128) {
                block_finalize += "            { if (" + sp(3u) + " != 0ULL) atomicMinMaxI128(&" + ptr + ".u64_a[gslot], &" + ptr + ".u64_b[gslot], &" + ptr + ".u64_c[gslot], &" + ptr + ".u64_d[gslot], " + sp(1u) + ", Int(" + sp(0u) + " ^ 0x8000000000000000ULL), " + string(op == TENZZA_AGG_OP_MIN ? "true" : "false") + "); }\n";
            } else {
                block_finalize += "            { if (" + sp(1u) + " != 0ULL) { " + string(op == TENZZA_AGG_OP_MIN ? "atomicMinU64(&" : "atomicMaxU64(&") + ptr + ".u64_a[gslot], " + sp(0u) + "); if (*reinterpret_cast<const volatile Word*>(&" + ptr + ".u64_b[gslot]) == 0ULL) atomicAddU64(&" + ptr + ".u64_b[gslot], 1ULL); } }\n";
            }
        }
        block_finalize += "        }\n    }\n";
    }

    std::vector<string> params = {
        ctx.dialect.ConstPtr("StageKernelCols") + " d_cols", ctx.dialect.ConstPtr("Word") + " d_consts",
        ctx.dialect.ConstPtr("Word") + " d_in_filter", "Word num_rows",
        ctx.dialect.GlobalPtr("Word") + " d_ht_k0", ctx.dialect.GlobalPtr("Word") + " d_ht_k1",
        ctx.dialect.GlobalPtr("Word") + " d_ht_k2", ctx.dialect.GlobalPtr("uint32_t") + " d_ht_rep",
        ctx.dialect.ConstPtr("StageAggSoaDev") + " d_soa", "Word ht_cap", "uint32_t extra_slots",
        ctx.dialect.GlobalPtr("uint32_t") + " d_flags", ctx.dialect.ConstPtr("uint32_t") + " d_abort_flag",
        ctx.dialect.ConstPtr("Byte") + " d_string_preds"
    };
    string voids = "    (void)d_consts;\n";
    if (ir.col_loads.Size() == 0u) voids += "    (void)d_cols;\n";
    if (!has_in_filt) voids += "    (void)d_in_filter;\n";
    if (plan.key_words == 1u) voids += "    (void)d_ht_k1; (void)d_ht_k2;\n";
    else if (plan.key_words == 2u) voids += "    (void)d_ht_rep; (void)extra_slots;\n";
    else voids += "    (void)extra_slots;\n";
    if (sink.num_aggs == 0u) voids += "    (void)d_soa;\n";
    if (ir.num_string_preds == 0u) voids += "    (void)d_string_preds;\n";

    ctx.sections.custom_kernel_body = AssembleAggKernel(ctx, helpers, params, voids, decls, block_setup, tile_setup, row_body, block_finalize);
    approx_smem_bytes_out = fixed_smem + smem_ht_bytes;
    return true;
}

} // namespace

bool ComputeStageKeyPackPlan(const StageSinkSpec &sink, StageKeyPackPlan &plan_out, std::string &error_out) {
    plan_out = StageKeyPackPlan{};
    error_out.clear();
    if (sink.num_keys == 0u || sink.num_keys > kStageMaxKeys) {
        error_out = "ComputeStageKeyPackPlan: num_keys must be in 1..8";
        return false;
    }
    plan_out.num_keys = sink.num_keys;

    auto compute_finalize_compat = [&]() -> uint8_t {
        if (plan_out.key_words > 2u) return 0u;
        for (uint32_t k = 0u; k < plan_out.num_keys; ++k) {
            if (plan_out.fields[k].dtype == TENZZA_DTYPE_I128 ||
                plan_out.fields[k].requires_rep_gather != 0u) {
                return 0u;
            }
        }
        return 1u;
    };

    if (sink.num_keys == 1u) {
        const int32_t dt = sink.key_dtypes[0];
        const uint8_t is_dict = (sink.key_is_dict_u32[0] != 0u) ? 1u : 0u;
        const uint8_t nb = KeyNativeBits(dt, is_dict);
        if (nb == 0u) { error_out = "ComputeStageKeyPackPlan: unsupported single-key dtype"; return false; }
        auto &f0 = plan_out.fields[0];
        f0.dtype = dt; f0.is_dict_code = is_dict; f0.bit_offset = 0u;
        f0.requires_rep_gather = IsFloatDType(dt) ? 1u : 0u;
        plan_out.key_has_nulls = 1u;
        if (nb == 128u) {
            plan_out.key_words = 2u; plan_out.key_is_128 = 1u; plan_out.total_bits = 128u; f0.val_bits = 128u;
            plan_out.fused_finalize_compat = compute_finalize_compat();
            return true;
        }
        plan_out.key_words = 1u; plan_out.single_direct = 1u; plan_out.extra_slots = 2u;
        plan_out.total_bits = 64u; f0.val_bits = 64u; f0.single_direct = 1u;
        plan_out.fused_finalize_compat = compute_finalize_compat();
        return true;
    }

    uint8_t vbits[kStageMaxKeys]{};
    uint32_t sum_val_bits = 0u, sum_with_null = 0u;
    for (uint32_t k = 0u; k < sink.num_keys; ++k) {
        const uint8_t nb = KeyNativeBits(sink.key_dtypes[k], (sink.key_is_dict_u32[k] != 0u) ? 1u : 0u);
        if (nb == 0u || nb > 64u) {
            error_out = "ComputeStageKeyPackPlan: unsupported multi-key dtype at key #" + to_string(k);
            return false;
        }
        vbits[k] = nb; sum_val_bits += nb; sum_with_null += nb + 1u;
    }
    if (sum_val_bits > 192u) {
        error_out = "ComputeStageKeyPackPlan: multi-key bit width (" + to_string(sum_val_bits) + ") exceeds 192-bit limit";
        return false;
    }
    if (sum_with_null <= 64u) {
        plan_out.key_words = 1u; plan_out.key_has_nulls = 1u; plan_out.extra_slots = 1u;
        plan_out.total_bits = static_cast<uint16_t>(sum_with_null);
        uint8_t bit = 0u;
        for (uint32_t k = 0u; k < sink.num_keys; ++k) {
            auto &f = plan_out.fields[k];
            f.dtype = sink.key_dtypes[k]; f.val_bits = vbits[k]; f.bit_offset = bit;
            bit = static_cast<uint8_t>(bit + vbits[k]); f.has_null_bit = 1u; f.null_bit_pos = bit++;
            f.is_dict_code = (sink.key_is_dict_u32[k] != 0u) ? 1u : 0u;
            f.requires_rep_gather = IsFloatDType(f.dtype) ? 1u : 0u;
        }
        plan_out.fused_finalize_compat = compute_finalize_compat();
        return true;
    }
    if (sum_val_bits <= 128u) {
        plan_out.key_words = 2u; plan_out.key_is_128 = 1u; plan_out.key_has_nulls = 1u;
        plan_out.total_bits = static_cast<uint16_t>(sum_val_bits);
        PackMultiKeyFieldsIntoWords(sink, vbits, 2u, false, plan_out);
        plan_out.fused_finalize_compat = compute_finalize_compat();
        return true;
    }
    const bool pack_null_bits = (sum_with_null <= 192u);
    plan_out.key_words = 3u; plan_out.key_has_nulls = pack_null_bits ? 1u : 0u;
    plan_out.total_bits = static_cast<uint16_t>(pack_null_bits ? sum_with_null : sum_val_bits);
    PackMultiKeyFieldsIntoWords(sink, vbits, 3u, pack_null_bits, plan_out);
    plan_out.fused_finalize_compat = compute_finalize_compat();
    return true;
}

bool EmitUngroupedReduceSink(BrickEmitContext &ctx, uint32_t &approx_smem_bytes_out, std::string &error_out) {
    if (ctx.dialect.Kind() != DialectKind::CUDA_HIP) {
        error_out = "UngroupedReduceSink: requires DialectKind::CUDA_HIP";
        return false;
    }
    const StageIR &ir = ctx.ir;
    const auto &sink = ir.sink;
    if (sink.kind != StageKind::AGG_UNGROUPED || sink.agg_mode != StageAggMode::UNGROUPED_A0 || sink.num_keys != 0u) {
        error_out = "UngroupedReduceSink: requires AGG_UNGROUPED with UNGROUPED_A0 mode and 0 keys";
        return false;
    }
    if (sink.num_aggs == 0u || sink.num_aggs > kStageMaxAggs) {
        error_out = "UngroupedReduceSink: num_aggs must be in 1..16";
        return false;
    }
    for (uint32_t a = 0u; a < sink.num_aggs; ++a) if (!ValidateAggItem(sink.aggs[a], a, error_out)) return false;

    const bool has_in_filt = (ir.has_input_filter_bitmask != 0u || sink.has_global_filter_bitmask != 0u);
    ctx.flags.block_chunk = true;
    if (has_in_filt) ctx.flags.bit_valid = true;

    bool need_cnt = false, need_i128 = false, need_f64 = false, need_mm = false, need_mm128 = false;
    bool need_f32_ord = false, need_f64_ord = false, any_checked_i128 = false;
    for (uint32_t a = 0u; a < sink.num_aggs; ++a) {
        const auto &ag = sink.aggs[a];
        const int32_t op = NormalizeAggOp(ag.agg_op);
        if (IsCheckedI128Item(ag)) any_checked_i128 = true;
        if (ag.has_filter_mask != 0u) ctx.flags.bit_valid = true;
        if (ag.val_dtype == TENZZA_DTYPE_I128) ctx.flags.wide = true;
        if (op == TENZZA_AGG_OP_COUNT_STAR || op == TENZZA_AGG_OP_COUNT) need_cnt = true;
        else if (IsNormalizedIntSumOrAvg(op, ag.val_dtype)) need_i128 = true;
        else if (op == TENZZA_AGG_OP_SUM_F64 || op == TENZZA_AGG_OP_AVG) { ctx.flags.float_bits = true; need_f64 = true; }
        else if (ag.val_dtype == TENZZA_DTYPE_I128) need_mm128 = true;
        else {
            need_mm = true;
            if (ag.val_dtype == TENZZA_DTYPE_F32) { ctx.flags.order_key_f32 = true; need_f32_ord = true; }
            if (ag.val_dtype == TENZZA_DTYPE_F64) { ctx.flags.order_key_f64 = true; need_f64_ord = true; }
        }
    }

    uint32_t smem_bytes = 4u;
    string in_decls, in_setup, in_reg_loads;
    if (!FilterBrick::EmitBlockSetup(ctx, in_decls, in_setup, in_reg_loads, &smem_bytes)) { error_out = ctx.error; return false; }

    string helpers = "struct StageA0Partial { Word u0, u1, u2, u3; };\n";
    if (need_mm) EmitOrderHelpers(need_f32_ord, need_f64_ord, helpers);
    if (need_cnt) {
        helpers += "__device__ __noinline__ void reduceA0Count(StageA0Partial* sp, Word v, StageA0Partial* out) {\n"
                   "    const uint32_t tid = threadIdx.x; sp[tid] = {v, 0ULL, 0ULL, 0ULL}; __syncthreads();\n"
                   "    #pragma unroll 1\n    for (uint32_t s = 128u; s > 0u; s >>= 1u) { if (tid < s) sp[tid].u0 += sp[tid + s].u0; __syncthreads(); }\n"
                   "    if (tid == 0u) *out = sp[0]; __syncthreads();\n}\n";
    }
    if (need_i128) {
        helpers += "__device__ __noinline__ void reduceA0I128(StageA0Partial* sp, Word u0, Word u1, Word u2, Word u3, StageA0Partial* out) {\n"
                   "    const uint32_t tid = threadIdx.x; sp[tid] = {u0, u1, u2, u3}; __syncthreads();\n"
                   "    #pragma unroll 1\n    for (uint32_t s = 128u; s > 0u; s >>= 1u) {\n"
                   "        if (tid < s) { StageA0Partial& d = sp[tid]; const StageA0Partial& o = sp[tid + s];\n"
                   "            if (o.u3 != 0ULL) { const Word nl = d.u0 + o.u0, c0 = (nl < d.u0) ? 1ULL : 0ULL, nh0 = d.u1 + o.u1, c1a = (nh0 < d.u1) ? 1ULL : 0ULL, nh = nh0 + c0, c1b = (nh < nh0) ? 1ULL : 0ULL;\n"
                   "                d.u0 = nl; d.u1 = nh; d.u2 = d.u2 + o.u2 + c1a + c1b; d.u3 += o.u3; } }\n"
                   "        __syncthreads();\n    }\n"
                   "    if (tid == 0u) *out = sp[0];\n"
                   "    __syncthreads();\n}\n";
    }
    if (need_f64) {
        helpers += "__device__ __noinline__ void reduceA0F64(StageA0Partial* sp, Word u0, Word u3, StageA0Partial* out) {\n"
                   "    const uint32_t tid = threadIdx.x; sp[tid] = {u0, 0ULL, 0ULL, u3}; __syncthreads();\n"
                   "    #pragma unroll 1\n    for (uint32_t s = 128u; s > 0u; s >>= 1u) {\n"
                   "        if (tid < s) { StageA0Partial& d = sp[tid]; const StageA0Partial& o = sp[tid + s];\n"
                   "            if (o.u3 != 0ULL) { d.u0 = (d.u3 == 0ULL) ? o.u0 : doubleBits(asDouble(d.u0) + asDouble(o.u0)); d.u3 += o.u3; } }\n"
                   "        __syncthreads();\n    }\n    if (tid == 0u) *out = sp[0]; __syncthreads();\n}\n";
    }
    if (need_mm) {
        helpers += "__device__ __noinline__ void reduceA0MinMax(StageA0Partial* sp, Word u0, Word u3, bool is_min, StageA0Partial* out) {\n"
                   "    const uint32_t tid = threadIdx.x; sp[tid] = {u0, 0ULL, 0ULL, u3}; __syncthreads();\n"
                   "    #pragma unroll 1\n    for (uint32_t s = 128u; s > 0u; s >>= 1u) {\n"
                   "        if (tid < s) { StageA0Partial& d = sp[tid]; const StageA0Partial& o = sp[tid + s];\n"
                   "            if (o.u3 != 0ULL) { if (d.u3 == 0ULL || (is_min ? (o.u0 < d.u0) : (o.u0 > d.u0))) d.u0 = o.u0; d.u3 += o.u3; } }\n"
                   "        __syncthreads();\n    }\n    if (tid == 0u) *out = sp[0]; __syncthreads();\n}\n";
    }
    if (need_mm128) {
        helpers += "__device__ __noinline__ void reduceA0MinMaxI128(StageA0Partial* sp, Word lo, Word hi, Word u3, bool is_min, StageA0Partial* out) {\n"
                   "    const uint32_t tid = threadIdx.x; sp[tid] = {lo, hi, 0ULL, u3}; __syncthreads();\n"
                   "    #pragma unroll 1\n    for (uint32_t s = 128u; s > 0u; s >>= 1u) {\n"
                   "        if (tid < s) { StageA0Partial& d = sp[tid]; const StageA0Partial& o = sp[tid + s];\n"
                   "            if (o.u3 != 0ULL) { const bool bet = (d.u3 == 0ULL) || (is_min ? (Int(o.u1) < Int(d.u1) || (o.u1 == d.u1 && o.u0 < d.u0)) : (Int(o.u1) > Int(d.u1) || (o.u1 == d.u1 && o.u0 > d.u0)));\n"
                   "                if (bet) { d.u0 = o.u0; d.u1 = o.u1; } d.u3 += o.u3; } }\n"
                   "        __syncthreads();\n    }\n    if (tid == 0u) *out = sp[0]; __syncthreads();\n}\n";
    }

    string decls, block_setup, tile_setup, row_body, block_finalize;
    if (ctx.use_comp_cache) {
        decls += "    union SharedArena { CompCache comp; StageA0Partial part[256]; };\n"
                 "    " + ctx.dialect.SharedDecl("SharedArena", "s_arena") + "\n"
                 "    CompCache& s_comp = s_arena.comp; StageA0Partial* s_part = s_arena.part;\n";
        const uint32_t cb = EstimateCompCacheSmemBytes(ctx.flags.comp_cfg);
        smem_bytes += (cb > 8192u) ? cb : 8192u;
    } else {
        decls += "    " + ctx.dialect.SharedDecl("StageA0Partial", "s_part", "[256]") + "\n";
        smem_bytes += 8192u;
    }
    decls += "    " + ctx.dialect.SharedDecl("uint32_t", "s_stop") + "\n" + in_decls;

    block_setup += "    const uint32_t tid = " + ctx.dialect.ThreadIdxX() + ";\n";
    if (ctx.use_comp_cache) block_setup += "    initCompCache(s_comp);\n";
    block_setup += "    if (tid == 0u) s_stop = 0u;\n" + in_setup + "    " + ctx.dialect.BlockBarrier() + "\n" + in_reg_loads;
    EmitAggFilterHoists(sink, block_setup);
    for (uint32_t a = 0u; a < sink.num_aggs; ++a) {
        const auto &ag = sink.aggs[a];
        const int32_t op = NormalizeAggOp(ag.agg_op);
        const string id = to_string(a);
        block_setup += "    Word a" + id + "_cnt = 0ULL;\n";
        if (IsNormalizedIntSumOrAvg(op, ag.val_dtype)) block_setup += "    Word a" + id + "_lo = 0ULL, a" + id + "_hi = 0ULL, a" + id + "_ext = 0ULL;\n";
        else if (op == TENZZA_AGG_OP_SUM_F64 || op == TENZZA_AGG_OP_AVG) block_setup += "    double a" + id + "_d = 0.0;\n";
        else if (op == TENZZA_AGG_OP_MIN || op == TENZZA_AGG_OP_MAX) {
            block_setup += (ag.val_dtype == TENZZA_DTYPE_I128)
                               ? ("    Word a" + id + "_lo = 0ULL, a" + id + "_hi = 0ULL;\n")
                               : ("    Word a" + id + "_mm = " + string(op == TENZZA_AGG_OP_MIN ? "~0ULL" : "0ULL") + ";\n");
        }
    }
    block_setup += "    bool local_ovf = false, local_fb = false, local_aborted = false;\n";
    if (any_checked_i128) {
        block_setup += "    const Word safe_i128_hi = (num_rows > 0ULL) ? (0x7FFFFFFFFFFFFFFFULL / num_rows) : 0ULL;\n";
    }
    block_setup += "    Word row_begin = 0ULL, row_end = 0ULL; computeBlockChunk(num_rows, 256ULL, row_begin, row_end);\n";
    if (ctx.use_comp_cache) block_setup += "    Word cached_fast_end = 0ULL;\n";
    EmitCommonTilePrologue(ctx, has_in_filt, tile_setup);

    ctx.row_var = "r"; ctx.in_row_do_loop = true;
    row_body += "        const Word r = block_row + tid; bool active = (r < row_end) && !local_aborted;\n"
                "        do {\n            if (!active) break;\n";
    if (!EmitRowFilters(ctx, has_in_filt, "            ", row_body, error_out)) return false;
    for (uint32_t a = 0u; a < sink.num_aggs; ++a) {
        const auto &ag = sink.aggs[a];
        if (ag.has_filter_mask != 0u || ag.agg_op == TENZZA_AGG_OP_COUNT_STAR) continue;
        if (!ComputeBrick::EmitExprCone(ctx, ag.val_reg, "            ", row_body)) { error_out = ctx.error; return false; }
        row_body += "            if (r" + to_string(ag.val_reg) + ".failed) { local_ovf = true; local_aborted = true; active = false; break; }\n";
    }
    for (uint32_t a = 0u; a < sink.num_aggs; ++a) {
        const auto &ag = sink.aggs[a];
        const int32_t op = NormalizeAggOp(ag.agg_op);
        const string id = to_string(a), ind1 = (ag.has_filter_mask != 0u) ? "                " : "            ";
        std::vector<bool> saved_cols, saved_regs;
        if (ag.has_filter_mask != 0u) {
            saved_cols = ctx.col_loaded; saved_regs = ctx.reg_emitted;
            row_body += "            if (bitValid(af" + id + "_bits, r)) {\n";
            if (op != TENZZA_AGG_OP_COUNT_STAR) {
                if (!ComputeBrick::EmitExprCone(ctx, ag.val_reg, ind1, row_body)) { error_out = ctx.error; return false; }
                row_body += ind1 + "if (r" + to_string(ag.val_reg) + ".failed) { local_ovf = true; local_aborted = true; active = false; break; }\n";
            }
        }
        if (op == TENZZA_AGG_OP_COUNT_STAR) {
            row_body += ind1 + "++a" + id + "_cnt;\n";
        } else {
            const string rn = "r" + to_string(ag.val_reg), ind2 = ind1 + "    ";
            row_body += ind1 + "if (" + rn + ".valid) {\n";
            if (op == TENZZA_AGG_OP_COUNT) {
                row_body += ind2 + "++a" + id + "_cnt;\n";
            } else if (IsNormalizedIntSumOrAvg(op, ag.val_dtype)) {
                if (ag.val_dtype == TENZZA_DTYPE_I128) {
                    row_body += ind2 + "{ const Bits _vb = Bits(" + rn + ".value); const Word _vlo = Word(_vb), _vhi = Word(_vb >> 64u), _vext = (Int(_vhi) < 0) ? ~0ULL : 0ULL;\n";
                    if (IsCheckedI128Item(ag)) {
                        row_body += ind2 + "  if ((Int(_vhi) < 0 ? ~_vhi : _vhi) >= safe_i128_hi) { local_fb = true; local_aborted = true; active = false; break; }\n";
                    }
                } else {
                    const bool is_u = IsUnsignedIntDType(ag.val_dtype) || ag.val_dtype == TENZZA_DTYPE_BOOL;
                    row_body += ind2 + "{ const Word _vlo = " + (is_u ? ("Word(" + rn + ".value)") : ("Word(Int(" + rn + ".value))")) +
                                ", _vhi = " + string(is_u ? "0ULL" : "((Int(_vlo) < 0) ? ~0ULL : 0ULL)") + ", _vext = " + string(is_u ? "0ULL" : "_vhi") + ";\n";
                }
                row_body += ind2 + "  const Word _nl = a" + id + "_lo + _vlo, _c0 = (_nl < a" + id + "_lo) ? 1ULL : 0ULL, _nh0 = a" + id + "_hi + _vhi, _c1a = (_nh0 < a" + id + "_hi) ? 1ULL : 0ULL, _nh = _nh0 + _c0, _c1b = (_nh < _nh0) ? 1ULL : 0ULL;\n"
                            + ind2 + "  a" + id + "_lo = _nl; a" + id + "_hi = _nh; a" + id + "_ext += _vext + _c1a + _c1b; ++a" + id + "_cnt; }\n";
            } else if (op == TENZZA_AGG_OP_SUM_F64 || op == TENZZA_AGG_OP_AVG) {
                const string dv = (ag.val_dtype == TENZZA_DTYPE_I128) ? ("wideToDouble(" + rn + ".value)") : ("static_cast<double>(" + rn + ".value)");
                row_body += ind2 + "{ const double _dv = " + dv + "; a" + id + "_d = (a" + id + "_cnt == 0ULL) ? _dv : (a" + id + "_d + _dv); ++a" + id + "_cnt; }\n";
            } else if (ag.val_dtype == TENZZA_DTYPE_I128) {
                const bool is_min = (op == TENZZA_AGG_OP_MIN);
                row_body += ind2 + "{ const Bits _vb = Bits(" + rn + ".value); const Word _lo = Word(_vb), _hi = Word(_vb >> 64u);\n"
                            + ind2 + "  if (a" + id + "_cnt == 0ULL || (" + string(is_min ? "Int(_hi) < Int(a" : "Int(_hi) > Int(a") + id + "_hi) || (_hi == a" + id + "_hi && _lo " + string(is_min ? "<" : ">") + " a" + id + "_lo))) { a" + id + "_lo = _lo; a" + id + "_hi = _hi; } ++a" + id + "_cnt; }\n";
            } else {
                row_body += ind2 + "{ const Word _ok = encodeMinMaxOrder64(" + rn + ".value, " + to_string(ag.val_dtype) + "); if (a" + id + "_cnt == 0ULL || (_ok " + string(op == TENZZA_AGG_OP_MIN ? "<" : ">") + " a" + id + "_mm)) a" + id + "_mm = _ok; ++a" + id + "_cnt; }\n";
            }
            row_body += ind1 + "}\n";
        }
        if (ag.has_filter_mask != 0u) { row_body += "            }\n"; ctx.col_loaded = std::move(saved_cols); ctx.reg_emitted = std::move(saved_regs); }
    }
    row_body += "        } while (false);\n";
    ctx.in_row_do_loop = false;

    block_finalize += "    if (d_flags) { if (local_ovf) " + ctx.dialect.AtomicOrU32("&d_flags[0]", "1u") +
                      "; if (local_fb) " + ctx.dialect.AtomicOrU32("&d_flags[1]", "1u") + "; }\n"
                      "    " + ctx.dialect.BlockBarrier() + "\n";
    for (uint32_t a = 0u; a < sink.num_aggs; ++a) {
        const auto &ag = sink.aggs[a];
        const int32_t op = NormalizeAggOp(ag.agg_op);
        const string id = to_string(a);
        const string out_p = "&d_partials[" + id + "ULL * Word(" + ctx.dialect.GridDimX() + ") + Word(" + ctx.dialect.BlockIdxX() + ")]";
        if (op == TENZZA_AGG_OP_COUNT_STAR || op == TENZZA_AGG_OP_COUNT) {
            block_finalize += "    reduceA0Count(s_part, a" + id + "_cnt, " + out_p + ");\n";
        } else if (IsNormalizedIntSumOrAvg(op, ag.val_dtype)) {
            block_finalize += "    reduceA0I128(s_part, a" + id + "_lo, a" + id + "_hi, a" + id + "_ext, a" + id + "_cnt, " + out_p + ");\n";
        } else if (op == TENZZA_AGG_OP_SUM_F64 || op == TENZZA_AGG_OP_AVG) {
            block_finalize += "    reduceA0F64(s_part, doubleBits(a" + id + "_d), a" + id + "_cnt, " + out_p + ");\n";
        } else if (ag.val_dtype == TENZZA_DTYPE_I128) {
            block_finalize += "    reduceA0MinMaxI128(s_part, a" + id + "_lo, a" + id + "_hi, a" + id + "_cnt, " + string(op == TENZZA_AGG_OP_MIN ? "true" : "false") + ", " + out_p + ");\n";
        } else {
            block_finalize += "    reduceA0MinMax(s_part, a" + id + "_mm, a" + id + "_cnt, " + string(op == TENZZA_AGG_OP_MIN ? "true" : "false") + ", " + out_p + ");\n";
        }
    }

    std::vector<string> params = {
        ctx.dialect.ConstPtr("StageKernelCols") + " d_cols", ctx.dialect.ConstPtr("Word") + " d_consts",
        ctx.dialect.ConstPtr("Word") + " d_in_filter", "Word num_rows",
        ctx.dialect.GlobalPtr("StageA0Partial") + " d_partials",
        ctx.dialect.GlobalPtr("uint32_t") + " d_flags", ctx.dialect.ConstPtr("uint32_t") + " d_abort_flag",
        ctx.dialect.ConstPtr("Byte") + " d_string_preds"
    };
    string voids = "    (void)d_consts;\n";
    if (ir.col_loads.Size() == 0u) voids += "    (void)d_cols;\n";
    if (!has_in_filt) voids += "    (void)d_in_filter;\n";
    if (ir.num_string_preds == 0u) voids += "    (void)d_string_preds;\n";

    ctx.sections.custom_kernel_body = AssembleAggKernel(ctx, helpers, params, voids, decls, block_setup, tile_setup, row_body, block_finalize);
    approx_smem_bytes_out = smem_bytes;
    return true;
}

bool EmitGroupedAggSink(BrickEmitContext &ctx, uint32_t &approx_smem_bytes_out, std::string &error_out) {
    if (ctx.dialect.Kind() != DialectKind::CUDA_HIP) {
        error_out = "GroupedAggSink: requires DialectKind::CUDA_HIP";
        return false;
    }
    if (ctx.ir.sink.kind != StageKind::AGG_GROUPED) { error_out = "GroupedAggSink: requires StageKind::AGG_GROUPED"; return false; }
    switch (ctx.ir.sink.agg_mode) {
    case StageAggMode::SMEM_HASH:    return EmitHashAggSink(ctx, true, approx_smem_bytes_out, error_out);
    case StageAggMode::GLOBAL_HASH:  return EmitHashAggSink(ctx, false, approx_smem_bytes_out, error_out);
    case StageAggMode::DIRECT_ARRAY: return EmitDirectArrayAggSink(ctx, approx_smem_bytes_out, error_out);
    default: error_out = "GroupedAggSink: unsupported StageAggMode for AGG_GROUPED"; return false;
    }
}

void RegisterAggStageSinkEmitters(StageEmitter &emitter) {
    emitter.RegisterSinkEmitter(StageKind::AGG_UNGROUPED, EmitUngroupedReduceSink);
    emitter.RegisterSinkEmitter(StageKind::AGG_GROUPED, EmitGroupedAggSink);
}

} // namespace tenzza::jit
