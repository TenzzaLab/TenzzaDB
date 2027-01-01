// SPDX-License-Identifier: Apache-2.0
// Fast Single-Pass Sample-Threshold GPU Top-K, Multi-Key Boundary Tie-Cascading,
// and Direct TENZZA_COL_FIXED_COMP Validation/View Builder.
// Portable NVIDIA CUDA + AMD ROCm HIP (wave32/wave64 safe, zero spin-locks).

#include "ops/sort/sort_internal.hpp"
#include "runtime/memory_arbitrator.hpp"

namespace tenzza::sort {
namespace {

constexpr uint32_t kTopKSampleSize = 65536u;
constexpr uint32_t kTopKMaxCascadePreds = 32u;
constexpr uint32_t kTopKMaxPredCursors = 4u;
constexpr uint32_t kTopKMaxVarcharChunks = 16u;
constexpr uint32_t kTopKBlkBufCap = 512u;
constexpr uint32_t kTopKDynThreshMaxTarget = 256u;
constexpr uint32_t kTopKDynCheckStrideIters = 64u;
constexpr uint32_t kTopKSmemFinalizeMax = 4096u;
constexpr uint32_t kTopKSmemHistMaxBins = 2048u;
constexpr uint64_t kTopKEarlyCompactMax = 16777216ULL;
constexpr uint64_t kCachedInactiveFlag = (1ULL << 61u);

__global__ void CheckFixedCompBpSupportedKernel(
    const tenzza::storage::internal::FixedCompSegDesc *d_segs, const uint8_t *d_payload,
    uint32_t num_segs, uint32_t *d_unsupported) {
    uint32_t bad = 0u;
    for (uint32_t s = blockIdx.x; s < num_segs; s += gridDim.x) {
        const auto seg = d_segs[s];
        if (seg.encoding != TENZZA_FIXED_SEG_BITPACKING) continue;
        const uint8_t *seg_base = d_payload + seg.payload_off;
        for (uint32_t g = threadIdx.x; g < seg.entry_count; g += kBlockThreads) {
            const uint32_t need_off = (g + 1u) * 4u;
            if (seg.aux_off < need_off || seg.aux_off > seg.payload_bytes) { bad = 1u; break; }
            const uint8_t mode = static_cast<uint8_t>(FcReadU32(seg_base + (seg.aux_off - need_off)) >> 24u);
            if (mode != TENZZA_BP_CONSTANT &&
                mode != TENZZA_BP_CONSTANT_DELTA &&
                mode != TENZZA_BP_FOR) { bad = 1u; break; }
        }
    }
    if (bad != 0u) atomicOr(d_unsupported, 1u);
}


// ---------------------------------------------------------------------------
// 3. Unified Top-K Key Evaluator, Bound Rank & Portable Block Compaction
// ---------------------------------------------------------------------------

struct KeyBound {
    uint8_t tier; // 0 = first rank tier, 1 = second rank tier, 2 = accept-all sentinel
    uint8_t _pad[7];
    uint64_t key;
};

struct CascadeEqPred {
    uint32_t key_idx;
    uint8_t is_null;
    uint8_t is_varchar_chunk;
    uint16_t varchar_byte_off;
    uint8_t require_short_end;
    uint8_t _pad[3];
    uint64_t target_ord_key;
};

__host__ __device__ __forceinline__ int CompareKeyBound(uint8_t ta, uint64_t ka, const KeyBound &b) {
    if (ta != b.tier) return (ta < b.tier) ? -1 : 1;
    if (ka != b.key) return (ka < b.key) ? -1 : 1;
    return 0;
}

__device__ __forceinline__ void ComputeBlockRowChunk(uint64_t n, uint64_t &b0, uint64_t &b1) {
    const uint64_t g = static_cast<uint64_t>(gridDim.x);
    const uint64_t chunk = (n + g - 1ULL) / g;
    b0 = static_cast<uint64_t>(blockIdx.x) * chunk;
    if (b0 > n) b0 = n;
    b1 = b0 + chunk;
    if (b1 > n) b1 = n;
}

__device__ __forceinline__ bool EvalTopKPlainKeyDev(const SortKeyColDev &col, uint32_t slot,
                                                    uint16_t v_off, TopKKeyCursor *cur,
                                                    uint64_t &ord_out, bool &more_out) {
    more_out = false;
    const uint64_t row = ResolveSlotRow(col, slot);
    if (col.dtype == TENZZA_DTYPE_VARCHAR && col.use_exact_lex_dict == 0u) {
        if (col.is_flex_str != 0u) {
            const uint64_t *sym = nullptr;
            const uint8_t *slen = nullptr;
            const auto sp = ReadFlexStrRowWithCursor(col.flex_str, row, cur, sym, slen);
            if (sp.is_null != 0u) return false;
            const uint64_t raw =
                (sp.len == 0u)
                    ? 0ULL
                    : (sp.is_fsst ? EncodeRadix257FsstAtOffset(sp.ptr, sp.len, sym, slen, v_off, more_out)
                                  : EncodeRadix257AtOffset(sp.ptr, sp.len, v_off, more_out));
            ord_out = (col.descending != 0u) ? (kRadix257Mask57 - raw) : raw;
            return true;
        }
        if (!RowValidCol(col, slot, row, cur)) return false;
        const uint8_t *ptr = nullptr;
        uint32_t len = 0u;
        ResolveVarcharSpan(col, row, ptr, len);
        const uint64_t raw =
            (len > 0u && ptr != nullptr) ? EncodeRadix257AtOffset(ptr, len, v_off, more_out) : 0ULL;
        ord_out = (col.descending != 0u) ? (kRadix257Mask57 - raw) : raw;
        return true;
    }
    if (col.is_fixed_comp != 0u) {
        uint64_t canon = 0ULL;
        if (!ReadFixedCompRowWithCursor(col.fixed_comp, col.dtype, row, cur, canon)) return false;
        ord_out = (col.descending != 0u) ? ~canon : canon;
        return true;
    }
    if (!RowValidCol(col, slot, row, cur)) return false;
    const uint64_t canon = CanonicalOrderU64(col, slot, row, cur);
    ord_out = (col.descending != 0u) ? ~canon : canon;
    return true;
}

__device__ __forceinline__ bool EvalTopKKeyAnyDev(
    const SortKeyColDev &col, const tenzza::expr::inlined::ExprInlineProgramRef *eref,
    const TenzzaExprProgramDesc *s_prog, const tenzza::expr::ExprProgramMeta *s_meta,
    const tenzza::expr::ExprDeviceCol *s_in, uint32_t slot, uint16_t v_off, TopKKeyCursor *cur,
    uint64_t &ord_out, bool &more_out, bool &ovf_out) {
    if (eref != nullptr && eref->active != 0u) {
        more_out = false;
        const uint64_t row = ResolveSlotRow(col, slot);
        const auto r = (s_prog != nullptr)
                           ? tenzza::expr::inlined::EvalFixedExprRow64(*s_prog, *s_meta, s_in, row)
                           : tenzza::expr::inlined::EvalFixedExprRow64(*eref->d_prog, *eref->d_meta, eref->d_inputs, row);
        if (r.overflow != 0u) { ovf_out = true; return false; }
        if (r.valid == 0u) return false;
        const uint64_t canon = CanonicalOrderFromScalar(r.val, static_cast<int64_t>(r.val), col.dtype);
        ord_out = (col.descending != 0u) ? ~canon : canon;
        return true;
    }
    return EvalTopKPlainKeyDev(col, slot, v_off, cur, ord_out, more_out);
}

template <bool kHasActiveExpr>
__device__ __forceinline__ bool EvalActiveKeyDev(
    const SortKeyColDev &col, const tenzza::expr::inlined::ExprInlineProgramRef *eref,
    const TenzzaExprProgramDesc *s_prog, const tenzza::expr::ExprProgramMeta *s_meta,
    const tenzza::expr::ExprDeviceCol *s_in, uint32_t slot, uint16_t v_off, TopKKeyCursor *cur,
    uint64_t &ord_out, bool &more_out, bool &ovf_out) {
    if constexpr (kHasActiveExpr) {
        return EvalTopKKeyAnyDev(col, eref, s_prog, s_meta, s_in, slot, v_off, cur, ord_out, more_out, ovf_out);
    } else {
        return EvalTopKPlainKeyDev(col, slot, v_off, cur, ord_out, more_out);
    }
}

__device__ __forceinline__ bool EvalCascadePredsDev(
    const SortKeyColDev *d_keys, const tenzza::expr::inlined::ExprInlineProgramRef *d_expr_refs,
    const CascadeEqPred *d_preds, uint32_t num_preds, uint32_t slot, TopKKeyCursor *pred_curs,
    bool &ovf_out) {
    for (uint32_t p = 0u; p < num_preds; ++p) {
        const CascadeEqPred pred = d_preds[p];
        const tenzza::expr::inlined::ExprInlineProgramRef *eref =
            (d_expr_refs != nullptr) ? (d_expr_refs + pred.key_idx) : nullptr;
        TopKKeyCursor *pcur = (pred_curs != nullptr && p < kTopKMaxPredCursors) ? (pred_curs + p) : nullptr;
        uint64_t ok = 0ULL;
        bool more = false;
        const bool valid = EvalTopKKeyAnyDev(d_keys[pred.key_idx], eref, nullptr, nullptr, nullptr,
                                             slot, pred.varchar_byte_off, pcur, ok, more, ovf_out);
        if (ovf_out) return false;
        if (pred.is_null != 0u) {
            if (valid) return false;
        } else {
            if (!valid || ok != pred.target_ord_key) return false;
            if (pred.require_short_end != 0u && more) return false;
        }
    }
    return true;
}

__device__ __forceinline__ void MakeKeyRank(const SortKeyColDev &col, bool valid, uint64_t ord_key,
                                            uint8_t &tier_out, uint64_t &key_out) {
    tier_out = valid ? ((col.nulls_last != 0u) ? 0u : 1u) : ((col.nulls_last != 0u) ? 1u : 0u);
    key_out = valid ? ord_key : 0ULL;
}

// Barrier-free per-block SMEM staging buffer (ZERO barriers in scan loop, wave32/wave64 safe).
__device__ __forceinline__ void StageHitDev(uint32_t row_val, uint32_t max_out, uint32_t *s_buf,
                                            uint32_t *s_cnt, uint32_t *d_out, uint32_t *d_written,
                                            bool &capped) {
    if (capped) return;
    const uint32_t sp = atomicAdd(s_cnt, 1u);
    if (sp < kTopKBlkBufCap) {
        s_buf[sp] = row_val;
    } else {
        const uint32_t gp = atomicAdd(d_written, 1u);
        if (gp < max_out) d_out[gp] = row_val;
        else capped = true;
    }
}

__device__ __forceinline__ void FlushStagedHitsDev(uint32_t max_out, const uint32_t *s_buf,
                                                   uint32_t s_cnt, uint32_t &s_base,
                                                   uint32_t *d_out, uint32_t *d_written) {
    const uint32_t tid = threadIdx.x;
    const uint32_t flush_n = (s_cnt < kTopKBlkBufCap) ? s_cnt : kTopKBlkBufCap;
    if (flush_n == 0u) return;
    if (tid == 0u) s_base = atomicAdd(d_written, flush_n);
    __syncthreads();
    const uint32_t base = s_base;
    if (base < max_out) {
        for (uint32_t i = tid; i < flush_n; i += kBlockThreads) {
            const uint32_t gp = base + i;
            if (gp < max_out) d_out[gp] = s_buf[i];
        }
    }
    __syncthreads();
}

__device__ __forceinline__ void BlockReduceSumToGlobal(uint64_t val, uint64_t *s_red,
                                                       unsigned long long *d_dst) {
    const uint32_t tid = threadIdx.x;
    s_red[tid] = val;
    __syncthreads();
    for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) s_red[tid] += s_red[tid + s];
        __syncthreads();
    }
    if (tid == 0u && s_red[0] > 0ULL) atomicAdd(d_dst, static_cast<unsigned long long>(s_red[0]));
    __syncthreads();
}

// ---------------------------------------------------------------------------
// 4. Single-Pass Sample-Threshold, Cached-Key & 16-Bit Radix Cascade Kernels
// ---------------------------------------------------------------------------

template <bool kHasActiveExpr>
__global__ void TopKSampleKeyKernel(const SortKeyColDev *d_keys,
                                    const tenzza::expr::inlined::ExprInlineProgramRef *d_expr_refs,
                                    const CascadeEqPred *d_preds, uint32_t num_preds,
                                    uint32_t cur_key_idx, uint16_t v_off, uint64_t n,
                                    const uint32_t *d_active_cands, const uint64_t *d_filter_mask,
                                    uint32_t sample_n, uint64_t *d_samp_keys, uint8_t *d_samp_tag,
                                    uint32_t *d_ovf) {
    __shared__ TenzzaExprProgramDesc s_prog;
    __shared__ tenzza::expr::ExprProgramMeta s_meta;
    __shared__ tenzza::expr::ExprDeviceCol s_in[tenzza::expr::inlined::kInlineMaxInputs];
    const auto *eref = (kHasActiveExpr && d_expr_refs != nullptr) ? (d_expr_refs + cur_key_idx) : nullptr;
    if constexpr (kHasActiveExpr) tenzza::expr::inlined::LoadInlineProgramToShared(*eref, s_prog, s_meta, s_in);

    const uint32_t idx = blockIdx.x * kBlockThreads + threadIdx.x;
    if (idx >= sample_n) return;
    const uint64_t lo = (static_cast<uint64_t>(idx) * n) / sample_n;
    const uint64_t hi = (static_cast<uint64_t>(idx + 1u) * n) / sample_n;
    uint64_t h = static_cast<uint64_t>(idx) * 0x9E3779B97F4A7C15ULL;
    h = (h ^ (h >> 30u)) * 0xBF58476D1CE4E5B9ULL;
    const uint64_t pos = lo + ((h ^ (h >> 27u)) % ((hi > lo) ? (hi - lo) : 1ULL));
    const uint32_t slot = (d_active_cands != nullptr) ? d_active_cands[pos] : static_cast<uint32_t>(pos);

    d_samp_tag[idx] = 0u;
    d_samp_keys[idx] = 0ULL;
    if (!FilterBitTest(d_filter_mask, slot)) return;
    bool ovf = false;
    if (num_preds > 0u && !EvalCascadePredsDev(d_keys, d_expr_refs, d_preds, num_preds, slot, nullptr, ovf)) {
        if (ovf) atomicOr(d_ovf, 1u);
        return;
    }
    uint64_t ord_k = 0ULL;
    bool more = false;
    const bool valid = EvalActiveKeyDev<kHasActiveExpr>(
        d_keys[cur_key_idx], eref, &s_prog, &s_meta, s_in, slot, v_off, nullptr, ord_k, more, ovf);
    if (ovf) { atomicOr(d_ovf, 1u); return; }
    d_samp_tag[idx] = valid ? 2u : 1u;
    d_samp_keys[idx] = valid ? ord_k : 0ULL;
}

template <bool kHasActiveExpr, bool kHasPreds>
__global__ void TopKSinglePassThresholdKernel(
    const SortKeyColDev *d_keys, const tenzza::expr::inlined::ExprInlineProgramRef *d_expr_refs,
    const CascadeEqPred *d_preds, uint32_t num_preds, uint32_t cur_key_idx, uint16_t v_off,
    uint64_t n, const uint32_t *d_active_cands, const uint64_t *d_filter_mask, KeyBound thresh,
    uint32_t compact_cap, uint32_t *d_strict_rows, uint32_t *d_strict_written,
    uint32_t *d_eq_rows, uint32_t *d_eq_written, unsigned long long *d_counters) {
    __shared__ uint32_t s_strict_buf[kTopKBlkBufCap];
    __shared__ uint32_t s_eq_buf[kTopKBlkBufCap];
    __shared__ uint64_t s_red[kBlockThreads];
    __shared__ uint32_t s_strict_cnt, s_eq_cnt, s_base;
    __shared__ TenzzaExprProgramDesc s_prog;
    __shared__ tenzza::expr::ExprProgramMeta s_meta;
    __shared__ tenzza::expr::ExprDeviceCol s_in[tenzza::expr::inlined::kInlineMaxInputs];
    const auto *eref = (kHasActiveExpr && d_expr_refs != nullptr) ? (d_expr_refs + cur_key_idx) : nullptr;
    if constexpr (kHasActiveExpr) tenzza::expr::inlined::LoadInlineProgramToShared(*eref, s_prog, s_meta, s_in);

    const uint32_t tid = threadIdx.x;
    if (tid == 0u) {
        s_strict_cnt = 0u;
        s_eq_cnt = 0u;
    }
    __syncthreads();

    const SortKeyColDev col = d_keys[cur_key_idx];
    uint64_t row_begin = 0ULL, row_end = 0ULL;
    ComputeBlockRowChunk(n, row_begin, row_end);

    TopKKeyCursor cur{};
    TopKKeyCursor pred_curs[kHasPreds ? kTopKMaxPredCursors : 1u]{};
    uint64_t l_act = 0ULL, l_strict = 0ULL, l_eq = 0ULL;
    uint32_t l_eq_long = 0u, l_ovf = 0u;
    bool strict_capped = false;
    bool eq_capped = (d_eq_rows == nullptr);

    for (uint64_t idx = row_begin + tid; idx < row_end; idx += kBlockThreads) {
        const uint32_t slot =
            (d_active_cands != nullptr) ? d_active_cands[idx] : static_cast<uint32_t>(idx);
        if (!FilterBitTest(d_filter_mask, slot)) continue;
        bool ovf = false;
        if constexpr (kHasPreds) {
            if (!EvalCascadePredsDev(d_keys, d_expr_refs, d_preds, num_preds, slot, pred_curs, ovf)) {
                if (ovf) l_ovf = 1u;
                continue;
            }
        }
        ++l_act;
        uint64_t ord_k = 0ULL;
        bool more = false;
        const bool valid = EvalActiveKeyDev<kHasActiveExpr>(
            col, eref, &s_prog, &s_meta, s_in, slot, v_off, &cur, ord_k, more, ovf);
        if (ovf) {
            l_ovf = 1u;
            continue;
        }
        uint8_t tier = 0u;
        uint64_t rk = 0ULL;
        MakeKeyRank(col, valid, ord_k, tier, rk);
        const int cmp = CompareKeyBound(tier, rk, thresh);
        if (cmp < 0) {
            ++l_strict;
            StageHitDev(slot, compact_cap, s_strict_buf, &s_strict_cnt, d_strict_rows,
                        d_strict_written, strict_capped);
        } else if (cmp == 0) {
            ++l_eq;
            if (more) l_eq_long = 1u;
            if (d_eq_rows != nullptr) {
                StageHitDev(slot, compact_cap, s_eq_buf, &s_eq_cnt, d_eq_rows, d_eq_written,
                            eq_capped);
            }
        }
    }
    __syncthreads();
    FlushStagedHitsDev(compact_cap, s_strict_buf, s_strict_cnt, s_base, d_strict_rows,
                       d_strict_written);
    if (d_eq_rows != nullptr) {
        FlushStagedHitsDev(compact_cap, s_eq_buf, s_eq_cnt, s_base, d_eq_rows, d_eq_written);
    }
    BlockReduceSumToGlobal(l_act, s_red, &d_counters[0]);
    BlockReduceSumToGlobal(l_strict, s_red, &d_counters[1]);
    BlockReduceSumToGlobal(l_eq, s_red, &d_counters[2]);
    if (l_eq_long != 0u) atomicAdd(&d_counters[3], 1ULL);
    if (l_ovf != 0u) atomicAdd(&d_counters[4], 1ULL);
}

__device__ __forceinline__ uint64_t LoadGlobalThreshRelaxed(const unsigned long long *p) {
#if defined(TENZZA_GPU_BACKEND_ROCM) || defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
    return static_cast<uint64_t>(__atomic_load_n(p, __ATOMIC_RELAXED));
#else
    return static_cast<uint64_t>(__ldcg(p));
#endif
}

// Single-pass block-level monotonic atomic threshold kernel (strictly obeying P1-4 invariants):
// 1. target_k = K + OFFSET (remaining target window, never bare K).
// 2. Tightens d_global_thresh via atomicMin ONLY when THIS block itself observed >= target_k active rows.
// 3. Always retains == d_global_thresh boundary ties (preserving secondary keys & stable_tiebreak).
// 4. Operates on a single 64-bit monotonic word within valid_tier (ZERO torn 65-bit KeyBound races).
// 5. Tracks exact kept count in d_counters[1]; host falls back to exact radix cascade on compact_cap overflow.
template <bool kHasActiveExpr, bool kHasPreds>
__global__ void TopKSinglePassDynThreshKernel(
    const SortKeyColDev *d_keys, const tenzza::expr::inlined::ExprInlineProgramRef *d_expr_refs,
    const CascadeEqPred *d_preds, uint32_t num_preds, uint32_t cur_key_idx, uint16_t v_off,
    uint64_t n, const uint32_t *d_active_cands, const uint64_t *d_filter_mask, uint8_t valid_tier,
    uint32_t target_k, uint32_t compact_cap, unsigned long long *d_global_thresh,
    uint32_t *d_strict_rows, uint32_t *d_strict_written, unsigned long long *d_counters) {
    __shared__ uint32_t s_buf[kTopKBlkBufCap];
    __shared__ uint64_t s_keys[kTopKBlkBufCap];
    __shared__ uint64_t s_red[kBlockThreads];
    __shared__ uint32_t s_cnt, s_lt_cnt, s_base, s_flush_cnt;
    __shared__ uint64_t s_thresh;
    __shared__ TenzzaExprProgramDesc s_prog;
    __shared__ tenzza::expr::ExprProgramMeta s_meta;
    __shared__ tenzza::expr::ExprDeviceCol s_in[tenzza::expr::inlined::kInlineMaxInputs];
    const auto *eref = (kHasActiveExpr && d_expr_refs != nullptr) ? (d_expr_refs + cur_key_idx) : nullptr;
    if constexpr (kHasActiveExpr) tenzza::expr::inlined::LoadInlineProgramToShared(*eref, s_prog, s_meta, s_in);

    const uint32_t tid = threadIdx.x;
    if (tid == 0u) {
        s_cnt = 0u;
        s_lt_cnt = 0u;
        s_thresh = LoadGlobalThreshRelaxed(d_global_thresh);
    }
    __syncthreads();

    const SortKeyColDev col = d_keys[cur_key_idx];
    uint64_t row_begin = 0ULL, row_end = 0ULL;
    ComputeBlockRowChunk(n, row_begin, row_end);

    TopKKeyCursor cur{};
    TopKKeyCursor pred_curs[kHasPreds ? kTopKMaxPredCursors : 1u]{};
    uint64_t l_act = 0ULL, l_ovf_written = 0ULL, l_flushed_total = 0ULL;
    uint32_t l_ovf = 0u;
    bool capped = false;

    auto block_tighten_and_prune = [&](bool is_final) {
        __syncthreads();
        const uint32_t raw_cnt = s_cnt;
        const uint32_t m = (raw_cnt < kTopKBlkBufCap) ? raw_cnt : kTopKBlkBufCap;
        // Only run SMEM Bitonic sort when s_lt_cnt >= target_k (guarantees strict progress on d_global_thresh;
        // skips wasted Bitonic sorts when staged rows are ties at s_thresh!).
        if (s_lt_cnt >= target_k && m >= target_k) {
            uint32_t P = 2u;
            while (P < m) P <<= 1u;
            for (uint32_t i = m + tid; i < P; i += kBlockThreads) {
                s_buf[i] = 0xFFFFFFFFu;
                s_keys[i] = UINT64_MAX;
            }
            __syncthreads();
            for (uint32_t k = 2u; k <= P; k <<= 1u) {
                for (uint32_t j = k >> 1u; j > 0u; j >>= 1u) {
                    for (uint32_t i = tid; i < P; i += kBlockThreads) {
                        const uint32_t ixj = i ^ j;
                        if (ixj > i) {
                            const uint32_t sa = s_buf[i], sb = s_buf[ixj];
                            const uint64_t ka = s_keys[i], kb = s_keys[ixj];
                            auto less_kv = [](uint64_t xk, uint32_t xs, uint64_t yk,
                                              uint32_t ys) -> bool {
                                if (xs == 0xFFFFFFFFu) return false;
                                if (ys == 0xFFFFFFFFu) return true;
                                return xk < yk;
                            };
                            if (((i & k) == 0u) ? less_kv(kb, sb, ka, sa) : less_kv(ka, sa, kb, sb)) {
                                s_buf[i] = sb;
                                s_buf[ixj] = sa;
                                s_keys[i] = kb;
                                s_keys[ixj] = ka;
                            }
                        }
                    }
                    __syncthreads();
                }
            }
            if (tid == 0u) {
                const uint64_t t_cand = s_keys[target_k - 1u];
                uint64_t cur_t = LoadGlobalThreshRelaxed(d_global_thresh);
                if (t_cand < cur_t) {
                    const uint64_t prev_t = static_cast<uint64_t>(
                        atomicMin(d_global_thresh, static_cast<unsigned long long>(t_cand)));
                    cur_t = (t_cand < prev_t) ? t_cand : prev_t;
                }
                s_thresh = cur_t;
                uint32_t lo = 0u, hi = m;
                while (lo < hi) {
                    const uint32_t mid = lo + ((hi - lo) >> 1u);
                    if (s_keys[mid] <= cur_t) lo = mid + 1u;
                    else hi = mid;
                }
                uint32_t lt_lo = 0u, lt_hi = lo;
                while (lt_lo < lt_hi) {
                    const uint32_t mid = lt_lo + ((lt_hi - lt_lo) >> 1u);
                    if (s_keys[mid] < cur_t) lt_lo = mid + 1u;
                    else lt_hi = mid;
                }
                s_cnt = lo;
                s_lt_cnt = lt_lo;
            }
            __syncthreads();
        } else {
            if (tid == 0u) {
                s_thresh = LoadGlobalThreshRelaxed(d_global_thresh);
                if (raw_cnt > kTopKBlkBufCap) s_cnt = kTopKBlkBufCap;
            }
            __syncthreads();
        }
        if (!is_final && s_cnt >= (kTopKBlkBufCap - 64u)) {
            if (tid == 0u) s_flush_cnt = 0u;
            __syncthreads();
            const uint32_t cur_m = (s_cnt < kTopKBlkBufCap) ? s_cnt : kTopKBlkBufCap;
            const uint64_t cur_t = s_thresh;
            auto *s_flush = reinterpret_cast<uint32_t *>(s_red);
            for (uint32_t i = tid; i < cur_m; i += kBlockThreads) {
                if (s_keys[i] <= cur_t) {
                    const uint32_t pos = atomicAdd(&s_flush_cnt, 1u);
                    s_flush[pos] = s_buf[i];
                }
            }
            __syncthreads();
            const uint32_t flush_n = s_flush_cnt;
            FlushStagedHitsDev(compact_cap, s_flush, flush_n, s_base, d_strict_rows,
                               d_strict_written);
            if (tid == 0u) {
                l_flushed_total += static_cast<uint64_t>(flush_n);
                s_cnt = 0u;
                s_lt_cnt = 0u;
            }
            __syncthreads();
        }
    };

    uint32_t iter = 0u;
    for (uint64_t base = row_begin; base < row_end; base += kBlockThreads, ++iter) {
        const uint64_t idx = base + tid;
        if (idx < row_end) {
            const uint32_t slot =
                (d_active_cands != nullptr) ? d_active_cands[idx] : static_cast<uint32_t>(idx);
            if (FilterBitTest(d_filter_mask, slot)) {
                bool ovf = false;
                bool pass = true;
                if constexpr (kHasPreds) {
                    pass = EvalCascadePredsDev(d_keys, d_expr_refs, d_preds, num_preds, slot,
                                               pred_curs, ovf);
                    if (ovf) l_ovf = 1u;
                }
                if (pass && !ovf) {
                    ++l_act;
                    uint64_t ord_k = 0ULL;
                    bool more = false;
                    const bool valid = EvalActiveKeyDev<kHasActiveExpr>(
                        col, eref, &s_prog, &s_meta, s_in, slot, v_off, &cur, ord_k, more, ovf);
                    if (ovf) {
                        l_ovf = 1u;
                    } else {
                        uint8_t tier = 0u;
                        uint64_t rk = 0ULL;
                        MakeKeyRank(col, valid, ord_k, tier, rk);
                        const uint64_t cur_t = s_thresh;
                        const bool keep =
                            (tier < valid_tier) || (tier == valid_tier && rk <= cur_t);
                        if (keep) {
                            const uint64_t rk_t = (tier < valid_tier) ? 0ULL : rk;
                            const uint32_t sp = atomicAdd(&s_cnt, 1u);
                            if (sp < kTopKBlkBufCap) {
                                s_buf[sp] = slot;
                                s_keys[sp] = rk_t;
                                if (rk_t < cur_t) atomicAdd(&s_lt_cnt, 1u);
                            } else {
                                ++l_ovf_written;
                                if (!capped) {
                                    const uint32_t gp = atomicAdd(d_strict_written, 1u);
                                    if (gp < compact_cap) d_strict_rows[gp] = slot;
                                    else capped = true;
                                }
                            }
                        }
                    }
                }
            }
        }
        if ((iter & (kTopKDynCheckStrideIters - 1u)) == (kTopKDynCheckStrideIters - 1u)) {
            block_tighten_and_prune(false);
        }
    }
    block_tighten_and_prune(true);

    if (tid == 0u) s_flush_cnt = 0u;
    __syncthreads();
    const uint32_t final_m = (s_cnt < kTopKBlkBufCap) ? s_cnt : kTopKBlkBufCap;
    const uint64_t final_t = s_thresh;
    auto *s_flush = reinterpret_cast<uint32_t *>(s_red);
    for (uint32_t i = tid; i < final_m; i += kBlockThreads) {
        if (s_keys[i] <= final_t) {
            const uint32_t pos = atomicAdd(&s_flush_cnt, 1u);
            s_flush[pos] = s_buf[i];
        }
    }
    __syncthreads();
    const uint32_t fn = s_flush_cnt;
    FlushStagedHitsDev(compact_cap, s_flush, fn, s_base, d_strict_rows, d_strict_written);
    if (tid == 0u) l_flushed_total += static_cast<uint64_t>(fn);
    __syncthreads();

    BlockReduceSumToGlobal(l_act, s_red, &d_counters[0]);
    BlockReduceSumToGlobal(l_ovf_written + l_flushed_total, s_red, &d_counters[1]);
    if (l_ovf != 0u) atomicAdd(&d_counters[4], 1ULL);
}

// Single-block SMEM Bitonic Top-K finalizer for <= 4096 candidates (41.5 KiB SMEM < 48 KiB).
// Evaluates key0 once into SMEM, sorts by exact multi-key comparator on ties, and writes final
// [slice_begin, slice_begin + slice_count) row IDs directly (skipping RadixSortKeys & RunMultiKeySort).
__global__ void TopKSmemBitonicFinalizeKernel(
    const SortKeyColDev *d_keys, uint32_t num_keys, uint8_t stable_tiebreak,
    const uint32_t *d_cands, uint32_t cand_cnt, uint32_t slice_begin, uint32_t slice_count,
    uint32_t *d_out_row_ids) {
    __shared__ uint64_t s_k0[kTopKSmemFinalizeMax];
    __shared__ uint16_t s_pos[kTopKSmemFinalizeMax];
    __shared__ uint32_t s_t0_bits[kTopKSmemFinalizeMax / 32u];
    __shared__ uint32_t s_any_k0_long;

    const uint32_t tid = threadIdx.x;
    if (tid < (kTopKSmemFinalizeMax / 32u)) s_t0_bits[tid] = 0u;
    if (tid == 0u) s_any_k0_long = 0u;
    __syncthreads();

    uint32_t P = 1u;
    while (P < cand_cnt) P <<= 1u;

    const SortKeyColDev col0 = d_keys[0];
    const uint32_t valid_tier = (col0.nulls_last != 0u) ? 0u : 1u;
    TopKKeyCursor cur{};
    uint32_t local_long = 0u;

    for (uint32_t i = tid; i < P; i += kBlockThreads) {
        if (i < cand_cnt) {
            const uint32_t row = d_cands[i];
            uint64_t ord_k = 0ULL;
            bool more = false;
            const bool valid = EvalTopKPlainKeyDev(col0, row, 0u, &cur, ord_k, more);
            uint8_t tier = 0u;
            uint64_t rk = 0ULL;
            MakeKeyRank(col0, valid, ord_k, tier, rk);
            s_k0[i] = rk;
            s_pos[i] = static_cast<uint16_t>(i);
            if (tier != 0u) atomicOr(&s_t0_bits[i >> 5u], 1u << (i & 31u));
            if (valid && more) local_long = 1u;
        } else {
            s_k0[i] = UINT64_MAX;
            s_pos[i] = 0xFFFFu;
        }
    }
    if (local_long != 0u) atomicOr(&s_any_k0_long, 1u);
    __syncthreads();

    const bool k0_exact_only = (num_keys == 1u && s_any_k0_long == 0u);
    const bool k0_has_long = (s_any_k0_long != 0u);
    const DirectMultiKeyRowCompare dcmp{d_keys, num_keys, stable_tiebreak};

    auto less_pos = [&](uint16_t pa, uint16_t pb) -> bool {
        if (pa == 0xFFFFu) return false;
        if (pb == 0xFFFFu) return true;
        const uint32_t ta = (s_t0_bits[pa >> 5u] >> (pa & 31u)) & 1u;
        const uint32_t tb = (s_t0_bits[pb >> 5u] >> (pb & 31u)) & 1u;
        if (ta != tb) return ta < tb;
        const uint64_t ka = s_k0[pa];
        const uint64_t kb = s_k0[pb];
        if (ka != kb) return ka < kb;
        const uint32_t ra = d_cands[pa];
        const uint32_t rb = d_cands[pb];
        if (k0_exact_only) return (stable_tiebreak != 0u) ? (ra < rb) : false;
        return dcmp.LessAfterKey0Prefix(ra, rb, k0_has_long && (ta == valid_tier));
    };

    for (uint32_t k = 2u; k <= P; k <<= 1u) {
        for (uint32_t j = k >> 1u; j > 0u; j >>= 1u) {
            for (uint32_t i = tid; i < P; i += kBlockThreads) {
                const uint32_t ixj = i ^ j;
                if (ixj > i) {
                    const uint16_t pa = s_pos[i];
                    const uint16_t pb = s_pos[ixj];
                    if (((i & k) == 0u) ? less_pos(pb, pa) : less_pos(pa, pb)) {
                        s_pos[i] = pb;
                        s_pos[ixj] = pa;
                    }
                }
            }
            __syncthreads();
        }
    }

    for (uint32_t i = tid; i < slice_count; i += kBlockThreads) {
        d_out_row_ids[i] = d_cands[s_pos[slice_begin + i]];
    }
}

__global__ void TopKSinglePassThresholdCachedKernel(
    const uint64_t *d_cached_keys, uint8_t nulls_last, uint64_t n, const uint32_t *d_active_cands,
    KeyBound thresh, uint32_t compact_cap, uint32_t *d_strict_rows, uint32_t *d_strict_written,
    uint32_t *d_eq_rows, uint32_t *d_eq_written, unsigned long long *d_counters) {
    __shared__ uint32_t s_strict_buf[kTopKBlkBufCap];
    __shared__ uint32_t s_eq_buf[kTopKBlkBufCap];
    __shared__ uint64_t s_red[kBlockThreads];
    __shared__ uint32_t s_strict_cnt, s_eq_cnt, s_base;
    const uint32_t tid = threadIdx.x;
    if (tid == 0u) {
        s_strict_cnt = 0u;
        s_eq_cnt = 0u;
    }
    __syncthreads();

    uint64_t row_begin = 0ULL, row_end = 0ULL;
    ComputeBlockRowChunk(n, row_begin, row_end);

    const uint8_t valid_tier = (nulls_last != 0u) ? 0u : 1u;
    const uint8_t null_tier = (nulls_last != 0u) ? 1u : 0u;
    uint64_t l_act = 0ULL, l_strict = 0ULL, l_eq = 0ULL;
    uint32_t l_eq_long = 0u;
    bool strict_capped = false;
    bool eq_capped = (d_eq_rows == nullptr);

    for (uint64_t idx = row_begin + tid; idx < row_end; idx += kBlockThreads) {
        const uint64_t cv = d_cached_keys[idx];
        if ((cv & kCachedInactiveFlag) != 0ULL) continue;
        ++l_act;
        const bool valid = (cv & kFlexNullSentinel) == 0ULL;
        const uint8_t tier = valid ? valid_tier : null_tier;
        const uint64_t rk = valid ? (cv & kRadix257Mask57) : 0ULL;
        const int cmp = CompareKeyBound(tier, rk, thresh);
        if (cmp < 0) {
            ++l_strict;
            const uint32_t slot =
                (d_active_cands != nullptr) ? d_active_cands[idx] : static_cast<uint32_t>(idx);
            StageHitDev(slot, compact_cap, s_strict_buf, &s_strict_cnt, d_strict_rows,
                        d_strict_written, strict_capped);
        } else if (cmp == 0) {
            ++l_eq;
            if (valid && (cv & kFlexLongFlag) != 0ULL) l_eq_long = 1u;
            if (d_eq_rows != nullptr) {
                const uint32_t slot =
                    (d_active_cands != nullptr) ? d_active_cands[idx] : static_cast<uint32_t>(idx);
                StageHitDev(slot, compact_cap, s_eq_buf, &s_eq_cnt, d_eq_rows, d_eq_written,
                            eq_capped);
            }
        }
    }
    __syncthreads();
    FlushStagedHitsDev(compact_cap, s_strict_buf, s_strict_cnt, s_base, d_strict_rows,
                       d_strict_written);
    if (d_eq_rows != nullptr) {
        FlushStagedHitsDev(compact_cap, s_eq_buf, s_eq_cnt, s_base, d_eq_rows, d_eq_written);
    }
    BlockReduceSumToGlobal(l_act, s_red, &d_counters[0]);
    BlockReduceSumToGlobal(l_strict, s_red, &d_counters[1]);
    BlockReduceSumToGlobal(l_eq, s_red, &d_counters[2]);
    if (l_eq_long != 0u) atomicAdd(&d_counters[3], 1ULL);
}

template <bool kHasActiveExpr, bool kHasPreds>
__global__ void TopKCascadeStatsKernel(
    const SortKeyColDev *d_keys, const tenzza::expr::inlined::ExprInlineProgramRef *d_expr_refs,
    const CascadeEqPred *d_preds, uint32_t num_preds, uint32_t cur_key_idx, uint16_t v_off,
    uint64_t n, const uint32_t *d_active_cands, const uint64_t *d_filter_mask,
    uint64_t *d_blk_min, uint64_t *d_blk_max, uint64_t *d_blk_valid, uint64_t *d_blk_active,
    uint32_t *d_ovf_flag) {
    __shared__ uint64_t s_min[kBlockThreads], s_max[kBlockThreads], s_val[kBlockThreads], s_act[kBlockThreads];
    __shared__ TenzzaExprProgramDesc s_prog;
    __shared__ tenzza::expr::ExprProgramMeta s_meta;
    __shared__ tenzza::expr::ExprDeviceCol s_in[tenzza::expr::inlined::kInlineMaxInputs];
    const auto *eref = (kHasActiveExpr && d_expr_refs != nullptr) ? (d_expr_refs + cur_key_idx) : nullptr;
    if constexpr (kHasActiveExpr) tenzza::expr::inlined::LoadInlineProgramToShared(*eref, s_prog, s_meta, s_in);

    const uint32_t tid = threadIdx.x;
    const SortKeyColDev col = d_keys[cur_key_idx];
    uint64_t row_begin = 0ULL, row_end = 0ULL;
    ComputeBlockRowChunk(n, row_begin, row_end);
    TopKKeyCursor cur{};
    TopKKeyCursor pred_curs[kHasPreds ? kTopKMaxPredCursors : 1u]{};
    uint64_t lmin = UINT64_MAX, lmax = 0ULL, lval = 0ULL, lact = 0ULL;
    uint32_t lovf = 0u;
    for (uint64_t idx = row_begin + tid; idx < row_end; idx += kBlockThreads) {
        const uint32_t slot =
            (d_active_cands != nullptr) ? d_active_cands[idx] : static_cast<uint32_t>(idx);
        if (!FilterBitTest(d_filter_mask, slot)) continue;
        bool ovf = false;
        if constexpr (kHasPreds) {
            if (!EvalCascadePredsDev(d_keys, d_expr_refs, d_preds, num_preds, slot, pred_curs, ovf)) {
                if (ovf) lovf = 1u;
                continue;
            }
        }
        ++lact;
        uint64_t k = 0ULL;
        bool more = false;
        const bool valid = EvalActiveKeyDev<kHasActiveExpr>(
            col, eref, &s_prog, &s_meta, s_in, slot, v_off, &cur, k, more, ovf);
        if (ovf) lovf = 1u;
        else if (valid) { if (k < lmin) lmin = k; if (k > lmax) lmax = k; ++lval; }
    }
    s_min[tid] = lmin; s_max[tid] = lmax; s_val[tid] = lval; s_act[tid] = lact;
    __syncthreads();
    for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) {
            if (s_min[tid + s] < s_min[tid]) s_min[tid] = s_min[tid + s];
            if (s_max[tid + s] > s_max[tid]) s_max[tid] = s_max[tid + s];
            s_val[tid] += s_val[tid + s];
            s_act[tid] += s_act[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0u) {
        d_blk_min[blockIdx.x] = s_min[0]; d_blk_max[blockIdx.x] = s_max[0];
        d_blk_valid[blockIdx.x] = s_val[0]; d_blk_active[blockIdx.x] = s_act[0];
    }
    if (lovf != 0u) atomicOr(d_ovf_flag, 1u);
}

// Single-pass FSST/VARCHAR decode + stats cache for miss/radix path (decodes FSST at most ONCE).
template <bool kHasPreds>
__global__ void TopKCacheVarcharKeyAndStatsKernel(
    const SortKeyColDev *d_keys, const tenzza::expr::inlined::ExprInlineProgramRef *d_expr_refs,
    const CascadeEqPred *d_preds, uint32_t num_preds, uint32_t cur_key_idx, uint16_t v_off,
    uint64_t n, const uint32_t *d_active_cands, const uint64_t *d_filter_mask,
    uint64_t *d_cached_keys, uint64_t *d_blk_min, uint64_t *d_blk_max, uint64_t *d_blk_valid,
    uint64_t *d_blk_active, uint32_t *d_ovf_flag) {
    __shared__ uint64_t s_min[kBlockThreads], s_max[kBlockThreads], s_val[kBlockThreads], s_act[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    const SortKeyColDev col = d_keys[cur_key_idx];
    uint64_t row_begin = 0ULL, row_end = 0ULL;
    ComputeBlockRowChunk(n, row_begin, row_end);
    TopKKeyCursor cur{};
    TopKKeyCursor pred_curs[kHasPreds ? kTopKMaxPredCursors : 1u]{};
    uint64_t lmin = UINT64_MAX, lmax = 0ULL, lval = 0ULL, lact = 0ULL;
    uint32_t lovf = 0u;

    for (uint64_t idx = row_begin + tid; idx < row_end; idx += kBlockThreads) {
        const uint32_t slot =
            (d_active_cands != nullptr) ? d_active_cands[idx] : static_cast<uint32_t>(idx);
        if (!FilterBitTest(d_filter_mask, slot)) {
            d_cached_keys[idx] = kCachedInactiveFlag;
            continue;
        }
        bool ovf = false;
        if constexpr (kHasPreds) {
            if (!EvalCascadePredsDev(d_keys, d_expr_refs, d_preds, num_preds, slot, pred_curs, ovf)) {
                if (ovf) lovf = 1u;
                d_cached_keys[idx] = kCachedInactiveFlag;
                continue;
            }
        }
        ++lact;
        uint64_t k = 0ULL;
        bool more = false;
        const bool valid = EvalTopKPlainKeyDev(col, slot, v_off, &cur, k, more);
        if (!valid) {
            d_cached_keys[idx] = kFlexNullSentinel;
        } else {
            d_cached_keys[idx] = (k & kRadix257Mask57) | (more ? kFlexLongFlag : 0ULL);
            if (k < lmin) lmin = k;
            if (k > lmax) lmax = k;
            ++lval;
        }
    }
    s_min[tid] = lmin; s_max[tid] = lmax; s_val[tid] = lval; s_act[tid] = lact;
    __syncthreads();
    for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) {
            if (s_min[tid + s] < s_min[tid]) s_min[tid] = s_min[tid + s];
            if (s_max[tid + s] > s_max[tid]) s_max[tid] = s_max[tid + s];
            s_val[tid] += s_val[tid + s];
            s_act[tid] += s_act[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0u) {
        d_blk_min[blockIdx.x] = s_min[0]; d_blk_max[blockIdx.x] = s_max[0];
        d_blk_valid[blockIdx.x] = s_val[0]; d_blk_active[blockIdx.x] = s_act[0];
    }
    if (lovf != 0u) atomicOr(d_ovf_flag, 1u);
}

template <bool kHasActiveExpr, bool kHasPreds>
__global__ void TopKCascadeRadixHistKernel(
    const SortKeyColDev *d_keys, const tenzza::expr::inlined::ExprInlineProgramRef *d_expr_refs,
    const CascadeEqPred *d_preds, uint32_t num_preds, uint32_t cur_key_idx, uint16_t v_off,
    uint64_t n, const uint32_t *d_active_cands, const uint64_t *d_filter_mask, uint64_t prefix,
    uint64_t prefix_mask, uint32_t shift, uint32_t num_bins, uint32_t *d_hist) {
    __shared__ uint32_t s_hist[kTopKSmemHistMaxBins];
    __shared__ TenzzaExprProgramDesc s_prog;
    __shared__ tenzza::expr::ExprProgramMeta s_meta;
    __shared__ tenzza::expr::ExprDeviceCol s_in[tenzza::expr::inlined::kInlineMaxInputs];
    const auto *eref = (kHasActiveExpr && d_expr_refs != nullptr) ? (d_expr_refs + cur_key_idx) : nullptr;
    if constexpr (kHasActiveExpr) tenzza::expr::inlined::LoadInlineProgramToShared(*eref, s_prog, s_meta, s_in);

    const uint32_t tid = threadIdx.x;
    const bool use_smem = (num_bins <= kTopKSmemHistMaxBins);
    if (use_smem) {
        for (uint32_t b = tid; b < num_bins; b += kBlockThreads) s_hist[b] = 0u;
        __syncthreads();
    }

    const SortKeyColDev col = d_keys[cur_key_idx];
    const uint64_t bin_mask = static_cast<uint64_t>(num_bins - 1u);
    uint64_t row_begin = 0ULL, row_end = 0ULL;
    ComputeBlockRowChunk(n, row_begin, row_end);
    TopKKeyCursor cur{};
    TopKKeyCursor pred_curs[kHasPreds ? kTopKMaxPredCursors : 1u]{};
    uint32_t last_bin = 0xFFFFFFFFu;
    uint32_t run_cnt = 0u;

    for (uint64_t idx = row_begin + tid; idx < row_end; idx += kBlockThreads) {
        const uint32_t slot =
            (d_active_cands != nullptr) ? d_active_cands[idx] : static_cast<uint32_t>(idx);
        if (!FilterBitTest(d_filter_mask, slot)) continue;
        bool ovf = false;
        if constexpr (kHasPreds) {
            if (!EvalCascadePredsDev(d_keys, d_expr_refs, d_preds, num_preds, slot, pred_curs, ovf)) continue;
        }
        uint64_t k = 0ULL;
        bool more = false;
        const bool valid = EvalActiveKeyDev<kHasActiveExpr>(
            col, eref, &s_prog, &s_meta, s_in, slot, v_off, &cur, k, more, ovf);
        if (!valid || ovf || (k & prefix_mask) != prefix) continue;
        const uint32_t bin = static_cast<uint32_t>((k >> shift) & bin_mask);
        if (use_smem) {
            atomicAdd(&s_hist[bin], 1u);
        } else if (bin == last_bin) {
            ++run_cnt;
        } else {
            if (run_cnt > 0u) atomicAdd(&d_hist[last_bin], run_cnt);
            last_bin = bin;
            run_cnt = 1u;
        }
    }
    if (!use_smem) {
        if (run_cnt > 0u) atomicAdd(&d_hist[last_bin], run_cnt);
    } else {
        __syncthreads();
        for (uint32_t b = tid; b < num_bins; b += kBlockThreads) {
            if (s_hist[b] != 0u) atomicAdd(&d_hist[b], s_hist[b]);
        }
    }
}

__global__ void TopKCascadeRadixHistCachedKernel(const uint64_t *d_cached_keys, uint64_t n,
                                                 uint64_t prefix, uint64_t prefix_mask,
                                                 uint32_t shift, uint32_t num_bins,
                                                 uint32_t *d_hist) {
    __shared__ uint32_t s_hist[kTopKSmemHistMaxBins];
    const uint32_t tid = threadIdx.x;
    const bool use_smem = (num_bins <= kTopKSmemHistMaxBins);
    if (use_smem) {
        for (uint32_t b = tid; b < num_bins; b += kBlockThreads) s_hist[b] = 0u;
        __syncthreads();
    }

    const uint64_t bin_mask = static_cast<uint64_t>(num_bins - 1u);
    uint64_t row_begin = 0ULL, row_end = 0ULL;
    ComputeBlockRowChunk(n, row_begin, row_end);
    uint32_t last_bin = 0xFFFFFFFFu;
    uint32_t run_cnt = 0u;

    for (uint64_t idx = row_begin + tid; idx < row_end; idx += kBlockThreads) {
        const uint64_t cv = d_cached_keys[idx];
        if ((cv & (kCachedInactiveFlag | kFlexNullSentinel)) != 0ULL) continue;
        const uint64_t k = cv & kRadix257Mask57;
        if ((k & prefix_mask) != prefix) continue;
        const uint32_t bin = static_cast<uint32_t>((k >> shift) & bin_mask);
        if (use_smem) {
            atomicAdd(&s_hist[bin], 1u);
        } else if (bin == last_bin) {
            ++run_cnt;
        } else {
            if (run_cnt > 0u) atomicAdd(&d_hist[last_bin], run_cnt);
            last_bin = bin;
            run_cnt = 1u;
        }
    }
    if (!use_smem) {
        if (run_cnt > 0u) atomicAdd(&d_hist[last_bin], run_cnt);
    } else {
        __syncthreads();
        for (uint32_t b = tid; b < num_bins; b += kBlockThreads) {
            if (s_hist[b] != 0u) atomicAdd(&d_hist[b], s_hist[b]);
        }
    }
}

__global__ void TopKBlockMatchCountsKernel(const SortKeyColDev *d_keys,
                                           const tenzza::expr::inlined::ExprInlineProgramRef *d_expr_refs,
                                           const CascadeEqPred *d_preds, uint32_t num_preds,
                                           uint64_t range_lo, uint64_t range_hi,
                                           const uint64_t *d_filter_mask, uint64_t *d_blk_counts) {
    __shared__ uint64_t s_sum[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    uint64_t c0 = 0ULL, c1 = 0ULL;
    ComputeBlockRowChunk((range_hi > range_lo) ? (range_hi - range_lo) : 0ULL, c0, c1);
    TopKKeyCursor pred_curs[kTopKMaxPredCursors]{};
    uint64_t lcnt = 0ULL;
    for (uint64_t slot = range_lo + c0 + tid; slot < range_lo + c1; slot += kBlockThreads) {
        if (!FilterBitTest(d_filter_mask, slot)) continue;
        bool ovf = false;
        if (EvalCascadePredsDev(d_keys, d_expr_refs, d_preds, num_preds, static_cast<uint32_t>(slot), pred_curs, ovf) && !ovf) ++lcnt;
    }
    s_sum[tid] = lcnt;
    __syncthreads();
    for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) s_sum[tid] += s_sum[tid + s];
        __syncthreads();
    }
    if (tid == 0u) d_blk_counts[blockIdx.x] = s_sum[0];
}

__global__ void TopKCollectMatchingRangeKernel(
    const SortKeyColDev *d_keys, const tenzza::expr::inlined::ExprInlineProgramRef *d_expr_refs,
    const CascadeEqPred *d_preds, uint32_t num_preds, uint64_t range_lo, uint64_t range_hi,
    const uint64_t *d_filter_mask, uint32_t max_out, uint32_t *d_out, uint32_t *d_written) {
    __shared__ uint32_t s_buf[kTopKBlkBufCap];
    __shared__ uint32_t s_cnt, s_base;
    const uint32_t tid = threadIdx.x;
    if (tid == 0u) s_cnt = 0u;
    __syncthreads();

    uint64_t c0 = 0ULL, c1 = 0ULL;
    ComputeBlockRowChunk((range_hi > range_lo) ? (range_hi - range_lo) : 0ULL, c0, c1);
    TopKKeyCursor pred_curs[kTopKMaxPredCursors]{};
    bool capped = false;
    for (uint64_t slot = range_lo + c0 + tid; slot < range_lo + c1; slot += kBlockThreads) {
        if (!FilterBitTest(d_filter_mask, slot)) continue;
        bool ovf = false;
        if (EvalCascadePredsDev(d_keys, d_expr_refs, d_preds, num_preds, static_cast<uint32_t>(slot), pred_curs, ovf) && !ovf) {
            StageHitDev(static_cast<uint32_t>(slot), max_out, s_buf, &s_cnt, d_out, d_written,
                        capped);
        }
    }
    __syncthreads();
    FlushStagedHitsDev(max_out, s_buf, s_cnt, s_base, d_out, d_written);
}


struct TopKScratchLayout {
    uint32_t *d_final_out = nullptr;
    uint32_t *d_strict_rows = nullptr;
    uint32_t *d_eq_rows = nullptr;
    uint32_t *d_winners = nullptr;
    void *d_temp_sort = nullptr;
    SortKeyColDev *d_keys_desc = nullptr;
    CascadeEqPred *d_preds = nullptr;
    uint64_t *d_samp_keys = nullptr;
    uint8_t *d_samp_tag = nullptr;
    uint64_t *d_blk_min = nullptr;
    uint64_t *d_blk_max = nullptr;
    uint64_t *d_blk_val = nullptr;
    uint64_t *d_blk_act = nullptr;
    uint32_t *d_hist = nullptr;
    unsigned long long *d_counters = nullptr;
    uint32_t *d_written = nullptr;
    tenzza::expr::inlined::ExprInlineProgramRef *d_expr_refs = nullptr;
    uint32_t *d_cands_buf = nullptr;
    uint64_t *d_cached_keys = nullptr;
    size_t cands_cap = 0u;
    size_t cached_cap = 0u;
};

inline KeyBound PickSampleThresholdBound(const SortKeyColDev &col, const uint64_t *h_keys,
                                         const uint8_t *h_tag, uint32_t sample_n, uint64_t total_n,
                                         uint64_t remaining, uint64_t compact_cap) {
    uint32_t samp_active = 0u, samp_null = 0u;
    std::vector<uint64_t> valid_vals;
    valid_vals.reserve(sample_n);
    for (uint32_t i = 0u; i < sample_n; ++i) {
        if (h_tag[i] == 0u) continue;
        ++samp_active;
        if (h_tag[i] == 1u) ++samp_null;
        else valid_vals.push_back(h_keys[i]);
    }
    const KeyBound kAcceptAll{2u, {}, 0ULL};
    if (samp_active < 64u) return kAcceptAll;
    const double scale = static_cast<double>(total_n) / static_cast<double>(sample_n);
    const double est_active = static_cast<double>(samp_active) * scale;
    if (est_active <= static_cast<double>(compact_cap) * 0.5) return kAcceptAll;

    const uint32_t samp_valid = static_cast<uint32_t>(valid_vals.size());
    const double est_null = static_cast<double>(samp_null) * scale;
    const double est_valid = static_cast<double>(samp_valid) * scale;
    if (col.nulls_last == 0u) {
        if (samp_valid == 0u || est_null >= static_cast<double>(remaining) * 2.0 + 4096.0) return KeyBound{0u, {}, 0ULL};
    } else if (samp_valid == 0u || (est_valid < static_cast<double>(remaining) * 0.9 && samp_null > 0u)) {
        return KeyBound{1u, {}, 0ULL};
    }

    const double base_nulls = (col.nulls_last == 0u) ? est_null : 0.0;
    const double need_valid = std::max<double>(1.0, static_cast<double>(remaining) - base_nulls);
    const double mu = (est_valid > 0.0) ? ((need_valid / est_valid) * static_cast<double>(samp_valid)) : 1.0;
    const double sq = std::sqrt(std::max<double>(mu, 1.0));
    const double want_d = mu + 4.0 * sq + 12.0;
    const double cap_d = std::max<double>(
        mu + 4.0 * sq + 12.0,
        (static_cast<double>(compact_cap) * 0.6 / std::max<double>(est_active, 1.0)) * static_cast<double>(samp_active));
    uint32_t r_idx = static_cast<uint32_t>(std::ceil(std::min<double>(want_d, cap_d)));
    if (r_idx >= samp_valid) r_idx = samp_valid - 1u;
    std::nth_element(valid_vals.begin(), valid_vals.begin() + r_idx, valid_vals.end());
    uint64_t pivot = valid_vals[r_idx];

    uint32_t samp_lt = 0u, samp_eq = 0u;
    uint64_t max_lt = 0ULL;
    for (uint64_t v : valid_vals) {
        if (v < pivot) { if (samp_lt == 0u || v > max_lt) max_lt = v; ++samp_lt; }
        else if (v == pivot) ++samp_eq;
    }
    if (static_cast<double>(samp_eq) * scale > static_cast<double>(compact_cap) * 0.5 &&
        static_cast<double>(samp_lt) >= (mu + 4.0 * sq + 12.0) && samp_lt > 0u) {
        pivot = max_lt;
    }
    return KeyBound{static_cast<uint8_t>((col.nulls_last != 0u) ? 0u : 1u), {}, pivot};
}


} // namespace

bool TryBuildFixedCompDirectView(const std::shared_ptr<tenzza::storage::internal::GpuFixedCompCol> &fc,
                                        int32_t dtype, uint64_t n, int32_t device_id,
                                        FixedCompColView &view_out, uint8_t &has_nulls_out) {
    if (!fc || fc->total_rows < n || fc->num_segs == 0u || !fc->d_segs) return false;
    if (fc->src_width != 1u && fc->src_width != 2u && fc->src_width != 4u && fc->src_width != 8u) return false;
    const bool is_float = (dtype == TENZZA_DTYPE_F32 || dtype == TENZZA_DTYPE_F64);
    if ((dtype == TENZZA_DTYPE_F32 && fc->src_width != 4u) || (dtype == TENZZA_DTYPE_F64 && fc->src_width != 8u)) return false;
    bool need_bp_check = false;
    bool any_null = fc->has_null;
    for (const auto &seg : fc->h_segs) {
        if (is_float && seg.src_width != fc->src_width) return false;
        if (seg.encoding == TENZZA_FIXED_SEG_CONST_ALL_NULL ||
            seg.valid_kind == TENZZA_VALID_ALL_NULL) { any_null = true; continue; }
        if (seg.valid_kind == TENZZA_VALID_BITMASK) {
            if (!fc->d_valid_bits) return false;
            any_null = true;
        }
        if (seg.encoding == TENZZA_FIXED_SEG_CONST_VAL) continue;
        if (seg.encoding == TENZZA_FIXED_SEG_UNCOMPRESSED) {
            if (!fc->d_payload) return false;
        } else if (seg.encoding == TENZZA_FIXED_SEG_RLE) {
            if (!fc->d_payload || !fc->d_rle_prefix || seg.entry_count == 0u) return false;
        } else if (seg.encoding == TENZZA_FIXED_SEG_BITPACKING) {
            if (is_float || !fc->d_payload || seg.entry_count == 0u) return false;
            need_bp_check = true;
        } else {
            return false;
        }
    }
    if (need_bp_check) {
        if (fc->bp_supported_checked) {
            if (!fc->bp_supported) return false;
        } else {
            DefaultStreamFence fence;
            auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(tenzza::runtime::arena_pool::ExecLane::FAST, kScratchAlign, device_id);
            if (!sc || !sc.Ensure(kScratchAlign, 64u, device_id)) return false;
            hipStream_t stream = sc.stream();
            StreamSyncGuard guard(stream);
            if (!fence.Wait(stream)) return false;
            guard.dirty = true;
            auto *d_bad = reinterpret_cast<uint32_t *>(sc.d_base());
            auto *h_bad = reinterpret_cast<uint32_t *>(sc.h_meta());
            if (HipFail(hipMemsetAsync(d_bad, 0, sizeof(uint32_t), stream))) return false;
            CheckFixedCompBpSupportedKernel<<<std::min<uint32_t>(fc->num_segs, 2048u), kBlockThreads, 0, stream>>>(
                fc->d_segs, fc->d_payload, fc->num_segs, d_bad);
            if (HipFail(hipGetLastError()) ||
                HipFail(hipMemcpyAsync(h_bad, d_bad, sizeof(uint32_t), hipMemcpyDeviceToHost, stream)) ||
                HipFail(hipStreamSynchronize(stream))) return false;
            guard.dirty = false;
            if (*h_bad != 0u) return false;
        }
    }
    view_out = FixedCompColView{fc->d_segs, fc->d_payload, fc->d_valid_bits, fc->d_rle_prefix, fc->num_segs, 0u};
    has_nulls_out = any_null ? 1u : 0u;
    return true;
}



// ---------------------------------------------------------------------------
// 3b. Code-Level Per-RG Top-K Selector for Byte-Lex-Sorted VarcharNative Dicts
// ---------------------------------------------------------------------------
constexpr uint32_t kSortedLexTopKMaxFilteredDict = 4096u;

__device__ __forceinline__ void ComputeSortedLexRgCutoff(
    const uint32_t *w, bool w_is_filtered_hist, uint32_t num_entries, uint32_t seg_rows,
    uint8_t valid_kind, uint8_t seg_has_null, uint8_t descending, uint8_t nulls_last,
    uint32_t need, uint32_t &strict_lo_out, uint32_t &strict_hi_out, uint32_t &has_cut_out,
    uint32_t &cut_code_out, uint32_t &rem_cut_out, uint32_t &rem_null_out,
    uint32_t &seg_total_out) {
    strict_lo_out = 1u;
    strict_hi_out = 1u;
    has_cut_out = 0u;
    cut_code_out = 0u;
    rem_cut_out = 0u;
    rem_null_out = 0u;
    seg_total_out = 0u;
    if (need == 0u || seg_rows == 0u) return;

    const uint32_t null_cnt =
        (valid_kind == TENZZA_VALID_ALL_NULL)
            ? (w_is_filtered_hist ? w[0] : seg_rows)
            : ((seg_has_null != 0u && w != nullptr) ? w[0] : 0u);
    if (valid_kind == TENZZA_VALID_ALL_NULL || num_entries <= 1u) {
        rem_null_out = (null_cnt < need) ? null_cnt : need;
        seg_total_out = rem_null_out;
        return;
    }

    uint32_t rem_nn = need;
    if (nulls_last == 0u) {
        rem_null_out = (null_cnt < need) ? null_cnt : need;
        rem_nn = need - rem_null_out;
    }

    uint32_t taken_nn = 0u;
    if (rem_nn > 0u) {
        if (descending == 0u) {
            uint32_t last_strict = 0u;
            for (uint32_t c = 1u; c < num_entries && rem_nn > 0u; ++c) {
                const uint32_t wc = w[c];
                if (wc == 0u) continue;
                if (wc <= rem_nn) {
                    rem_nn -= wc;
                    taken_nn += wc;
                    last_strict = c;
                } else {
                    has_cut_out = 1u;
                    cut_code_out = c;
                    rem_cut_out = rem_nn;
                    taken_nn += rem_nn;
                    rem_nn = 0u;
                }
            }
            if (last_strict >= 1u) {
                strict_lo_out = 1u;
                strict_hi_out = last_strict + 1u;
            }
        } else {
            uint32_t first_strict = num_entries;
            for (uint32_t c = num_entries; c > 1u && rem_nn > 0u; --c) {
                const uint32_t code = c - 1u;
                const uint32_t wc = w[code];
                if (wc == 0u) continue;
                if (wc <= rem_nn) {
                    rem_nn -= wc;
                    taken_nn += wc;
                    first_strict = code;
                } else {
                    has_cut_out = 1u;
                    cut_code_out = code;
                    rem_cut_out = rem_nn;
                    taken_nn += rem_nn;
                    rem_nn = 0u;
                }
            }
            if (first_strict < num_entries) {
                strict_lo_out = first_strict;
                strict_hi_out = num_entries;
            }
        }
    }

    if (nulls_last != 0u && taken_nn < need) {
        const uint32_t room = need - taken_nn;
        rem_null_out = (null_cnt < room) ? null_cnt : room;
    }
    seg_total_out = taken_nn + rem_null_out;
}

template <bool kFiltered>
__global__ void SortedLexCodeTopKSelectKernel(
    tenzza::common::storage_views::VNativeColView vn, uint64_t n,
    const uint64_t *__restrict__ d_filter_mask, uint8_t descending, uint8_t nulls_last,
    uint32_t need, uint32_t *__restrict__ d_cand_rows, unsigned long long *__restrict__ d_counters) {
    __shared__ uint32_t s_hist[kFiltered ? kSortedLexTopKMaxFilteredDict : 1u];
    __shared__ uint32_t s_scan[kBlockThreads];
    __shared__ uint32_t s_meta[9]; // abort, slo, shi, has_cut, cut, rem_cut, rem_null, seg_tot, base
    __shared__ uint32_t s_emitted;

    const uint32_t tid = threadIdx.x;
    const uint32_t s = blockIdx.x;
    const auto seg = vn.d_segs[s];

    if (tid == 0u) {
        uint32_t abort_f = 0u;
        if (seg.is_sorted_lex == 0u || seg.has_symtable != 0u || seg.num_entries == 0u ||
            seg.row_start + static_cast<uint64_t>(seg.row_count) > n) {
            abort_f = 1u;
        }
        if constexpr (kFiltered) {
            if (seg.num_entries > kSortedLexTopKMaxFilteredDict) abort_f = 1u;
        } else {
            if (vn.d_local_weights == nullptr) abort_f = 1u;
        }
        s_meta[0] = abort_f;
        if (abort_f != 0u) atomicAdd(&d_counters[2], 1ULL);
    }
    __syncthreads();
    if (s_meta[0] != 0u) return;

    const uint32_t seg_rows = seg.row_count;
    const uint32_t num_entries = seg.num_entries;
    const uint8_t *packed = vn.d_packed + seg.packed_off;

    if constexpr (kFiltered) {
        for (uint32_t c = tid; c < num_entries; c += kBlockThreads) s_hist[c] = 0u;
        __syncthreads();
        uint32_t local_act = 0u;
        for (uint32_t r = tid; r < seg_rows; r += kBlockThreads) {
            const uint64_t abs_r = seg.row_start + static_cast<uint64_t>(r);
            if (!tenzza::runtime::prim::BitmaskRowValid(d_filter_mask, abs_r)) continue;
            ++local_act;
            const uint32_t code =
                (seg.valid_kind == TENZZA_VALID_ALL_NULL)
                    ? 0u
                    : tenzza::common::storage_views::UnpackBitpackedU32(packed, r, seg.bit_width);
            if (code < num_entries) atomicAdd(&s_hist[code], 1u);
        }
        s_scan[tid] = local_act;
        __syncthreads();
        for (uint32_t st = kBlockThreads >> 1u; st > 0u; st >>= 1u) {
            if (tid < st) s_scan[tid] += s_scan[tid + st];
            __syncthreads();
        }
        if (tid == 0u && s_scan[0] > 0u) {
            atomicAdd(&d_counters[0], static_cast<unsigned long long>(s_scan[0]));
        }
    }

    if (tid == 0u) {
        const uint32_t *w_ptr = kFiltered ? s_hist : (vn.d_local_weights + seg.weights_off);
        uint32_t slo = 1u, shi = 1u, has_cut = 0u, cut = 0u, rcut = 0u, rnull = 0u, stot = 0u;
        ComputeSortedLexRgCutoff(w_ptr, kFiltered, num_entries, seg_rows, seg.valid_kind,
                                 seg.seg_has_null, descending, nulls_last, need, slo, shi,
                                 has_cut, cut, rcut, rnull, stot);
        s_meta[1] = slo;
        s_meta[2] = shi;
        s_meta[3] = has_cut;
        s_meta[4] = cut;
        s_meta[5] = rcut;
        s_meta[6] = rnull;
        s_meta[7] = stot;
        s_meta[8] = (stot > 0u)
                        ? static_cast<uint32_t>(
                              atomicAdd(&d_counters[1], static_cast<unsigned long long>(stot)))
                        : 0u;
        s_emitted = 0u;
    }
    __syncthreads();

    const uint32_t slo = s_meta[1], shi = s_meta[2], has_cut = s_meta[3], cut_code = s_meta[4];
    const uint32_t seg_tot = s_meta[7], out_base = s_meta[8];
    if (seg_tot == 0u) return;

    for (uint32_t tile = 0u; tile < seg_rows; tile += kBlockThreads) {
        if (s_emitted >= seg_tot) break;
        const uint32_t r = tile + tid;
        uint32_t cls = 0u;
        if (r < seg_rows) {
            const uint64_t abs_r = seg.row_start + static_cast<uint64_t>(r);
            const bool active = !kFiltered ||
                                tenzza::runtime::prim::BitmaskRowValid(d_filter_mask, abs_r);
            if (active) {
                const uint32_t code =
                    (seg.valid_kind == TENZZA_VALID_ALL_NULL)
                        ? 0u
                        : tenzza::common::storage_views::UnpackBitpackedU32(packed, r,
                                                                            seg.bit_width);
                if (code == 0u) {
                    if (s_meta[6] > 0u) cls = 3u;
                } else if (code >= slo && code < shi) {
                    cls = 1u;
                } else if (has_cut != 0u && code == cut_code && s_meta[5] > 0u) {
                    cls = 2u;
                }
            }
        }
        uint32_t pval = (cls == 1u) ? 1u : ((cls == 2u) ? (1u << 10u) : ((cls == 3u) ? (1u << 20u) : 0u));
        s_scan[tid] = pval;
        __syncthreads();
        for (uint32_t off = 1u; off < kBlockThreads; off <<= 1u) {
            const uint32_t add = (tid >= off) ? s_scan[tid - off] : 0u;
            __syncthreads();
            s_scan[tid] += add;
            __syncthreads();
        }
        const uint32_t ex = (tid > 0u) ? s_scan[tid - 1u] : 0u;
        const uint32_t tot = s_scan[kBlockThreads - 1u];
        const uint32_t t1 = tot & 1023u;
        const uint32_t t2 = (tot >> 10u) & 1023u;
        const uint32_t t3 = (tot >> 20u) & 1023u;
        const uint32_t rem_cut = s_meta[5];
        const uint32_t rem_null = s_meta[6];
        const uint32_t take2 = (t2 < rem_cut) ? t2 : rem_cut;
        const uint32_t take3 = (t3 < rem_null) ? t3 : rem_null;
        const uint32_t base_cur = out_base + s_emitted;
        if (cls == 1u) {
            d_cand_rows[base_cur + (ex & 1023u)] = static_cast<uint32_t>(seg.row_start + r);
        } else if (cls == 2u) {
            const uint32_t ex2 = (ex >> 10u) & 1023u;
            if (ex2 < take2) {
                d_cand_rows[base_cur + t1 + ex2] = static_cast<uint32_t>(seg.row_start + r);
            }
        } else if (cls == 3u) {
            const uint32_t ex3 = (ex >> 20u) & 1023u;
            if (ex3 < take3) {
                d_cand_rows[base_cur + t1 + take2 + ex3] = static_cast<uint32_t>(seg.row_start + r);
            }
        }
        __syncthreads();
        if (tid == 0u) {
            s_emitted += t1 + take2 + take3;
            s_meta[5] = rem_cut - take2;
            s_meta[6] = rem_null - take3;
        }
        __syncthreads();
    }
}


TopKFastResult TryTopKFastAndCascade(
    const SortKeyColDev *keys_host, uint32_t num_keys,
    const std::vector<PreparedSortExprKey> &expr_keys, const int32_t *key_to_expr_idx,
    uint64_t n, const uint64_t *d_filter_mask, uint64_t offset_m, uint64_t limit_k,
    uint8_t stable_tiebreak, int32_t device_id, tenzza::runtime::arena_pool::ExecSlotLease &sc_out,
    uint32_t *d_direct_out_row_ids) {
    TopKFastResult res{};
    if (!FitsTopKWindow(n, offset_m, limit_k) ||
        num_keys == 0u || keys_host[0].dtype == TENZZA_DTYPE_I128) {
        return res;
    }
    const uint64_t target_window = offset_m + limit_k;

    const auto &prof = tenzza::runtime::hw::GetGpuDeviceProfile(device_id);
    const uint64_t eff_free = tenzza::runtime::QueryEffectiveFreeVramBytes(device_id);
    const uint64_t soft_cap =
        (eff_free == 0ULL)
            ? 0ULL
            : std::min<uint64_t>(eff_free, std::max<uint64_t>(prof.ScratchSoftCapBytes(eff_free),
                                                              eff_free / 4ULL));
    if (soft_cap <= (4ULL << 20)) return res;
    const uint64_t compact_cap = std::min<uint64_t>({n, kTopKMaxCompactCap, soft_cap / 64ULL});
    if (compact_cap < target_window) return res;

    const uint32_t sm_grid = std::clamp<uint32_t>(prof.multiprocessor_count * 16u, 128u, 4096u);
    const uint32_t scan_grid = std::min<uint32_t>(GridBlocksFor(n), sm_grid);
    const uint32_t want_sample =
        (d_filter_mask != nullptr)
            ? ((n >= 1000000ULL || target_window > 4096ULL) ? kTopKSampleSize : 32768u)
            : ((target_window <= 256ULL) ? 16384u
                                         : ((target_window <= 4096ULL) ? 32768u : kTopKSampleSize));
    const uint32_t sample_n = static_cast<uint32_t>(std::min<uint64_t>(n, want_sample));

    bool any_raw_varchar_key = false;
    for (uint32_t k = 0u; k < num_keys; ++k) {
        const bool is_ex = (key_to_expr_idx != nullptr) && (key_to_expr_idx[k] >= 0);
        if (!is_ex && keys_host[k].dtype == TENZZA_DTYPE_VARCHAR && keys_host[k].use_exact_lex_dict == 0u) {
            any_raw_varchar_key = true;
            break;
        }
    }

    size_t temp_sort_rows = 0u;
    if (HipFail(tenzza::runtime::prim::RadixSortKeys(nullptr, temp_sort_rows, static_cast<const uint32_t *>(nullptr),
                                             static_cast<uint32_t *>(nullptr), static_cast<size_t>(compact_cap),
                                             false, nullptr))) return res;
    const size_t temp_sort_alloc = AlignUp(std::max<size_t>(temp_sort_rows, kScratchAlign));
    const size_t expr_bytes = expr_keys.empty() ? 0u
        : (AlignUp(TENZZA_SORT_MAX_KEYS * sizeof(tenzza::expr::inlined::ExprInlineProgramRef)) +
           expr_keys.size() * (AlignUp(sizeof(TenzzaExprProgramDesc)) + AlignUp(sizeof(tenzza::expr::ExprProgramMeta)) +
                               AlignUp(tenzza::expr::inlined::kInlineMaxInputs * sizeof(tenzza::expr::ExprDeviceCol))));
    const size_t base_dev_bytes =
        AlignUp(static_cast<size_t>(compact_cap) * sizeof(uint32_t)) * 3u +
        AlignUp(static_cast<size_t>(target_window) * sizeof(uint32_t)) + temp_sort_alloc + expr_bytes +
        AlignUp(TENZZA_SORT_MAX_KEYS * sizeof(SortKeyColDev)) +
        AlignUp(kTopKMaxCascadePreds * sizeof(CascadeEqPred)) +
        AlignUp(static_cast<size_t>(sample_n) * sizeof(uint64_t)) +
        AlignUp(static_cast<size_t>(sample_n) * sizeof(uint8_t)) +
        AlignUp(static_cast<size_t>(scan_grid) * sizeof(uint64_t)) * 4u +
        AlignUp(static_cast<size_t>(kTopKHistBins) * sizeof(uint32_t)) + kScratchAlign * 4u;
    const size_t need_host = std::max<size_t>({
        AlignUp(static_cast<size_t>(sample_n) * sizeof(uint64_t), 64u) +
            AlignUp(static_cast<size_t>(sample_n) * sizeof(uint8_t), 64u) + 64u,
        AlignUp(static_cast<size_t>(scan_grid) * sizeof(uint64_t) * 4u, 64u) + 64u,
        AlignUp(static_cast<size_t>(kTopKHistBins) * sizeof(uint32_t), 64u) + 64u}) + 256u;

    auto run_body = [&]() {
        TopKScratchLayout p{};
        hipStream_t stream = nullptr;
        StreamSyncGuard guard(nullptr);
        bool waited_default_fence = false;

        auto setup_scratch = [&](size_t want_cands, size_t want_cached, uint64_t save_winners_cnt) -> bool {
            if (sc_out && want_cands <= p.cands_cap && want_cached <= p.cached_cap) return true;
            const size_t next_cands = std::max<size_t>(want_cands, p.cands_cap);
            const size_t next_cached = std::max<size_t>(want_cached, p.cached_cap);
            size_t need_dev = base_dev_bytes;
            if (next_cands > 0u) {
                size_t cb = 0u;
                if (MulOverflow(next_cands, sizeof(uint32_t), &cb) ||
                    AddOverflow(need_dev, AlignUp(cb), &need_dev)) return false;
            }
            if (next_cached > 0u) {
                size_t kb = 0u;
                if (MulOverflow(next_cached, sizeof(uint64_t), &kb) ||
                    AddOverflow(need_dev, AlignUp(kb), &need_dev)) return false;
            }
            if (static_cast<uint64_t>(need_dev) > soft_cap) return false;

            std::vector<uint32_t> h_winners_save;
            if (sc_out) {
                if (save_winners_cnt > 0ULL && p.d_winners != nullptr) {
                    h_winners_save.resize(static_cast<size_t>(save_winners_cnt));
                    if (HipFail(hipMemcpyAsync(h_winners_save.data(), p.d_winners,
                                               static_cast<size_t>(save_winners_cnt) * sizeof(uint32_t),
                                               hipMemcpyDeviceToHost, stream)) ||
                        HipFail(hipStreamSynchronize(stream))) return false;
                } else if (HipFail(hipStreamSynchronize(stream))) {
                    return false;
                }
                guard.dirty = false;
                guard.stream = nullptr;
                sc_out.Release();
            }

            DefaultStreamFence fence;
            sc_out = tenzza::runtime::arena_pool::ArenaPool().Acquire(LaneForBytes(need_dev), need_dev, device_id);
            if (!sc_out || !sc_out.Ensure(need_dev, need_host, device_id)) {
                sc_out.Release();
                return false;
            }
            stream = sc_out.stream();
            guard.stream = stream;
            if (!waited_default_fence) {
                if (!fence.Wait(stream)) return false;
                waited_default_fence = true;
            }
            guard.dirty = true;

            // Place `d_final_out` at `sc_out.d_base()` so `RunMultiKeySort` reuses `sc_out` with zero copy!
            p = TopKScratchLayout{};
            BumpAlloc ba(sc_out.d_base(), sc_out.d_cap());
            p.d_final_out = ba.Alloc<uint32_t>(static_cast<size_t>(compact_cap));
            p.d_strict_rows = ba.Alloc<uint32_t>(static_cast<size_t>(compact_cap));
            p.d_eq_rows = ba.Alloc<uint32_t>(static_cast<size_t>(compact_cap));
            p.d_winners = ba.Alloc<uint32_t>(static_cast<size_t>(target_window));
            p.d_temp_sort = ba.AllocBytes(temp_sort_alloc);
            p.d_keys_desc = ba.Alloc<SortKeyColDev>(TENZZA_SORT_MAX_KEYS);
            p.d_preds = ba.Alloc<CascadeEqPred>(kTopKMaxCascadePreds);
            p.d_samp_keys = ba.Alloc<uint64_t>(sample_n);
            p.d_samp_tag = ba.Alloc<uint8_t>(sample_n);
            p.d_blk_min = ba.Alloc<uint64_t>(scan_grid);
            p.d_blk_max = ba.Alloc<uint64_t>(scan_grid);
            p.d_blk_val = ba.Alloc<uint64_t>(scan_grid);
            p.d_blk_act = ba.Alloc<uint64_t>(scan_grid);
            p.d_hist = ba.Alloc<uint32_t>(kTopKHistBins);
            p.d_counters = ba.Alloc<unsigned long long>(8u);
            p.d_written = ba.Alloc<uint32_t>(4u);
            if (!p.d_final_out || !p.d_strict_rows || !p.d_eq_rows || !p.d_winners || !p.d_temp_sort ||
                !p.d_keys_desc || !p.d_preds || !p.d_samp_keys || !p.d_samp_tag || !p.d_blk_min ||
                !p.d_blk_max || !p.d_blk_val || !p.d_blk_act || !p.d_hist || !p.d_counters || !p.d_written) {
                return false;
            }
            if (!expr_keys.empty() && key_to_expr_idx != nullptr) {
                p.d_expr_refs = ba.Alloc<tenzza::expr::inlined::ExprInlineProgramRef>(TENZZA_SORT_MAX_KEYS);
                if (!p.d_expr_refs) return false;
                tenzza::expr::inlined::ExprInlineProgramRef h_refs[TENZZA_SORT_MAX_KEYS]{};
                for (const auto &pk : expr_keys) {
                    auto *d_prog = ba.Alloc<TenzzaExprProgramDesc>(1u);
                    auto *d_meta = ba.Alloc<tenzza::expr::ExprProgramMeta>(1u);
                    auto *d_in = (pk.num_inputs > 0u) ? ba.Alloc<tenzza::expr::ExprDeviceCol>(pk.num_inputs) : nullptr;
                    if (!d_prog || !d_meta || (pk.num_inputs > 0u && !d_in)) return false;
                    if (HipFail(hipMemcpyAsync(d_prog, &pk.prog, sizeof(TenzzaExprProgramDesc), hipMemcpyHostToDevice, stream)) ||
                        HipFail(hipMemcpyAsync(d_meta, &pk.meta, sizeof(tenzza::expr::ExprProgramMeta), hipMemcpyHostToDevice, stream)) ||
                        (pk.num_inputs > 0u && HipFail(hipMemcpyAsync(d_in, pk.inputs, pk.num_inputs * sizeof(tenzza::expr::ExprDeviceCol), hipMemcpyHostToDevice, stream)))) {
                        return false;
                    }
                    h_refs[pk.key_idx] = tenzza::expr::inlined::ExprInlineProgramRef{d_prog, d_meta, d_in, pk.num_inputs, 1u, pk.out_dtype};
                }
                if (HipFail(hipMemcpyAsync(p.d_expr_refs, h_refs, TENZZA_SORT_MAX_KEYS * sizeof(h_refs[0]), hipMemcpyHostToDevice, stream))) {
                    return false;
                }
            }
            if (next_cands > 0u) {
                p.d_cands_buf = ba.Alloc<uint32_t>(next_cands);
                if (!p.d_cands_buf) return false;
                p.cands_cap = next_cands;
            }
            if (next_cached > 0u) {
                p.d_cached_keys = ba.Alloc<uint64_t>(next_cached);
                if (!p.d_cached_keys) return false;
                p.cached_cap = next_cached;
            }
            if (HipFail(hipMemcpyAsync(p.d_keys_desc, keys_host, num_keys * sizeof(SortKeyColDev), hipMemcpyHostToDevice, stream))) {
                return false;
            }
            if (!h_winners_save.empty() &&
                HipFail(hipMemcpyAsync(p.d_winners, h_winners_save.data(),
                                       h_winners_save.size() * sizeof(uint32_t),
                                       hipMemcpyHostToDevice, stream))) {
                return false;
            }
            return true;
        };

        if (!setup_scratch(0u, 0u, 0ULL)) return;

        auto d2h_sync = [&](void *dst, const void *src, size_t bytes) -> bool {
            return !HipFail(hipGetLastError()) &&
                   !HipFail(hipMemcpyAsync(dst, src, bytes, hipMemcpyDeviceToHost, stream)) &&
                   !HipFail(hipStreamSynchronize(stream));
        };

        auto finalize_candidates = [&](const uint32_t *d_tail, uint64_t tail_cnt, uint64_t w_cnt) -> bool {
            const uint64_t total_cands = w_cnt + tail_cnt;
            if (total_cands == 0ULL || total_cands > compact_cap) return false;
            if (d_direct_out_row_ids != nullptr && expr_keys.empty() &&
                total_cands <= kTopKSmemFinalizeMax && res.has_active_cnt) {
                const uint64_t slice_begin = offset_m;
                const uint64_t slice_count =
                    (offset_m < res.active_cnt)
                        ? std::min<uint64_t>(limit_k, res.active_cnt - offset_m)
                        : 0ULL;
                if (slice_count == 0ULL) {
                    res.status = TopKFastStatus::kEmptyResult;
                    guard.dirty = false;
                    return true;
                }
                if (slice_begin + slice_count <= total_cands) {
                    const uint32_t *d_cands_src = d_tail;
                    if (w_cnt > 0ULL) {
                        uint32_t *d_asm = p.d_final_out;
                        if (d_tail == d_asm) {
                            if (tail_cnt > 0ULL &&
                                HipFail(hipMemcpyAsync(p.d_eq_rows, d_tail,
                                                       static_cast<size_t>(tail_cnt) * sizeof(uint32_t),
                                                       hipMemcpyDeviceToDevice, stream))) {
                                return false;
                            }
                            d_tail = p.d_eq_rows;
                        }
                        if (HipFail(hipMemcpyAsync(d_asm, p.d_winners,
                                                   static_cast<size_t>(w_cnt) * sizeof(uint32_t),
                                                   hipMemcpyDeviceToDevice, stream))) {
                            return false;
                        }
                        if (tail_cnt > 0ULL &&
                            HipFail(hipMemcpyAsync(d_asm + w_cnt, d_tail,
                                                   static_cast<size_t>(tail_cnt) * sizeof(uint32_t),
                                                   hipMemcpyDeviceToDevice, stream))) {
                            return false;
                        }
                        d_cands_src = d_asm;
                    }
                    TopKSmemBitonicFinalizeKernel<<<1u, kBlockThreads, 0, stream>>>(
                        p.d_keys_desc, num_keys, stable_tiebreak, d_cands_src,
                        static_cast<uint32_t>(total_cands), static_cast<uint32_t>(slice_begin),
                        static_cast<uint32_t>(slice_count), d_direct_out_row_ids);
                    if (HipFail(hipGetLastError()) || HipFail(hipStreamSynchronize(stream))) {
                        return false;
                    }
                    res.status = TopKFastStatus::kFinalized;
                    res.out_count = slice_count;
                    guard.dirty = false;
                    return true;
                }
            }
            uint32_t *d_asm = (stable_tiebreak != 0u && total_cands > 1ULL) ? p.d_strict_rows : p.d_final_out;
            if (!(d_tail == d_asm && w_cnt == 0ULL)) {
                if (d_tail == d_asm) {
                    if (tail_cnt > 0ULL && HipFail(hipMemcpyAsync(p.d_eq_rows, d_tail, static_cast<size_t>(tail_cnt) * sizeof(uint32_t), hipMemcpyDeviceToDevice, stream))) return false;
                    d_tail = p.d_eq_rows;
                }
                if (w_cnt > 0ULL && HipFail(hipMemcpyAsync(d_asm, p.d_winners, static_cast<size_t>(w_cnt) * sizeof(uint32_t), hipMemcpyDeviceToDevice, stream))) return false;
                if (tail_cnt > 0ULL && HipFail(hipMemcpyAsync(d_asm + w_cnt, d_tail, static_cast<size_t>(tail_cnt) * sizeof(uint32_t), hipMemcpyDeviceToDevice, stream))) return false;
            }
            if (stable_tiebreak != 0u && total_cands > 1ULL) {
                size_t exec_sort = temp_sort_alloc;
                if (HipFail(tenzza::runtime::prim::RadixSortKeys(p.d_temp_sort, exec_sort, d_asm, p.d_final_out, static_cast<size_t>(total_cands), false, stream))) return false;
            }
            res.status = TopKFastStatus::kCompacted;
            res.d_cand_rows = p.d_final_out;
            res.cand_cnt = total_cands;
            res.lease_used_prefix_bytes = AlignUp(static_cast<size_t>(total_cands) * sizeof(uint32_t));
            guard.dirty = false;
            return true;
        };

        auto finalize_strict_eq = [&](uint64_t s_cnt, uint64_t e_cnt, uint64_t w_cnt) -> bool {
            if (s_cnt == 0ULL) return finalize_candidates(p.d_eq_rows, e_cnt, w_cnt);
            if (e_cnt > 0ULL && HipFail(hipMemcpyAsync(p.d_strict_rows + s_cnt, p.d_eq_rows, static_cast<size_t>(e_cnt) * sizeof(uint32_t), hipMemcpyDeviceToDevice, stream))) return false;
            return finalize_candidates(p.d_strict_rows, s_cnt + e_cnt, w_cnt);
        };

        // Code-level per-RG Top-K for byte-lex-sorted VarcharNative dict columns (zero string-byte reads).
        if (num_keys == 1u && expr_keys.empty() && keys_host[0].dtype == TENZZA_DTYPE_VARCHAR &&
            keys_host[0].is_flex_str != 0u && keys_host[0].flex_str.kind == 1 &&
            keys_host[0].flex_str.d_row_ids == nullptr &&
            keys_host[0].flex_str.vn.all_segs_sorted_lex != 0u &&
            keys_host[0].flex_str.vn.num_segs > 0u &&
            keys_host[0].flex_str.vn.num_segs <= 4096u &&
            target_window > 0ULL && target_window <= 4096ULL &&
            static_cast<uint64_t>(keys_host[0].flex_str.vn.num_segs) * target_window <= compact_cap &&
            (d_filter_mask != nullptr || keys_host[0].flex_str.vn.d_local_weights != nullptr)) {
            const auto vn = keys_host[0].flex_str.vn;
            if (!HipFail(hipMemsetAsync(p.d_counters, 0, sizeof(unsigned long long) * 3u, stream))) {
                if (d_filter_mask != nullptr) {
                    SortedLexCodeTopKSelectKernel<true><<<vn.num_segs, kBlockThreads, 0, stream>>>(
                        vn, n, d_filter_mask, keys_host[0].descending, keys_host[0].nulls_last,
                        static_cast<uint32_t>(target_window), p.d_strict_rows, p.d_counters);
                } else {
                    SortedLexCodeTopKSelectKernel<false><<<vn.num_segs, kBlockThreads, 0, stream>>>(
                        vn, n, nullptr, keys_host[0].descending, keys_host[0].nulls_last,
                        static_cast<uint32_t>(target_window), p.d_strict_rows, p.d_counters);
                }
                unsigned long long h_lex[3] = {0ULL, 0ULL, 0ULL};
                if (d2h_sync(h_lex, p.d_counters, sizeof(h_lex)) && h_lex[2] == 0ULL) {
                    res.has_active_cnt = true;
                    res.active_cnt = (d_filter_mask != nullptr) ? h_lex[0] : n;
                    if (res.active_cnt <= offset_m || h_lex[1] == 0ULL) {
                        res.status = TopKFastStatus::kEmptyResult;
                        guard.dirty = false;
                        return;
                    }
                    if (h_lex[1] <= compact_cap && finalize_candidates(p.d_strict_rows, h_lex[1], 0ULL)) {
                        return;
                    }
                }
            }
        }

        std::vector<CascadeEqPred> h_preds;
        std::vector<CascadeEqPred> h_all_preds;
        const uint32_t *d_active_cands = nullptr;
        const uint64_t *cur_filter_mask = d_filter_mask;
        uint64_t cur_n = n;
        uint64_t winners_cnt = 0ULL, eff_target = target_window;
        uint32_t cur_key_idx = 0u, cur_v_depth = 0u;
        uint16_t cur_v_off = 0u;

        auto run_threshold_pass = [&](bool is_expr, uint32_t k_idx, uint16_t v_off, uint32_t n_preds,
                                      const KeyBound &b, uint64_t cap, uint32_t *d_eq_ptr,
                                      bool use_cached, uint8_t nl, unsigned long long *h_cnt) -> bool {
            if (HipFail(hipMemsetAsync(p.d_counters, 0, sizeof(unsigned long long) * 5u, stream)) ||
                HipFail(hipMemsetAsync(p.d_written, 0, sizeof(uint32_t) * 2u, stream))) return false;
            const uint32_t cur_grid = std::min<uint32_t>(GridBlocksFor(cur_n), scan_grid);
            if (use_cached) {
                TopKSinglePassThresholdCachedKernel<<<cur_grid, kBlockThreads, 0, stream>>>(
                    p.d_cached_keys, nl, cur_n, d_active_cands, b, static_cast<uint32_t>(cap),
                    p.d_strict_rows, p.d_written + 0, d_eq_ptr, p.d_written + 1, p.d_counters);
            } else if (is_expr) {
                if (n_preds > 0u) {
                    TopKSinglePassThresholdKernel<true, true><<<cur_grid, kBlockThreads, 0, stream>>>(
                        p.d_keys_desc, p.d_expr_refs, p.d_preds, n_preds, k_idx, v_off, cur_n,
                        d_active_cands, cur_filter_mask, b, static_cast<uint32_t>(cap),
                        p.d_strict_rows, p.d_written + 0, d_eq_ptr, p.d_written + 1, p.d_counters);
                } else {
                    TopKSinglePassThresholdKernel<true, false><<<cur_grid, kBlockThreads, 0, stream>>>(
                        p.d_keys_desc, p.d_expr_refs, p.d_preds, 0u, k_idx, v_off, cur_n,
                        d_active_cands, cur_filter_mask, b, static_cast<uint32_t>(cap),
                        p.d_strict_rows, p.d_written + 0, d_eq_ptr, p.d_written + 1, p.d_counters);
                }
            } else {
                if (n_preds > 0u) {
                    TopKSinglePassThresholdKernel<false, true><<<cur_grid, kBlockThreads, 0, stream>>>(
                        p.d_keys_desc, p.d_expr_refs, p.d_preds, n_preds, k_idx, v_off, cur_n,
                        d_active_cands, cur_filter_mask, b, static_cast<uint32_t>(cap),
                        p.d_strict_rows, p.d_written + 0, d_eq_ptr, p.d_written + 1, p.d_counters);
                } else {
                    TopKSinglePassThresholdKernel<false, false><<<cur_grid, kBlockThreads, 0, stream>>>(
                        p.d_keys_desc, p.d_expr_refs, p.d_preds, 0u, k_idx, v_off, cur_n,
                        d_active_cands, cur_filter_mask, b, static_cast<uint32_t>(cap),
                        p.d_strict_rows, p.d_written + 0, d_eq_ptr, p.d_written + 1, p.d_counters);
                }
            }
            return d2h_sync(h_cnt, p.d_counters, sizeof(unsigned long long) * 5u);
        };

        while (cur_key_idx < num_keys && h_all_preds.size() < kTopKMaxCascadePreds) {
            const SortKeyColDev &cur_col = keys_host[cur_key_idx];
            if (cur_col.dtype == TENZZA_DTYPE_I128) return;
            const bool is_expr_cur = (key_to_expr_idx != nullptr) && (key_to_expr_idx[cur_key_idx] >= 0);
            const bool is_raw_varchar = !is_expr_cur && (cur_col.dtype == TENZZA_DTYPE_VARCHAR && cur_col.use_exact_lex_dict == 0u);
            const uint64_t remaining = eff_target - winners_cnt;
            if (remaining == 0ULL) { (void)finalize_candidates(nullptr, 0ULL, winners_cnt); return; }

            const uint64_t avail_cap = compact_cap - winners_cnt;
            if (d_active_cands != nullptr && h_preds.empty() && cur_n <= avail_cap) {
                (void)finalize_candidates(d_active_cands, cur_n, winners_cnt);
                return;
            }

            const uint32_t num_preds = static_cast<uint32_t>(h_preds.size());
            if (num_preds > 0u && HipFail(hipMemcpyAsync(p.d_preds, h_preds.data(), num_preds * sizeof(CascadeEqPred), hipMemcpyHostToDevice, stream))) return;

            // Step A: Stratified GPU sample -> conservative upper-bound threshold T.
            const uint32_t eff_samp = static_cast<uint32_t>(std::min<uint64_t>(cur_n, sample_n));
            if (HipFail(hipMemsetAsync(p.d_written, 0, sizeof(uint32_t) * 4u, stream))) return;
            const uint32_t samp_grid = GridBlocksFor(eff_samp);
            if (is_expr_cur) {
                TopKSampleKeyKernel<true><<<samp_grid, kBlockThreads, 0, stream>>>(
                    p.d_keys_desc, p.d_expr_refs, p.d_preds, num_preds, cur_key_idx, cur_v_off,
                    cur_n, d_active_cands, cur_filter_mask, eff_samp, p.d_samp_keys, p.d_samp_tag, p.d_written);
            } else {
                TopKSampleKeyKernel<false><<<samp_grid, kBlockThreads, 0, stream>>>(
                    p.d_keys_desc, p.d_expr_refs, p.d_preds, num_preds, cur_key_idx, cur_v_off,
                    cur_n, d_active_cands, cur_filter_mask, eff_samp, p.d_samp_keys, p.d_samp_tag, p.d_written);
            }
            auto *h_samp_keys = reinterpret_cast<uint64_t *>(sc_out.h_meta());
            auto *h_samp_tag = reinterpret_cast<uint8_t *>(sc_out.h_meta() + AlignUp(static_cast<size_t>(eff_samp) * sizeof(uint64_t), 64u));
            auto *h_ovf = reinterpret_cast<uint32_t *>(h_samp_tag + AlignUp(static_cast<size_t>(eff_samp) * sizeof(uint8_t), 64u));
            if (HipFail(hipGetLastError()) ||
                HipFail(hipMemcpyAsync(h_samp_keys, p.d_samp_keys, static_cast<size_t>(eff_samp) * sizeof(uint64_t), hipMemcpyDeviceToHost, stream)) ||
                HipFail(hipMemcpyAsync(h_samp_tag, p.d_samp_tag, static_cast<size_t>(eff_samp) * sizeof(uint8_t), hipMemcpyDeviceToHost, stream)) ||
                HipFail(hipMemcpyAsync(h_ovf, p.d_written, sizeof(uint32_t), hipMemcpyDeviceToHost, stream)) ||
                HipFail(hipStreamSynchronize(stream))) return;
            if (*h_ovf != 0u) { res.status = TopKFastStatus::kExprOverflow; guard.dirty = false; return; }

            const KeyBound thresh = PickSampleThresholdBound(cur_col, h_samp_keys, h_samp_tag, eff_samp, cur_n, remaining, avail_cap);

            // Step B: Single-pass GPU filter + compaction.
            // Use the coarsened dynamic monotonic atomic threshold on fixed-width keys where
            // coalesced loads avoid warp-divergent stalls; keep variable-latency raw VARCHAR
            // on the zero-barrier TopKSinglePassThresholdKernel with tightened 32K-64K sample.
            auto *h_cnt = reinterpret_cast<unsigned long long *>(sc_out.h_meta());
            const uint8_t valid_tier = (cur_col.nulls_last != 0u) ? 0u : 1u;
            const bool use_dyn_thresh =
                !is_raw_varchar && (thresh.tier == valid_tier) && (remaining > 0ULL) &&
                (remaining <= static_cast<uint64_t>(kTopKDynThreshMaxTarget));
            uint64_t active_cnt = 0ULL, strict_cnt = 0ULL, eq_cnt = 0ULL;
            bool eq_has_long = false;
            bool dyn_ran = false;
            if (use_dyn_thresh) {
                dyn_ran = true;
                auto *h_init_t = reinterpret_cast<unsigned long long *>(sc_out.h_meta());
                *h_init_t = static_cast<unsigned long long>(thresh.key);
                if (HipFail(hipMemsetAsync(p.d_counters, 0, sizeof(unsigned long long) * 5u, stream)) ||
                    HipFail(hipMemcpyAsync(p.d_counters + 5, h_init_t, sizeof(unsigned long long),
                                           hipMemcpyHostToDevice, stream)) ||
                    HipFail(hipMemsetAsync(p.d_written, 0, sizeof(uint32_t) * 2u, stream))) {
                    return;
                }
                const uint32_t cur_grid = std::min<uint32_t>(GridBlocksFor(cur_n), scan_grid);
                const uint32_t tgt32 = static_cast<uint32_t>(remaining);
                const uint32_t cap32 = static_cast<uint32_t>(avail_cap);
                if (is_expr_cur) {
                    if (num_preds > 0u) {
                        TopKSinglePassDynThreshKernel<true, true><<<cur_grid, kBlockThreads, 0, stream>>>(
                            p.d_keys_desc, p.d_expr_refs, p.d_preds, num_preds, cur_key_idx,
                            cur_v_off, cur_n, d_active_cands, cur_filter_mask, valid_tier, tgt32,
                            cap32, p.d_counters + 5, p.d_strict_rows, p.d_written + 0,
                            p.d_counters);
                    } else {
                        TopKSinglePassDynThreshKernel<true, false><<<cur_grid, kBlockThreads, 0, stream>>>(
                            p.d_keys_desc, p.d_expr_refs, p.d_preds, 0u, cur_key_idx, cur_v_off,
                            cur_n, d_active_cands, cur_filter_mask, valid_tier, tgt32, cap32,
                            p.d_counters + 5, p.d_strict_rows, p.d_written + 0, p.d_counters);
                    }
                } else {
                    if (num_preds > 0u) {
                        TopKSinglePassDynThreshKernel<false, true><<<cur_grid, kBlockThreads, 0, stream>>>(
                            p.d_keys_desc, p.d_expr_refs, p.d_preds, num_preds, cur_key_idx,
                            cur_v_off, cur_n, d_active_cands, cur_filter_mask, valid_tier, tgt32,
                            cap32, p.d_counters + 5, p.d_strict_rows, p.d_written + 0,
                            p.d_counters);
                    } else {
                        TopKSinglePassDynThreshKernel<false, false><<<cur_grid, kBlockThreads, 0, stream>>>(
                            p.d_keys_desc, p.d_expr_refs, p.d_preds, 0u, cur_key_idx, cur_v_off,
                            cur_n, d_active_cands, cur_filter_mask, valid_tier, tgt32, cap32,
                            p.d_counters + 5, p.d_strict_rows, p.d_written + 0, p.d_counters);
                    }
                }
                if (!d2h_sync(h_cnt, p.d_counters, sizeof(unsigned long long) * 6u)) return;
                if (h_cnt[4] != 0ULL) { res.status = TopKFastStatus::kExprOverflow; guard.dirty = false; return; }
                active_cnt = static_cast<uint64_t>(h_cnt[0]);
                strict_cnt = static_cast<uint64_t>(h_cnt[1]);
                eq_cnt = 0ULL;
            } else {
                if (!run_threshold_pass(is_expr_cur, cur_key_idx, cur_v_off, num_preds, thresh, avail_cap,
                                        p.d_eq_rows, false, cur_col.nulls_last, h_cnt)) return;
                if (h_cnt[4] != 0ULL) { res.status = TopKFastStatus::kExprOverflow; guard.dirty = false; return; }
                active_cnt = static_cast<uint64_t>(h_cnt[0]);
                strict_cnt = static_cast<uint64_t>(h_cnt[1]);
                eq_cnt = static_cast<uint64_t>(h_cnt[2]);
                eq_has_long = (h_cnt[3] != 0ULL);
            }

            if (h_all_preds.empty()) {
                res.active_cnt = active_cnt;
                res.has_active_cnt = true;
                if (active_cnt == 0ULL || offset_m >= active_cnt || limit_k == 0ULL) {
                    res.status = TopKFastStatus::kEmptyResult;
                    guard.dirty = false;
                    return;
                }
                eff_target = std::min<uint64_t>(target_window, active_cnt);
            }
            const uint64_t need_rem = eff_target - winners_cnt;

            if (strict_cnt >= need_rem && strict_cnt <= avail_cap) {
                (void)finalize_candidates(p.d_strict_rows, strict_cnt, winners_cnt);
                return;
            }
            if (!dyn_ran && strict_cnt + eq_cnt >= need_rem && strict_cnt + eq_cnt <= avail_cap) {
                (void)finalize_strict_eq(strict_cnt, eq_cnt, winners_cnt);
                return;
            }

            auto advance_cascade = [&](const KeyBound &pivot_b, uint64_t s_cnt, uint64_t e_cnt,
                                       bool p_eq_long, bool eq_captured) -> bool {
                if (s_cnt > 0ULL) {
                    if (winners_cnt + s_cnt > target_window ||
                        HipFail(hipMemcpyAsync(p.d_winners + winners_cnt, p.d_strict_rows,
                                               static_cast<size_t>(s_cnt) * sizeof(uint32_t),
                                               hipMemcpyDeviceToDevice, stream))) return false;
                    winners_cnt += s_cnt;
                }
                const bool p_null = (cur_col.nulls_last == 0u) ? (pivot_b.tier == 0u) : (pivot_b.tier == 1u);
                CascadeEqPred cp{cur_key_idx, static_cast<uint8_t>(p_null ? 1u : 0u),
                                 static_cast<uint8_t>((!p_null && is_raw_varchar) ? 1u : 0u), cur_v_off, 0u, {},
                                 p_null ? 0ULL : pivot_b.key};
                if (!p_null && is_raw_varchar && p_eq_long) {
                    if (cur_v_depth + 1u >= kTopKMaxVarcharChunks) return false;
                    h_preds.push_back(cp);
                    h_all_preds.push_back(cp);
                    cur_v_off = static_cast<uint16_t>(cur_v_off + kRadix257Bytes);
                    ++cur_v_depth;
                } else {
                    cp.require_short_end = (!p_null && is_raw_varchar) ? 1u : 0u;
                    h_preds.push_back(cp);
                    h_all_preds.push_back(cp);
                    ++cur_key_idx;
                    cur_v_off = 0u;
                    cur_v_depth = 0u;
                }

                // Early candidate compaction: shrink subsequent tie-cascade scans from N to `e_cnt`.
                if (cur_key_idx < num_keys && e_cnt > 0ULL) {
                    if (eq_captured && e_cnt <= avail_cap && e_cnt <= p.cands_cap && p.d_cands_buf != nullptr) {
                        if (HipFail(hipMemcpyAsync(p.d_cands_buf, p.d_eq_rows,
                                                   static_cast<size_t>(e_cnt) * sizeof(uint32_t),
                                                   hipMemcpyDeviceToDevice, stream))) return false;
                        d_active_cands = p.d_cands_buf;
                        cur_n = e_cnt;
                        cur_filter_mask = nullptr;
                        h_preds.clear();
                    } else if (d_active_cands == nullptr && e_cnt <= kTopKEarlyCompactMax &&
                               e_cnt * 4ULL < cur_n) {
                        const size_t want_cached =
                            (any_raw_varchar_key && e_cnt * 12ULL <= soft_cap / 2ULL)
                                ? static_cast<size_t>(e_cnt)
                                : 0u;
                        if (setup_scratch(static_cast<size_t>(e_cnt), want_cached, winners_cnt)) {
                            const uint32_t all_np = static_cast<uint32_t>(h_all_preds.size());
                            if (!HipFail(hipMemcpyAsync(p.d_preds, h_all_preds.data(),
                                                        all_np * sizeof(CascadeEqPred),
                                                        hipMemcpyHostToDevice, stream)) &&
                                !HipFail(hipMemsetAsync(p.d_written, 0, sizeof(uint32_t), stream))) {
                                TopKCollectMatchingRangeKernel<<<scan_grid, kBlockThreads, 0, stream>>>(
                                    p.d_keys_desc, p.d_expr_refs, p.d_preds, all_np, 0ULL, n,
                                    d_filter_mask, static_cast<uint32_t>(e_cnt), p.d_cands_buf, p.d_written);
                                auto *h_cw = reinterpret_cast<uint32_t *>(sc_out.h_meta());
                                if (d2h_sync(h_cw, p.d_written, sizeof(uint32_t)) &&
                                    static_cast<uint64_t>(*h_cw) == e_cnt) {
                                    d_active_cands = p.d_cands_buf;
                                    cur_n = e_cnt;
                                    cur_filter_mask = nullptr;
                                    h_preds.clear();
                                }
                            }
                        }
                    }
                }
                return true;
            };

            if (strict_cnt < need_rem && strict_cnt + eq_cnt >= need_rem && thresh.tier < 2u) {
                if (!advance_cascade(thresh, strict_cnt, eq_cnt, eq_has_long, true)) return;
                continue;
            }

            // Sample miss fallback: optional 1-pass FSST/VARCHAR key cache + 16-bit radix histogram-select.
            bool use_cached = false;
            if (is_raw_varchar && cur_n * sizeof(uint64_t) <= soft_cap / 2ULL) {
                if (d_active_cands == nullptr) {
                    use_cached = setup_scratch(p.cands_cap, static_cast<size_t>(cur_n), winners_cnt);
                    if (use_cached && num_preds > 0u &&
                        HipFail(hipMemcpyAsync(p.d_preds, h_preds.data(), num_preds * sizeof(CascadeEqPred),
                                               hipMemcpyHostToDevice, stream))) {
                        return;
                    }
                } else if (cur_n <= p.cached_cap && p.d_cached_keys != nullptr) {
                    use_cached = true;
                }
            }

            const uint32_t cur_grid = std::min<uint32_t>(GridBlocksFor(cur_n), scan_grid);
            if (HipFail(hipMemsetAsync(p.d_written, 0, sizeof(uint32_t), stream))) return;
            if (use_cached) {
                if (num_preds > 0u) {
                    TopKCacheVarcharKeyAndStatsKernel<true><<<cur_grid, kBlockThreads, 0, stream>>>(
                        p.d_keys_desc, p.d_expr_refs, p.d_preds, num_preds, cur_key_idx, cur_v_off,
                        cur_n, d_active_cands, cur_filter_mask, p.d_cached_keys, p.d_blk_min,
                        p.d_blk_max, p.d_blk_val, p.d_blk_act, p.d_written);
                } else {
                    TopKCacheVarcharKeyAndStatsKernel<false><<<cur_grid, kBlockThreads, 0, stream>>>(
                        p.d_keys_desc, p.d_expr_refs, p.d_preds, 0u, cur_key_idx, cur_v_off,
                        cur_n, d_active_cands, cur_filter_mask, p.d_cached_keys, p.d_blk_min,
                        p.d_blk_max, p.d_blk_val, p.d_blk_act, p.d_written);
                }
            } else if (is_expr_cur) {
                if (num_preds > 0u) {
                    TopKCascadeStatsKernel<true, true><<<cur_grid, kBlockThreads, 0, stream>>>(
                        p.d_keys_desc, p.d_expr_refs, p.d_preds, num_preds, cur_key_idx, cur_v_off,
                        cur_n, d_active_cands, cur_filter_mask, p.d_blk_min, p.d_blk_max,
                        p.d_blk_val, p.d_blk_act, p.d_written);
                } else {
                    TopKCascadeStatsKernel<true, false><<<cur_grid, kBlockThreads, 0, stream>>>(
                        p.d_keys_desc, p.d_expr_refs, p.d_preds, 0u, cur_key_idx, cur_v_off,
                        cur_n, d_active_cands, cur_filter_mask, p.d_blk_min, p.d_blk_max,
                        p.d_blk_val, p.d_blk_act, p.d_written);
                }
            } else {
                if (num_preds > 0u) {
                    TopKCascadeStatsKernel<false, true><<<cur_grid, kBlockThreads, 0, stream>>>(
                        p.d_keys_desc, p.d_expr_refs, p.d_preds, num_preds, cur_key_idx, cur_v_off,
                        cur_n, d_active_cands, cur_filter_mask, p.d_blk_min, p.d_blk_max,
                        p.d_blk_val, p.d_blk_act, p.d_written);
                } else {
                    TopKCascadeStatsKernel<false, false><<<cur_grid, kBlockThreads, 0, stream>>>(
                        p.d_keys_desc, p.d_expr_refs, p.d_preds, 0u, cur_key_idx, cur_v_off,
                        cur_n, d_active_cands, cur_filter_mask, p.d_blk_min, p.d_blk_max,
                        p.d_blk_val, p.d_blk_act, p.d_written);
                }
            }
            auto *h_min = reinterpret_cast<uint64_t *>(sc_out.h_meta());
            auto *h_max = h_min + cur_grid, *h_val = h_max + cur_grid, *h_act = h_val + cur_grid;
            auto *h_st_ovf = reinterpret_cast<uint32_t *>(h_act + cur_grid);
            const size_t blk_b = static_cast<size_t>(cur_grid) * sizeof(uint64_t);
            if (HipFail(hipGetLastError()) ||
                HipFail(hipMemcpyAsync(h_min, p.d_blk_min, blk_b, hipMemcpyDeviceToHost, stream)) ||
                HipFail(hipMemcpyAsync(h_max, p.d_blk_max, blk_b, hipMemcpyDeviceToHost, stream)) ||
                HipFail(hipMemcpyAsync(h_val, p.d_blk_val, blk_b, hipMemcpyDeviceToHost, stream)) ||
                HipFail(hipMemcpyAsync(h_act, p.d_blk_act, blk_b, hipMemcpyDeviceToHost, stream)) ||
                HipFail(hipMemcpyAsync(h_st_ovf, p.d_written, sizeof(uint32_t), hipMemcpyDeviceToHost, stream)) ||
                HipFail(hipStreamSynchronize(stream))) return;
            if (*h_st_ovf != 0u) { res.status = TopKFastStatus::kExprOverflow; guard.dirty = false; return; }

            uint64_t min_key = UINT64_MAX, max_key = 0ULL, valid_cnt = 0ULL, lvl_active = 0ULL;
            for (uint32_t b = 0u; b < cur_grid; ++b) {
                lvl_active += h_act[b];
                if (h_val[b] > 0ULL) {
                    if (h_min[b] < min_key) min_key = h_min[b];
                    if (h_max[b] > max_key) max_key = h_max[b];
                    valid_cnt += h_val[b];
                }
            }
            const uint64_t null_cnt = lvl_active - valid_cnt;
            const uint64_t early_cap = std::min<uint64_t>(avail_cap, std::max<uint64_t>(need_rem * 8ULL, 65536ULL));
            KeyBound exact_bound{2u, {}, 0ULL};
            bool found_tie = false;

            if (lvl_active <= avail_cap) {
                exact_bound = KeyBound{2u, {}, 0ULL};
            } else if (cur_col.nulls_last == 0u && null_cnt >= need_rem) {
                exact_bound = KeyBound{0u, {}, 0ULL};
                found_tie = (null_cnt > avail_cap);
            } else if (cur_col.nulls_last != 0u && valid_cnt < need_rem) {
                exact_bound = KeyBound{1u, {}, 0ULL};
                found_tie = (lvl_active > avail_cap);
            } else {
                const uint64_t base_nulls = (cur_col.nulls_last == 0u) ? null_cnt : 0ULL;
                const uint64_t need_valid = need_rem - base_nulls;
                const uint64_t diff = min_key ^ max_key;
                const uint8_t v_tier = (cur_col.nulls_last != 0u) ? 0u : 1u;
                if (diff == 0ULL) {
                    exact_bound = KeyBound{v_tier, {}, min_key};
                    found_tie = (base_nulls + valid_cnt > avail_cap);
                } else {
                    int bit_hi = 63;
                    while (bit_hi > 0 && ((diff >> bit_hi) & 1ULL) == 0ULL) --bit_hi;
                    uint64_t pmask = (bit_hi == 63) ? 0ULL : (~0ULL << (bit_hi + 1));
                    uint64_t pref = min_key & pmask, lt_cnt = 0ULL, win_cnt = valid_cnt, thi = max_key;
                    auto *h_hist = reinterpret_cast<uint32_t *>(sc_out.h_meta());
                    while (bit_hi >= 0) {
                        const int bits = (bit_hi + 1 >= kTopKHistBits) ? kTopKHistBits : (bit_hi + 1);
                        const int shift = bit_hi + 1 - bits;
                        const uint32_t nb = 1u << bits;
                        if (HipFail(hipMemsetAsync(p.d_hist, 0, nb * sizeof(uint32_t), stream))) return;
                        if (use_cached) {
                            TopKCascadeRadixHistCachedKernel<<<cur_grid, kBlockThreads, 0, stream>>>(
                                p.d_cached_keys, cur_n, pref, pmask, static_cast<uint32_t>(shift), nb, p.d_hist);
                        } else if (is_expr_cur) {
                            if (num_preds > 0u) {
                                TopKCascadeRadixHistKernel<true, true><<<cur_grid, kBlockThreads, 0, stream>>>(
                                    p.d_keys_desc, p.d_expr_refs, p.d_preds, num_preds, cur_key_idx, cur_v_off,
                                    cur_n, d_active_cands, cur_filter_mask, pref, pmask, static_cast<uint32_t>(shift), nb, p.d_hist);
                            } else {
                                TopKCascadeRadixHistKernel<true, false><<<cur_grid, kBlockThreads, 0, stream>>>(
                                    p.d_keys_desc, p.d_expr_refs, p.d_preds, 0u, cur_key_idx, cur_v_off,
                                    cur_n, d_active_cands, cur_filter_mask, pref, pmask, static_cast<uint32_t>(shift), nb, p.d_hist);
                            }
                        } else {
                            if (num_preds > 0u) {
                                TopKCascadeRadixHistKernel<false, true><<<cur_grid, kBlockThreads, 0, stream>>>(
                                    p.d_keys_desc, p.d_expr_refs, p.d_preds, num_preds, cur_key_idx, cur_v_off,
                                    cur_n, d_active_cands, cur_filter_mask, pref, pmask, static_cast<uint32_t>(shift), nb, p.d_hist);
                            } else {
                                TopKCascadeRadixHistKernel<false, false><<<cur_grid, kBlockThreads, 0, stream>>>(
                                    p.d_keys_desc, p.d_expr_refs, p.d_preds, 0u, cur_key_idx, cur_v_off,
                                    cur_n, d_active_cands, cur_filter_mask, pref, pmask, static_cast<uint32_t>(shift), nb, p.d_hist);
                            }
                        }
                        if (!d2h_sync(h_hist, p.d_hist, nb * sizeof(uint32_t))) return;
                        uint64_t cum = lt_cnt;
                        uint32_t wb = nb - 1u;
                        for (uint32_t b = 0u; b < nb; ++b) {
                            if (cum + static_cast<uint64_t>(h_hist[b]) >= need_valid) { wb = b; break; }
                            cum += static_cast<uint64_t>(h_hist[b]);
                        }
                        lt_cnt = cum;
                        win_cnt = static_cast<uint64_t>(h_hist[wb]);
                        pref |= (static_cast<uint64_t>(wb) << shift);
                        pmask |= (static_cast<uint64_t>(nb - 1u) << shift);
                        thi = pref | ((shift == 0) ? 0ULL : ((1ULL << shift) - 1ULL));
                        bit_hi = shift - 1;
                        if (base_nulls + lt_cnt + win_cnt <= early_cap) break;
                    }
                    exact_bound = KeyBound{v_tier, {}, thi};
                    found_tie = (base_nulls + lt_cnt + win_cnt > avail_cap) && (bit_hi < 0);
                    if (base_nulls + lt_cnt + win_cnt > avail_cap && !found_tie) return;
                }
            }

            auto *h_cnt2 = reinterpret_cast<unsigned long long *>(sc_out.h_meta());
            if (!run_threshold_pass(is_expr_cur, cur_key_idx, cur_v_off, num_preds, exact_bound, avail_cap,
                                    found_tie ? nullptr : p.d_eq_rows, use_cached, cur_col.nulls_last, h_cnt2)) return;
            if (h_cnt2[4] != 0ULL) { res.status = TopKFastStatus::kExprOverflow; guard.dirty = false; return; }
            const uint64_t ex_s = static_cast<uint64_t>(h_cnt2[1]), ex_e = static_cast<uint64_t>(h_cnt2[2]);
            if (!found_tie) {
                if (ex_s + ex_e < need_rem || ex_s + ex_e > avail_cap) return;
                (void)finalize_strict_eq(ex_s, ex_e, winners_cnt);
                return;
            }
            if (ex_s >= need_rem || ex_s + ex_e < need_rem ||
                !advance_cascade(exact_bound, ex_s, ex_e, h_cnt2[3] != 0ULL, false)) return;
        }

        // Terminal all-keys-tied: take the first `remaining` matching rows in ascending row-ID order.
        if (cur_key_idx >= num_keys && winners_cnt < eff_target && !h_all_preds.empty()) {
            const uint64_t need_rem = eff_target - winners_cnt;
            const uint64_t avail_cap = compact_cap - winners_cnt;
            if (d_active_cands != nullptr && h_preds.empty()) {
                if (cur_n <= avail_cap) {
                    (void)finalize_candidates(d_active_cands, cur_n, winners_cnt);
                    return;
                }
                if (stable_tiebreak == 0u && need_rem <= cur_n) {
                    (void)finalize_candidates(d_active_cands, need_rem, winners_cnt);
                    return;
                }
            }
            const uint32_t num_preds = static_cast<uint32_t>(h_all_preds.size());
            if (HipFail(hipMemcpyAsync(p.d_preds, h_all_preds.data(), num_preds * sizeof(CascadeEqPred), hipMemcpyHostToDevice, stream))) return;

            auto *h_w = reinterpret_cast<uint32_t *>(sc_out.h_meta());
            auto collect_range = [&](uint64_t lo, uint64_t hi, uint64_t cap, uint32_t *dst, uint32_t &out_n) -> bool {
                if (HipFail(hipMemsetAsync(p.d_written, 0, sizeof(uint32_t), stream))) return false;
                const uint32_t g = std::min<uint32_t>(GridBlocksFor(hi - lo), scan_grid);
                TopKCollectMatchingRangeKernel<<<g, kBlockThreads, 0, stream>>>(
                    p.d_keys_desc, p.d_expr_refs, p.d_preds, num_preds, lo, hi, d_filter_mask, static_cast<uint32_t>(cap), dst, p.d_written);
                if (!d2h_sync(h_w, p.d_written, sizeof(uint32_t))) return false;
                out_n = *h_w;
                return true;
            };

            const uint64_t win0_end = std::min<uint64_t>(n, std::min<uint64_t>(compact_cap, 262144ULL));
            uint32_t found = 0u;
            if (!collect_range(0ULL, win0_end, compact_cap, p.d_strict_rows, found)) return;
            if (static_cast<uint64_t>(found) < need_rem && win0_end < n) {
                const uint64_t rest = n - win0_end;
                const uint32_t c_grid = std::min<uint32_t>(GridBlocksFor(rest), scan_grid);
                TopKBlockMatchCountsKernel<<<c_grid, kBlockThreads, 0, stream>>>(
                    p.d_keys_desc, p.d_expr_refs, p.d_preds, num_preds, win0_end, n, d_filter_mask, p.d_blk_act);
                auto *h_bc = reinterpret_cast<uint64_t *>(sc_out.h_meta());
                if (!d2h_sync(h_bc, p.d_blk_act, static_cast<size_t>(c_grid) * sizeof(uint64_t))) return;
                const uint64_t chunk = (rest + c_grid - 1ULL) / c_grid;
                uint64_t cum = found;
                uint32_t stop_b = c_grid - 1u;
                for (uint32_t b = 0u; b < c_grid; ++b) {
                    cum += h_bc[b];
                    if (cum >= need_rem) { stop_b = b; break; }
                }
                const uint64_t prev_cum = cum - h_bc[stop_b];
                const uint64_t blk_lo = win0_end + static_cast<uint64_t>(stop_b) * chunk;
                const uint64_t blk_hi = std::min<uint64_t>(n, win0_end + static_cast<uint64_t>(stop_b + 1u) * chunk);
                if (cum <= compact_cap) {
                    if (!collect_range(0ULL, blk_hi, compact_cap, p.d_strict_rows, found)) return;
                } else {
                    found = 0u;
                    if (prev_cum > 0ULL && blk_lo > 0ULL && !collect_range(0ULL, blk_lo, compact_cap, p.d_strict_rows, found)) return;
                    for (uint64_t pos = blk_lo; static_cast<uint64_t>(found) < need_rem && pos < blk_hi;) {
                        const uint64_t room = compact_cap - static_cast<uint64_t>(found);
                        const uint64_t step_end = std::min<uint64_t>(blk_hi, pos + room);
                        uint32_t add_n = 0u;
                        if (!collect_range(pos, step_end, room, p.d_strict_rows + found, add_n)) return;
                        found += add_n;
                        pos = step_end;
                    }
                }
            }
            if (static_cast<uint64_t>(found) < need_rem || static_cast<uint64_t>(found) > compact_cap) return;
            const uint32_t *d_src = p.d_strict_rows;
            if (stable_tiebreak != 0u && found > 1u) {
                size_t exec_sort = temp_sort_alloc;
                if (HipFail(tenzza::runtime::prim::RadixSortKeys(p.d_temp_sort, exec_sort, p.d_strict_rows, p.d_eq_rows, static_cast<size_t>(found), false, stream))) return;
                d_src = p.d_eq_rows;
            }
            (void)finalize_candidates(d_src, need_rem, winners_cnt);
        }
    };
    run_body();
    if (res.status != TopKFastStatus::kCompacted) sc_out.Release();
    return res;
}


} // namespace tenzza::sort
