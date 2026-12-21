// SPDX-License-Identifier: Apache-2.0
// Hardware-adaptive L2-resident batched GPU radix-partitioned GroupBy engine +
// shared read-only probe Pass-2 variance kernels for inline64/128 hash tables.
// Portable across NVIDIA CUDA and AMD ROCm HIP (wave32/wave64 safe, zero spin-locks).
#pragma once

#include "ops/agg/grouped_agg_internal.hpp"
#include "runtime/device_context.hpp"

extern "C" uint64_t tenzza_pool_idle_bytes(int32_t device_id);

namespace tenzza::agg {

// Implemented in ops/agg/agg_l2_radix_bitmask.hip:
bool LaunchL2ShortStrHist(hipStream_t stream, uint32_t blocks, const GaggKeySet &keys,
                          const uint64_t *global_filter, const uint32_t *d_active_rows, uint64_t n,
                          uint32_t num_parts, uint32_t *d_hist, uint32_t *d_str_ovf);
bool LaunchL2ShortStrScatter(hipStream_t stream, uint32_t blocks, const GaggKeySet &keys,
                             const uint64_t *global_filter, const uint32_t *d_active_rows,
                             uint64_t n, uint32_t num_parts, uint32_t *d_boff,
                             uint64_t *d_part_k0, uint64_t *d_part_k1, uint32_t *d_part_rows,
                             uint32_t *d_str_ovf);
int32_t CompactL2InlineFilteredRows(hipStream_t stream, const GaggResolvedContext &ctx,
                                    ScratchBudgetTracker &tracker, DeviceBuf &d_filtered_rows_out,
                                    uint64_t &filtered_count_out);
int32_t TryRunL2RadixDistinctGroupBy(const GaggResolvedContext &ctx, const TenzzaAggPlanDesc *plan,
                                     TenzzaAggResultDesc *result, int32_t device_id,
                                     ScratchBudgetTracker &tracker, uint64_t est_ndv_hint,
                                     bool &handled_out);

namespace {

constexpr uint32_t kL2RadixMinParts = 16u;
constexpr uint32_t kL2RadixMaxParts = 512u;
constexpr uint32_t kL2RadixPartShift = 55u;
constexpr uint32_t kL2RadixMaxHistBlocks = 1024u;
constexpr uint32_t kL2RadixSampleRows = 65536u;
constexpr uint32_t kL2RadixSampleCap = 131072u;
constexpr uint32_t kL2RadixSampleMask = kL2RadixSampleCap - 1u;

inline uint64_t ComputeSampleNdvFromStats(uint64_t n, uint64_t s_valid, uint64_t s_dist,
                                          uint64_t s_ge2) {
    if (s_valid == 0ULL || s_dist == 0ULL) return 0ULL;
    const uint64_t singletons = (s_dist > s_ge2) ? (s_dist - s_ge2) : 0ULL;
    if (singletons == 0ULL) return s_dist;
    if (s_ge2 == 0ULL) return n;
    const uint64_t chao_add = (singletons * singletons) / (2ULL * s_ge2);
    uint64_t est = (chao_add > n - s_dist) ? n : (s_dist + chao_add);
    if (static_cast<double>(singletons) / static_cast<double>(s_valid) > 0.25) {
        const double gt_lin = static_cast<double>(s_dist) *
                              (static_cast<double>(n) / static_cast<double>(s_valid)) *
                              (static_cast<double>(singletons) / static_cast<double>(s_dist)) * 0.5;
        const uint64_t gt_est =
            static_cast<uint64_t>(std::min<double>(static_cast<double>(n), gt_lin));
        if (gt_est > est) est = gt_est;
    }
    return std::min<uint64_t>(n, std::max<uint64_t>(s_dist, est));
}

inline bool CanUseL2InlineKeyExpr(const GaggResolvedContext &ctx) {
    if (!ctx.has_inline_key_expr || ctx.has_inline_agg_expr || ctx.d_inline_exprs == nullptr) {
        return false;
    }
    if (ctx.keys.num_keys < 1u || ctx.keys.num_keys > 2u) return false;
    for (uint32_t k = 0u; k < ctx.keys.num_keys; ++k) {
        if ((ctx.inline_exprs.inline_key_mask & (1u << k)) != 0u) {
            const auto &kr = ctx.inline_exprs.key_progs[k];
            if (kr.d_prog == nullptr || !IsFixed64EncodableDType(kr.output_dtype)) return false;
        } else {
            const GaggDeviceCol &c = ctx.keys.cols[k];
            if (c.is_flex_varchar != 0u || c.data == nullptr || !IsFixed64EncodableDType(c.dtype)) {
                return false;
            }
        }
    }
    return true;
}

inline bool CanCompactL2Key1U32(const GaggKeySet &keys, const InlineKeyPackPlan &kp,
                                bool use_short_str128, bool use_inline_key_expr,
                                const GaggInlineAggExprSet &inline_exprs) {
    if (use_short_str128) return false;
    if (use_inline_key_expr) {
        if (keys.num_keys != 2u) return false;
        const int32_t dt1 = ((inline_exprs.inline_key_mask & 2u) != 0u)
                                ? inline_exprs.key_progs[1].output_dtype
                                : keys.cols[1].dtype;
        return Is32BitOrNarrowerDType(dt1);
    }
    if (kp.mode != 2u) return false;
    if (kp.fast_kind == 3u) {
        return keys.num_keys == 2u && keys.cols[1].is_flex_varchar == 0u &&
               keys.cols[1].has_nulls == 0u && Is32BitOrNarrowerDType(keys.cols[1].dtype);
    }
    uint32_t max_bit_w1 = 0u;
    for (uint32_t k = 0u; k < kp.num_keys; ++k) {
        if (kp.word_idx[k] == 1u) {
            const uint32_t end_b = static_cast<uint32_t>(kp.val_shift[k]) + kp.val_bits[k];
            if (end_b > max_bit_w1) max_bit_w1 = end_b;
        }
        if (kp.valid_word[k] == 1u) {
            const uint32_t end_b = static_cast<uint32_t>(kp.valid_bit[k]) + 1u;
            if (end_b > max_bit_w1) max_bit_w1 = end_b;
        }
    }
    return max_bit_w1 <= 32u;
}

__device__ inline bool EvalL2InlineKeysDev(const GaggKeySet &keys,
                                           const GaggInlineAggExprSet *d_inline_exprs,
                                           uint32_t inline_key_mask, uint32_t r, uint64_t &k0_out,
                                           uint64_t &k1_out, uint8_t &nm_out, bool &ovf_out) {
    bool n0 = false;
    bool n1 = false;
    if ((inline_key_mask & 1u) != 0u) {
        const auto &kr0 = d_inline_exprs->key_progs[0];
        const auto r0 =
            tenzza::expr::inlined::EvalFixedExprRow64Call(kr0.d_prog, kr0.d_meta, kr0.d_inputs, r);
        if (r0.overflow != 0u) {
            ovf_out = true;
            return false;
        }
        if (r0.valid == 0u) {
            n0 = true;
            k0_out = 0ULL;
        } else {
            k0_out = tenzza::expr::inlined::EncodeInlineScalarTotalOrderKey64(kr0.output_dtype,
                                                                              r0.val);
        }
    } else if (!ColRowValidFixed(keys.cols[0], r)) {
        n0 = true;
        k0_out = 0ULL;
    } else {
        k0_out = EncodeTotalOrderKey64Fixed(keys.cols[0], r);
    }
    if (keys.num_keys == 2u) {
        if ((inline_key_mask & 2u) != 0u) {
            const auto &kr1 = d_inline_exprs->key_progs[1];
            const auto r1 = tenzza::expr::inlined::EvalFixedExprRow64Call(kr1.d_prog, kr1.d_meta,
                                                                          kr1.d_inputs, r);
            if (r1.overflow != 0u) {
                ovf_out = true;
                return false;
            }
            if (r1.valid == 0u) {
                n1 = true;
                k1_out = 0ULL;
            } else {
                k1_out = tenzza::expr::inlined::EncodeInlineScalarTotalOrderKey64(kr1.output_dtype,
                                                                                  r1.val);
            }
        } else if (!ColRowValidFixed(keys.cols[1], r)) {
            n1 = true;
            k1_out = 0ULL;
        } else {
            k1_out = EncodeTotalOrderKey64Fixed(keys.cols[1], r);
        }
    } else {
        k1_out = 0ULL;
    }
    nm_out = static_cast<uint8_t>((n0 ? 1u : 0u) | (n1 ? 2u : 0u));
    return true;
}

__device__ inline uint64_t HashL2InlineKeysDev(uint32_t num_keys, uint64_t k0, uint64_t k1,
                                               uint8_t nm) {
    if (num_keys == 1u) {
        return SplitMix64(k0 ^ (nm ? 0x9E3779B97F4A7C15ULL : 0ULL));
    }
    return CombineHash64(
        CombineHash64(0x243F6A8885A308D3ULL, SplitMix64(k0)),
        SplitMix64(k1 ^ (static_cast<uint64_t>(nm) * 0x9E3779B97F4A7C15ULL)));
}

__device__ inline void WriteZeroFixedKeyValue(int32_t dtype, void *dst_data, uint64_t dst_idx) {
    switch (dtype) {
    case TENZZA_DTYPE_I8:   static_cast<int8_t *>(dst_data)[dst_idx] = 0; break;
    case TENZZA_DTYPE_I16:  static_cast<int16_t *>(dst_data)[dst_idx] = 0; break;
    case TENZZA_DTYPE_I32:  static_cast<int32_t *>(dst_data)[dst_idx] = 0; break;
    case TENZZA_DTYPE_I64:  static_cast<int64_t *>(dst_data)[dst_idx] = 0; break;
    case TENZZA_DTYPE_U8:
    case TENZZA_DTYPE_BOOL: static_cast<uint8_t *>(dst_data)[dst_idx] = 0u; break;
    case TENZZA_DTYPE_U16:  static_cast<uint16_t *>(dst_data)[dst_idx] = 0u; break;
    case TENZZA_DTYPE_U32:  static_cast<uint32_t *>(dst_data)[dst_idx] = 0u; break;
    case TENZZA_DTYPE_U64:  static_cast<uint64_t *>(dst_data)[dst_idx] = 0ULL; break;
    case TENZZA_DTYPE_F32:  static_cast<float *>(dst_data)[dst_idx] = 0.0f; break;
    case TENZZA_DTYPE_F64:  static_cast<double *>(dst_data)[dst_idx] = 0.0; break;
    default: break;
    }
}

inline bool L2SyncStream(hipStream_t stream) { return !HipFail(hipStreamSynchronize(stream)); }

__device__ inline void AccumVarPass2DirectRow(const GaggAggSet &aggs, const AggSoaSet &soa,
                                              uint32_t wslot, uint32_t r) {
    for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
        const GaggAggDesc &ad = aggs.aggs[a];
        if (!IsVarOrStdOp(ad.agg_op)) continue;
        if (ad.has_filter != 0u && !RowIsValid(ad.filter_bits, r)) continue;
        double xv = 0.0;
        if (ad.val_transform != TENZZA_AGG_VAL_IDENTITY) {
            uint32_t seg_hint = 0xFFFFFFFFu;
            const int64_t vlen = LoadVarcharTransformedLenDevWithHint(ad.val_col, r, seg_hint);
            if (vlen < 0LL) continue;
            xv = static_cast<double>(vlen);
        } else {
            if (!ColRowValidFixed(ad.val_col, r)) continue;
            xv = LoadNumericAsDoubleFixed(ad.val_col, r);
        }
        const AggSoaPtrs &p = soa.ptrs[a];
        const uint64_t cnt = p.u64_b[wslot];
        if (cnt < 2ULL) continue;
        const double mean = p.f64_a[wslot] / static_cast<double>(cnt);
        if (ObserveVarianceAnchor(p, wslot, mean, xv)) continue;
        const double d = xv - mean;
        AtomicAddF64(&p.f64_b[wslot], d * d);
        AtomicAddF64(&p.f64_c[wslot], d);
    }
}

// ---------------------------------------------------------------------------
// Shared Read-Only Probe Variance Pass-2 Kernels (Zero d_row_slots)
// ---------------------------------------------------------------------------

template <int kKeyMode>
__global__ void InlineVarPass2Kernel(GaggKeySet keys, GaggAggSet aggs,
                                     const uint64_t *global_filter,
                                     const uint32_t *d_row_ids_or_null, uint64_t num_rows,
                                     const uint64_t *d_main, const uint64_t *d_k0,
                                     const uint64_t *d_k1, uint64_t ht_cap, AggSoaSet slot_soa) {
    (void)d_k0;
    (void)d_k1;
    __shared__ InlineKeyPackPlan s_kp;
    if (threadIdx.x == 0u) s_kp = BuildInlineKeyPackPlan(keys);
    __syncthreads();
    const InlineKeyPackPlan kp = s_kp;
    __shared__ uint32_t s_gid[kAggCombMaxSlots];
    __shared__ SmemWord64 s_pool[kAggCombPoolWords];
    __shared__ uint16_t s_var_off[TENZZA_AGG_MAX_AGGS];
    const uint32_t comb_slots =
        (ht_cap <= 4096ULL) ? SmemVar2Setup(aggs, s_gid, s_pool, s_var_off) : 0u;

    uint64_t row_begin = 0ULL;
    uint64_t row_end = 0ULL;
    ComputeBlockRowChunk(num_rows, row_begin, row_end);

    const uint64_t cap_mask = ht_cap - 1ULL;
    const uint32_t sentinel_slot = static_cast<uint32_t>(ht_cap);
    const bool single_null_f64 = (kKeyMode == 1 && kp.mode != 1u);
    bool has_prev = false;
    bool prev_is_null = false;
    uint64_t prev_k0 = 0ULL;
    uint64_t prev_k1 = 0ULL;
    uint32_t prev_slot = kEmptyRowId;

    for (uint64_t i = row_begin + threadIdx.x; i < row_end; i += kBlockThreads) {
        const uint32_t r = d_row_ids_or_null ? d_row_ids_or_null[i] : static_cast<uint32_t>(i);
        if (global_filter != nullptr && !RowIsValid(global_filter, r)) continue;
        const bool key_is_null = single_null_f64 && !ColRowValidFixed(keys.cols[0], r);
        uint64_t k0 = 0ULL;
        uint64_t k1 = 0ULL;
        if constexpr (kKeyMode == 1) {
            if (!key_is_null) {
                k0 = single_null_f64 ? EncodeTotalOrderKey64Fixed(keys.cols[0], r)
                                     : LoadInlineFixed64KeyWithPlan(keys, kp, r);
            }
        } else {
            LoadInlineFixed128KeyWithPlan(keys, kp, r, k0, k1);
        }

        uint32_t sl = kEmptyRowId;
        if (has_prev && key_is_null == prev_is_null &&
            (key_is_null || (k0 == prev_k0 && (kKeyMode == 1 || k1 == prev_k1)))) {
            sl = prev_slot;
        } else {
            if constexpr (kKeyMode == 1) {
                if (key_is_null) {
                    sl = sentinel_slot + 1u;
                } else if (k0 == kEmptyInlineKey) {
                    sl = sentinel_slot;
                } else {
                    uint64_t pos = SplitMix64(k0) & cap_mask;
                    for (uint64_t step = 0ULL; step < ht_cap; ++step) {
                        const uint64_t cur = ReadOnlyLoadU64(&d_main[pos]);
                        if (cur == k0) { sl = static_cast<uint32_t>(pos); break; }
                        if (cur == kEmptyInlineKey) break;
                        pos = (pos + 1ULL) & cap_mask;
                    }
                }
            } else {
                uint64_t h64 = CombineHash64(0x243F6A8885A308D3ULL, SplitMix64(k0));
                h64 = CombineHash64(h64, SplitMix64(k1));
                if (h64 == 0ULL) h64 = 1ULL;
                const uint32_t tag31 = static_cast<uint32_t>(h64 >> 33u);
                uint64_t pos = h64 & cap_mask;
                for (uint64_t step = 0ULL; step < ht_cap; ++step) {
                    const uint64_t ent = ReadOnlyLoadU64(&d_main[pos]);
                    if (ent == kEmptyEntryU64) break;
                    if (static_cast<uint32_t>(ent >> 33u) == tag31 &&
                        ReadOnlyLoadU64(&d_k0[pos]) == k0 && ReadOnlyLoadU64(&d_k1[pos]) == k1) {
                        sl = static_cast<uint32_t>(pos);
                        break;
                    }
                    pos = (pos + 1ULL) & cap_mask;
                }
            }
            if (sl == kEmptyRowId) continue;
            has_prev = true;
            prev_is_null = key_is_null;
            prev_k0 = k0;
            prev_k1 = k1;
            prev_slot = sl;
        }
        if (comb_slots != 0u) {
            SmemVar2AccumulateRow(aggs, slot_soa, s_gid, s_pool, s_var_off, comb_slots, sl, r);
        } else {
            AccumVarPass2DirectRow(aggs, slot_soa, sl, r);
        }
    }
    if (comb_slots != 0u) SmemVar2FlushToSoa(aggs, slot_soa, s_gid, s_pool, s_var_off, comb_slots);
}

// ---------------------------------------------------------------------------
// Fast 64K-Row L2 Cardinality Estimator (Unknown-NDV Auto-Routing)
// ---------------------------------------------------------------------------

template <int kKeyMode>
__global__ void L2RadixSampleNdvKernel(GaggKeySet keys, InlineKeyPackPlan kp,
                                       const uint64_t *global_filter,
                                       const uint32_t *d_row_ids_or_null, uint64_t num_rows,
                                       uint64_t step, uint64_t *d_ht, uint32_t *d_cnt,
                                       uint32_t *d_stats) {
    __shared__ uint32_t s_v[kBlockThreads];
    __shared__ uint32_t s_d[kBlockThreads];
    __shared__ uint32_t s_g[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    const uint32_t s_idx = blockIdx.x * kBlockThreads + tid;
    uint32_t lv = 0u;
    uint32_t ld = 0u;
    uint32_t lg = 0u;
    if (s_idx < kL2RadixSampleRows) {
        const uint64_t idx = static_cast<uint64_t>(s_idx) * step;
        if (idx < num_rows) {
            const uint32_t r = d_row_ids_or_null ? d_row_ids_or_null[idx] : static_cast<uint32_t>(idx);
            if (global_filter == nullptr || RowIsValid(global_filter, r)) {
                lv = 1u;
                uint64_t h64 = 0ULL;
                if constexpr (kKeyMode == 1) {
                    h64 = SplitMix64(LoadInlineFixed64KeyWithPlan(keys, kp, r));
                } else if constexpr (kKeyMode == 2) {
                    uint64_t k0 = 0ULL;
                    uint64_t k1 = 0ULL;
                    LoadInlineFixed128KeyWithPlan(keys, kp, r, k0, k1);
                    h64 = CombineHash64(CombineHash64(0x243F6A8885A308D3ULL, SplitMix64(k0)),
                                        SplitMix64(k1));
                } else {
                    h64 = HashKeyTuple(keys, r);
                }
                if (h64 == 0ULL) h64 = 1ULL;
                uint32_t sl = static_cast<uint32_t>(h64) & kL2RadixSampleMask;
                for (uint32_t probe = 0u; probe < 4u; ++probe) {
                    uint64_t cur = AtomicLoadAcquireU64(&d_ht[sl]);
                    if (cur == 0ULL) {
                        const uint64_t prev = AtomicCasU64(&d_ht[sl], 0ULL, h64);
                        if (prev == 0ULL) {
                            ld = 1u;
                            cur = h64;
                        } else {
                            cur = prev;
                        }
                    }
                    if (cur == h64) {
                        const uint32_t c = atomicAdd(&d_cnt[sl], 1u) + 1u;
                        if (c == 2u) lg = 1u;
                        break;
                    }
                    sl = (sl + 1u) & kL2RadixSampleMask;
                }
            }
        }
    }
    s_v[tid] = lv;
    s_d[tid] = ld;
    s_g[tid] = lg;
    __syncthreads();
    for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) {
            s_v[tid] += s_v[tid + s];
            s_d[tid] += s_d[tid + s];
            s_g[tid] += s_g[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0u) {
        if (s_v[0] != 0u) atomicAdd(&d_stats[0], s_v[0]);
        if (s_d[0] != 0u) atomicAdd(&d_stats[1], s_d[0]);
        if (s_g[0] != 0u) atomicAdd(&d_stats[2], s_g[0]);
    }
}

__global__ void L2RadixSampleNdvInlineExprKernel(GaggKeySet keys,
                                                 const GaggInlineAggExprSet *d_inline_exprs,
                                                 uint32_t inline_key_mask,
                                                 const uint64_t *global_filter,
                                                 const uint32_t *d_row_ids_or_null,
                                                 uint64_t num_rows, uint64_t step, uint64_t *d_ht,
                                                 uint32_t *d_cnt, uint32_t *d_stats) {
    __shared__ uint32_t s_v[kBlockThreads];
    __shared__ uint32_t s_d[kBlockThreads];
    __shared__ uint32_t s_g[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    const uint32_t s_idx = blockIdx.x * kBlockThreads + tid;
    uint32_t lv = 0u;
    uint32_t ld = 0u;
    uint32_t lg = 0u;
    if (s_idx < kL2RadixSampleRows) {
        const uint64_t idx = static_cast<uint64_t>(s_idx) * step;
        if (idx < num_rows) {
            const uint32_t r = d_row_ids_or_null ? d_row_ids_or_null[idx] : static_cast<uint32_t>(idx);
            if (global_filter == nullptr || RowIsValid(global_filter, r)) {
                uint64_t k0 = 0ULL;
                uint64_t k1 = 0ULL;
                uint8_t nm = 0u;
                bool ovf = false;
                if (EvalL2InlineKeysDev(keys, d_inline_exprs, inline_key_mask, r, k0, k1, nm, ovf) &&
                    !ovf) {
                    lv = 1u;
                    uint64_t h64 = HashL2InlineKeysDev(keys.num_keys, k0, k1, nm);
                    if (h64 == 0ULL) h64 = 1ULL;
                    uint32_t sl = static_cast<uint32_t>(h64) & kL2RadixSampleMask;
                    for (uint32_t probe = 0u; probe < 4u; ++probe) {
                        uint64_t cur = AtomicLoadAcquireU64(&d_ht[sl]);
                        if (cur == 0ULL) {
                            const uint64_t prev = AtomicCasU64(&d_ht[sl], 0ULL, h64);
                            if (prev == 0ULL) {
                                ld = 1u;
                                cur = h64;
                            } else {
                                cur = prev;
                            }
                        }
                        if (cur == h64) {
                            const uint32_t c = atomicAdd(&d_cnt[sl], 1u) + 1u;
                            if (c == 2u) lg = 1u;
                            break;
                        }
                        sl = (sl + 1u) & kL2RadixSampleMask;
                    }
                }
            }
        }
    }
    s_v[tid] = lv;
    s_d[tid] = ld;
    s_g[tid] = lg;
    __syncthreads();
    for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) {
            s_v[tid] += s_v[tid + s];
            s_d[tid] += s_d[tid + s];
            s_g[tid] += s_g[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0u) {
        if (s_v[0] != 0u) atomicAdd(&d_stats[0], s_v[0]);
        if (s_d[0] != 0u) atomicAdd(&d_stats[1], s_d[0]);
        if (s_g[0] != 0u) atomicAdd(&d_stats[2], s_g[0]);
    }
}

// ---------------------------------------------------------------------------
// Pass 1: Zero-Global-Atomic SMEM Histogram + SMEM-Buffered Coalesced Scatter
// ---------------------------------------------------------------------------

struct L2Pass1Args {
    GaggKeySet keys;
    InlineKeyPackPlan kp;
};

template <int kKeyMode>
__global__ void L2RadixHistogramKernel(const L2Pass1Args *__restrict__ d_p1,
                                       const uint64_t *global_filter,
                                       const uint32_t *d_row_ids_or_null, uint64_t num_rows,
                                       uint32_t num_parts, uint32_t *d_block_hist) {
    const GaggKeySet &keys = d_p1->keys;
    const InlineKeyPackPlan &kp = d_p1->kp;
    __shared__ uint32_t s_hist[kL2RadixMaxParts];
    const uint32_t tid = threadIdx.x;
    for (uint32_t p = tid; p < num_parts; p += kBlockThreads) s_hist[p] = 0u;
    __syncthreads();

    uint64_t row_begin = 0ULL;
    uint64_t row_end = 0ULL;
    ComputeBlockRowChunk(num_rows, row_begin, row_end);

    const uint32_t p_mask = num_parts - 1u;
    std::conditional_t<kKeyMode == 0, VNativeSegCursor, uint8_t> seg_cur{};
    (void)seg_cur;
    (void)kp;

    for (uint64_t i = row_begin + tid; i < row_end; i += kBlockThreads) {
        const uint32_t r = d_row_ids_or_null ? d_row_ids_or_null[i] : static_cast<uint32_t>(i);
        if (global_filter != nullptr && !RowIsValid(global_filter, r)) continue;
        uint64_t h64 = 0ULL;
        if constexpr (kKeyMode == 1) {
            h64 = SplitMix64(LoadInlineFixed64KeyWithPlan(keys, kp, r));
        } else if constexpr (kKeyMode == 2) {
            uint64_t k0 = 0ULL;
            uint64_t k1 = 0ULL;
            LoadInlineFixed128KeyWithPlan(keys, kp, r, k0, k1);
            h64 = CombineHash64(CombineHash64(0x243F6A8885A308D3ULL, SplitMix64(k0)),
                                SplitMix64(k1));
        } else {
            h64 = FastHashKeyWithCursor(keys, r, seg_cur);
        }
        const uint32_t p = static_cast<uint32_t>((h64 >> kL2RadixPartShift) & p_mask);
        atomicAdd(&s_hist[p], 1u);
    }
    __syncthreads();
    for (uint32_t p = tid; p < num_parts; p += kBlockThreads) {
        d_block_hist[static_cast<uint64_t>(p) * static_cast<uint64_t>(gridDim.x) + blockIdx.x] =
            s_hist[p];
    }
}

__global__ void L2RadixInlineExprHistogramKernel(const L2Pass1Args *__restrict__ d_p1,
                                                 const GaggInlineAggExprSet *d_inline_exprs,
                                                 uint32_t inline_key_mask,
                                                 const uint64_t *global_filter,
                                                 const uint32_t *d_row_ids_or_null,
                                                 uint64_t num_rows, uint32_t num_parts,
                                                 uint32_t *d_block_hist, uint32_t *d_expr_flags) {
    const GaggKeySet &keys = d_p1->keys;
    __shared__ uint32_t s_hist[kL2RadixMaxParts];
    __shared__ uint32_t s_flags[2];
    const uint32_t tid = threadIdx.x;
    for (uint32_t p = tid; p < num_parts; p += kBlockThreads) s_hist[p] = 0u;
    if (tid < 2u) s_flags[tid] = 0u;
    __syncthreads();

    uint64_t row_begin = 0ULL;
    uint64_t row_end = 0ULL;
    ComputeBlockRowChunk(num_rows, row_begin, row_end);

    const uint32_t p_mask = num_parts - 1u;
    uint32_t local_ovf = 0u;
    uint32_t local_null = 0u;
    for (uint64_t i = row_begin + tid; i < row_end; i += kBlockThreads) {
        const uint32_t r = d_row_ids_or_null ? d_row_ids_or_null[i] : static_cast<uint32_t>(i);
        if (global_filter != nullptr && !RowIsValid(global_filter, r)) continue;
        uint64_t k0 = 0ULL;
        uint64_t k1 = 0ULL;
        uint8_t nm = 0u;
        bool ovf = false;
        if (!EvalL2InlineKeysDev(keys, d_inline_exprs, inline_key_mask, r, k0, k1, nm, ovf) ||
            ovf) {
            local_ovf = 1u;
            break;
        }
        if (nm != 0u) local_null = 1u;
        const uint64_t h64 = HashL2InlineKeysDev(keys.num_keys, k0, k1, nm);
        const uint32_t p = static_cast<uint32_t>((h64 >> kL2RadixPartShift) & p_mask);
        atomicAdd(&s_hist[p], 1u);
    }
    if (local_ovf != 0u) atomicOr(&s_flags[0], 1u);
    if (local_null != 0u) atomicOr(&s_flags[1], 1u);
    __syncthreads();
    for (uint32_t p = tid; p < num_parts; p += kBlockThreads) {
        d_block_hist[static_cast<uint64_t>(p) * static_cast<uint64_t>(gridDim.x) + blockIdx.x] =
            s_hist[p];
    }
    if (tid == 0u) {
        if (s_flags[0] != 0u) atomicOr(&d_expr_flags[0], 1u);
        if (s_flags[1] != 0u) atomicOr(&d_expr_flags[1], 1u);
    }
}

__global__ void L2RadixExtractPartOffsetsKernel(const uint32_t *d_block_off, uint32_t num_parts,
                                                uint32_t num_blocks, uint32_t *d_part_off) {
    const uint32_t p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p <= num_parts) {
        d_part_off[p] = d_block_off[static_cast<uint64_t>(p) * static_cast<uint64_t>(num_blocks)];
    }
}

template <int kKeyMode, bool kWriteRows, bool kCompactK1U32>
__global__ void L2RadixScatterKernel(const L2Pass1Args *__restrict__ d_p1,
                                     const uint64_t *global_filter,
                                     const uint32_t *d_row_ids_or_null, uint64_t num_rows,
                                     uint32_t num_parts, const uint32_t *d_block_off,
                                     uint64_t *d_out_k0, uint64_t *d_out_k1,
                                     uint32_t *d_out_k1_u32, uint32_t *d_out_rows) {
    constexpr uint32_t kItemsPerThread = (kKeyMode == 2) ? 2u : 4u;
    constexpr uint32_t kTileRows = kBlockThreads * kItemsPerThread;
    const GaggKeySet &keys = d_p1->keys;
    const InlineKeyPackPlan &kp = d_p1->kp;
    (void)kp;
    (void)d_out_k1;
    (void)d_out_k1_u32;
    (void)d_out_rows;

    __shared__ uint32_t s_cur[kL2RadixMaxParts];
    __shared__ uint32_t s_tile_cnt[kL2RadixMaxParts];
    __shared__ uint32_t s_tile_off[kL2RadixMaxParts + 1u];
    __shared__ uint32_t s_gbase[kL2RadixMaxParts];
    __shared__ uint64_t s_buf_k0[kTileRows];
    __shared__ uint64_t s_buf_k1[(kKeyMode == 2 && !kCompactK1U32) ? kTileRows : 1u];
    __shared__ uint32_t s_buf_k1_u32[(kKeyMode == 2 && kCompactK1U32) ? kTileRows : 1u];
    __shared__ uint32_t s_buf_rows[kWriteRows ? kTileRows : 1u];
    __shared__ uint16_t s_buf_part[kTileRows];
    __shared__ uint32_t s_chunk_sum[16u];

    const uint32_t tid = threadIdx.x;
    const uint32_t p_mask = num_parts - 1u;
    for (uint32_t p = tid; p < num_parts; p += kBlockThreads) {
        s_cur[p] =
            d_block_off[static_cast<uint64_t>(p) * static_cast<uint64_t>(gridDim.x) + blockIdx.x];
    }
    __syncthreads();

    uint64_t row_begin = 0ULL;
    uint64_t row_end = 0ULL;
    ComputeBlockRowChunk(num_rows, row_begin, row_end);

    std::conditional_t<kKeyMode == 0, VNativeSegCursor, uint8_t> seg_cur{};
    (void)seg_cur;

    for (uint64_t base = row_begin; base < row_end; base += kTileRows) {
        for (uint32_t p = tid; p < num_parts; p += kBlockThreads) s_tile_cnt[p] = 0u;
        __syncthreads();

        uint64_t rk0[kItemsPerThread];
        uint64_t rk1[kItemsPerThread];
        uint32_t rrow[kItemsPerThread];
        uint32_t rloc[kItemsPerThread];
        uint16_t rpart[kItemsPerThread];
        uint8_t rvalid[kItemsPerThread];

#pragma unroll
        for (uint32_t t = 0u; t < kItemsPerThread; ++t) {
            rvalid[t] = 0u;
            const uint64_t idx = base + static_cast<uint64_t>(t) * kBlockThreads + tid;
            if (idx < row_end) {
                const uint32_t r =
                    d_row_ids_or_null ? d_row_ids_or_null[idx] : static_cast<uint32_t>(idx);
                if (global_filter == nullptr || RowIsValid(global_filter, r)) {
                    uint64_t k0 = 0ULL;
                    uint64_t k1 = 0ULL;
                    uint64_t h64 = 0ULL;
                    if constexpr (kKeyMode == 1) {
                        k0 = LoadInlineFixed64KeyWithPlan(keys, kp, r);
                        h64 = SplitMix64(k0);
                    } else if constexpr (kKeyMode == 2) {
                        LoadInlineFixed128KeyWithPlan(keys, kp, r, k0, k1);
                        h64 = CombineHash64(CombineHash64(0x243F6A8885A308D3ULL, SplitMix64(k0)),
                                            SplitMix64(k1));
                    } else {
                        h64 = FastHashKeyWithCursor(keys, r, seg_cur);
                        k0 = h64;
                    }
                    const uint32_t p = static_cast<uint32_t>((h64 >> kL2RadixPartShift) & p_mask);
                    rk0[t] = k0;
                    rk1[t] = k1;
                    rrow[t] = r;
                    rpart[t] = static_cast<uint16_t>(p);
                    rloc[t] = atomicAdd(&s_tile_cnt[p], 1u);
                    rvalid[t] = 1u;
                }
            }
        }
        __syncthreads();

        // Portable 16-chunk parallel scan over num_parts (16..1024), wave32/wave64 safe.
        const uint32_t chunk_len = (num_parts + 15u) >> 4u;
        if (tid < 16u) {
            const uint32_t pb = tid * chunk_len;
            const uint32_t pe = (pb + chunk_len < num_parts) ? (pb + chunk_len) : num_parts;
            uint32_t sum = 0u;
            for (uint32_t p = pb; p < pe; ++p) {
                const uint32_t c = s_tile_cnt[p];
                s_tile_off[p] = sum;
                s_gbase[p] = s_cur[p];
                s_cur[p] += c;
                sum += c;
            }
            s_chunk_sum[tid] = sum;
        }
        __syncthreads();
        if (tid == 0u) {
            uint32_t off = 0u;
            for (uint32_t c = 0u; c < 16u; ++c) {
                const uint32_t v = s_chunk_sum[c];
                s_chunk_sum[c] = off;
                off += v;
            }
            s_tile_off[num_parts] = off;
        }
        __syncthreads();
        for (uint32_t p = tid; p < num_parts; p += kBlockThreads) {
            s_tile_off[p] += s_chunk_sum[p / chunk_len];
        }
        __syncthreads();

        const uint32_t tile_valid = s_tile_off[num_parts];
        if (tile_valid == 0u) continue;

#pragma unroll
        for (uint32_t t = 0u; t < kItemsPerThread; ++t) {
            if (rvalid[t] != 0u) {
                const uint32_t p = rpart[t];
                const uint32_t pos = s_tile_off[p] + rloc[t];
                s_buf_k0[pos] = rk0[t];
                if constexpr (kKeyMode == 2) {
                    if constexpr (kCompactK1U32) s_buf_k1_u32[pos] = static_cast<uint32_t>(rk1[t]);
                    else s_buf_k1[pos] = rk1[t];
                }
                if constexpr (kWriteRows) s_buf_rows[pos] = rrow[t];
                s_buf_part[pos] = static_cast<uint16_t>(p);
            }
        }
        __syncthreads();

        for (uint32_t j = tid; j < tile_valid; j += kBlockThreads) {
            const uint32_t p = s_buf_part[j];
            const uint32_t dst = s_gbase[p] + (j - s_tile_off[p]);
            d_out_k0[dst] = s_buf_k0[j];
            if constexpr (kKeyMode == 2) {
                if constexpr (kCompactK1U32) d_out_k1_u32[dst] = s_buf_k1_u32[j];
                else d_out_k1[dst] = s_buf_k1[j];
            }
            if constexpr (kWriteRows) d_out_rows[dst] = s_buf_rows[j];
        }
        __syncthreads();
    }
}

__global__ void L2RadixInlineExprScatterKernel(const L2Pass1Args *__restrict__ d_p1,
                                               const GaggInlineAggExprSet *d_inline_exprs,
                                               uint32_t inline_key_mask,
                                               const uint64_t *global_filter,
                                               const uint32_t *d_row_ids_or_null,
                                               uint64_t num_rows, uint32_t num_parts,
                                               const uint32_t *d_block_off, uint64_t *d_out_k0,
                                               uint64_t *d_out_k1, uint32_t *d_out_k1_u32,
                                               uint8_t *d_out_nm, uint32_t *d_out_rows) {
    constexpr uint32_t kItemsPerThread = 2u;
    constexpr uint32_t kTileRows = kBlockThreads * kItemsPerThread;
    const GaggKeySet &keys = d_p1->keys;

    __shared__ uint32_t s_cur[kL2RadixMaxParts];
    __shared__ uint32_t s_tile_cnt[kL2RadixMaxParts];
    __shared__ uint32_t s_tile_off[kL2RadixMaxParts + 1u];
    __shared__ uint32_t s_gbase[kL2RadixMaxParts];
    __shared__ uint64_t s_buf_k0[kTileRows];
    __shared__ uint64_t s_buf_k1[kTileRows];
    __shared__ uint32_t s_buf_rows[kTileRows];
    __shared__ uint8_t s_buf_nm[kTileRows];
    __shared__ uint16_t s_buf_part[kTileRows];
    __shared__ uint32_t s_chunk_sum[16u];

    const uint32_t tid = threadIdx.x;
    const uint32_t p_mask = num_parts - 1u;
    for (uint32_t p = tid; p < num_parts; p += kBlockThreads) {
        s_cur[p] =
            d_block_off[static_cast<uint64_t>(p) * static_cast<uint64_t>(gridDim.x) + blockIdx.x];
    }
    __syncthreads();

    uint64_t row_begin = 0ULL;
    uint64_t row_end = 0ULL;
    ComputeBlockRowChunk(num_rows, row_begin, row_end);

    const bool write_k1_u32 = (d_out_k1_u32 != nullptr);
    const bool write_k1_u64 = (d_out_k1 != nullptr);
    const bool write_nm = (d_out_nm != nullptr);
    const bool write_rows = (d_out_rows != nullptr);

    for (uint64_t base = row_begin; base < row_end; base += kTileRows) {
        for (uint32_t p = tid; p < num_parts; p += kBlockThreads) s_tile_cnt[p] = 0u;
        __syncthreads();

        uint64_t rk0[kItemsPerThread];
        uint64_t rk1[kItemsPerThread];
        uint32_t rrow[kItemsPerThread];
        uint32_t rloc[kItemsPerThread];
        uint16_t rpart[kItemsPerThread];
        uint8_t rnm[kItemsPerThread];
        uint8_t rvalid[kItemsPerThread];

#pragma unroll
        for (uint32_t t = 0u; t < kItemsPerThread; ++t) {
            rvalid[t] = 0u;
            const uint64_t idx = base + static_cast<uint64_t>(t) * kBlockThreads + tid;
            if (idx < row_end) {
                const uint32_t r =
                    d_row_ids_or_null ? d_row_ids_or_null[idx] : static_cast<uint32_t>(idx);
                if (global_filter == nullptr || RowIsValid(global_filter, r)) {
                    uint64_t k0 = 0ULL;
                    uint64_t k1 = 0ULL;
                    uint8_t nm = 0u;
                    bool ovf = false;
                    (void)EvalL2InlineKeysDev(keys, d_inline_exprs, inline_key_mask, r, k0, k1, nm,
                                              ovf);
                    const uint64_t h64 = HashL2InlineKeysDev(keys.num_keys, k0, k1, nm);
                    const uint32_t p = static_cast<uint32_t>((h64 >> kL2RadixPartShift) & p_mask);
                    rk0[t] = k0;
                    rk1[t] = k1;
                    rrow[t] = r;
                    rnm[t] = nm;
                    rpart[t] = static_cast<uint16_t>(p);
                    rloc[t] = atomicAdd(&s_tile_cnt[p], 1u);
                    rvalid[t] = 1u;
                }
            }
        }
        __syncthreads();

        const uint32_t chunk_len = (num_parts + 15u) >> 4u;
        if (tid < 16u) {
            const uint32_t pb = tid * chunk_len;
            const uint32_t pe = (pb + chunk_len < num_parts) ? (pb + chunk_len) : num_parts;
            uint32_t sum = 0u;
            for (uint32_t p = pb; p < pe; ++p) {
                const uint32_t c = s_tile_cnt[p];
                s_tile_off[p] = sum;
                s_gbase[p] = s_cur[p];
                s_cur[p] += c;
                sum += c;
            }
            s_chunk_sum[tid] = sum;
        }
        __syncthreads();
        if (tid == 0u) {
            uint32_t off = 0u;
            for (uint32_t c = 0u; c < 16u; ++c) {
                const uint32_t v = s_chunk_sum[c];
                s_chunk_sum[c] = off;
                off += v;
            }
            s_tile_off[num_parts] = off;
        }
        __syncthreads();
        for (uint32_t p = tid; p < num_parts; p += kBlockThreads) {
            s_tile_off[p] += s_chunk_sum[p / chunk_len];
        }
        __syncthreads();

        const uint32_t tile_valid = s_tile_off[num_parts];
        if (tile_valid == 0u) continue;

#pragma unroll
        for (uint32_t t = 0u; t < kItemsPerThread; ++t) {
            if (rvalid[t] != 0u) {
                const uint32_t p = rpart[t];
                const uint32_t pos = s_tile_off[p] + rloc[t];
                s_buf_k0[pos] = rk0[t];
                if (write_k1_u32 || write_k1_u64) s_buf_k1[pos] = rk1[t];
                if (write_nm) s_buf_nm[pos] = rnm[t];
                if (write_rows) s_buf_rows[pos] = rrow[t];
                s_buf_part[pos] = static_cast<uint16_t>(p);
            }
        }
        __syncthreads();

        for (uint32_t j = tid; j < tile_valid; j += kBlockThreads) {
            const uint32_t p = s_buf_part[j];
            const uint32_t dst = s_gbase[p] + (j - s_tile_off[p]);
            d_out_k0[dst] = s_buf_k0[j];
            if (write_k1_u32) d_out_k1_u32[dst] = static_cast<uint32_t>(s_buf_k1[j]);
            else if (write_k1_u64) d_out_k1[dst] = s_buf_k1[j];
            if (write_nm) d_out_nm[dst] = s_buf_nm[j];
            if (write_rows) d_out_rows[dst] = s_buf_rows[j];
        }
        __syncthreads();
    }
}

template <int kKeyMode>
__global__ void L2RadixScatterRowOnlyKernel(const L2Pass1Args *__restrict__ d_p1,
                                            const uint64_t *global_filter,
                                            const uint32_t *d_row_ids_or_null, uint64_t num_rows,
                                            uint32_t num_parts, const uint32_t *d_block_off,
                                            uint32_t *d_out_rows) {
    constexpr uint32_t kItemsPerThread = 4u;
    constexpr uint32_t kTileRows = kBlockThreads * kItemsPerThread;
    const GaggKeySet &keys = d_p1->keys;
    const InlineKeyPackPlan &kp = d_p1->kp;
    (void)kp;

    __shared__ uint32_t s_cur[kL2RadixMaxParts];
    __shared__ uint32_t s_tile_cnt[kL2RadixMaxParts];
    __shared__ uint32_t s_tile_off[kL2RadixMaxParts + 1u];
    __shared__ uint32_t s_gbase[kL2RadixMaxParts];
    __shared__ uint32_t s_buf_rows[kTileRows];
    __shared__ uint16_t s_buf_part[kTileRows];
    __shared__ uint32_t s_chunk_sum[16u];

    const uint32_t tid = threadIdx.x;
    const uint32_t p_mask = num_parts - 1u;
    for (uint32_t p = tid; p < num_parts; p += kBlockThreads) {
        s_cur[p] =
            d_block_off[static_cast<uint64_t>(p) * static_cast<uint64_t>(gridDim.x) + blockIdx.x];
    }
    __syncthreads();

    uint64_t row_begin = 0ULL;
    uint64_t row_end = 0ULL;
    ComputeBlockRowChunk(num_rows, row_begin, row_end);

    for (uint64_t base = row_begin; base < row_end; base += kTileRows) {
        for (uint32_t p = tid; p < num_parts; p += kBlockThreads) s_tile_cnt[p] = 0u;
        __syncthreads();

        uint32_t rrow[kItemsPerThread];
        uint32_t rloc[kItemsPerThread];
        uint16_t rpart[kItemsPerThread];
        uint8_t rvalid[kItemsPerThread];

#pragma unroll
        for (uint32_t t = 0u; t < kItemsPerThread; ++t) {
            rvalid[t] = 0u;
            const uint64_t idx = base + static_cast<uint64_t>(t) * kBlockThreads + tid;
            if (idx < row_end) {
                const uint32_t r =
                    d_row_ids_or_null ? d_row_ids_or_null[idx] : static_cast<uint32_t>(idx);
                if (global_filter == nullptr || RowIsValid(global_filter, r)) {
                    uint64_t h64 = 0ULL;
                    if constexpr (kKeyMode == 1) {
                        h64 = SplitMix64(LoadInlineFixed64KeyWithPlan(keys, kp, r));
                    } else if constexpr (kKeyMode == 2) {
                        uint64_t k0 = 0ULL;
                        uint64_t k1 = 0ULL;
                        LoadInlineFixed128KeyWithPlan(keys, kp, r, k0, k1);
                        h64 = CombineHash64(CombineHash64(0x243F6A8885A308D3ULL, SplitMix64(k0)),
                                            SplitMix64(k1));
                    }
                    const uint32_t p = static_cast<uint32_t>((h64 >> kL2RadixPartShift) & p_mask);
                    rrow[t] = r;
                    rpart[t] = static_cast<uint16_t>(p);
                    rloc[t] = atomicAdd(&s_tile_cnt[p], 1u);
                    rvalid[t] = 1u;
                }
            }
        }
        __syncthreads();

        const uint32_t chunk_len = (num_parts + 15u) >> 4u;
        if (tid < 16u) {
            const uint32_t pb = tid * chunk_len;
            const uint32_t pe = (pb + chunk_len < num_parts) ? (pb + chunk_len) : num_parts;
            uint32_t sum = 0u;
            for (uint32_t p = pb; p < pe; ++p) {
                const uint32_t c = s_tile_cnt[p];
                s_tile_off[p] = sum;
                s_gbase[p] = s_cur[p];
                s_cur[p] += c;
                sum += c;
            }
            s_chunk_sum[tid] = sum;
        }
        __syncthreads();
        if (tid == 0u) {
            uint32_t off = 0u;
            for (uint32_t c = 0u; c < 16u; ++c) {
                const uint32_t v = s_chunk_sum[c];
                s_chunk_sum[c] = off;
                off += v;
            }
            s_tile_off[num_parts] = off;
        }
        __syncthreads();
        for (uint32_t p = tid; p < num_parts; p += kBlockThreads) {
            s_tile_off[p] += s_chunk_sum[p / chunk_len];
        }
        __syncthreads();

        const uint32_t tile_valid = s_tile_off[num_parts];
        if (tile_valid == 0u) continue;

#pragma unroll
        for (uint32_t t = 0u; t < kItemsPerThread; ++t) {
            if (rvalid[t] != 0u) {
                const uint32_t p = rpart[t];
                const uint32_t pos = s_tile_off[p] + rloc[t];
                s_buf_rows[pos] = rrow[t];
                s_buf_part[pos] = static_cast<uint16_t>(p);
            }
        }
        __syncthreads();

        for (uint32_t j = tid; j < tile_valid; j += kBlockThreads) {
            const uint32_t p = s_buf_part[j];
            const uint32_t dst = s_gbase[p] + (j - s_tile_off[p]);
            d_out_rows[dst] = s_buf_rows[j];
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// Pass 2: Unified Batched Multi-Partition L2-Resident Build + VarPass2 + Finalize
// ---------------------------------------------------------------------------

struct L2RadixOutDesc {
    uint64_t capacity_groups = 0ULL;
    uint32_t *d_rep_out = nullptr;
    uint8_t decode_inline_keys = 0u;
    uint8_t has_out_keys = 0u;
    uint8_t _pad[6]{};
    void *out_key_data[TENZZA_AGG_MAX_KEYS]{};
    uint64_t *out_key_valid[TENZZA_AGG_MAX_KEYS]{};
    void *out_agg_data[TENZZA_AGG_MAX_AGGS]{};
    uint64_t *out_agg_valid[TENZZA_AGG_MAX_AGGS]{};
    int32_t out_agg_dtype[TENZZA_AGG_MAX_AGGS]{};
    uint32_t *d_vbest_out[TENZZA_AGG_MAX_AGGS]{};
};

struct L2CompactArgs {
    GaggKeySet keys;
    GaggAggSet aggs;
    L2RadixOutDesc out;
    AggSoaSet batch_soa;
    InlineKeyPackPlan kp;
};

template <int kKeyMode, bool kFusedCount, bool kHasVarcharMm, bool kValXform>
__launch_bounds__(256, 2)
__global__ void L2RadixBatchBuildKernel(
    const L2CompactArgs *__restrict__ d_args,
    const uint64_t *d_part_k0_or_null, const uint64_t *d_part_k1_or_null,
    const uint32_t *d_part_k1_u32_or_null, const uint8_t *d_part_nm_or_null,
    const uint32_t *d_part_rows_or_null, const uint32_t *d_part_off, uint32_t part_start,
    uint64_t *d_batch_main, uint32_t *d_batch_rep_or_null, uint64_t *d_batch_k0_or_null,
    uint64_t *d_batch_k1_or_null, uint64_t part_ht_cap, uint64_t max_probe,
    uint32_t *d_batch_overflow) {
    const GaggKeySet &keys = d_args->keys;
    const GaggAggSet &aggs = d_args->aggs;
    const AggSoaSet &batch_soa = d_args->batch_soa;
    const InlineKeyPackPlan &kp = d_args->kp;
    (void)keys;
    (void)kp;
    (void)d_part_k1_or_null;
    (void)d_part_k1_u32_or_null;
    (void)d_part_nm_or_null;
    (void)d_batch_rep_or_null;
    (void)d_batch_k0_or_null;
    (void)d_batch_k1_or_null;

    const uint32_t b = blockIdx.y;
    const uint32_t p = part_start + b;
    const uint32_t p_begin = d_part_off[p];
    const uint32_t p_end = d_part_off[p + 1u];
    const uint64_t np = static_cast<uint64_t>(p_end - p_begin);
    if (np == 0ULL) return;

    const uint64_t slot_stride = (kKeyMode == 1) ? (part_ht_cap + 1ULL) : part_ht_cap;
    const uint64_t ht_base = static_cast<uint64_t>(b) * part_ht_cap;
    uint64_t *d_main = d_batch_main + ht_base;
    uint32_t *d_ht_rep =
        (kKeyMode == 1 && d_batch_rep_or_null != nullptr)
            ? (d_batch_rep_or_null + static_cast<uint64_t>(b) * slot_stride)
            : nullptr;
    uint64_t *d_ht_k0 = (kKeyMode == 2) ? (d_batch_k0_or_null + ht_base) : nullptr;
    uint64_t *d_ht_k1 = (kKeyMode == 2) ? (d_batch_k1_or_null + ht_base) : nullptr;
    const uint32_t soa_base = static_cast<uint32_t>(static_cast<uint64_t>(b) * slot_stride);

    __shared__ uint32_t s_c_slot[kFusedCount ? kFusedCountCombSlots : kFusedMultiCombSlots];
    __shared__ uint64_t s_c_cnt[kFusedCount ? kFusedCountCombSlots : 1u];
    __shared__ SmemWord64 s_m_pool[kFusedCount ? 1u : kAggCombPoolWords];
    __shared__ uint16_t s_agg_off[kFusedCount ? 1u : TENZZA_AGG_MAX_AGGS];
    __shared__ RegCoalPlan s_rp;

    bool comb_on = false;
    if constexpr (kFusedCount) {
        FusedCountCombInit(s_c_slot, s_c_cnt);
    } else {
        if (threadIdx.x == 0u) s_rp = MakeRegCoalPlan(aggs, 1u);
        comb_on = (FusedMultiCombSetup(aggs, s_c_slot, s_m_pool, s_agg_off) != 0u);
    }
    const RegCoalPlan rp = kFusedCount ? RegCoalPlan{} : s_rp;
    VNativePrefCursor vn_pref_cur{};
    (void)vn_pref_cur;

    uint64_t row_begin = 0ULL;
    uint64_t row_end = 0ULL;
    ComputeBlockRowChunk(np, row_begin, row_end);

    const uint64_t cap_mask = part_ht_cap - 1ULL;
    const uint32_t sentinel_slot = static_cast<uint32_t>(part_ht_cap);
    bool has_prev = false;
    uint64_t prev_k0 = 0ULL;
    uint64_t prev_k1 = 0ULL;
    uint8_t prev_nm = 0u;
    uint32_t prev_row = kEmptyRowId;
    uint32_t prev_wslot = kEmptyRowId;
    uint64_t prev_cstar_run = 0ULL;
    RegCoalSlot s0{};
    uint32_t vlen_seg_hint = 0xFFFFFFFFu;
    uint32_t iter = 0u;
    bool aborted = false;

    for (uint64_t li = row_begin + threadIdx.x; li < row_end; li += kBlockThreads, ++iter) {
        if ((iter & 15u) == 0u &&
            *reinterpret_cast<const volatile uint32_t *>(d_batch_overflow) != 0u) {
            aborted = true;
            break;
        }
        const uint64_t gi = static_cast<uint64_t>(p_begin) + li;
        const uint32_t r = d_part_rows_or_null ? StreamLoadU32(&d_part_rows_or_null[gi]) : 0u;
        uint64_t k0 = 0ULL;
        uint64_t k1 = 0ULL;
        const uint8_t nm = (kKeyMode == 2 && d_part_nm_or_null != nullptr)
                               ? d_part_nm_or_null[gi]
                               : 0u;
        if (d_part_k0_or_null != nullptr) {
            k0 = StreamLoadU64(&d_part_k0_or_null[gi]);
            if constexpr (kKeyMode == 2) {
                k1 = d_part_k1_u32_or_null
                         ? static_cast<uint64_t>(StreamLoadU32(&d_part_k1_u32_or_null[gi]))
                         : (d_part_k1_or_null ? StreamLoadU64(&d_part_k1_or_null[gi]) : 0ULL);
            }
        } else {
            if constexpr (kKeyMode == 1) {
                k0 = LoadInlineFixed64KeyWithPlan(keys, kp, r);
            } else if constexpr (kKeyMode == 2) {
                LoadInlineFixed128KeyWithPlan(keys, kp, r, k0, k1);
            }
        }

        bool same_as_prev = false;
        if (has_prev) {
            if constexpr (kKeyMode == 1) {
                same_as_prev = (k0 == prev_k0);
            } else if constexpr (kKeyMode == 2) {
                same_as_prev = (k0 == prev_k0 && k1 == prev_k1 && nm == prev_nm);
            } else {
                same_as_prev = (k0 == prev_k0 && (r == prev_row || KeyTuplesEqual(keys, prev_row, r)));
            }
        }

        uint32_t wslot = kEmptyRowId;
        if (same_as_prev) {
            if constexpr (kFusedCount) {
                ++prev_cstar_run;
                continue;
            }
            wslot = prev_wslot;
        } else {
            if (has_prev) {
                if constexpr (kFusedCount) {
                    if (prev_cstar_run != 0ULL) {
                        FusedCountCombAdd(s_c_slot, s_c_cnt, batch_soa.ptrs[0].u64_a, prev_wslot,
                                          prev_cstar_run);
                        prev_cstar_run = 0ULL;
                    }
                } else {
                    FusedMultiCombFlushRegSingle(aggs, batch_soa, rp, s_c_slot, s_m_pool, s_agg_off,
                                                 comb_on, prev_wslot, prev_cstar_run, s0);
                }
            }
            uint32_t matched = kEmptyRowId;
            if constexpr (kKeyMode == 1) {
                if (k0 == kEmptyInlineKey) {
                    if (d_ht_rep != nullptr &&
                        *reinterpret_cast<const volatile uint32_t *>(&d_ht_rep[sentinel_slot]) ==
                            kEmptyRowId) {
                        (void)atomicCAS(&d_ht_rep[sentinel_slot], kEmptyRowId, r);
                    }
                    matched = sentinel_slot;
                } else {
                    uint64_t sl = SplitMix64(k0) & cap_mask;
                    for (uint64_t step = 0ULL; step < max_probe; ++step) {
                        const uint64_t cur = d_main[sl];
                        if (cur == k0) {
                            matched = static_cast<uint32_t>(sl);
                            break;
                        }
                        if (cur == kEmptyInlineKey) {
                            const uint64_t prev = AtomicCasU64(&d_main[sl], kEmptyInlineKey, k0);
                            if (prev == kEmptyInlineKey) {
                                if (d_ht_rep != nullptr) d_ht_rep[sl] = r;
                                matched = static_cast<uint32_t>(sl);
                                break;
                            }
                            if (prev == k0) {
                                matched = static_cast<uint32_t>(sl);
                                break;
                            }
                        }
                        sl = (sl + 1ULL) & cap_mask;
                    }
                }
            } else if constexpr (kKeyMode == 2) {
                uint64_t h64 = CombineHash64(0x243F6A8885A308D3ULL, SplitMix64(k0));
                h64 = CombineHash64(h64, SplitMix64(k1));
                if (d_part_nm_or_null != nullptr) {
                    h64 = CombineHash64(h64, static_cast<uint64_t>(nm) + 1ULL);
                }
                if (h64 == 0ULL) h64 = 1ULL;
                const uint32_t tag31 =
                    (d_part_nm_or_null != nullptr)
                        ? ((static_cast<uint32_t>(nm & 3u) << 29u) |
                           (static_cast<uint32_t>(h64 >> 35u) & 0x1FFFFFFEu))
                        : static_cast<uint32_t>(h64 >> 33u);
                const uint32_t pending_ref =
                    (d_part_k0_or_null != nullptr) ? static_cast<uint32_t>(gi) : r;
                const uint64_t desired_pending =
                    (static_cast<uint64_t>(tag31) << 33u) | static_cast<uint64_t>(pending_ref);
                const uint64_t desired_ready =
                    (static_cast<uint64_t>(tag31) << 33u) | (1ULL << 32u) | static_cast<uint64_t>(r);
                uint64_t sl = h64 & cap_mask;
                for (uint64_t step = 0ULL; step < max_probe; ++step) {
                    uint64_t cur = AtomicLoadAcquireU64(&d_main[sl]);
                    if (cur == kEmptyEntryU64) {
                        const uint64_t prev =
                            AtomicCasU64(&d_main[sl], kEmptyEntryU64, desired_pending);
                        if (prev == kEmptyEntryU64) {
                            d_ht_k0[sl] = k0;
                            d_ht_k1[sl] = k1;
                            AtomicStoreReleaseU64(&d_main[sl], desired_ready);
                            matched = static_cast<uint32_t>(sl);
                            break;
                        }
                        cur = (((prev >> 32u) & 1ULL) != 0ULL) ? AtomicLoadAcquireU64(&d_main[sl])
                                                               : prev;
                    }
                    if (static_cast<uint32_t>(cur >> 33u) == tag31) {
                        if (((cur >> 32u) & 1ULL) != 0ULL) {
                            if (*reinterpret_cast<const volatile uint64_t *>(&d_ht_k0[sl]) == k0 &&
                                *reinterpret_cast<const volatile uint64_t *>(&d_ht_k1[sl]) == k1) {
                                matched = static_cast<uint32_t>(sl);
                                break;
                            }
                        } else {
                            const uint32_t cref = static_cast<uint32_t>(cur & 0xFFFFFFFFULL);
                            uint64_t ck0 = 0ULL;
                            uint64_t ck1 = 0ULL;
                            if (d_part_k0_or_null != nullptr) {
                                ck0 = d_part_k0_or_null[cref];
                                ck1 = d_part_k1_u32_or_null
                                          ? static_cast<uint64_t>(d_part_k1_u32_or_null[cref])
                                          : (d_part_k1_or_null ? d_part_k1_or_null[cref] : 0ULL);
                            } else {
                                LoadInlineFixed128KeyWithPlan(keys, kp, cref, ck0, ck1);
                            }
                            if (ck0 == k0 && ck1 == k1) {
                                matched = static_cast<uint32_t>(sl);
                                break;
                            }
                        }
                    }
                    sl = (sl + 1ULL) & cap_mask;
                }
            } else {
                const uint32_t tag = static_cast<uint32_t>(k0 >> 32u);
                const uint64_t desired =
                    (static_cast<uint64_t>(tag) << 32u) | static_cast<uint64_t>(r);
                uint64_t sl = k0 & cap_mask;
                for (uint64_t step = 0ULL; step < max_probe; ++step) {
                    uint64_t cur = AtomicLoadAcquireU64(&d_main[sl]);
                    if (cur == kEmptyEntryU64) {
                        const uint64_t prev = AtomicCasU64(&d_main[sl], kEmptyEntryU64, desired);
                        if (prev == kEmptyEntryU64) {
                            matched = static_cast<uint32_t>(sl);
                            break;
                        }
                        cur = prev;
                    }
                    if (static_cast<uint32_t>(cur >> 32u) == tag) {
                        const uint32_t crow = static_cast<uint32_t>(cur & 0xFFFFFFFFULL);
                        if (crow == r || KeyTuplesEqual(keys, crow, r)) {
                            matched = static_cast<uint32_t>(sl);
                            break;
                        }
                    }
                    sl = (sl + 1ULL) & cap_mask;
                }
            }
            if (matched == kEmptyRowId) {
                atomicOr(d_batch_overflow, 1u);
                aborted = true;
                break;
            }
            wslot = soa_base + matched;
            has_prev = true;
            prev_k0 = k0;
            prev_k1 = k1;
            prev_nm = nm;
            prev_row = r;
            prev_wslot = wslot;
            if constexpr (kFusedCount) {
                prev_cstar_run = 1ULL;
                continue;
            }
        }
        if constexpr (!kFusedCount) {
            if constexpr (kHasVarcharMm) {
                if (rp.has_varchar_mm != 0u) {
                    AccumulateVarcharMmWithCursor(aggs, batch_soa, rp.first_vn_mm_agg, wslot, r,
                                                  vn_pref_cur);
                }
            }
            if (rp.cstar_mask != 0u) ++prev_cstar_run;
            if (rp.num_coal >= 1u) {
                RegCoalAccumSlot<kValXform ? 1 : 0>(aggs.aggs[rp.coal_idx[0]], s0, r,
                                                    &vlen_seg_hint);
            }
            if (rp.direct_mask != 0u) {
                FusedMultiCombAccumDirectMask<kValXform ? 1 : 0>(
                    aggs, batch_soa, rp.direct_mask, s_c_slot, s_m_pool, s_agg_off, comb_on, wslot,
                    r, &vlen_seg_hint);
            }
        }
    }

    if constexpr (kFusedCount) {
        if (!aborted && prev_cstar_run != 0ULL) {
            FusedCountCombAdd(s_c_slot, s_c_cnt, batch_soa.ptrs[0].u64_a, prev_wslot,
                              prev_cstar_run);
        }
        FusedCountCombFlush(s_c_slot, s_c_cnt, batch_soa.ptrs[0].u64_a, d_batch_overflow);
    } else {
        if (!aborted && has_prev) {
            FusedMultiCombFlushRegSingle(aggs, batch_soa, rp, s_c_slot, s_m_pool, s_agg_off,
                                         comb_on, prev_wslot, prev_cstar_run, s0);
        }
        FusedMultiCombFlushToSoa(aggs, batch_soa, s_c_slot, s_m_pool, s_agg_off, comb_on,
                                 d_batch_overflow);
    }
}

template <int kKeyMode>
__global__ void L2RadixBatchVarPass2Kernel(
    const L2CompactArgs *__restrict__ d_args,
    const uint64_t *d_part_k0_or_null, const uint64_t *d_part_k1,
    const uint32_t *d_part_k1_u32, const uint8_t *d_part_nm, const uint32_t *d_part_rows,
    const uint32_t *d_part_off, uint32_t part_start, const uint64_t *d_batch_ht_main,
    const uint64_t *d_batch_k0, const uint64_t *d_batch_k1, uint64_t part_ht_cap,
    const uint32_t *d_batch_overflow) {
    const GaggKeySet &keys = d_args->keys;
    const GaggAggSet &aggs = d_args->aggs;
    const AggSoaSet &batch_soa = d_args->batch_soa;
    const InlineKeyPackPlan &kp = d_args->kp;
    (void)keys;
    (void)kp;
    (void)d_part_k1;
    (void)d_part_k1_u32;
    (void)d_part_nm;
    (void)d_batch_k0;
    (void)d_batch_k1;
    if (*reinterpret_cast<const volatile uint32_t *>(d_batch_overflow) != 0u) return;
    const uint32_t b = blockIdx.y;
    const uint32_t p = part_start + b;
    const uint32_t p_begin = d_part_off[p];
    const uint32_t p_end = d_part_off[p + 1u];
    const uint64_t np = static_cast<uint64_t>(p_end - p_begin);
    if (np == 0ULL) return;

    const uint64_t slot_stride = (kKeyMode == 1) ? (part_ht_cap + 1ULL) : part_ht_cap;
    const uint64_t ht_base = static_cast<uint64_t>(b) * part_ht_cap;
    const uint32_t soa_base = static_cast<uint32_t>(static_cast<uint64_t>(b) * slot_stride);
    const uint64_t *d_main = d_batch_ht_main + ht_base;
    const uint64_t *d_k0 = (kKeyMode == 2) ? (d_batch_k0 + ht_base) : nullptr;
    const uint64_t *d_k1 = (kKeyMode == 2) ? (d_batch_k1 + ht_base) : nullptr;
    const uint64_t cap_mask = part_ht_cap - 1ULL;
    const uint32_t sentinel_slot = static_cast<uint32_t>(part_ht_cap);

    uint64_t row_begin = 0ULL;
    uint64_t row_end = 0ULL;
    ComputeBlockRowChunk(np, row_begin, row_end);

    bool has_prev = false;
    uint64_t prev_k0 = 0ULL;
    uint64_t prev_k1 = 0ULL;
    uint8_t prev_nm = 0u;
    uint32_t prev_row = kEmptyRowId;
    uint32_t prev_wslot = kEmptyRowId;

    for (uint64_t li = row_begin + threadIdx.x; li < row_end; li += kBlockThreads) {
        const uint64_t gi = static_cast<uint64_t>(p_begin) + li;
        const uint32_t r = StreamLoadU32(&d_part_rows[gi]);
        uint64_t k0 = 0ULL;
        uint64_t k1 = 0ULL;
        const uint8_t nm = (kKeyMode == 2 && d_part_nm != nullptr) ? d_part_nm[gi] : 0u;
        if (d_part_k0_or_null != nullptr) {
            k0 = StreamLoadU64(&d_part_k0_or_null[gi]);
            if constexpr (kKeyMode == 2) {
                k1 = d_part_k1_u32
                         ? static_cast<uint64_t>(StreamLoadU32(&d_part_k1_u32[gi]))
                         : (d_part_k1 ? StreamLoadU64(&d_part_k1[gi]) : 0ULL);
            }
        } else {
            if constexpr (kKeyMode == 1) k0 = LoadInlineFixed64KeyWithPlan(keys, kp, r);
            else if constexpr (kKeyMode == 2) LoadInlineFixed128KeyWithPlan(keys, kp, r, k0, k1);
        }
        bool same_prev = false;
        if (has_prev) {
            if constexpr (kKeyMode == 1) same_prev = (k0 == prev_k0);
            else if constexpr (kKeyMode == 2) same_prev = (k0 == prev_k0 && k1 == prev_k1 && nm == prev_nm);
            else same_prev = (k0 == prev_k0 && (r == prev_row || KeyTuplesEqual(keys, prev_row, r)));
        }
        uint32_t wslot = kEmptyRowId;
        if (same_prev) {
            wslot = prev_wslot;
        } else {
            uint32_t matched = kEmptyRowId;
            if constexpr (kKeyMode == 1) {
                if (k0 == kEmptyInlineKey) {
                    matched = sentinel_slot;
                } else {
                    uint64_t sl = SplitMix64(k0) & cap_mask;
                    for (uint64_t step = 0ULL; step < part_ht_cap; ++step) {
                        const uint64_t cur = ReadOnlyLoadU64(&d_main[sl]);
                        if (cur == k0) {
                            matched = static_cast<uint32_t>(sl);
                            break;
                        }
                        if (cur == kEmptyInlineKey) break;
                        sl = (sl + 1ULL) & cap_mask;
                    }
                }
            } else if constexpr (kKeyMode == 2) {
                uint64_t h64 = CombineHash64(0x243F6A8885A308D3ULL, SplitMix64(k0));
                h64 = CombineHash64(h64, SplitMix64(k1));
                if (d_part_nm != nullptr) {
                    h64 = CombineHash64(h64, static_cast<uint64_t>(nm) + 1ULL);
                }
                if (h64 == 0ULL) h64 = 1ULL;
                const uint32_t tag31 =
                    (d_part_nm != nullptr)
                        ? ((static_cast<uint32_t>(nm & 3u) << 29u) |
                           (static_cast<uint32_t>(h64 >> 35u) & 0x1FFFFFFEu))
                        : static_cast<uint32_t>(h64 >> 33u);
                uint64_t sl = h64 & cap_mask;
                for (uint64_t step = 0ULL; step < part_ht_cap; ++step) {
                    const uint64_t ent = ReadOnlyLoadU64(&d_main[sl]);
                    if (ent == kEmptyEntryU64) break;
                    if (static_cast<uint32_t>(ent >> 33u) == tag31 &&
                        ReadOnlyLoadU64(&d_k0[sl]) == k0 && ReadOnlyLoadU64(&d_k1[sl]) == k1) {
                        matched = static_cast<uint32_t>(sl);
                        break;
                    }
                    sl = (sl + 1ULL) & cap_mask;
                }
            } else {
                const uint32_t tag = static_cast<uint32_t>(k0 >> 32u);
                uint64_t sl = k0 & cap_mask;
                for (uint64_t step = 0ULL; step < part_ht_cap; ++step) {
                    const uint64_t ent = ReadOnlyLoadU64(&d_main[sl]);
                    if (ent == kEmptyEntryU64) break;
                    if (static_cast<uint32_t>(ent >> 32u) == tag) {
                        const uint32_t crow = static_cast<uint32_t>(ent & 0xFFFFFFFFULL);
                        if (crow == r || KeyTuplesEqual(keys, crow, r)) {
                            matched = static_cast<uint32_t>(sl);
                            break;
                        }
                    }
                    sl = (sl + 1ULL) & cap_mask;
                }
            }
            if (matched == kEmptyRowId) continue;
            wslot = soa_base + matched;
            has_prev = true;
            prev_k0 = k0;
            prev_k1 = k1;
            prev_nm = nm;
            prev_row = r;
            prev_wslot = wslot;
        }
        AccumVarPass2DirectRow(aggs, batch_soa, wslot, r);
    }
}

// Direct L2-batch compaction + inline fixed-key decoding + aggregate finalization (1 pass).
// Meta layout in d_meta:
//   [0] = batch_overflow, [1] = global_group_cursor, [2] = agg_overflow,
//   [3 .. 3 + K - 1] = key_any_null[k], [3 + K .. 3 + K + A - 1] = agg_any_null[a].
template <int kKeyMode>
__global__ void L2RadixBatchCompactFinalizeKernel(
    const L2CompactArgs *__restrict__ d_args,
    const uint64_t *__restrict__ d_batch_ht_main, const uint32_t *__restrict__ d_batch_rep_or_null,
    const uint64_t *__restrict__ d_batch_k0, const uint64_t *__restrict__ d_batch_k1,
    uint64_t part_ht_cap, uint32_t *__restrict__ d_meta) {
    (void)d_batch_rep_or_null;
    (void)d_batch_k0;
    (void)d_batch_k1;
    if (*reinterpret_cast<const volatile uint32_t *>(&d_meta[0]) != 0u) return;

    const GaggKeySet &keys = d_args->keys;
    const GaggAggSet &aggs = d_args->aggs;
    const L2RadixOutDesc &out = d_args->out;
    const AggSoaSet &batch_soa = d_args->batch_soa;
    const InlineKeyPackPlan &kp = d_args->kp;
    (void)kp;

    __shared__ uint32_t s_scan[kBlockThreads];
    __shared__ uint32_t s_chunk[17];
    __shared__ uint32_t s_base;
    __shared__ uint64_t s_vmask[5];

    const uint32_t tid = threadIdx.x;
    const uint32_t b = blockIdx.y;
    const uint64_t slot_stride = (kKeyMode == 1) ? (part_ht_cap + 1ULL) : part_ht_cap;
    const uint64_t ht_base = static_cast<uint64_t>(b) * part_ht_cap;
    const uint32_t soa_base = static_cast<uint32_t>(static_cast<uint64_t>(b) * slot_stride);

    const uint64_t *d_main = d_batch_ht_main + ht_base;
    const uint32_t *d_rep =
        (kKeyMode == 1 && d_batch_rep_or_null != nullptr)
            ? (d_batch_rep_or_null + static_cast<uint64_t>(b) * slot_stride)
            : nullptr;
    const uint64_t *d_k0 = (kKeyMode == 2) ? (d_batch_k0 + ht_base) : nullptr;
    const uint64_t *d_k1 = (kKeyMode == 2) ? (d_batch_k1 + ht_base) : nullptr;

    uint32_t *d_cursor = &d_meta[1];
    uint32_t *d_agg_ovf = &d_meta[2];
    uint32_t *d_key_null = &d_meta[3];
    uint32_t *d_agg_null = &d_meta[3u + keys.num_keys];

    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t base = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; base < part_ht_cap;
         base += block_stride) {
        const uint64_t sl = base + tid;
        uint64_t ent = kEmptyEntryU64;
        bool active = false;
        if (sl < part_ht_cap) {
            ent = d_main[sl];
            active = (kKeyMode == 1) ? (ent != kEmptyInlineKey) : (ent != kEmptyEntryU64);
        }
        uint32_t block_total = 0u;
        const uint32_t g =
            BlockCompactAlloc256(active ? 1u : 0u, d_cursor, s_scan, s_chunk, s_base, block_total);
        if (block_total == 0u) continue;

        const bool in_cap = active && (static_cast<uint64_t>(g) < out.capacity_groups);
        const uint32_t wslot = soa_base + static_cast<uint32_t>(sl);
        uint64_t key0 = 0ULL;
        uint64_t key1 = 0ULL;
        if (in_cap) {
            if (out.d_rep_out != nullptr) {
                if constexpr (kKeyMode == 1) out.d_rep_out[g] = d_rep ? d_rep[sl] : 0u;
                else out.d_rep_out[g] = static_cast<uint32_t>(ent & 0xFFFFFFFFULL);
            }
            if constexpr (kKeyMode == 1) {
                key0 = ent;
            } else if constexpr (kKeyMode == 2) {
                key0 = d_k0[sl];
                key1 = d_k1[sl];
            }
        }

        if (out.has_out_keys != 0u && out.decode_inline_keys != 0u) {
            for (uint32_t k = 0u; k < keys.num_keys; ++k) {
                if (keys.cols[k].dtype == TENZZA_DTYPE_VARCHAR || out.out_key_data[k] == nullptr) {
                    continue;
                }
                uint8_t vf = 0u;
                if (in_cap) {
                    if (out.decode_inline_keys == 1u) {
                        vf = DecodeInlineKeyColValue(keys.cols[k], kp, k, key0, key1,
                                                     out.out_key_data[k], g);
                    } else {
                        const uint32_t nm = (out.decode_inline_keys == 3u)
                                                ? static_cast<uint32_t>((ent >> 62u) & 3ULL)
                                                : 0u;
                        if ((nm & (1u << k)) != 0u) {
                            WriteZeroFixedKeyValue(keys.cols[k].dtype, out.out_key_data[k], g);
                            vf = 0u;
                        } else {
                            DecodeTotalOrderKey64(out.out_key_data[k], keys.cols[k].dtype, g,
                                                  (k == 0u) ? key0 : key1);
                            vf = 1u;
                        }
                    }
                }
                BlockOrValidBits(vf, active, g, s_base, block_total, out.capacity_groups,
                                 out.out_key_valid[k], &d_key_null[k], s_vmask);
            }
        }

        for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
            const GaggAggDesc &ad = aggs.aggs[a];
            if (IsVarcharMinMaxAgg(ad)) {
                if (in_cap && out.d_vbest_out[a] != nullptr) {
                    out.d_vbest_out[a][g] = batch_soa.ptrs[a].row_id[wslot];
                }
                continue;
            }
            uint8_t vf = 0u;
            if (in_cap) {
                vf = FinalizeSingleAggToDst(ad, batch_soa.ptrs[a], wslot, g, 0u,
                                            out.out_agg_data[a], out.out_agg_dtype[a], d_agg_ovf);
            }
            BlockOrValidBits(vf, active, g, s_base, block_total, out.capacity_groups,
                             out.out_agg_valid[a], &d_agg_null[a], s_vmask);
        }
    }

    if constexpr (kKeyMode == 1) {
        if (blockIdx.x == 0u && tid == 0u) {
            const uint32_t wslot = soa_base + static_cast<uint32_t>(part_ht_cap);
            const uint32_t srep = d_rep ? d_rep[part_ht_cap] : 0u;
            const bool has_sent = d_rep ? (srep != kEmptyRowId)
                                        : (batch_soa.ptrs[0].u64_a[wslot] != 0ULL);
            if (has_sent) {
                const uint32_t g = atomicAdd(d_cursor, 1u);
                if (static_cast<uint64_t>(g) < out.capacity_groups) {
                    if (out.d_rep_out != nullptr) out.d_rep_out[g] = srep;
                    if (out.has_out_keys != 0u && out.decode_inline_keys != 0u) {
                        for (uint32_t k = 0u; k < keys.num_keys; ++k) {
                            if (keys.cols[k].dtype == TENZZA_DTYPE_VARCHAR || !out.out_key_data[k]) {
                                continue;
                            }
                            uint8_t vf = 1u;
                            if (out.decode_inline_keys == 1u) {
                                vf = DecodeInlineKeyColValue(keys.cols[k], kp, k, kEmptyInlineKey,
                                                             0ULL, out.out_key_data[k], g);
                            } else {
                                DecodeTotalOrderKey64(out.out_key_data[k], keys.cols[k].dtype, g,
                                                      kEmptyInlineKey);
                            }
                            if (vf != 0u) {
                                if (out.out_key_valid[k]) {
                                    AtomicOrU64(&out.out_key_valid[k][g >> 6u], 1ULL << (g & 63u));
                                }
                            } else {
                                atomicOr(&d_key_null[k], 1u);
                            }
                        }
                    }
                    for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
                        const GaggAggDesc &ad = aggs.aggs[a];
                        if (IsVarcharMinMaxAgg(ad)) {
                            if (out.d_vbest_out[a]) out.d_vbest_out[a][g] = batch_soa.ptrs[a].row_id[wslot];
                            continue;
                        }
                        const uint8_t vf = FinalizeSingleAggToDst(
                            ad, batch_soa.ptrs[a], wslot, g, 0u, out.out_agg_data[a],
                            out.out_agg_dtype[a], d_agg_ovf);
                        if (vf != 0u) {
                            if (out.out_agg_valid[a]) {
                                AtomicOrU64(&out.out_agg_valid[a][g >> 6u], 1ULL << (g & 63u));
                            }
                        } else {
                            atomicOr(&d_agg_null[a], 1u);
                        }
                    }
                }
            }
        }
    }
}

template <int kKeyMode>
inline void LaunchL2RadixBatchBuild(dim3 bgrid, hipStream_t stream,
                                    const L2CompactArgs *d_args,
                                    bool use_fused_cstar, bool has_vmm, bool has_vx,
                                    const uint64_t *d_pk0, const uint64_t *d_pk1,
                                    const uint32_t *d_pk1_u32, const uint8_t *d_pnm,
                                    const uint32_t *d_prows, const uint32_t *d_poff,
                                    uint32_t p_start, uint64_t *d_main, uint32_t *d_rep,
                                    uint64_t *d_k0, uint64_t *d_k1, uint64_t part_ht_cap,
                                    uint64_t max_probe, uint32_t *d_ovf) {
    auto run = [&](auto fc_tag, auto vmm_tag, auto vx_tag) {
        L2RadixBatchBuildKernel<kKeyMode, decltype(fc_tag)::value, decltype(vmm_tag)::value,
                                decltype(vx_tag)::value><<<bgrid, kBlockThreads, 0, stream>>>(
            d_args, d_pk0, d_pk1, d_pk1_u32, d_pnm, d_prows, d_poff, p_start, d_main, d_rep,
            d_k0, d_k1, part_ht_cap, max_probe, d_ovf);
    };
    if (use_fused_cstar) {
        run(std::true_type{}, std::false_type{}, std::false_type{});
    } else if constexpr (kKeyMode != 2) {
        if (has_vmm && has_vx) run(std::false_type{}, std::true_type{}, std::true_type{});
        else if (has_vmm) run(std::false_type{}, std::true_type{}, std::false_type{});
        else if (has_vx) run(std::false_type{}, std::false_type{}, std::true_type{});
        else run(std::false_type{}, std::false_type{}, std::false_type{});
    } else {
        (void)has_vmm;
        if (has_vx) run(std::false_type{}, std::false_type{}, std::true_type{});
        else run(std::false_type{}, std::false_type{}, std::false_type{});
    }
}

template <typename Fn>
inline void DispatchL2KeyMode(int key_mode, Fn &&fn) {
    if (key_mode == 1) fn(std::integral_constant<int, 1>{});
    else if (key_mode == 2) fn(std::integral_constant<int, 2>{});
    else fn(std::integral_constant<int, 0>{});
}

// ---------------------------------------------------------------------------
// Host Orchestrator: Hardware-Adaptive L2-Resident Batched Radix GroupBy
// ---------------------------------------------------------------------------

inline uint64_t SampleEstimateGroupNdvInternal(hipStream_t stream, uint8_t *h_meta,
                                               const GaggResolvedContext &ctx,
                                               const uint64_t *eff_gfilter,
                                               const uint32_t *d_act_rows, uint64_t n,
                                               bool use_inline_key_expr,
                                               ScratchBudgetTracker &tracker) {
    if (n < 65536ULL) return n;
    const size_t ht_bytes = static_cast<size_t>(kL2RadixSampleCap) * sizeof(uint64_t);
    const size_t cnt_bytes = static_cast<size_t>(kL2RadixSampleCap) * sizeof(uint32_t);
    DeviceBuf d_buf;
    if (!d_buf.Alloc(AlignUp(ht_bytes) + AlignUp(cnt_bytes) + AlignUp(3u * sizeof(uint32_t)),
                     &tracker) ||
        HipFail(hipMemsetAsync(d_buf.ptr, 0, d_buf.bytes, stream))) {
        return 0ULL;
    }
    BumpAlloc ba(d_buf.As<uint8_t>(), d_buf.bytes);
    auto *d_ht = ba.Alloc<uint64_t>(kL2RadixSampleCap);
    auto *d_cnt = ba.Alloc<uint32_t>(kL2RadixSampleCap);
    auto *d_stats = ba.Alloc<uint32_t>(3u);
    uint64_t step = n / static_cast<uint64_t>(kL2RadixSampleRows);
    if (step > 1ULL && (step & 1ULL) == 0ULL) --step;
    const uint32_t sblocks = kL2RadixSampleRows / kBlockThreads;
    if (use_inline_key_expr) {
        L2RadixSampleNdvInlineExprKernel<<<sblocks, kBlockThreads, 0, stream>>>(
            ctx.keys, ctx.d_inline_exprs, ctx.inline_exprs.inline_key_mask, eff_gfilter,
            d_act_rows, n, step, d_ht, d_cnt, d_stats);
    } else {
        const InlineKeyPackPlan kp = BuildInlineKeyPackPlan(ctx.keys);
        DispatchL2KeyMode(kp.mode, [&](auto tag) {
            L2RadixSampleNdvKernel<decltype(tag)::value><<<sblocks, kBlockThreads, 0, stream>>>(
                ctx.keys, kp, eff_gfilter, d_act_rows, n, step, d_ht, d_cnt, d_stats);
        });
    }
    uint32_t h_st[3] = {0u, 0u, 0u};
    if (HipFail(hipGetLastError()) ||
        HipFail(hipMemcpyAsync(h_meta, d_stats, sizeof(h_st), hipMemcpyDeviceToHost, stream)) ||
        !L2SyncStream(stream)) {
        return 0ULL;
    }
    std::memcpy(h_st, h_meta, sizeof(h_st));
    return ComputeSampleNdvFromStats(n, h_st[0], h_st[1], h_st[2]);
}

inline uint64_t SampleEstimateGroupNdv(hipStream_t stream, uint8_t *h_meta,
                                       const GaggResolvedContext &ctx,
                                       ScratchBudgetTracker &tracker) {
    return SampleEstimateGroupNdvInternal(
        stream, h_meta, ctx, ctx.aggs.global_filter, ctx.d_active_rows, ctx.active_row_count,
        CanUseL2InlineKeyExpr(ctx), tracker);
}

inline int32_t TryRunL2RadixGroupBy(const GaggResolvedContext &ctx, const TenzzaAggPlanDesc *plan,
                                    TenzzaAggResultDesc *result, int32_t device_id,
                                    ScratchBudgetTracker &tracker, uint64_t est_ndv_hint,
                                    bool &handled_out) {
    handled_out = false;
    if (ctx.active_row_count == 0ULL) return TENZZA_AGG_OK;
    if (ctx.has_inline_agg_expr || ctx.has_any_distinct) return TENZZA_AGG_OK;
    const bool use_inline_key_expr = CanUseL2InlineKeyExpr(ctx);
    if (ctx.has_inline_key_expr && !use_inline_key_expr) return TENZZA_AGG_OK;

    const int32_t out_variant = (plan->variant_hint == TENZZA_AGG_VARIANT_L2_RADIX)
                                    ? TENZZA_AGG_VARIANT_L2_RADIX
                                    : TENZZA_AGG_VARIANT_A5_RADIX_PARTITIONED;

    const InlineKeyPackPlan kp =
        use_inline_key_expr ? InlineKeyPackPlan{} : BuildInlineKeyPackPlan(ctx.keys);
    const bool use_fused_cstar = IsPureFusedCountStar(ctx.aggs);
    bool fused_ma_has_vmm = false;
    const bool use_fused_multi_agg =
        !use_fused_cstar && CanUseFusedInlineMultiAgg(ctx.aggs, fused_ma_has_vmm);

    int key_mode = 0;
    bool use_short_str128 = false;
    if (use_inline_key_expr) {
        if (!use_fused_cstar && (!use_fused_multi_agg || fused_ma_has_vmm)) return TENZZA_AGG_OK;
        key_mode = (ctx.keys.num_keys == 1u) ? 1 : 2;
    } else if (kp.mode == 1u && (use_fused_cstar || use_fused_multi_agg)) {
        key_mode = 1;
    } else if (kp.mode == 2u && (use_fused_cstar || (use_fused_multi_agg && !fused_ma_has_vmm))) {
        key_mode = 2;
    } else if (kp.mode == 0u && ctx.keys.num_keys == 1u &&
               ctx.keys.cols[0].dtype == TENZZA_DTYPE_VARCHAR &&
               (use_fused_cstar || (use_fused_multi_agg && !fused_ma_has_vmm))) {
        // Pack <=15-byte VARCHAR group keys as order-preserving ShortStrKey128 (hi, lo)
        // so Pass-2 L2 hash probes avoid random HBM variable-length memcmp.
        key_mode = 2;
        use_short_str128 = true;
    } else if (use_fused_cstar || use_fused_multi_agg) {
        key_mode = 0;
    } else {
        return TENZZA_AGG_OK;
    }

    const auto &prof = tenzza::runtime::GetDeviceContext(device_id).Profile();
    const uint64_t l2_bytes = prof.l2_cache_bytes;
    const uint64_t l2_target = prof.L2PartitionTargetBytes();

    size_t free_b = 0u;
    size_t total_b = 0u;
    uint64_t eff_free = 0ULL;
    uint64_t scratch_cap = (prof.total_vram_bytes > 0ULL) ? (prof.total_vram_bytes / 2ULL)
                                                          : (2ULL << 30);
    if (!HipFail(hipMemGetInfo(&free_b, &total_b))) {
        eff_free = static_cast<uint64_t>(free_b) + tenzza_pool_idle_bytes(device_id);
        if (eff_free > 0ULL) {
            scratch_cap = prof.ScratchSoftCapBytes(eff_free);
        }
    }
    if (tracker.budget_bytes > 0ULL) {
        const uint64_t rem = (tracker.budget_bytes > tracker.current_bytes)
                                 ? (tracker.budget_bytes - tracker.current_bytes)
                                 : 0ULL;
        scratch_cap = std::min<uint64_t>(scratch_cap, rem);
    }

    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(tenzza::runtime::arena_pool::ExecLane::FAST, 4096u, device_id);
    if (!sc || !sc.Ensure(4096u, 8192u, device_id)) return TENZZA_AGG_ERR_DEVICE_ALLOC;
    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream, ctx.caller_stream)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    uint8_t *h_meta = sc.h_meta();

    DeviceBuf d_inline_filtered;
    uint64_t n = ctx.active_row_count;
    const uint32_t *d_act_rows = ctx.d_active_rows;
    const uint64_t *eff_gfilter = ctx.aggs.global_filter;
    if (ctx.has_inline_filter) {
        uint64_t fcnt = 0ULL;
        const int32_t frc = CompactL2InlineFilteredRows(stream, ctx, tracker, d_inline_filtered, fcnt);
        if (frc != TENZZA_AGG_OK) return frc;
        if (fcnt == 0ULL) {
            handled_out = true;
            return FinalizeEmptyResult(stream, ctx, out_variant, result);
        }
        n = fcnt;
        d_act_rows = d_inline_filtered.As<uint32_t>();
        eff_gfilter = nullptr;
    }

    // Always sample NDV for n >= 262144 (never bypass on ndv_hint!) and guard low-NDV skew.
    uint64_t est_ndv = std::min<uint64_t>(
        n, est_ndv_hint > 0ULL ? est_ndv_hint : (plan->ndv_hint > 0ULL ? plan->ndv_hint : 4194304ULL));
    if (n >= 262144ULL && plan->partition_bits == 0u) {
        const uint64_t sampled = SampleEstimateGroupNdvInternal(
            stream, h_meta, ctx, eff_gfilter, d_act_rows, n, use_inline_key_expr, tracker);
        if (sampled > 0ULL) {
            est_ndv = std::min<uint64_t>(n, sampled);
            if (est_ndv <= 4096ULL) {
                return TENZZA_AGG_OK;
            }
        }
    }
    if (use_inline_key_expr && plan->variant_hint != TENZZA_AGG_VARIANT_L2_RADIX) {
        const uint64_t est_cap = NextPow2(std::max<uint64_t>(64ULL, est_ndv * 2ULL));
        const uint64_t l2_trig = std::max<uint64_t>(l2_bytes, l2_target * 2ULL);
        if (n < 1048576ULL || EstimateSingleTableGroupByBytes(ctx, est_cap) <= l2_trig) {
            return TENZZA_AGG_OK;
        }
    }

    bool any_varchar_key = false;
    for (uint32_t k = 0u; k < ctx.keys.num_keys; ++k) {
        if (ctx.keys.cols[k].dtype == TENZZA_DTYPE_VARCHAR) any_varchar_key = true;
    }
    bool compact_k1_u32 = (key_mode == 2) &&
                          CanCompactL2Key1U32(ctx.keys, kp, use_short_str128, use_inline_key_expr,
                                              ctx.inline_exprs);
    bool need_rep_rows =
        (key_mode == 0) || any_varchar_key || (result->d_rep_row_ids_out != nullptr);
    bool need_ht_rep = (key_mode == 1) && (need_rep_rows || !use_fused_cstar);
    bool need_part_rows = !use_fused_cstar || need_rep_rows;
    const uint64_t key_scatter_b =
        (key_mode == 2) ? (compact_k1_u32 ? 12ULL : 16ULL) : 8ULL;
    uint64_t scatter_est =
        n * (key_scatter_b + (need_part_rows ? 4ULL : 0ULL) + (use_inline_key_expr ? 1ULL : 0ULL));
    const uint64_t row_only_est = n * sizeof(uint32_t);
    const uint64_t min_reserve = std::min<uint64_t>(prof.ScratchReserveBytes(), 512ULL << 20);
    uint64_t row_only_cap =
        (eff_free > 0ULL) ? ((eff_free > min_reserve) ? (eff_free - min_reserve) : 0ULL)
                          : scratch_cap;
    if (tracker.budget_bytes > 0ULL) {
        const uint64_t rem = (tracker.budget_bytes > tracker.current_bytes)
                                 ? (tracker.budget_bytes - tracker.current_bytes)
                                 : 0ULL;
        row_only_cap = std::min<uint64_t>(row_only_cap, rem);
    }
    bool row_id_only = false;
    bool mat_keys_ok =
        (scatter_est + (16ULL << 20) <= scratch_cap) &&
        (tracker.budget_bytes == 0ULL || tracker.CanReserve(scatter_est + (16ULL << 20)));
    if (!mat_keys_ok && use_short_str128) {
        use_short_str128 = false;
        key_mode = 0;
        compact_k1_u32 = false;
        need_rep_rows = true;
        need_part_rows = true;
        scatter_est = n * (8ULL + 4ULL);
        mat_keys_ok =
            (scatter_est + (16ULL << 20) <= scratch_cap) &&
            (tracker.budget_bytes == 0ULL || tracker.CanReserve(scatter_est + (16ULL << 20)));
    }
    if (!mat_keys_ok) {
        const bool row_only_ok =
            !use_short_str128 && !use_inline_key_expr && (key_mode == 1 || key_mode == 2) &&
            (row_only_est + (16ULL << 20) <= row_only_cap) &&
            (tracker.budget_bytes == 0ULL || tracker.CanReserve(row_only_est + (16ULL << 20)));
        if (!row_only_ok) return TENZZA_AGG_OK;
        row_id_only = true;
    }

    const uint64_t per_slot_ht =
        (key_mode == 1) ? (sizeof(uint64_t) + (need_ht_rep ? sizeof(uint32_t) : 0ULL))
                        : ((key_mode == 2) ? (3ULL * sizeof(uint64_t)) : sizeof(uint64_t));
    const uint64_t per_slot_total = std::max<uint64_t>(
        16ULL, per_slot_ht +
                   static_cast<uint64_t>(EstimateAggSoaBytes(ctx.aggs, 1024ULL, false, true)) / 1024ULL);

    // Dynamically parameterize partition count P (16..512) strictly from DeviceContext L2 bytes.
    const uint64_t l2_part_budget = std::max<uint64_t>(l2_target / 4ULL, 1ULL << 20);
    const uint32_t max_parts_for_n =
        (est_ndv > 33554432ULL) ? kL2RadixMaxParts
                                : ((est_ndv >= 262144ULL || n >= 2000000ULL) ? 256u : 128u);
    uint32_t num_parts = (est_ndv >= 2097152ULL) ? 64u : kL2RadixMinParts;
    if (plan->partition_bits >= 4u && plan->partition_bits <= 9u) {
        num_parts = 1u << plan->partition_bits;
    } else {
        while (num_parts < max_parts_for_n) {
            const uint64_t est_p_ndv =
                std::max<uint64_t>(64ULL, (est_ndv + num_parts - 1ULL) / num_parts);
            const uint64_t est_p_cap = NextPow2((est_p_ndv * 7ULL + 3ULL) / 4ULL);
            if (est_p_cap * per_slot_total <= l2_part_budget) break;
            num_parts <<= 1u;
        }
    }

    const auto *d_p1_args = reinterpret_cast<const L2Pass1Args *>(sc.d_base());
    {
        static_assert(sizeof(L2Pass1Args) <= 4096u, "L2Pass1Args fits in 4 KiB arena meta buf");
        const L2Pass1Args h_p1{ctx.keys, kp};
        if (!StageH2DAsync(sc.d_base(), &h_p1, sizeof(L2Pass1Args), stream)) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
    }

    const uint32_t sm_cnt = std::max<uint32_t>(1u, prof.multiprocessor_count);
    const uint32_t hist_blocks = std::min<uint32_t>(
        kL2RadixMaxHistBlocks,
        std::min<uint32_t>(sm_cnt * 8u, std::max<uint32_t>(1u, GridBlocksFor(n))));
    const size_t hist_len = static_cast<size_t>(num_parts) * static_cast<size_t>(hist_blocks);

    std::vector<uint32_t> h_part_off(num_parts + 1u, 0u);
    DeviceBuf d_part_off, d_part_k0, d_part_k1, d_part_nm, d_part_rows;
    uint32_t total_passing = 0u;
    bool expr_has_nulls = false;
    {
        size_t scan_tmp = 0u;
        if (HipFail(tenzza::runtime::prim::ExclusiveSum(nullptr, scan_tmp,
                                                static_cast<const uint32_t *>(nullptr),
                                                static_cast<uint32_t *>(nullptr), hist_len + 1u,
                                                nullptr))) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        DeviceBuf d_hist, d_boff, d_scan_tmp, d_str_ovf, d_expr_flags;
        if (!d_hist.Alloc((hist_len + 1u) * sizeof(uint32_t), &tracker) ||
            !d_boff.Alloc((hist_len + 1u) * sizeof(uint32_t), &tracker) ||
            !d_scan_tmp.Alloc(std::max<size_t>(kScratchAlign, scan_tmp), &tracker) ||
            !d_part_off.Alloc((num_parts + 1u) * sizeof(uint32_t), &tracker) ||
            (use_short_str128 && !d_str_ovf.Alloc(sizeof(uint32_t), &tracker)) ||
            (use_inline_key_expr && !d_expr_flags.Alloc(2u * sizeof(uint32_t), &tracker))) {
            return TENZZA_AGG_OK;
        }
        for (int htry = 0; htry < 2; ++htry) {
            if (HipFail(hipMemsetAsync(d_hist.As<uint32_t>() + hist_len, 0, sizeof(uint32_t), stream)) ||
                (use_short_str128 && HipFail(hipMemsetAsync(d_str_ovf.ptr, 0, sizeof(uint32_t), stream))) ||
                (use_inline_key_expr &&
                 HipFail(hipMemsetAsync(d_expr_flags.ptr, 0, 2u * sizeof(uint32_t), stream)))) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
            if (use_inline_key_expr) {
                L2RadixInlineExprHistogramKernel<<<hist_blocks, kBlockThreads, 0, stream>>>(
                    d_p1_args, ctx.d_inline_exprs, ctx.inline_exprs.inline_key_mask, eff_gfilter,
                    d_act_rows, n, num_parts, d_hist.As<uint32_t>(), d_expr_flags.As<uint32_t>());
            } else if (use_short_str128) {
                if (!LaunchL2ShortStrHist(stream, hist_blocks, ctx.keys, eff_gfilter, d_act_rows, n,
                                          num_parts, d_hist.As<uint32_t>(), d_str_ovf.As<uint32_t>())) {
                    return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                }
            } else {
                DispatchL2KeyMode(key_mode, [&](auto tag) {
                    L2RadixHistogramKernel<decltype(tag)::value><<<hist_blocks, kBlockThreads, 0, stream>>>(
                        d_p1_args, eff_gfilter, d_act_rows, n, num_parts,
                        d_hist.As<uint32_t>());
                });
            }
            size_t st = d_scan_tmp.bytes;
            if (HipFail(hipGetLastError()) ||
                HipFail(tenzza::runtime::prim::ExclusiveSum(d_scan_tmp.ptr, st, d_hist.As<uint32_t>(),
                                                    d_boff.As<uint32_t>(), hist_len + 1u, stream))) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
            const uint32_t ext_blocks = (num_parts + 256u) / 256u;
            L2RadixExtractPartOffsetsKernel<<<ext_blocks, 256u, 0, stream>>>(
                d_boff.As<uint32_t>(), num_parts, hist_blocks, d_part_off.As<uint32_t>());
            const size_t poff_bytes = (num_parts + 1u) * sizeof(uint32_t);
            uint32_t h_str_ovf = 0u;
            uint32_t h_eflags[2] = {0u, 0u};
            if (HipFail(hipGetLastError()) ||
                HipFail(hipMemcpyAsync(h_meta, d_part_off.ptr, poff_bytes, hipMemcpyDeviceToHost,
                                       stream)) ||
                (use_short_str128 &&
                 HipFail(hipMemcpyAsync(&h_str_ovf, d_str_ovf.ptr, sizeof(uint32_t),
                                        hipMemcpyDeviceToHost, stream))) ||
                (use_inline_key_expr &&
                 HipFail(hipMemcpyAsync(h_eflags, d_expr_flags.ptr, sizeof(h_eflags),
                                        hipMemcpyDeviceToHost, stream))) ||
                !L2SyncStream(stream)) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
            ctx.pending_default_stream_work = false;
            if (use_inline_key_expr && h_eflags[0] != 0u) {
                PropagateExternalOverflow(stream, ctx);
                return TENZZA_AGG_ERR_OVERFLOW;
            }
            if (use_inline_key_expr) {
                expr_has_nulls = (h_eflags[1] != 0u);
                if (expr_has_nulls && key_mode == 1) {
                    key_mode = 2;
                    need_ht_rep = false;
                    compact_k1_u32 = false;
                }
            }
            if (use_short_str128 && h_str_ovf != 0u) {
                use_short_str128 = false;
                key_mode = 0;
                compact_k1_u32 = false;
                continue;
            }
            std::memcpy(h_part_off.data(), h_meta, poff_bytes);
            total_passing = h_part_off[num_parts];
            break;
        }
        if (total_passing == 0u) {
            handled_out = true;
            return FinalizeEmptyResult(stream, ctx, out_variant, result);
        }

        d_hist.Reset();
        d_scan_tmp.Reset();

        const size_t tp = static_cast<size_t>(total_passing);
        const bool has_part_k1 =
            (key_mode == 2) && (!use_inline_key_expr || ctx.keys.num_keys == 2u);
        const bool use_part_nm = use_inline_key_expr && expr_has_nulls;
        if (!row_id_only) {
            const size_t k1_bytes = tp * (compact_k1_u32 ? sizeof(uint32_t) : sizeof(uint64_t));
            if (!d_part_k0.Alloc(tp * sizeof(uint64_t), &tracker) ||
                (has_part_k1 && !d_part_k1.Alloc(k1_bytes, &tracker)) ||
                (use_part_nm && !d_part_nm.Alloc(tp * sizeof(uint8_t), &tracker)) ||
                (need_part_rows && !d_part_rows.Alloc(tp * sizeof(uint32_t), &tracker))) {
                d_part_k0.Reset();
                d_part_k1.Reset();
                d_part_nm.Reset();
                d_part_rows.Reset();
                if (!use_short_str128 && !use_inline_key_expr && (key_mode == 1 || key_mode == 2)) {
                    row_id_only = true;
                } else {
                    return TENZZA_AGG_OK;
                }
            }
        }
        if (row_id_only) {
            if (!d_part_rows.Alloc(tp * sizeof(uint32_t), &tracker)) {
                return TENZZA_AGG_OK;
            }
            if (key_mode == 1) {
                L2RadixScatterRowOnlyKernel<1><<<hist_blocks, kBlockThreads, 0, stream>>>(
                    d_p1_args, eff_gfilter, d_act_rows, n, num_parts,
                    d_boff.As<uint32_t>(), d_part_rows.As<uint32_t>());
            } else {
                L2RadixScatterRowOnlyKernel<2><<<hist_blocks, kBlockThreads, 0, stream>>>(
                    d_p1_args, eff_gfilter, d_act_rows, n, num_parts,
                    d_boff.As<uint32_t>(), d_part_rows.As<uint32_t>());
            }
        } else if (use_inline_key_expr) {
            uint64_t *d_pk1_u64 = (has_part_k1 && !compact_k1_u32) ? d_part_k1.As<uint64_t>() : nullptr;
            uint32_t *d_pk1_u32 = (has_part_k1 && compact_k1_u32) ? d_part_k1.As<uint32_t>() : nullptr;
            uint8_t *d_pnm = use_part_nm ? d_part_nm.As<uint8_t>() : nullptr;
            uint32_t *d_pr = need_part_rows ? d_part_rows.As<uint32_t>() : nullptr;
            L2RadixInlineExprScatterKernel<<<hist_blocks, kBlockThreads, 0, stream>>>(
                d_p1_args, ctx.d_inline_exprs, ctx.inline_exprs.inline_key_mask, eff_gfilter,
                d_act_rows, n, num_parts, d_boff.As<uint32_t>(), d_part_k0.As<uint64_t>(),
                d_pk1_u64, d_pk1_u32, d_pnm, d_pr);
        } else if (use_short_str128) {
            if (!LaunchL2ShortStrScatter(stream, hist_blocks, ctx.keys, eff_gfilter, d_act_rows, n,
                                         num_parts, d_boff.As<uint32_t>(), d_part_k0.As<uint64_t>(),
                                         d_part_k1.As<uint64_t>(), d_part_rows.As<uint32_t>(),
                                         d_str_ovf.As<uint32_t>())) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
        } else {
            uint64_t *d_pk1_u64 = (has_part_k1 && !compact_k1_u32) ? d_part_k1.As<uint64_t>() : nullptr;
            uint32_t *d_pk1_u32 = (has_part_k1 && compact_k1_u32) ? d_part_k1.As<uint32_t>() : nullptr;
            uint32_t *d_pr_ptr = need_part_rows ? d_part_rows.As<uint32_t>() : nullptr;
            DispatchL2KeyMode(key_mode, [&](auto tag) {
                constexpr int kM = decltype(tag)::value;
                auto run_sc = [&](auto wr_tag, auto c32_tag) {
                    L2RadixScatterKernel<kM, decltype(wr_tag)::value, decltype(c32_tag)::value>
                        <<<hist_blocks, kBlockThreads, 0, stream>>>(
                            d_p1_args, eff_gfilter, d_act_rows, n, num_parts,
                            d_boff.As<uint32_t>(), d_part_k0.As<uint64_t>(), d_pk1_u64, d_pk1_u32,
                            decltype(wr_tag)::value ? d_pr_ptr : nullptr);
                };
                if (need_part_rows || kM == 0) {
                    if (kM == 2 && compact_k1_u32) run_sc(std::true_type{}, std::true_type{});
                    else run_sc(std::true_type{}, std::false_type{});
                } else {
                    if (kM == 2 && compact_k1_u32) run_sc(std::false_type{}, std::true_type{});
                    else run_sc(std::false_type{}, std::false_type{});
                }
            });
        }
        if (HipFail(hipGetLastError()) || !L2SyncStream(stream)) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        d_inline_filtered.Reset();
    }

    uint32_t max_np = 0u;
    for (uint32_t p = 0u; p < num_parts; ++p) {
        const uint32_t np = h_part_off[p + 1u] - h_part_off[p];
        if (np > max_np) max_np = np;
    }

    const uint64_t out_bound =
        std::min<uint64_t>(static_cast<uint64_t>(total_passing), result->capacity_groups);
    DeviceBuf d_owned_rep;
    uint32_t *d_rep_out = result->d_rep_row_ids_out;
    if (d_rep_out == nullptr && (key_mode == 0 || any_varchar_key) && out_bound > 0ULL) {
        if (!d_owned_rep.Alloc(static_cast<size_t>(out_bound) * sizeof(uint32_t), &tracker)) {
            return TENZZA_AGG_OK;
        }
        d_rep_out = d_owned_rep.As<uint32_t>();
    }
    std::vector<DeviceBuf> d_owned_vbest(ctx.aggs.num_aggs);
    L2RadixOutDesc out_desc{};
    out_desc.capacity_groups = result->capacity_groups;
    out_desc.d_rep_out = d_rep_out;
    out_desc.decode_inline_keys =
        use_inline_key_expr
            ? (expr_has_nulls ? 3u : 2u)
            : ((!use_short_str128 && (key_mode == 1 || key_mode == 2)) ? 1u : 0u);
    out_desc.has_out_keys = (result->out_key_cols != nullptr && ctx.keys.num_keys > 0u) ? 1u : 0u;
    if (out_desc.has_out_keys != 0u) {
        for (uint32_t k = 0u; k < ctx.keys.num_keys; ++k) {
            if (ctx.keys.cols[k].dtype == TENZZA_DTYPE_VARCHAR) continue;
            if (!result->out_key_cols[k].d_data) {
                if (result->capacity_groups == 0ULL) continue;
                return TENZZA_AGG_OK;
            }
            out_desc.out_key_data[k] = result->out_key_cols[k].d_data;
            out_desc.out_key_valid[k] = result->out_key_cols[k].d_valid_bits;
        }
    }
    for (uint32_t a = 0u; a < ctx.aggs.num_aggs; ++a) {
        const GaggAggDesc &ad = ctx.aggs.aggs[a];
        if (IsVarcharMinMaxAgg(ad)) {
            if (out_bound > 0ULL) {
                if (!d_owned_vbest[a].Alloc(static_cast<size_t>(out_bound) * sizeof(uint32_t),
                                            &tracker)) {
                    return TENZZA_AGG_OK;
                }
                out_desc.d_vbest_out[a] = d_owned_vbest[a].As<uint32_t>();
            }
            continue;
        }
        if (!result->out_agg_cols[a].d_data) {
            if (result->capacity_groups == 0ULL) continue;
            return TENZZA_AGG_OK;
        }
        out_desc.out_agg_data[a] = result->out_agg_cols[a].d_data;
        out_desc.out_agg_valid[a] = result->out_agg_cols[a].d_valid_bits;
        out_desc.out_agg_dtype[a] = result->out_agg_cols[a].dtype;
    }

    const size_t meta_count = 3u + ctx.keys.num_keys + ctx.aggs.num_aggs;
    DeviceBuf d_meta;
    if (!d_meta.Alloc(meta_count * sizeof(uint32_t), &tracker)) return TENZZA_AGG_OK;

    const uint64_t est_p_ndv =
        std::min<uint64_t>(static_cast<uint64_t>(max_np),
                           std::max<uint64_t>(64ULL, (est_ndv + num_parts - 1ULL) / num_parts));
    const uint64_t max_part_ht_cap =
        NextPow2(std::max<uint64_t>(256ULL, static_cast<uint64_t>(max_np) * 2ULL));
    // Size initial per-partition HT directly from estimated per-partition NDV (~57% target load)
    // without down-clamping below actual per-partition NDV (avoids wasted attempt-0 retries).
    uint64_t part_ht_cap = NextPow2(std::max<uint64_t>(256ULL, (est_p_ndv * 7ULL + 3ULL) / 4ULL));
    if (part_ht_cap > max_part_ht_cap) part_ht_cap = max_part_ht_cap;

    GaggAggSet part_aggs = ctx.aggs;
    part_aggs.global_filter = nullptr;
    const bool has_vx = HasAnyValTransform(part_aggs);
    const uint64_t valid_words = NumBitmaskWords(out_bound);

    uint32_t final_groups = 0u;
    std::vector<uint32_t> h_meta_vals(meta_count, 0u);
    bool pass2_ok = false;

    for (uint32_t attempt = 0u; attempt < 4u; ++attempt) {
        if (part_ht_cap >= 0x7FFFFFFFULL) break;
        const uint64_t slot_stride = (key_mode == 1) ? (part_ht_cap + 1ULL) : part_ht_cap;
        const uint64_t ht_bytes_1 =
            (key_mode == 1)
                ? (part_ht_cap * sizeof(uint64_t) +
                   (need_ht_rep ? slot_stride * sizeof(uint32_t) : 0ULL))
                : ((key_mode == 2) ? (3ULL * part_ht_cap * sizeof(uint64_t))
                                   : (part_ht_cap * sizeof(uint64_t)));
        const uint64_t soa_bytes_1 =
            static_cast<uint64_t>(EstimateAggSoaBytes(part_aggs, slot_stride, false, true));
        const uint64_t per_part_ws = std::max<uint64_t>(4096ULL, ht_bytes_1 + soa_bytes_1);

        // Size Pass-2 batches to keep total launches <= 8-16 while pacing SM concurrency in L2.
        const uint64_t eff_cap_now = row_id_only ? row_only_cap : scratch_cap;
        const uint64_t used_scatter = row_id_only ? row_only_est : scatter_est;
        const uint64_t avail_batch_vram =
            (eff_cap_now > used_scatter + (32ULL << 20))
                ? (eff_cap_now - used_scatter - (32ULL << 20))
                : (l2_target * 2ULL);
        const uint64_t batch_vram_target = std::min<uint64_t>(
            avail_batch_vram, std::max<uint64_t>(l2_bytes * 4ULL, 128ULL << 20));
        const uint32_t max_batch_cap = std::min<uint32_t>(num_parts, 64u);
        uint32_t batch_cnt = 1u;
        while ((batch_cnt << 1u) <= max_batch_cap &&
               static_cast<uint64_t>(batch_cnt << 1u) * per_part_ws <= batch_vram_target) {
            batch_cnt <<= 1u;
        }
        while (batch_cnt > 1u && tracker.budget_bytes > 0ULL &&
               !tracker.CanReserve(static_cast<uint64_t>(batch_cnt) * per_part_ws + 65536ULL)) {
            batch_cnt >>= 1u;
        }

        DeviceBuf d_batch_main, d_batch_rep, d_batch_k0, d_batch_k1, d_batch_soa;
        bool batch_alloc_ok = false;
        while (batch_cnt >= 1u) {
            const uint64_t total_ht_slots = static_cast<uint64_t>(batch_cnt) * part_ht_cap;
            const uint64_t total_soa_slots = static_cast<uint64_t>(batch_cnt) * slot_stride;
            const size_t total_soa_bytes =
                EstimateAggSoaBytes(part_aggs, total_soa_slots, false, true);
            if (d_batch_main.Alloc(static_cast<size_t>(total_ht_slots) * sizeof(uint64_t),
                                   &tracker) &&
                (!need_ht_rep ||
                 d_batch_rep.Alloc(static_cast<size_t>(total_soa_slots) * sizeof(uint32_t),
                                   &tracker)) &&
                (key_mode != 2 ||
                 (d_batch_k0.Alloc(static_cast<size_t>(total_ht_slots) * sizeof(uint64_t),
                                   &tracker) &&
                  d_batch_k1.Alloc(static_cast<size_t>(total_ht_slots) * sizeof(uint64_t),
                                   &tracker))) &&
                d_batch_soa.Alloc(total_soa_bytes, &tracker)) {
                batch_alloc_ok = true;
                break;
            }
            d_batch_main.Reset();
            d_batch_rep.Reset();
            d_batch_k0.Reset();
            d_batch_k1.Reset();
            d_batch_soa.Reset();
            if (batch_cnt == 1u) break;
            batch_cnt >>= 1u;
        }
        if (!batch_alloc_ok) break;

        if (HipFail(hipMemsetAsync(d_meta.ptr, 0, meta_count * sizeof(uint32_t), stream))) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        if (valid_words > 0ULL) {
            const size_t vbytes = static_cast<size_t>(valid_words) * sizeof(uint64_t);
            if (out_desc.has_out_keys != 0u && out_desc.decode_inline_keys != 0u) {
                for (uint32_t k = 0u; k < ctx.keys.num_keys; ++k) {
                    if (out_desc.out_key_valid[k] != nullptr &&
                        HipFail(hipMemsetAsync(out_desc.out_key_valid[k], 0, vbytes, stream))) {
                        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                    }
                }
            }
            for (uint32_t a = 0u; a < ctx.aggs.num_aggs; ++a) {
                if (out_desc.out_agg_valid[a] != nullptr &&
                    HipFail(hipMemsetAsync(out_desc.out_agg_valid[a], 0, vbytes, stream))) {
                    return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                }
            }
        }

        const uint64_t max_probe =
            (part_ht_cap >= max_part_ht_cap) ? part_ht_cap : std::min<uint64_t>(part_ht_cap, 256ULL);
        const uint32_t l2_concurrent_parts =
            std::max<uint32_t>(1u, static_cast<uint32_t>(l2_target / per_part_ws));
        const uint32_t active_parts = std::max<uint32_t>(
            1u, std::min<uint32_t>(batch_cnt, l2_concurrent_parts));
        const uint32_t blocks_per_part = std::max<uint32_t>(
            1u, std::min<uint32_t>(
                    (sm_cnt * 2u + active_parts - 1u) / active_parts,
                    std::max<uint32_t>(1u, GridBlocksFor(std::max<uint32_t>(1u, max_np)))));
        const uint32_t max_compact_blocks = std::max<uint32_t>(1u, GridBlocksFor(part_ht_cap));
        const uint32_t compact_blocks = std::max<uint32_t>(
            1u, std::min<uint32_t>((sm_cnt * 4u + active_parts - 1u) / active_parts,
                                   max_compact_blocks));

        // Stage L2CompactArgs once per attempt using fixed batch_cnt * slot_stride SoA layout
        // so L2RadixBatchCompactFinalizeKernel uses 0 stack spill and tiny constant param space.
        const uint64_t total_soa_slots_all = static_cast<uint64_t>(batch_cnt) * slot_stride;
        DeviceBuf d_compact_args;
        L2CompactArgs h_compact_args{};
        h_compact_args.keys = ctx.keys;
        h_compact_args.aggs = part_aggs;
        h_compact_args.out = out_desc;
        h_compact_args.kp = kp;
        {
            BumpAlloc init_ba(d_batch_soa.As<uint8_t>(), d_batch_soa.bytes);
            if (!AllocAndInitAggSoa(part_aggs, total_soa_slots_all, init_ba, stream,
                                    h_compact_args.batch_soa, false, true) ||
                !d_compact_args.Alloc(sizeof(L2CompactArgs), &tracker) ||
                HipFail(hipMemcpyAsync(d_compact_args.ptr, &h_compact_args, sizeof(L2CompactArgs),
                                       hipMemcpyHostToDevice, stream))) {
                return TENZZA_AGG_ERR_DEVICE_ALLOC;
            }
        }

        // Launch all partition batches asynchronously on stream (zero per-partition host syncs).
        StreamSyncGuard batch_guard;
        batch_guard.Arm(stream);
        for (uint32_t p_start = 0u; p_start < num_parts; p_start += batch_cnt) {
            const uint32_t cur_b = std::min<uint32_t>(batch_cnt, num_parts - p_start);
            const uint64_t cur_ht_slots = static_cast<uint64_t>(cur_b) * part_ht_cap;
            const uint64_t cur_soa_slots = static_cast<uint64_t>(cur_b) * slot_stride;
            if (HipFail(hipMemsetAsync(d_batch_main.ptr, 0xFF,
                                       static_cast<size_t>(cur_ht_slots) * sizeof(uint64_t),
                                       stream)) ||
                (need_ht_rep &&
                 HipFail(hipMemsetAsync(d_batch_rep.ptr, 0xFF,
                                        static_cast<size_t>(cur_soa_slots) * sizeof(uint32_t),
                                        stream)))) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
            if (p_start > 0u) {
                AggSoaSet batch_soa{};
                BumpAlloc sba(d_batch_soa.As<uint8_t>(), d_batch_soa.bytes);
                if (!AllocAndInitAggSoa(part_aggs, total_soa_slots_all, sba, stream, batch_soa,
                                        false, true)) {
                    return TENZZA_AGG_ERR_DEVICE_ALLOC;
                }
            }

            const uint32_t cur_compact_blocks = std::min<uint32_t>(
                max_compact_blocks,
                std::max<uint32_t>(compact_blocks, (sm_cnt * 2u + cur_b - 1u) / cur_b));
            const dim3 bgrid(blocks_per_part, cur_b, 1u);
            const dim3 cgrid(cur_compact_blocks, cur_b, 1u);
            const uint64_t *pk0 = d_part_k0.ptr ? d_part_k0.As<uint64_t>() : nullptr;
            const uint64_t *pk1 =
                (d_part_k1.ptr && !compact_k1_u32) ? d_part_k1.As<uint64_t>() : nullptr;
            const uint32_t *pk1_u32 =
                (d_part_k1.ptr && compact_k1_u32) ? d_part_k1.As<uint32_t>() : nullptr;
            const uint8_t *pnm = d_part_nm.ptr ? d_part_nm.As<uint8_t>() : nullptr;
            const uint32_t *prows = d_part_rows.ptr ? d_part_rows.As<uint32_t>() : nullptr;
            const uint32_t *poff = d_part_off.As<uint32_t>();
            uint64_t *bmain = d_batch_main.As<uint64_t>();
            uint32_t *brep = d_batch_rep.ptr ? d_batch_rep.As<uint32_t>() : nullptr;
            uint64_t *bk0 = d_batch_k0.ptr ? d_batch_k0.As<uint64_t>() : nullptr;
            uint64_t *bk1 = d_batch_k1.ptr ? d_batch_k1.As<uint64_t>() : nullptr;
            uint32_t *meta_p = d_meta.As<uint32_t>();
            const auto *d_cargs = d_compact_args.As<L2CompactArgs>();

            DispatchL2KeyMode(key_mode, [&](auto tag) {
                constexpr int kM = decltype(tag)::value;
                LaunchL2RadixBatchBuild<kM>(bgrid, stream, d_cargs, use_fused_cstar,
                                            (kM != 2) && fused_ma_has_vmm, has_vx, pk0, pk1,
                                            pk1_u32, pnm, prows, poff, p_start, bmain, brep, bk0,
                                            bk1, part_ht_cap, max_probe, meta_p);
                if (ctx.has_any_var) {
                    L2RadixBatchVarPass2Kernel<kM><<<bgrid, kBlockThreads, 0, stream>>>(
                        d_cargs, pk0, pk1, pk1_u32, pnm, prows, poff, p_start, bmain, bk0, bk1,
                        part_ht_cap, meta_p);
                }
                L2RadixBatchCompactFinalizeKernel<kM><<<cgrid, kBlockThreads, 0, stream>>>(
                    d_cargs, bmain, brep, bk0, bk1, part_ht_cap, meta_p);
            });
            if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }

        if (HipFail(hipMemcpyAsync(h_meta, d_meta.ptr, meta_count * sizeof(uint32_t),
                                   hipMemcpyDeviceToHost, stream)) ||
            !L2SyncStream(stream)) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        batch_guard.Disarm();
        std::memcpy(h_meta_vals.data(), h_meta, meta_count * sizeof(uint32_t));
        if (h_meta_vals[0] == 0u) {
            final_groups = h_meta_vals[1];
            pass2_ok = true;
            break;
        }
        if (part_ht_cap >= max_part_ht_cap) break;
        part_ht_cap = (attempt >= 2u)
                          ? max_part_ht_cap
                          : std::min<uint64_t>(max_part_ht_cap, part_ht_cap << 1u);
    }

    if (!pass2_ok) return TENZZA_AGG_OK;

    d_part_k0.Reset();
    d_part_k1.Reset();
    d_part_nm.Reset();
    d_part_rows.Reset();
    d_part_off.Reset();
    d_meta.Reset();

    if (h_meta_vals[2] != 0u) return TENZZA_AGG_ERR_OVERFLOW;
    if (final_groups == 0u) {
        handled_out = true;
        return FinalizeEmptyResult(stream, ctx, out_variant, result);
    }
    if (static_cast<uint64_t>(final_groups) > result->capacity_groups) {
        handled_out = true;
        result->out_num_groups = final_groups;
        return TENZZA_AGG_ERR_BUFFER_TOO_SMALL;
    }

    if (out_desc.has_out_keys != 0u) {
        for (uint32_t k = 0u; k < ctx.keys.num_keys; ++k) {
            if (out_desc.decode_inline_keys != 0u && ctx.keys.cols[k].dtype != TENZZA_DTYPE_VARCHAR) {
                result->out_key_cols[k].row_count = final_groups;
                result->out_key_cols[k].has_nulls = (h_meta_vals[3u + k] != 0u) ? 1u : 0u;
            } else {
                const int32_t krc = GatherSingleColumnByRowIds(
                    stream, h_meta, ctx.keys.cols[k], d_rep_out, final_groups,
                    &result->out_key_cols[k], tracker);
                if (krc != TENZZA_AGG_OK) return krc;
            }
        }
    }
    for (uint32_t a = 0u; a < ctx.aggs.num_aggs; ++a) {
        if (IsVarcharMinMaxAgg(ctx.aggs.aggs[a])) {
            const int32_t vrc = GatherSingleColumnByRowIds(
                stream, h_meta, ctx.aggs.aggs[a].val_col, out_desc.d_vbest_out[a], final_groups,
                &result->out_agg_cols[a], tracker);
            if (vrc != TENZZA_AGG_OK) return vrc;
        } else {
            result->out_agg_cols[a].row_count = final_groups;
            result->out_agg_cols[a].has_nulls =
                (h_meta_vals[3u + ctx.keys.num_keys + a] != 0u) ? 1u : 0u;
        }
    }

    result->out_num_groups = final_groups;
    result->executed_variant = out_variant;
    result->spill_triggered = 0u;
    result->partitions_processed = num_parts;
    handled_out = true;
    return TENZZA_AGG_OK;
}

template <int kKeyMode>
inline int32_t LaunchInlineVarPass2Impl(hipStream_t stream, const GaggKeySet &keys,
                                        const GaggAggSet &aggs,
                                        const uint64_t *global_filter_or_null,
                                        const uint32_t *d_row_ids_or_null, uint64_t num_rows,
                                        const uint64_t *d_main, const uint64_t *d_k0,
                                        const uint64_t *d_k1, uint64_t ht_cap,
                                        const AggSoaSet &slot_soa) {
    if (num_rows == 0ULL) return TENZZA_AGG_OK;
    const uint32_t grid =
        std::min<uint32_t>(kAggCombMaxBlocks, std::max<uint32_t>(1u, GridBlocksFor(num_rows)));
    InlineVarPass2Kernel<kKeyMode><<<grid, kBlockThreads, 0, stream>>>(
        keys, aggs, global_filter_or_null, d_row_ids_or_null, num_rows, d_main, d_k0, d_k1, ht_cap,
        slot_soa);
    return HipFail(hipGetLastError()) ? TENZZA_AGG_ERR_KERNEL_LAUNCH : TENZZA_AGG_OK;
}

} // namespace

int32_t LaunchInline64VarPass2(hipStream_t stream, const GaggKeySet &keys, const GaggAggSet &aggs,
                               const uint64_t *global_filter_or_null,
                               const uint32_t *d_row_ids_or_null, uint64_t num_rows,
                               const uint64_t *d_inline_keys, uint64_t ht_cap,
                               const AggSoaSet &slot_soa) {
    return LaunchInlineVarPass2Impl<1>(stream, keys, aggs, global_filter_or_null, d_row_ids_or_null,
                                       num_rows, d_inline_keys, nullptr, nullptr, ht_cap, slot_soa);
}

int32_t LaunchInline128VarPass2(hipStream_t stream, const GaggKeySet &keys, const GaggAggSet &aggs,
                                const uint64_t *global_filter_or_null,
                                const uint32_t *d_row_ids_or_null, uint64_t num_rows,
                                const uint64_t *d_entries, const uint64_t *d_k0,
                                const uint64_t *d_k1, uint64_t ht_cap, const AggSoaSet &slot_soa) {
    return LaunchInlineVarPass2Impl<2>(stream, keys, aggs, global_filter_or_null, d_row_ids_or_null,
                                       num_rows, d_entries, d_k0, d_k1, ht_cap, slot_soa);
}

} // namespace tenzza::agg
