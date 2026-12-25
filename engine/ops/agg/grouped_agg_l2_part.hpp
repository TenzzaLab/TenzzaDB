// SPDX-License-Identifier: Apache-2.0
// Hardware-adaptive L2-resident batched GPU radix-partitioned GroupBy engine +
// shared read-only probe Pass-2 variance kernels for inline64/128 hash tables.
// Portable across NVIDIA CUDA and AMD ROCm HIP (wave32/wave64 safe, zero spin-locks).
#pragma once

#include "ops/agg/grouped_agg_internal.hpp"
#include "runtime/gpu_device_profile.hpp"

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
            if (kr.d_prog == nullptr || !IsFixed64EncodableDType(kr.output_dtype) ||
                kr.output_dtype == TENZZA_DTYPE_F32 || kr.output_dtype == TENZZA_DTYPE_F64) {
                return false;
            }
        } else {
            const GaggDeviceCol &c = ctx.keys.cols[k];
            if (c.is_flex_varchar != 0u || c.data == nullptr || !IsFixed64EncodableDType(c.dtype) ||
                c.dtype == TENZZA_DTYPE_F32 || c.dtype == TENZZA_DTYPE_F64) {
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

// Shared Read-Only Probe Variance Pass-2 Kernels (Zero d_row_slots)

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

// Fast 64K-Row L2 Cardinality Estimator (Unknown-NDV Auto-Routing)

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

// Pass 1: Zero-Global-Atomic SMEM Histogram + SMEM-Buffered Coalesced Scatter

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

template <typename Fn>
inline void DispatchL2KeyMode(int key_mode, Fn &&fn) {
    if (key_mode == 1) fn(std::integral_constant<int, 1>{});
    else if (key_mode == 2) fn(std::integral_constant<int, 2>{});
    else fn(std::integral_constant<int, 0>{});
}

// Host Orchestrator: Hardware-Adaptive L2-Resident Batched Radix GroupBy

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

} // namespace
} // namespace tenzza::agg
