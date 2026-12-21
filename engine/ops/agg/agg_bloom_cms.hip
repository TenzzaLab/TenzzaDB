// SPDX-License-Identifier: Apache-2.0
// Variant A7 Stage 0: L2 Skew Detector, Exact Count-Min Sketch Heavy-Hitter Pruner, and Probe Filter.

#include "ops/agg/agg_bloom_device_helpers.hpp"

namespace tenzza::agg {
namespace {

// 128K-row L2-resident skew & cardinality detector: samples evenly-strided active rows into a
// 262144-slot 64-bit hash-matched counter table so uniform/nearly-unique inputs skip CMS cleanly
// and low-NDV fixed-key inputs bypass both CMS and Bloom directly into 1-pass hash aggregation.
// d_stats[0] = max_sample_cnt, d_stats[1] = sample_distinct, d_stats[2] = sample_ge2,
// d_stats[3] = sample_valid.
template <int kHashMode>
__global__ void A7SampleSkewKernel(GaggKeySet keys, const uint64_t *global_filter,
                                   const uint32_t *d_active_rows_or_null, uint64_t num_rows,
                                   uint64_t step, GaggDeviceCol ord_col, uint8_t filter_ord_null,
                                   uint64_t *d_sample_hash, uint32_t *d_sample_cnt,
                                   uint32_t *d_stats) {
    __shared__ uint32_t s_max[kBlockThreads];
    __shared__ uint32_t s_dist[kBlockThreads];
    __shared__ uint32_t s_ge2[kBlockThreads];
    __shared__ uint32_t s_valid[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    const uint32_t s_idx = blockIdx.x * kBlockThreads + tid;
    uint32_t local_max = 0u;
    uint32_t local_dist = 0u;
    uint32_t local_ge2 = 0u;
    uint32_t local_valid = 0u;
    if (s_idx < kA7SkewSampleRows) {
        const uint64_t idx = static_cast<uint64_t>(s_idx) * step;
        if (idx < num_rows) {
            const uint32_t r =
                d_active_rows_or_null ? d_active_rows_or_null[idx] : static_cast<uint32_t>(idx);
            if ((global_filter == nullptr || RowIsValid(global_filter, r)) &&
                (filter_ord_null == 0u || ColRowValid(ord_col, r))) {
                local_valid = 1u;
                uint64_t h64 = 0ULL;
                if constexpr (kHashMode == 1) {
                    h64 = SplitMix64(LoadInlineFixed64Key(keys, r, false));
                } else if constexpr (kHashMode == 2) {
                    h64 = SplitMix64(LoadInlineFixed64Key(keys, r, true));
                } else if constexpr (kHashMode == 3) {
                    h64 = HashInlineFixed2Key128(keys, r);
                } else {
                    h64 = HashKeyTuple(keys, r);
                }
                if (h64 == 0ULL) h64 = 1ULL;
                uint32_t sl = static_cast<uint32_t>(h64) & kA7SkewTableMask;
                for (uint32_t p = 0u; p < 2u; ++p) {
                    uint64_t cur = AtomicLoadU64(&d_sample_hash[sl]);
                    if (cur == 0ULL) {
                        const uint64_t prev = AtomicCasU64(&d_sample_hash[sl], 0ULL, h64);
                        if (prev == 0ULL) {
                            local_dist = 1u;
                            cur = h64;
                        } else {
                            cur = prev;
                        }
                    }
                    if (cur == h64) {
                        const uint32_t c = atomicAdd(&d_sample_cnt[sl], 1u) + 1u;
                        if (c == 2u) local_ge2 = 1u;
                        if (c > local_max) local_max = c;
                        break;
                    }
                    sl = (sl + 1u) & kA7SkewTableMask;
                }
            }
        }
    }
    s_max[tid] = local_max;
    s_dist[tid] = local_dist;
    s_ge2[tid] = local_ge2;
    s_valid[tid] = local_valid;
    __syncthreads();
    for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) {
            if (s_max[tid + s] > s_max[tid]) s_max[tid] = s_max[tid + s];
            s_dist[tid] += s_dist[tid + s];
            s_ge2[tid] += s_ge2[tid + s];
            s_valid[tid] += s_valid[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0u) {
        if (s_max[0] > 0u) atomicMax(&d_stats[0], s_max[0]);
        if (s_dist[0] > 0u) atomicAdd(&d_stats[1], s_dist[0]);
        if (s_ge2[0] > 0u) atomicAdd(&d_stats[2], s_ge2[0]);
        if (s_valid[0] > 0u) atomicAdd(&d_stats[3], s_valid[0]);
    }
}

struct A7CmsHhCtx {
    uint64_t *d_hh_hash;
    uint32_t *d_hh_rep;
    uint32_t *d_hh_lb;
    uint32_t *d_hh_occupied;
};

// Lightweight 64-bit-hash heavy-hitter lower-bound tracker for Pass 1 CMS pruning.
// Exactness is always post-verified by A7CountGeThreshGroupsKernel over exact Pass 2 counts,
// so avoiding KeyTuplesEqual/VarcharRowsEqual inside the 100M-row Pass 1 kernel eliminates
// 3-deep nested call spills and doubles Pass 1 occupancy (2 -> 4 blocks/SM on sm_89).
static __device__ __noinline__ void A7CmsTrackHhHash64(const A7CmsHhCtx *ctx, uint64_t fh,
                                                       uint32_t frow, uint32_t frun) {
    const uint64_t h_nz = (fh == 0ULL) ? 1ULL : fh;
    uint64_t *d_hh_hash = ctx->d_hh_hash;
    uint32_t *d_hh_rep = ctx->d_hh_rep;
    uint32_t *d_hh_lb = ctx->d_hh_lb;
    uint32_t *d_hh_occupied = ctx->d_hh_occupied;
    uint32_t sl = static_cast<uint32_t>(h_nz) & kCmsHhMask;
    for (uint32_t step = 0u; step < 16u; ++step) {
        const uint64_t cur = d_hh_hash[sl];
        if (cur == h_nz) {
            atomicAdd(&d_hh_lb[sl], frun);
            return;
        }
        if (cur == 0ULL) {
            if (*reinterpret_cast<const volatile uint32_t *>(d_hh_occupied) >= 2048u) return;
            const uint64_t prev = AtomicCasU64(&d_hh_hash[sl], 0ULL, h_nz);
            if (prev == 0ULL) {
                d_hh_rep[sl] = frow;
                atomicAdd(d_hh_occupied, 1u);
                atomicAdd(&d_hh_lb[sl], frun);
                return;
            }
            if (prev == h_nz) {
                atomicAdd(&d_hh_lb[sl], frun);
                return;
            }
        }
        sl = (sl + 1u) & kCmsHhMask;
    }
}

// Block-shared POD segment + key descriptor for 1..4-key fixed + optional VNative LocalDict
// ephemeral-hash lookup (reloaded once per ~64K-row segment on tid == 0, zero per-row binary
// searches and zero __noinline__ HashKeyTuple calls on multi-key fixed+VARCHAR tuples).

struct CmsFastFixedCol {
    const void *data;
    uint8_t fast_kind; // 1=I64(8B), 2=U64(8B), 3=I32(4B), 4=U32(4B), 5=I64(4B), 6=U64(4B), 0=generic
};

__device__ __forceinline__ CmsFastFixedCol MakeCmsFastFixedCol(const GaggDeviceCol &col) {
    CmsFastFixedCol fc{col.data, 0u};
    if (col.has_nulls != 0u || col.data == nullptr) return fc;
    if (col.fixed_width == 0u || col.fixed_width == 8u) {
        if (col.dtype == TENZZA_DTYPE_I64) fc.fast_kind = 1u;
        else if (col.dtype == TENZZA_DTYPE_U64) fc.fast_kind = 2u;
    }
    if (fc.fast_kind == 0u && (col.fixed_width == 0u || col.fixed_width == 4u)) {
        if (col.dtype == TENZZA_DTYPE_I32) fc.fast_kind = 3u;
        else if (col.dtype == TENZZA_DTYPE_U32) fc.fast_kind = 4u;
    }
    if (fc.fast_kind == 0u && col.fixed_width == 4u) {
        if (col.dtype == TENZZA_DTYPE_I64) fc.fast_kind = 5u;
        else if (col.dtype == TENZZA_DTYPE_U64) fc.fast_kind = 6u;
    }
    return fc;
}

__device__ __forceinline__ uint64_t CmsLoadFastKey64(const CmsFastFixedCol &fc,
                                                     const GaggDeviceCol &col, uint32_t r) {
    if (fc.fast_kind == 1u) {
        return StreamLoadU64(static_cast<const uint64_t *>(fc.data) + r) ^ 0x8000000000000000ULL;
    }
    if (fc.fast_kind == 2u) {
        return StreamLoadU64(static_cast<const uint64_t *>(fc.data) + r);
    }
    if (fc.fast_kind == 3u) {
        return static_cast<uint64_t>(StreamLoadU32(static_cast<const uint32_t *>(fc.data) + r) ^
                                     0x80000000u);
    }
    if (fc.fast_kind == 4u) {
        return static_cast<uint64_t>(StreamLoadU32(static_cast<const uint32_t *>(fc.data) + r));
    }
    if (fc.fast_kind == 5u) {
        const uint64_t sx = static_cast<uint64_t>(static_cast<int64_t>(
            static_cast<int32_t>(StreamLoadU32(static_cast<const uint32_t *>(fc.data) + r))));
        return sx ^ 0x8000000000000000ULL;
    }
    if (fc.fast_kind == 6u) {
        return static_cast<uint64_t>(StreamLoadU32(static_cast<const uint32_t *>(fc.data) + r));
    }
    return EncodeTotalOrderKey64Fixed(col, r);
}

// Dedicated ultra-lean vectorized uint4 CMS Pass 1 kernel for dense non-null 8-byte integer keys
// (I64/U64). Kept as a separate small kernel to guarantee <= 48 regs (0 spills, 4+ blocks/SM).
__launch_bounds__(256, 4)
__global__ void A7CmsPass1Dense8bKernel(const uint64_t *__restrict__ src64, uint64_t xor_mask,
                                        uint64_t num_rows, uint32_t hh_thresh,
                                        uint32_t *__restrict__ d_cms, uint32_t cms_mask,
                                        uint64_t *__restrict__ d_hh_hash,
                                        uint32_t *__restrict__ d_hh_rep,
                                        uint32_t *__restrict__ d_hh_lb,
                                        uint32_t *__restrict__ d_hh_occupied) {
    __shared__ uint64_t s_h[kCmsSmemSlots];
    __shared__ uint32_t s_cnt[kCmsSmemSlots];
    __shared__ uint32_t s_rep[kCmsSmemSlots];
    __shared__ uint32_t s_occ;
    __shared__ A7CmsHhCtx s_hh_ctx;
    const uint32_t tid = threadIdx.x;
    for (uint32_t s = tid; s < kCmsSmemSlots; s += kBlockThreads) {
        s_h[s] = 0ULL;
        s_cnt[s] = 0u;
        s_rep[s] = kEmptyRowId;
    }
    if (tid == 0u) {
        s_occ = 0u;
        s_hh_ctx.d_hh_hash = d_hh_hash;
        s_hh_ctx.d_hh_rep = d_hh_rep;
        s_hh_ctx.d_hh_lb = d_hh_lb;
        s_hh_ctx.d_hh_occupied = d_hh_occupied;
    }
    __syncthreads();

    uint64_t row_begin = 0ULL;
    uint64_t row_end = 0ULL;
    ComputeBlockRowChunk(num_rows, row_begin, row_end);

    auto flush_global = [&](uint64_t fh, uint32_t frow, uint32_t frun) {
        const uint32_t i0 = Cms1IndexFromHash(fh, cms_mask);
        const uint32_t c0 = atomicAdd(&d_cms[i0], frun) + frun;
        if (c0 < hh_thresh) return;
        A7CmsTrackHhHash64(&s_hh_ctx, fh, frow, frun);
    };

    auto combine_or_flush = [&](uint64_t fh, uint32_t frow, uint32_t frun) {
        if (fh == 0ULL) {
            flush_global(fh, frow, frun);
            return;
        }
        const uint32_t s0 =
            (static_cast<uint32_t>(fh) ^ static_cast<uint32_t>(fh >> 16u)) & kCmsSmemMask;
        const uint64_t c0 = *reinterpret_cast<const volatile uint64_t *>(&s_h[s0]);
        if (c0 == fh) {
            atomicAdd(&s_cnt[s0], frun);
            return;
        }
        if (c0 == 0ULL &&
            *reinterpret_cast<const volatile uint32_t *>(&s_occ) < kCmsSmemResetThresh) {
            const uint64_t old = AtomicCasU64(&s_h[s0], 0ULL, fh);
            if (old == 0ULL) {
                s_rep[s0] = frow;
                atomicAdd(&s_cnt[s0], frun);
                atomicAdd(&s_occ, 1u);
                return;
            }
            if (old == fh) {
                atomicAdd(&s_cnt[s0], frun);
                return;
            }
        }
        flush_global(fh, frow, frun);
    };

    auto flush_smem_all = [&]() {
        for (uint32_t slot = tid; slot < kCmsSmemSlots; slot += kBlockThreads) {
            const uint32_t fcnt = s_cnt[slot];
            if (fcnt > 0u) {
                flush_global(s_h[slot], s_rep[slot], fcnt);
            }
        }
    };

    uint64_t p0_k = 0ULL;
    uint32_t p0_row = kEmptyRowId;
    uint32_t p0_run = 0u;
    uint64_t p1_k = 0ULL;
    uint32_t p1_row = kEmptyRowId;
    uint32_t p1_run = 0u;

    auto push_key = [&](uint64_t k0, uint32_t r) {
        if (p0_run != 0u && k0 == p0_k) {
            ++p0_run;
            return;
        }
        if (p1_run != 0u && k0 == p1_k) {
            ++p1_run;
            return;
        }
        if (p0_run == 0u) {
            p0_k = k0;
            p0_row = r;
            p0_run = 1u;
            return;
        }
        if (p1_run == 0u) {
            p1_k = k0;
            p1_row = r;
            p1_run = 1u;
            return;
        }
        if (p0_run <= p1_run) {
            combine_or_flush(SplitMix64(p0_k), p0_row, p0_run);
            p0_k = k0;
            p0_row = r;
            p0_run = 1u;
        } else {
            combine_or_flush(SplitMix64(p1_k), p1_row, p1_run);
            p1_k = k0;
            p1_row = r;
            p1_run = 1u;
        }
    };

    const uint64_t v_begin = (row_begin + 1ULL) >> 1u;
    const uint64_t v_end = row_end >> 1u;
    const uint64_t lead_end = (v_begin << 1u < row_end) ? (v_begin << 1u) : row_end;
    if (row_begin + tid < lead_end) {
        const uint32_t r = static_cast<uint32_t>(row_begin + tid);
        push_key(StreamLoadU64(&src64[r]) ^ xor_mask, r);
    }
    const uint4 *__restrict__ src4 = reinterpret_cast<const uint4 *>(src64);
    uint32_t tile_iter = 0u;
    for (uint64_t vb = v_begin; vb < v_end; vb += kBlockThreads, ++tile_iter) {
        const uint64_t vi = vb + tid;
        if (vi < v_end) {
            const uint4 v = StreamLoadU4(&src4[vi]);
            const uint32_t r0 = static_cast<uint32_t>(vi << 1u);
            const uint64_t q0 = static_cast<uint64_t>(v.x) | (static_cast<uint64_t>(v.y) << 32u);
            const uint64_t q1 = static_cast<uint64_t>(v.z) | (static_cast<uint64_t>(v.w) << 32u);
            push_key(q0 ^ xor_mask, r0);
            push_key(q1 ^ xor_mask, r0 + 1u);
        }
        if ((tile_iter & 63u) == 63u) {
            __syncthreads();
            if (s_occ >= kCmsSmemResetThresh) {
                __syncthreads();
                flush_smem_all();
                for (uint32_t s = tid; s < kCmsSmemSlots; s += kBlockThreads) {
                    s_h[s] = 0ULL;
                    s_cnt[s] = 0u;
                    s_rep[s] = kEmptyRowId;
                }
                if (tid == 0u) s_occ = 0u;
                __syncthreads();
            }
        }
    }
    const uint64_t tail_start = (v_end > v_begin) ? (v_end << 1u) : lead_end;
    if (tail_start + tid < row_end) {
        const uint32_t r = static_cast<uint32_t>(tail_start + tid);
        push_key(StreamLoadU64(&src64[r]) ^ xor_mask, r);
    }
    if (p0_run > 0u) combine_or_flush(SplitMix64(p0_k), p0_row, p0_run);
    if (p1_run > 0u) combine_or_flush(SplitMix64(p1_k), p1_row, p1_run);

    __syncthreads();
    flush_smem_all();
}

// Pass 1 of exact CMS Heavy-Hitter Lower-Bound Pruner:
// - Uses a lightweight 128-slot (2 KiB) wait-free block SMEM pre-combiner (reset_thresh = 80)
//   plus per-thread register run-coalescing (all modes 0..3) into an L2-hot single-array
//   (up to 8M * 4B = 32 MiB) conservative CMS (1 global L2 atomic per flush, 0 false negatives).
// - Uses lightweight 64-bit hash heavy-hitter tracking (exactness post-verified over exact
//   Pass 2 counts) so all 4 modes compile at <= 64 regs (4 blocks/SM on sm_89, 0 spills).
// - Hoists fixed key decoders into registers and skips all-zero 256-row filter tiles uniformly.
// kHashMode: 0 = generic/VNative hash, 1 = single fixed64, 2 = packed pair32, 3 = 2-key fixed128.
template <int kHashMode>
__launch_bounds__(256, 4)
__global__ void A7CmsPass1Kernel(const GaggKeySet *__restrict__ d_keys,
                                 const uint64_t *__restrict__ global_filter,
                                 const uint32_t *__restrict__ d_active_rows_or_null,
                                 uint64_t num_rows, GaggDeviceCol ord_col, uint8_t filter_ord_null,
                                 uint32_t hh_thresh, uint32_t *__restrict__ d_cms,
                                 uint32_t cms_mask, uint64_t *__restrict__ d_hh_slots,
                                 uint64_t *__restrict__ d_hh_hash, uint32_t *__restrict__ d_hh_rep,
                                 uint32_t *__restrict__ d_hh_lb,
                                 uint32_t *__restrict__ d_hh_occupied) {
    (void)d_hh_slots;
    __shared__ uint64_t s_h[kCmsSmemSlots];
    __shared__ uint32_t s_cnt[kCmsSmemSlots];
    __shared__ uint32_t s_rep[kCmsSmemSlots];
    __shared__ uint32_t s_occ;
    __shared__ A7CmsHhCtx s_hh_ctx;
    __shared__ std::conditional_t<kHashMode == 0, VNativeSegSmemPod, uint32_t> s_vn1;
    __shared__ const GaggFlexVarcharRef *s_vn1_fref;
    __shared__ std::conditional_t<kHashMode != 0, GaggDeviceCol, uint32_t> s_kcol0;
    __shared__ std::conditional_t<(kHashMode == 2 || kHashMode == 3), GaggDeviceCol, uint32_t>
        s_kcol1;
    const uint32_t tid = threadIdx.x;
    for (uint32_t s = tid; s < kCmsSmemSlots; s += kBlockThreads) {
        s_h[s] = 0ULL;
        s_cnt[s] = 0u;
        s_rep[s] = kEmptyRowId;
    }
    if (tid == 0u) {
        s_occ = 0u;
        s_hh_ctx.d_hh_hash = d_hh_hash;
        s_hh_ctx.d_hh_rep = d_hh_rep;
        s_hh_ctx.d_hh_lb = d_hh_lb;
        s_hh_ctx.d_hh_occupied = d_hh_occupied;
        if constexpr (kHashMode == 0) {
            InitSharedVNativeSegPod(d_keys, s_vn1_fref, s_vn1);
        } else {
            s_vn1_fref = nullptr;
            s_kcol0 = d_keys->cols[0];
            if constexpr (kHashMode == 2 || kHashMode == 3) {
                s_kcol1 = d_keys->cols[1];
            }
        }
    }
    __syncthreads();
    (void)s_vn1;
    (void)s_vn1_fref;
    (void)s_kcol0;
    (void)s_kcol1;

    uint64_t row_begin = 0ULL;
    uint64_t row_end = 0ULL;
    ComputeBlockRowChunk(num_rows, row_begin, row_end);

    auto flush_global = [&](uint64_t fh, uint32_t frow, uint32_t frun) {
        const uint32_t i0 = Cms1IndexFromHash(fh, cms_mask);
        const uint32_t c0 = atomicAdd(&d_cms[i0], frun) + frun;
        if (c0 < hh_thresh) return;
        A7CmsTrackHhHash64(&s_hh_ctx, fh, frow, frun);
    };

    auto combine_or_flush = [&](uint64_t fh, uint32_t frow, uint32_t frun) {
        if (fh == 0ULL) {
            flush_global(fh, frow, frun);
            return;
        }
        const uint32_t s0 =
            (static_cast<uint32_t>(fh) ^ static_cast<uint32_t>(fh >> 16u)) & kCmsSmemMask;
        const uint64_t c0 = *reinterpret_cast<const volatile uint64_t *>(&s_h[s0]);
        if (c0 == fh) {
            atomicAdd(&s_cnt[s0], frun);
            return;
        }
        if (c0 == 0ULL && *reinterpret_cast<const volatile uint32_t *>(&s_occ) < kCmsSmemResetThresh) {
            const uint64_t old = AtomicCasU64(&s_h[s0], 0ULL, fh);
            if (old == 0ULL) {
                s_rep[s0] = frow;
                atomicAdd(&s_cnt[s0], frun);
                atomicAdd(&s_occ, 1u);
                return;
            }
            if (old == fh) {
                atomicAdd(&s_cnt[s0], frun);
                return;
            }
        }
        flush_global(fh, frow, frun);
    };

    auto flush_smem_all = [&]() {
        for (uint32_t slot = tid; slot < kCmsSmemSlots; slot += kBlockThreads) {
            const uint32_t fcnt = s_cnt[slot];
            if (fcnt > 0u) {
                flush_global(s_h[slot], s_rep[slot], fcnt);
            }
        }
    };

    auto maybe_reset_smem = [&](uint32_t iter) {
        if ((iter & 63u) == 63u) {
            __syncthreads();
            const bool do_reset = (s_occ >= kCmsSmemResetThresh);
            if (do_reset) {
                __syncthreads();
                flush_smem_all();
                for (uint32_t s = tid; s < kCmsSmemSlots; s += kBlockThreads) {
                    s_h[s] = 0ULL;
                    s_cnt[s] = 0u;
                    s_rep[s] = kEmptyRowId;
                }
                if (tid == 0u) s_occ = 0u;
                __syncthreads();
            }
        }
    };

    const bool fast_filter_skip = (global_filter != nullptr && d_active_rows_or_null == nullptr);
    auto tile_filter_empty = [&](uint64_t base) -> bool {
        if (!fast_filter_skip) return false;
        const uint64_t b1 = (base + kBlockThreads < row_end) ? (base + kBlockThreads) : row_end;
        const uint64_t w0 = base >> 6u;
        const uint64_t w1 = (b1 + 63ULL) >> 6u;
        uint64_t any_w = 0ULL;
        for (uint64_t w = w0; w < w1; ++w) {
            any_w |= ReadOnlyLoadU64(&global_filter[w]);
        }
        return any_w == 0ULL;
    };

    if constexpr (kHashMode == 0) {
        uint64_t prev_h64 = 0ULL;
        uint32_t prev_row = kEmptyRowId;
        uint32_t prev_run = 0u;
        uint32_t tile_iter = 0u;
        for (uint64_t base = row_begin; base < row_end; base += kBlockThreads) {
            if (tile_filter_empty(base)) continue;
            MaybeReloadSharedVNativeSegPod(s_vn1_fref, d_active_rows_or_null, base, tid, s_vn1);
            const uint64_t i = base + tid;
            if (i < row_end) {
                const uint32_t r =
                    d_active_rows_or_null ? d_active_rows_or_null[i] : static_cast<uint32_t>(i);
                if ((global_filter == nullptr || RowIsValid(global_filter, r)) &&
                    (filter_ord_null == 0u || ColRowValid(ord_col, r))) {
                    const uint64_t h64 =
                        HashRowWithSharedVNativeSegPod(d_keys, s_vn1_fref, s_vn1, r);
                    if (prev_run != 0u && h64 == prev_h64) {
                        ++prev_run;
                    } else {
                        if (prev_run != 0u) {
                            combine_or_flush(prev_h64, prev_row, prev_run);
                        }
                        prev_h64 = h64;
                        prev_row = r;
                        prev_run = 1u;
                    }
                }
            }
            maybe_reset_smem(tile_iter++);
        }
        if (prev_run != 0u) {
            combine_or_flush(prev_h64, prev_row, prev_run);
        }
    } else if constexpr (kHashMode == 1 || kHashMode == 2) {
        // 2-entry register Space-Saving run-coalescer: pins hottest key + catches alternating runs
        // in registers with zero SplitMix64, SMEM, or global atomic traffic on hits.
        uint64_t p0_k = 0ULL;
        uint32_t p0_row = kEmptyRowId;
        uint32_t p0_run = 0u;
        uint64_t p1_k = 0ULL;
        uint32_t p1_row = kEmptyRowId;
        uint32_t p1_run = 0u;

        auto push_key = [&](uint64_t k0, uint32_t r) {
            if (p0_run != 0u && k0 == p0_k) {
                ++p0_run;
                return;
            }
            if (p1_run != 0u && k0 == p1_k) {
                ++p1_run;
                return;
            }
            if (p0_run == 0u) {
                p0_k = k0;
                p0_row = r;
                p0_run = 1u;
                return;
            }
            if (p1_run == 0u) {
                p1_k = k0;
                p1_row = r;
                p1_run = 1u;
                return;
            }
            if (p0_run <= p1_run) {
                combine_or_flush(SplitMix64(p0_k), p0_row, p0_run);
                p0_k = k0;
                p0_row = r;
                p0_run = 1u;
            } else {
                combine_or_flush(SplitMix64(p1_k), p1_row, p1_run);
                p1_k = k0;
                p1_row = r;
                p1_run = 1u;
            }
        };

        bool handled_fast_u4 = false;
        if constexpr (kHashMode == 1) {
            const bool is_4b_int =
                (global_filter == nullptr && d_active_rows_or_null == nullptr &&
                 filter_ord_null == 0u && s_kcol0.has_nulls == 0u &&
                 ((reinterpret_cast<uintptr_t>(s_kcol0.data) & 15u) == 0u) &&
                 ((s_kcol0.fixed_width == 4u &&
                   (s_kcol0.dtype == TENZZA_DTYPE_I32 || s_kcol0.dtype == TENZZA_DTYPE_U32 ||
                    s_kcol0.dtype == TENZZA_DTYPE_I64 || s_kcol0.dtype == TENZZA_DTYPE_U64)) ||
                  (s_kcol0.fixed_width == 0u &&
                   (s_kcol0.dtype == TENZZA_DTYPE_I32 || s_kcol0.dtype == TENZZA_DTYPE_U32))));
            if (is_4b_int) {
                handled_fast_u4 = true;
                const uint32_t *__restrict__ src32 =
                    static_cast<const uint32_t *>(s_kcol0.data);
                const int32_t dt = s_kcol0.dtype;
                auto enc32 = [dt](uint32_t raw) -> uint64_t {
                    if (dt == TENZZA_DTYPE_I32) return static_cast<uint64_t>(raw ^ 0x80000000u);
                    if (dt == TENZZA_DTYPE_U32) return static_cast<uint64_t>(raw);
                    const uint64_t sx = static_cast<uint64_t>(
                        static_cast<int64_t>(static_cast<int32_t>(raw)));
                    return (dt == TENZZA_DTYPE_I64) ? (sx ^ 0x8000000000000000ULL) : sx;
                };
                const uint64_t v_begin = (row_begin + 3ULL) >> 2u;
                const uint64_t v_end = row_end >> 2u;
                const uint64_t lead_end = (v_begin << 2u < row_end) ? (v_begin << 2u) : row_end;
                if (row_begin + tid < lead_end) {
                    const uint32_t r = static_cast<uint32_t>(row_begin + tid);
                    push_key(enc32(StreamLoadU32(&src32[r])), r);
                }
                const uint4 *__restrict__ src4 = reinterpret_cast<const uint4 *>(src32);
                uint32_t tile_iter = 0u;
                for (uint64_t vb = v_begin; vb < v_end; vb += kBlockThreads, ++tile_iter) {
                    const uint64_t vi = vb + tid;
                    if (vi < v_end) {
                        const uint4 v = StreamLoadU4(&src4[vi]);
                        const uint32_t r0 = static_cast<uint32_t>(vi << 2u);
#pragma unroll 1
                        for (uint32_t lane = 0u; lane < 4u; ++lane) {
                            const uint32_t raw =
                                (lane == 0u) ? v.x : ((lane == 1u) ? v.y : ((lane == 2u) ? v.z : v.w));
                            push_key(enc32(raw), r0 + lane);
                        }
                    }
                    maybe_reset_smem(tile_iter);
                }
                const uint64_t tail_start = (v_end > v_begin) ? (v_end << 2u) : lead_end;
                if (tail_start + tid < row_end) {
                    const uint32_t r = static_cast<uint32_t>(tail_start + tid);
                    push_key(enc32(StreamLoadU32(&src32[r])), r);
                }
            }
        }
        if (!handled_fast_u4) {
            const CmsFastFixedCol fc0 = MakeCmsFastFixedCol(s_kcol0);
            CmsFastFixedCol fc1{nullptr, 0u};
            if constexpr (kHashMode == 2) {
                fc1 = MakeCmsFastFixedCol(s_kcol1);
            }
            uint32_t tile_iter = 0u;
            for (uint64_t base = row_begin; base < row_end; base += kBlockThreads) {
                if (tile_filter_empty(base)) continue;
                const uint64_t i = base + tid;
                if (i < row_end) {
                    const uint32_t r =
                        d_active_rows_or_null ? d_active_rows_or_null[i] : static_cast<uint32_t>(i);
                    if ((global_filter == nullptr || RowIsValid(global_filter, r)) &&
                        (filter_ord_null == 0u || ColRowValid(ord_col, r))) {
                        uint64_t k0 = 0ULL;
                        if constexpr (kHashMode == 1) {
                            k0 = CmsLoadFastKey64(fc0, s_kcol0, r);
                        } else {
                            const uint64_t hi = static_cast<uint64_t>(
                                static_cast<uint32_t>(CmsLoadFastKey64(fc0, s_kcol0, r)));
                            const uint64_t lo = static_cast<uint64_t>(
                                static_cast<uint32_t>(CmsLoadFastKey64(fc1, s_kcol1, r)));
                            k0 = (hi << 32u) | lo;
                        }
                        push_key(k0, r);
                    }
                }
                maybe_reset_smem(tile_iter++);
            }
        }
        if (p0_run > 0u) combine_or_flush(SplitMix64(p0_k), p0_row, p0_run);
        if (p1_run > 0u) combine_or_flush(SplitMix64(p1_k), p1_row, p1_run);
    } else {
        // kHashMode == 3: 2-key 128-bit fixed tuple with 1-entry register run-coalescer.
        const CmsFastFixedCol fc0 = MakeCmsFastFixedCol(s_kcol0);
        const CmsFastFixedCol fc1 = MakeCmsFastFixedCol(s_kcol1);
        uint64_t prev_k0 = 0ULL;
        uint64_t prev_k1 = 0ULL;
        uint32_t prev_row = kEmptyRowId;
        uint32_t prev_run = 0u;
        uint32_t tile_iter = 0u;
        for (uint64_t base = row_begin; base < row_end; base += kBlockThreads) {
            if (tile_filter_empty(base)) continue;
            const uint64_t i = base + tid;
            if (i < row_end) {
                const uint32_t r =
                    d_active_rows_or_null ? d_active_rows_or_null[i] : static_cast<uint32_t>(i);
                if ((global_filter == nullptr || RowIsValid(global_filter, r)) &&
                    (filter_ord_null == 0u || ColRowValid(ord_col, r))) {
                    const uint64_t k0 = CmsLoadFastKey64(fc0, s_kcol0, r);
                    const uint64_t k1 = CmsLoadFastKey64(fc1, s_kcol1, r);
                    if (prev_run != 0u && k0 == prev_k0 && k1 == prev_k1) {
                        ++prev_run;
                    } else {
                        if (prev_run != 0u) {
                            uint64_t ph = CombineHash64(0x243F6A8885A308D3ULL, SplitMix64(prev_k0));
                            ph = CombineHash64(ph, SplitMix64(prev_k1));
                            if (ph == 0ULL) ph = 1ULL;
                            combine_or_flush(ph, prev_row, prev_run);
                        }
                        prev_k0 = k0;
                        prev_k1 = k1;
                        prev_row = r;
                        prev_run = 1u;
                    }
                }
            }
            maybe_reset_smem(tile_iter++);
        }
        if (prev_run > 0u) {
            uint64_t ph = CombineHash64(0x243F6A8885A308D3ULL, SplitMix64(prev_k0));
            ph = CombineHash64(ph, SplitMix64(prev_k1));
            if (ph == 0ULL) ph = 1ULL;
            combine_or_flush(ph, prev_row, prev_run);
        }
    }

    __syncthreads();
    flush_smem_all();
}


template <int kHashMode>
__global__ void A7BuildProbeTableKernel(GaggKeySet keys, const uint32_t *d_probe_reps,
                                        uint32_t num_probes, uint64_t *d_ptab_hash,
                                        uint32_t *d_ptab_rep, uint32_t *d_ptab_gid,
                                        uint64_t *d_ptab_k0, uint64_t *d_ptab_k1) {
    const uint32_t tid = threadIdx.x;
    for (uint32_t i = tid; i < kA7ProbeTableCap; i += kBlockThreads) {
        d_ptab_hash[i] = 0ULL;
        d_ptab_rep[i] = kEmptyRowId;
        d_ptab_gid[i] = kInvalidGroupId;
        if (d_ptab_k0 != nullptr) d_ptab_k0[i] = 0ULL;
        if (d_ptab_k1 != nullptr) d_ptab_k1[i] = 0ULL;
    }
    __syncthreads();
    if (tid < num_probes) {
        const uint32_t r = d_probe_reps[tid];
        uint64_t h64 = 0ULL;
        uint64_t k0 = 0ULL;
        uint64_t k1 = 0ULL;
        if constexpr (kHashMode == 1) {
            k0 = LoadInlineFixed64Key(keys, r, false);
            h64 = SplitMix64(k0);
        } else if constexpr (kHashMode == 2) {
            k0 = LoadInlineFixed64Key(keys, r, true);
            h64 = SplitMix64(k0);
        } else if constexpr (kHashMode == 3) {
            k0 = EncodeTotalOrderKey64Fixed(keys.cols[0], r);
            k1 = EncodeTotalOrderKey64Fixed(keys.cols[1], r);
            h64 = CombineHash64(0x243F6A8885A308D3ULL, SplitMix64(k0));
            h64 = CombineHash64(h64, SplitMix64(k1));
        } else {
            h64 = HashKeyTuple(keys, r);
        }
        if (h64 == 0ULL) h64 = 1ULL;
        uint32_t sl = static_cast<uint32_t>(h64) & kA7ProbeTableMask;
#pragma unroll 1
        for (uint32_t step = 0u; step < kA7ProbeTableCap; ++step) {
            const uint64_t prev = AtomicCasU64(&d_ptab_hash[sl], 0ULL, h64);
            if (prev == 0ULL) {
                d_ptab_rep[sl] = r;
                d_ptab_gid[sl] = tid;
                if constexpr (kHashMode == 1 || kHashMode == 2) d_ptab_k0[sl] = k0;
                if constexpr (kHashMode == 3) {
                    d_ptab_k0[sl] = k0;
                    d_ptab_k1[sl] = k1;
                }
                break;
            }
            sl = (sl + 1u) & kA7ProbeTableMask;
        }
    }
}

// Filters active rows matching any of P <= 256 heavy-hitter probe groups (512-slot SMEM table),
// capping collected rows per group at `cap_per_group` so memory/time stay strictly bounded while
// preserving a 100% exact lower bound: COUNT(DISTINCT on subset) <= COUNT(DISTINCT on full group).
template <int kHashMode>
__global__ void A7FilterProbeGroupsKernel(
    GaggKeySet keys, const uint64_t *global_filter, const uint32_t *d_active_rows_or_null,
    uint64_t num_rows, GaggDeviceCol ord_col, uint8_t filter_ord_null,
    const uint64_t *d_ptab_hash, const uint32_t *d_ptab_rep, const uint32_t *d_ptab_gid,
    const uint64_t *d_ptab_k0, const uint64_t *d_ptab_k1, uint32_t cap_per_group,
    uint32_t *d_probe_gcnt, uint32_t *d_probe_rows, uint32_t *d_probe_gids, uint32_t *d_probe_cnt) {
    __shared__ uint64_t s_hash[kA7ProbeTableCap];
    __shared__ uint32_t s_rep[kA7ProbeTableCap];
    __shared__ uint32_t s_gid[kA7ProbeTableCap];
    __shared__ uint64_t s_k0[(kHashMode == 1 || kHashMode == 2 || kHashMode == 3) ? kA7ProbeTableCap
                                                                                  : 1u];
    __shared__ uint64_t s_k1[(kHashMode == 3) ? kA7ProbeTableCap : 1u];
    __shared__ uint32_t s_tile_cnt;
    __shared__ uint32_t s_tile_base;

    const uint32_t tid = threadIdx.x;
    for (uint32_t i = tid; i < kA7ProbeTableCap; i += kBlockThreads) {
        s_hash[i] = d_ptab_hash[i];
        s_rep[i] = d_ptab_rep[i];
        s_gid[i] = d_ptab_gid[i];
        if constexpr (kHashMode == 1 || kHashMode == 2 || kHashMode == 3) {
            s_k0[i] = d_ptab_k0[i];
        }
        if constexpr (kHashMode == 3) {
            s_k1[i] = d_ptab_k1[i];
        }
    }
    __syncthreads();

    uint64_t row_begin = 0ULL;
    uint64_t row_end = 0ULL;
    ComputeBlockRowChunk(num_rows, row_begin, row_end);
    std::conditional_t<kHashMode == 0, VNativeSegCursor, uint8_t> seg_cur{};
    (void)seg_cur;

    for (uint64_t base = row_begin; base < row_end; base += kBlockThreads) {
        if (tid == 0u) s_tile_cnt = 0u;
        __syncthreads();
        const uint64_t idx = base + tid;
        bool keep = false;
        uint32_t r_keep = 0u;
        uint32_t gid_keep = kInvalidGroupId;
        uint32_t local_off = 0u;
        if (idx < row_end) {
            const uint32_t r =
                d_active_rows_or_null ? d_active_rows_or_null[idx] : static_cast<uint32_t>(idx);
            if (global_filter == nullptr || RowIsValid(global_filter, r)) {
                uint64_t h64 = 0ULL;
                uint64_t k0 = 0ULL;
                uint64_t k1 = 0ULL;
                if constexpr (kHashMode == 1) {
                    k0 = LoadInlineFixed64Key(keys, r, false);
                    h64 = SplitMix64(k0);
                } else if constexpr (kHashMode == 2) {
                    k0 = LoadInlineFixed64Key(keys, r, true);
                    h64 = SplitMix64(k0);
                } else if constexpr (kHashMode == 3) {
                    k0 = EncodeTotalOrderKey64Fixed(keys.cols[0], r);
                    k1 = EncodeTotalOrderKey64Fixed(keys.cols[1], r);
                    h64 = CombineHash64(0x243F6A8885A308D3ULL, SplitMix64(k0));
                    h64 = CombineHash64(h64, SplitMix64(k1));
                } else {
                    h64 = FastHashKeyWithCursor(keys, r, seg_cur);
                }
                if (h64 == 0ULL) h64 = 1ULL;
                uint32_t sl = static_cast<uint32_t>(h64) & kA7ProbeTableMask;
#pragma unroll 1
                for (uint32_t step = 0u; step < kA7ProbeTableCap; ++step) {
                    const uint64_t sh = s_hash[sl];
                    if (sh == 0ULL) break;
                    if (sh == h64) {
                        bool eq = false;
                        if constexpr (kHashMode == 1 || kHashMode == 2) {
                            eq = (s_k0[sl] == k0);
                        } else if constexpr (kHashMode == 3) {
                            eq = (s_k0[sl] == k0 && s_k1[sl] == k1);
                        } else {
                            eq = KeyTuplesEqual(keys, s_rep[sl], r);
                        }
                        if (eq) {
                            gid_keep = s_gid[sl];
                            break;
                        }
                    }
                    sl = (sl + 1u) & kA7ProbeTableMask;
                }
                if (gid_keep != kInvalidGroupId &&
                    *reinterpret_cast<const volatile uint32_t *>(&d_probe_gcnt[gid_keep]) <
                        cap_per_group &&
                    (filter_ord_null == 0u || ColRowValid(ord_col, r))) {
                    if (atomicAdd(&d_probe_gcnt[gid_keep], 1u) < cap_per_group) {
                        keep = true;
                        r_keep = r;
                        local_off = atomicAdd(&s_tile_cnt, 1u);
                    }
                }
            }
        }
        __syncthreads();
        if (tid == 0u && s_tile_cnt != 0u) {
            s_tile_base = atomicAdd(d_probe_cnt, s_tile_cnt);
        }
        __syncthreads();
        if (keep) {
            const uint32_t pos = s_tile_base + local_off;
            d_probe_rows[pos] = r_keep;
            d_probe_gids[pos] = gid_keep;
        }
    }
}

// Pass 2 of exact single-array CMS Heavy-Hitter Pruner: retains ALL active rows (including NULL
// ord_col rows so sibling aggregates stay 100% exact!) whose key has d_cms[i0] >= t_lb.
// Processes 1024-row blocks (4 rows/thread) with register-hoisted key decoders, uniform bitmask
// zero-word skipping, and __syncthreads_or zero-hit fast-skip (4x-12x fewer block barriers).
template <int kHashMode>
__launch_bounds__(256, 4)
__global__ void A7CmsFilterCandidatesKernel(const GaggKeySet *__restrict__ d_keys,
                                            const uint64_t *__restrict__ global_filter,
                                            const uint32_t *__restrict__ d_active_rows_or_null,
                                            uint64_t num_rows, uint32_t t_lb,
                                            const uint32_t *__restrict__ d_cms, uint32_t cms_mask,
                                            uint32_t max_out, uint32_t *__restrict__ d_cand_rows,
                                            uint32_t *__restrict__ d_cand_cnt) {
    __shared__ uint32_t s_tile_base;
#if defined(TENZZA_GPU_BACKEND_ROCM) || defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
    using CmsBlockScanT = rocprim::block_scan<uint32_t, kBlockThreads>;
    __shared__ typename CmsBlockScanT::storage_type s_scan_tmp;
#else
    using CmsBlockScanT = cub::BlockScan<uint32_t, kBlockThreads>;
    __shared__ typename CmsBlockScanT::TempStorage s_scan_tmp;
#endif
    __shared__ std::conditional_t<kHashMode == 0, VNativeSegSmemPod, uint32_t> s_vn1;
    __shared__ const GaggFlexVarcharRef *s_vn1_fref;
    __shared__ std::conditional_t<kHashMode != 0, GaggDeviceCol, uint32_t> s_kcol0;
    __shared__ std::conditional_t<(kHashMode == 2 || kHashMode == 3), GaggDeviceCol, uint32_t>
        s_kcol1;
    const uint32_t tid = threadIdx.x;
    if (tid == 0u) {
        if constexpr (kHashMode == 0) {
            InitSharedVNativeSegPod(d_keys, s_vn1_fref, s_vn1);
        } else {
            s_vn1_fref = nullptr;
            s_kcol0 = d_keys->cols[0];
            if constexpr (kHashMode == 2 || kHashMode == 3) {
                s_kcol1 = d_keys->cols[1];
            }
        }
    }
    __syncthreads();
    (void)s_vn1;
    (void)s_vn1_fref;
    (void)s_kcol0;
    (void)s_kcol1;

    CmsFastFixedCol fc0{nullptr, 0u};
    CmsFastFixedCol fc1{nullptr, 0u};
    if constexpr (kHashMode != 0) {
        fc0 = MakeCmsFastFixedCol(s_kcol0);
        if constexpr (kHashMode == 2 || kHashMode == 3) {
            fc1 = MakeCmsFastFixedCol(s_kcol1);
        }
    }
    (void)fc0;
    (void)fc1;

    uint64_t row_begin = 0ULL;
    uint64_t row_end = 0ULL;
    ComputeBlockRowChunk(num_rows, row_begin, row_end);
    if (row_begin >= row_end) return;

    const bool fast_filter_skip = (global_filter != nullptr && d_active_rows_or_null == nullptr);
    constexpr uint64_t kTileRows = static_cast<uint64_t>(kBlockThreads) * 4ULL;
    for (uint64_t base = row_begin; base < row_end; base += kTileRows) {
        if (fast_filter_skip) {
            const uint64_t b1 = (base + kTileRows < row_end) ? (base + kTileRows) : row_end;
            const uint64_t w0 = base >> 6u;
            const uint64_t w1 = (b1 + 63ULL) >> 6u;
            uint64_t any_w = 0ULL;
            for (uint64_t w = w0; w < w1; ++w) {
                any_w |= ReadOnlyLoadU64(&global_filter[w]);
            }
            if (any_w == 0ULL) continue;
        }
        uint32_t kr0 = 0u;
        uint32_t kr1 = 0u;
        uint32_t kr2 = 0u;
        uint32_t kr3 = 0u;
        uint32_t keep_n = 0u;
        for (uint32_t sub = 0u; sub < 4u; ++sub) {
            const uint64_t sub_base = base + static_cast<uint64_t>(sub) * kBlockThreads;
            if (sub_base >= row_end) break;
            if (fast_filter_skip) {
                const uint64_t sb1 =
                    (sub_base + kBlockThreads < row_end) ? (sub_base + kBlockThreads) : row_end;
                const uint64_t sw0 = sub_base >> 6u;
                const uint64_t sw1 = (sb1 + 63ULL) >> 6u;
                uint64_t sub_any = 0ULL;
                for (uint64_t w = sw0; w < sw1; ++w) {
                    sub_any |= ReadOnlyLoadU64(&global_filter[w]);
                }
                if (sub_any == 0ULL) continue;
            }
            if constexpr (kHashMode == 0) {
                MaybeReloadSharedVNativeSegPod(s_vn1_fref, d_active_rows_or_null, sub_base, tid,
                                               s_vn1);
            }
            const uint64_t idx = sub_base + tid;
            if (idx < row_end) {
                const uint32_t r =
                    d_active_rows_or_null ? d_active_rows_or_null[idx] : static_cast<uint32_t>(idx);
                if (global_filter == nullptr || RowIsValid(global_filter, r)) {
                    uint64_t h64 = 0ULL;
                    if constexpr (kHashMode == 1) {
                        h64 = SplitMix64(CmsLoadFastKey64(fc0, s_kcol0, r));
                    } else if constexpr (kHashMode == 2) {
                        const uint64_t hi = static_cast<uint64_t>(
                            static_cast<uint32_t>(CmsLoadFastKey64(fc0, s_kcol0, r)));
                        const uint64_t lo = static_cast<uint64_t>(
                            static_cast<uint32_t>(CmsLoadFastKey64(fc1, s_kcol1, r)));
                        h64 = SplitMix64((hi << 32u) | lo);
                    } else if constexpr (kHashMode == 3) {
                        uint64_t h = 0x243F6A8885A308D3ULL;
                        h = CombineHash64(h, SplitMix64(CmsLoadFastKey64(fc0, s_kcol0, r)));
                        h = CombineHash64(h, SplitMix64(CmsLoadFastKey64(fc1, s_kcol1, r)));
                        h64 = (h == 0ULL) ? 1ULL : h;
                    } else {
                        h64 = HashRowWithSharedVNativeSegPod(d_keys, s_vn1_fref, s_vn1, r);
                    }
                    const uint32_t i0 = Cms1IndexFromHash(h64, cms_mask);
                    if (ReadOnlyLoadU32(&d_cms[i0]) >= t_lb) {
                        if (keep_n == 0u) kr0 = r;
                        else if (keep_n == 1u) kr1 = r;
                        else if (keep_n == 2u) kr2 = r;
                        else kr3 = r;
                        ++keep_n;
                    }
                }
            }
        }
        if (!__syncthreads_or(keep_n != 0u)) continue;
        uint32_t local_off = 0u;
        uint32_t block_total = 0u;
#if defined(TENZZA_GPU_BACKEND_ROCM) || defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
        CmsBlockScanT().exclusive_scan(keep_n, local_off, 0u, block_total, s_scan_tmp);
#else
        CmsBlockScanT(s_scan_tmp).ExclusiveSum(keep_n, local_off, block_total);
#endif
        if (tid == 0u) {
            s_tile_base = (block_total != 0u) ? atomicAdd(d_cand_cnt, block_total) : 0u;
        }
        __syncthreads();
        const uint32_t out_off = s_tile_base + local_off;
        if (keep_n > 0u && out_off < max_out) d_cand_rows[out_off] = kr0;
        if (keep_n > 1u && out_off + 1u < max_out) d_cand_rows[out_off + 1u] = kr1;
        if (keep_n > 2u && out_off + 2u < max_out) d_cand_rows[out_off + 2u] = kr2;
        if (keep_n > 3u && out_off + 3u < max_out) d_cand_rows[out_off + 3u] = kr3;
    }
}


} // namespace

void TryRunA7CmsStage0(A7StageContext &st) {
    const GaggResolvedContext &ctx = st.ctx;
    const TenzzaAggPlanDesc *plan = st.plan;
    ScratchBudgetTracker &tracker = st.tracker;
    hipStream_t stream = st.stream;
    uint8_t *h_meta = st.h_meta;
    uint8_t *const d_sc_stage = st.d_sc_stage;
    const size_t d_sc_stage_cap = st.d_sc_stage_cap;
    const GaggKeySet *&d_keys_ptr = st.d_keys_ptr;
    auto ensure_d_keys = [&]() -> bool { return st.EnsureDeviceKeys(); };
    auto flush_deferred_after_sync = [&]() { st.FlushDeferredAfterSync(); };
    auto sync_and_flush_deferred = [&]() { st.SyncAndFlushDeferred(); };
    const uint32_t order_idx = st.order_idx;
    const int32_t order_op = st.order_op;
    const GaggAggDesc &ord_ad = ctx.aggs.aggs[order_idx];
    const uint64_t active_rows = st.active_rows;
    const uint32_t *d_act_rows = st.d_act_rows;
    const bool limit_sum_safe = st.limit_sum_safe;
    const uint64_t needed_window = st.needed_window;
    const bool defer_non_order_distinct = st.defer_non_order_distinct;
    const int key_hash_mode = st.key_hash_mode;
    const bool defer_inline64_zero_slots = st.defer_inline64_zero_slots;
    DeviceBuf *const pass1_row_gids_out = st.pass1_row_gids_out;
    uint64_t &total_groups = st.total_groups;
    DeviceBuf &d_rep_rows = st.d_rep_rows;
    DeviceBuf &d_soa_buf = st.d_soa_buf;
    std::vector<DeviceBuf> &deferred_agg_bufs = st.deferred_agg_bufs;
    StreamSyncGuard &deferred_sync_guard = st.deferred_sync_guard;
    AggSoaSet &soa = st.soa;
    bool &bloom_verified = st.bloom_verified;
    bool &has_deferred_distinct = st.has_deferred_distinct;
    DeviceBuf &d_deferred_row_gids = st.d_deferred_row_gids;
    DeviceBuf &d_deferred_row_ids_owner = st.d_deferred_row_ids_owner;
    const uint32_t *&d_deferred_row_ids = st.d_deferred_row_ids;
    const uint64_t *&d_deferred_global_filter = st.d_deferred_global_filter;
    uint64_t &deferred_num_rows = st.deferred_num_rows;

    const bool is_count_distinct_order = (order_op == TENZZA_AGG_OP_COUNT_DISTINCT);
    bool &skip_bloom = st.skip_bloom;
    bool &bloom_uniform_keys = st.bloom_uniform_keys;
    uint64_t &low_ndv_hint = st.low_ndv_hint;
    const bool cms_eligible =
        limit_sum_safe && (needed_window >= 1ULL) &&
        (is_count_distinct_order ? (needed_window <= 256ULL) : (needed_window <= 2048ULL)) &&
        ((plan->order_desc & 0x01u) != 0u) && (ord_ad.has_filter == 0u) &&
        (order_op == TENZZA_AGG_OP_COUNT_STAR || order_op == TENZZA_AGG_OP_COUNT ||
         is_count_distinct_order) &&
        (active_rows >= 262144ULL) &&
        (plan->vram_budget_bytes == 0ULL || plan->vram_budget_bytes >= (64ULL << 20));
    if (cms_eligible) {
        const uint8_t filter_ord_null =
            (order_op != TENZZA_AGG_OP_COUNT_STAR && ord_ad.val_col.has_nulls != 0u) ? 1u : 0u;
        bool skip_cms = false;

        // 0.10 ms 128K-row L2 skew & cardinality detector: skips CMS on uniform/nearly-unique
        // distributions AND bypasses both CMS & Bloom on low-NDV fixed-key inputs.
        if (active_rows >= 2000000ULL) {
            const size_t shash_bytes = static_cast<size_t>(kA7SkewTableCap) * sizeof(uint64_t);
            const size_t scnt_bytes = static_cast<size_t>(kA7SkewTableCap) * sizeof(uint32_t);
            BumpAlloc skew_ba(d_sc_stage, d_sc_stage_cap);
            auto *d_sample_hash_ptr = skew_ba.Alloc<uint64_t>(kA7SkewTableCap);
            auto *d_sample_cnt_ptr = skew_ba.Alloc<uint32_t>(kA7SkewTableCap);
            auto *d_sample_stats_ptr = skew_ba.Alloc<uint32_t>(4u);
            const size_t skew_clear_bytes = skew_ba.off;
            if (d_sample_hash_ptr && d_sample_cnt_ptr && d_sample_stats_ptr &&
                tracker.CanReserve(shash_bytes + scnt_bytes + 4096u) &&
                !HipFail(hipMemsetAsync(d_sc_stage, 0, skew_clear_bytes, stream))) {
                uint64_t skew_step = active_rows / static_cast<uint64_t>(kA7SkewSampleRows);
                if (skew_step > 1ULL && (skew_step & 1ULL) == 0ULL) --skew_step;
                const uint32_t skew_blocks = kA7SkewSampleRows / kBlockThreads;
                auto launch_skew = [&](auto mode_tag) {
                    constexpr int kMode = decltype(mode_tag)::value;
                    A7SampleSkewKernel<kMode><<<skew_blocks, kBlockThreads, 0, stream>>>(
                        ctx.keys, ctx.aggs.global_filter, d_act_rows, active_rows, skew_step,
                        ord_ad.val_col, filter_ord_null, d_sample_hash_ptr, d_sample_cnt_ptr,
                        d_sample_stats_ptr);
                };
                if (key_hash_mode == 1) launch_skew(std::integral_constant<int, 1>{});
                else if (key_hash_mode == 2) launch_skew(std::integral_constant<int, 2>{});
                else if (key_hash_mode == 3) launch_skew(std::integral_constant<int, 3>{});
                else launch_skew(std::integral_constant<int, 0>{});
                uint32_t h_stats[4] = {0u, 0u, 0u, 0u};
                if (!HipFail(hipGetLastError()) &&
                    !HipFail(hipMemcpyAsync(h_meta, d_sample_stats_ptr, sizeof(h_stats),
                                            hipMemcpyDeviceToHost, stream)) &&
                    SyncStream(stream)) {
                    ctx.pending_default_stream_work = false;
                    std::memcpy(h_stats, h_meta, sizeof(h_stats));
                    const uint32_t max_sample_cnt = h_stats[0];
                    const uint32_t sample_distinct = h_stats[1];
                    const uint32_t sample_ge2 = h_stats[2];
                    const uint32_t sample_valid = h_stats[3];
                    const uint32_t sample_singletons =
                        (sample_distinct > sample_ge2) ? (sample_distinct - sample_ge2) : 0u;
                    const bool low_ndv_fixed_direct =
                        (key_hash_mode == 1) && (sample_valid >= 65536u) &&
                        ((is_count_distinct_order && sample_distinct <= 16384u &&
                          sample_singletons <= 8192u) ||
                         (!is_count_distinct_order && sample_distinct <= 16384u &&
                          sample_singletons <= 6144u));
                    const bool low_ndv_cd_skip =
                        is_count_distinct_order && (sample_valid >= 65536u) &&
                        (sample_distinct <= 16384u) && (sample_singletons <= 8192u);
                    if (low_ndv_fixed_direct) {
                        skip_cms = true;
                        skip_bloom = true;
                        low_ndv_hint = std::max<uint64_t>(
                            low_ndv_hint, static_cast<uint64_t>(sample_distinct) * 2ULL);
                    } else if (low_ndv_cd_skip) {
                        skip_cms = true;
                        low_ndv_hint = std::max<uint64_t>(
                            low_ndv_hint, static_cast<uint64_t>(sample_distinct) * 2ULL);
                    } else if (max_sample_cnt < 3u) {
                        skip_cms = true;
                        if (sample_valid >= 65536u) bloom_uniform_keys = true;
                    }
                }
            }
        }

        uint32_t cms_width = kCms1WidthSmall;
        if (active_rows >= 32000000ULL &&
            (plan->vram_budget_bytes == 0ULL || plan->vram_budget_bytes >= (128ULL << 20))) {
            cms_width = kCms1WidthLarge;
        } else if (active_rows >= 8000000ULL &&
                   (plan->vram_budget_bytes == 0ULL || plan->vram_budget_bytes >= (96ULL << 20))) {
            cms_width = kCms1WidthMed;
        }
        const size_t hh_slots_bytes = static_cast<size_t>(kCmsHhCap) * sizeof(uint64_t);
        const size_t hh_hash_bytes = static_cast<size_t>(kCmsHhCap) * sizeof(uint64_t);
        const size_t hh_rep_bytes = static_cast<size_t>(kCmsHhCap + 1u) * sizeof(uint32_t);
        const size_t hh_lb_bytes = static_cast<size_t>(kCmsHhCap + 1u) * sizeof(uint32_t);
        const size_t hh_meta_reserve =
            hh_slots_bytes + hh_hash_bytes + hh_rep_bytes + hh_lb_bytes + 8192u;
        while (cms_width > kCms1WidthSmall &&
               !tracker.CanReserve(static_cast<size_t>(cms_width) * sizeof(uint32_t) +
                                   hh_meta_reserve)) {
            cms_width >>= 1u;
        }
        const size_t cms_bytes = static_cast<size_t>(cms_width) * sizeof(uint32_t);
        const uint32_t cms_mask = cms_width - 1u;
        BumpAlloc cms_hh_ba(d_sc_stage, d_sc_stage_cap);
        auto *d_hh_slots_ptr = cms_hh_ba.Alloc<uint64_t>(kCmsHhCap);
        auto *d_hh_rep_ptr = cms_hh_ba.Alloc<uint32_t>(kCmsHhCap + 1u);
        const size_t cms_ff_bytes = cms_hh_ba.off;
        const size_t cms_z_start = cms_hh_ba.off;
        auto *d_hh_hash_ptr = cms_hh_ba.Alloc<uint64_t>(kCmsHhCap);
        auto *d_hh_lb_ptr = cms_hh_ba.Alloc<uint32_t>(kCmsHhCap + 1u);
        auto *d_hh_occ_ptr = cms_hh_ba.Alloc<uint32_t>(1u);
        const size_t cms_z_bytes = cms_hh_ba.off - cms_z_start;
        DeviceBuf d_cms;
        if (!skip_cms && d_hh_slots_ptr && d_hh_rep_ptr && d_hh_hash_ptr && d_hh_lb_ptr &&
            d_hh_occ_ptr && ensure_d_keys() && tracker.CanReserve(cms_bytes + hh_meta_reserve) &&
            d_cms.Alloc(cms_bytes, &tracker)) {
            if (!HipFail(hipMemsetAsync(d_cms.ptr, 0, cms_bytes, stream)) &&
                !HipFail(hipMemsetAsync(d_sc_stage, 0xFF, cms_ff_bytes, stream)) &&
                !HipFail(hipMemsetAsync(d_sc_stage + cms_z_start, 0, cms_z_bytes, stream))) {
                const uint32_t rgrid = std::max<uint32_t>(1u, GridBlocksFor(active_rows));
                const uint32_t cgrid = std::min<uint32_t>(kInsertMaxBlocks, rgrid);
                uint32_t *d_cms_ptr = d_cms.As<uint32_t>();
                const uint32_t cms_mean =
                    static_cast<uint32_t>(active_rows / static_cast<uint64_t>(cms_width));
                const uint32_t hh_thresh =
                    std::min<uint32_t>(128u, std::max<uint32_t>(16u, cms_mean * 2u + 12u));

                const bool use_dense_8b_cms1 =
                    (key_hash_mode == 1 && ctx.aggs.global_filter == nullptr &&
                     d_act_rows == nullptr && filter_ord_null == 0u &&
                     ctx.keys.cols[0].has_nulls == 0u && ctx.keys.cols[0].data != nullptr &&
                     ((reinterpret_cast<uintptr_t>(ctx.keys.cols[0].data) & 15u) == 0u) &&
                     (ctx.keys.cols[0].fixed_width == 0u || ctx.keys.cols[0].fixed_width == 8u) &&
                     (ctx.keys.cols[0].dtype == TENZZA_DTYPE_I64 ||
                      ctx.keys.cols[0].dtype == TENZZA_DTYPE_U64));
                auto launch_cms1 = [&](auto mode_tag) {
                    constexpr int kMode = decltype(mode_tag)::value;
                    A7CmsPass1Kernel<kMode><<<cgrid, kBlockThreads, 0, stream>>>(
                        d_keys_ptr, ctx.aggs.global_filter, d_act_rows, active_rows, ord_ad.val_col,
                        filter_ord_null, hh_thresh, d_cms_ptr, cms_mask, d_hh_slots_ptr,
                        d_hh_hash_ptr, d_hh_rep_ptr, d_hh_lb_ptr, d_hh_occ_ptr);
                };
                if (use_dense_8b_cms1) {
                    const uint64_t xor_m = (ctx.keys.cols[0].dtype == TENZZA_DTYPE_I64)
                                               ? 0x8000000000000000ULL
                                               : 0ULL;
                    A7CmsPass1Dense8bKernel<<<cgrid, kBlockThreads, 0, stream>>>(
                        static_cast<const uint64_t *>(ctx.keys.cols[0].data), xor_m, active_rows,
                        hh_thresh, d_cms_ptr, cms_mask, d_hh_hash_ptr, d_hh_rep_ptr, d_hh_lb_ptr,
                        d_hh_occ_ptr);
                } else if (key_hash_mode == 1) launch_cms1(std::integral_constant<int, 1>{});
                else if (key_hash_mode == 2) launch_cms1(std::integral_constant<int, 2>{});
                else if (key_hash_mode == 3) launch_cms1(std::integral_constant<int, 3>{});
                else launch_cms1(std::integral_constant<int, 0>{});

                bool hh_copy_ok =
                    !HipFail(hipGetLastError()) &&
                    !HipFail(hipMemcpyAsync(h_meta, d_hh_lb_ptr, hh_lb_bytes,
                                            hipMemcpyDeviceToHost, stream));
                if (hh_copy_ok && is_count_distinct_order) {
                    hh_copy_ok = !HipFail(hipMemcpyAsync(h_meta + 20480u, d_hh_rep_ptr,
                                                         hh_rep_bytes, hipMemcpyDeviceToHost,
                                                         stream));
                }
                if (hh_copy_ok && SyncStream(stream)) {
                    ctx.pending_default_stream_work = false;
                    auto *p_hh_lb = reinterpret_cast<uint32_t *>(h_meta);
                    const auto *p_hh_rep =
                        reinterpret_cast<const uint32_t *>(h_meta + 20480u);

                    uint32_t t_lb = 0u;
                    if (!is_count_distinct_order) {
                        const size_t n_lb = static_cast<size_t>(kCmsHhCap + 1u);
                        std::nth_element(p_hh_lb,
                                         p_hh_lb + static_cast<ptrdiff_t>(needed_window - 1ULL),
                                         p_hh_lb + n_lb, std::greater<uint32_t>{});
                        t_lb = p_hh_lb[static_cast<size_t>(needed_window - 1ULL)];
                    } else {
                        std::vector<std::pair<uint32_t, uint32_t>> cand_hh;
                        cand_hh.reserve(256u);
                        for (size_t s = 0u; s < static_cast<size_t>(kCmsHhCap + 1u); ++s) {
                            if (p_hh_lb[s] > 0u && p_hh_rep[s] != kEmptyRowId) {
                                cand_hh.emplace_back(p_hh_lb[s], p_hh_rep[s]);
                            }
                        }
                        if (cand_hh.size() >= static_cast<size_t>(needed_window)) {
                            std::sort(cand_hh.begin(), cand_hh.end(),
                                      [](const auto &a, const auto &b) {
                                          return (a.first != b.first) ? (a.first > b.first)
                                                                      : (a.second < b.second);
                                      });
                            const size_t max_probes = std::min<size_t>(
                                256u, std::max<size_t>(64u, static_cast<size_t>(needed_window) * 8u));
                            const uint32_t num_probes =
                                static_cast<uint32_t>(std::min<size_t>(cand_hh.size(), max_probes));
                            auto *h_probe_reps_pin = reinterpret_cast<uint32_t *>(h_meta);
                            for (uint32_t pi = 0u; pi < num_probes; ++pi) {
                                h_probe_reps_pin[pi] = cand_hh[pi].second;
                            }

                            const uint64_t max_probe_rows = std::min<uint64_t>(active_rows, 4194304ULL);
                            const uint32_t cap_per_group = std::max<uint32_t>(
                                1u, static_cast<uint32_t>(
                                        max_probe_rows / static_cast<uint64_t>(num_probes)));
                            const uint64_t alloc_probe_rows =
                                static_cast<uint64_t>(cap_per_group) *
                                static_cast<uint64_t>(num_probes);
                            const size_t probe_rows_bytes =
                                static_cast<size_t>(alloc_probe_rows) * sizeof(uint32_t);
                            const size_t ptab_bytes =
                                static_cast<size_t>(kA7ProbeTableCap) *
                                (sizeof(uint64_t) * 3u + sizeof(uint32_t) * 2u);

                            BumpAlloc probe_ba(d_sc_stage, d_sc_stage_cap);
                            auto *d_probe_reps_ptr = probe_ba.Alloc<uint32_t>(num_probes);
                            auto *d_ptab_hash_ptr = probe_ba.Alloc<uint64_t>(kA7ProbeTableCap);
                            auto *d_ptab_rep_ptr = probe_ba.Alloc<uint32_t>(kA7ProbeTableCap);
                            auto *d_ptab_gid_ptr = probe_ba.Alloc<uint32_t>(kA7ProbeTableCap);
                            uint64_t *d_ptab_k0_ptr =
                                (key_hash_mode != 0) ? probe_ba.Alloc<uint64_t>(kA7ProbeTableCap)
                                                     : nullptr;
                            uint64_t *d_ptab_k1_ptr =
                                (key_hash_mode == 3) ? probe_ba.Alloc<uint64_t>(kA7ProbeTableCap)
                                                     : nullptr;
                            const size_t probe_z_start = probe_ba.off;
                            auto *d_probe_gcnt_ptr = probe_ba.Alloc<uint32_t>(num_probes);
                            auto *d_probe_cnt_ptr = probe_ba.Alloc<uint32_t>(1u);
                            const size_t probe_z_bytes = probe_ba.off - probe_z_start;
                            DeviceBuf d_probe_rows;
                            DeviceBuf d_probe_gids;
                            if (d_probe_reps_ptr && d_ptab_hash_ptr && d_ptab_rep_ptr &&
                                d_ptab_gid_ptr && (key_hash_mode == 0 || d_ptab_k0_ptr) &&
                                (key_hash_mode != 3 || d_ptab_k1_ptr) && d_probe_gcnt_ptr &&
                                d_probe_cnt_ptr &&
                                tracker.CanReserve(probe_rows_bytes * 2u + ptab_bytes + 16384u) &&
                                d_probe_rows.Alloc(probe_rows_bytes, &tracker) &&
                                d_probe_gids.Alloc(probe_rows_bytes, &tracker) &&
                                !HipFail(hipMemcpyAsync(d_probe_reps_ptr, h_probe_reps_pin,
                                                        static_cast<size_t>(num_probes) *
                                                            sizeof(uint32_t),
                                                        hipMemcpyHostToDevice, stream)) &&
                                !HipFail(hipMemsetAsync(d_sc_stage + probe_z_start, 0,
                                                        probe_z_bytes, stream))) {
                                auto launch_probe = [&](auto mode_tag) {
                                    constexpr int kMode = decltype(mode_tag)::value;
                                    A7BuildProbeTableKernel<kMode><<<1u, kBlockThreads, 0, stream>>>(
                                        ctx.keys, d_probe_reps_ptr, num_probes, d_ptab_hash_ptr,
                                        d_ptab_rep_ptr, d_ptab_gid_ptr, d_ptab_k0_ptr,
                                        d_ptab_k1_ptr);
                                    A7FilterProbeGroupsKernel<kMode><<<cgrid, kBlockThreads, 0,
                                                                       stream>>>(
                                        ctx.keys, ctx.aggs.global_filter, d_act_rows, active_rows,
                                        ord_ad.val_col, filter_ord_null, d_ptab_hash_ptr,
                                        d_ptab_rep_ptr, d_ptab_gid_ptr, d_ptab_k0_ptr,
                                        d_ptab_k1_ptr, cap_per_group, d_probe_gcnt_ptr,
                                        d_probe_rows.As<uint32_t>(), d_probe_gids.As<uint32_t>(),
                                        d_probe_cnt_ptr);
                                };
                                if (key_hash_mode == 1) launch_probe(std::integral_constant<int, 1>{});
                                else if (key_hash_mode == 2) launch_probe(std::integral_constant<int, 2>{});
                                else if (key_hash_mode == 3) launch_probe(std::integral_constant<int, 3>{});
                                else launch_probe(std::integral_constant<int, 0>{});

                                uint32_t probe_cnt = 0u;
                                if (!HipFail(hipGetLastError()) &&
                                    !HipFail(hipMemcpyAsync(h_meta, d_probe_cnt_ptr,
                                                            sizeof(uint32_t), hipMemcpyDeviceToHost,
                                                            stream)) &&
                                    SyncStream(stream)) {
                                    std::memcpy(&probe_cnt, h_meta, sizeof(uint32_t));
                                    if (probe_cnt > 0u) {
                                        DeviceBuf d_probe_distinct;
                                        if (d_probe_distinct.Alloc(
                                                static_cast<size_t>(num_probes) * sizeof(uint64_t),
                                                &tracker)) {
                                            const int32_t drc = ComputeCountDistinctForGroups(
                                                stream, h_meta, ord_ad, nullptr,
                                                d_probe_rows.As<uint32_t>(),
                                                d_probe_gids.As<uint32_t>(), probe_cnt, num_probes,
                                                d_probe_distinct.As<uint64_t>(), tracker);
                                            d_probe_rows.Reset();
                                            d_probe_gids.Reset();
                                            if (drc == TENZZA_AGG_OK) {
                                                if (!HipFail(hipMemcpyAsync(
                                                        h_meta, d_probe_distinct.ptr,
                                                        static_cast<size_t>(num_probes) *
                                                            sizeof(uint64_t),
                                                        hipMemcpyDeviceToHost, stream)) &&
                                                    SyncStream(stream)) {
                                                    auto *p_pdist =
                                                        reinterpret_cast<uint64_t *>(h_meta);
                                                    std::nth_element(
                                                        p_pdist,
                                                        p_pdist + static_cast<ptrdiff_t>(
                                                                      needed_window - 1ULL),
                                                        p_pdist + num_probes,
                                                        std::greater<uint64_t>{});
                                                    const uint64_t td64 =
                                                        p_pdist[static_cast<size_t>(needed_window -
                                                                                    1ULL)];
                                                    t_lb = (td64 > 0xFFFFFFFFULL)
                                                               ? 0xFFFFFFFFu
                                                               : static_cast<uint32_t>(td64);
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }

                    if (t_lb >= std::max<uint32_t>(8u, cms_mean + 8u)) {
                        DeviceBuf d_cand_rows;
                        auto *d_cand_cnt_ptr = reinterpret_cast<uint32_t *>(d_sc_stage);
                        const uint32_t init_cand_cap = static_cast<uint32_t>(std::min<uint64_t>(
                            active_rows, std::max<uint64_t>(1048576ULL, active_rows / 16ULL)));
                        const size_t cand_bytes =
                            static_cast<size_t>(init_cand_cap) * sizeof(uint32_t);
                        if (d_sc_stage_cap >= sizeof(uint32_t) &&
                            tracker.CanReserve(cand_bytes + 4096u) &&
                            d_cand_rows.Alloc(cand_bytes, &tracker) &&
                            !HipFail(hipMemsetAsync(d_cand_cnt_ptr, 0, sizeof(uint32_t), stream))) {
                            auto launch_cms2 = [&](auto mode_tag, uint32_t max_out) {
                                constexpr int kMode = decltype(mode_tag)::value;
                                A7CmsFilterCandidatesKernel<kMode><<<cgrid, kBlockThreads, 0, stream>>>(
                                    d_keys_ptr, ctx.aggs.global_filter, d_act_rows, active_rows, t_lb,
                                    d_cms_ptr, cms_mask, max_out, d_cand_rows.As<uint32_t>(),
                                    d_cand_cnt_ptr);
                            };
                            auto dispatch_cms2 = [&](uint32_t max_out) {
                                if (key_hash_mode == 1)
                                    launch_cms2(std::integral_constant<int, 1>{}, max_out);
                                else if (key_hash_mode == 2)
                                    launch_cms2(std::integral_constant<int, 2>{}, max_out);
                                else if (key_hash_mode == 3)
                                    launch_cms2(std::integral_constant<int, 3>{}, max_out);
                                else
                                    launch_cms2(std::integral_constant<int, 0>{}, max_out);
                            };
                            dispatch_cms2(init_cand_cap);

                            uint32_t cand_cnt = 0u;
                            bool cms2_ok =
                                !HipFail(hipGetLastError()) &&
                                !HipFail(hipMemcpyAsync(h_meta, d_cand_cnt_ptr,
                                                        sizeof(uint32_t), hipMemcpyDeviceToHost,
                                                        stream)) &&
                                SyncStream(stream);
                            if (cms2_ok) {
                                std::memcpy(&cand_cnt, h_meta, sizeof(uint32_t));
                                if (cand_cnt > init_cand_cap) {
                                    const size_t exact_bytes =
                                        static_cast<size_t>(cand_cnt) * sizeof(uint32_t);
                                    d_cand_rows.Reset();
                                    cms2_ok =
                                        tracker.CanReserve(exact_bytes + 4096u) &&
                                        d_cand_rows.Alloc(exact_bytes, &tracker) &&
                                        !HipFail(hipMemsetAsync(d_cand_cnt_ptr, 0, sizeof(uint32_t),
                                                                stream));
                                    if (cms2_ok) {
                                        dispatch_cms2(cand_cnt);
                                        cms2_ok = !HipFail(hipGetLastError()) && SyncStream(stream);
                                    }
                                }
                            }
                            if (cms2_ok) {
                                d_cms.Reset();
                                if (cand_cnt > 0u) {
                                    const bool direct_src =
                                        (static_cast<uint64_t>(cand_cnt) == active_rows) &&
                                        (ctx.aggs.global_filter == nullptr);
                                    if (direct_src) d_cand_rows.Reset();
                                    const uint32_t *agg_rows_ptr =
                                        direct_src ? d_act_rows : d_cand_rows.As<uint32_t>();
                                    const uint64_t cms_ndv_est = std::min<uint64_t>(
                                        static_cast<uint64_t>(cand_cnt),
                                        std::max<uint64_t>(
                                            needed_window * 4ULL,
                                            std::min<uint64_t>(
                                                65536ULL,
                                                (active_rows / static_cast<uint64_t>(t_lb)) * 2ULL)));
                                    const int32_t arc = AggregateRowsIntoSoa(
                                        stream, h_meta, ctx, agg_rows_ptr, cand_cnt, nullptr,
                                        cms_ndv_est, total_groups, d_rep_rows, d_soa_buf, soa,
                                        tracker, pass1_row_gids_out, &deferred_agg_bufs,
                                        defer_non_order_distinct);
                                    if (!deferred_agg_bufs.empty()) deferred_sync_guard.Arm(stream);
                                    if (arc == TENZZA_AGG_OK && total_groups >= needed_window) {
                                        auto *d_ge_t_ptr = reinterpret_cast<uint32_t *>(d_sc_stage);
                                        if (!HipFail(hipMemsetAsync(d_ge_t_ptr, 0, sizeof(uint32_t),
                                                                    stream))) {
                                            uint32_t ge_t = 0u;
                                            if (LaunchA7CountGeThreshGroups(
                                                    stream,
                                                    std::max<uint32_t>(
                                                        1u, GridBlocksFor(total_groups)),
                                                    soa.ptrs[order_idx].u64_a, total_groups,
                                                    static_cast<uint64_t>(t_lb), d_ge_t_ptr) &&
                                                !HipFail(hipMemcpyAsync(h_meta, d_ge_t_ptr,
                                                                        sizeof(uint32_t),
                                                                        hipMemcpyDeviceToHost,
                                                                        stream)) &&
                                                SyncStream(stream)) {
                                                flush_deferred_after_sync();
                                                std::memcpy(&ge_t, h_meta, sizeof(uint32_t));
                                                if (static_cast<uint64_t>(ge_t) >= needed_window) {
                                                    bloom_verified = true;
                                                }
                                            }
                                        }
                                    }
                                    sync_and_flush_deferred();
                                    if (bloom_verified && defer_non_order_distinct &&
                                        (d_deferred_row_gids.ptr != nullptr ||
                                         defer_inline64_zero_slots)) {
                                        if (!direct_src) {
                                            d_deferred_row_ids_owner = std::move(d_cand_rows);
                                            d_deferred_row_ids =
                                                d_deferred_row_ids_owner.As<uint32_t>();
                                        } else {
                                            d_deferred_row_ids = d_act_rows;
                                        }
                                        d_deferred_global_filter = nullptr;
                                        deferred_num_rows = static_cast<uint64_t>(cand_cnt);
                                        has_deferred_distinct = true;
                                    } else {
                                        d_cand_rows.Reset();
                                        d_deferred_row_gids.Reset();
                                    }
                                    if (!bloom_verified) {
                                        d_rep_rows.Reset();
                                        d_soa_buf.Reset();
                                        total_groups = 0ULL;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

} // namespace tenzza::agg
