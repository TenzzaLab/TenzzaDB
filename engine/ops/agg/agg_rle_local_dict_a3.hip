// SPDX-License-Identifier: Apache-2.0
// Variant A3 RLE pre-aggregation, LocalDict entry-weight COUNT(*) fast path, and ephemeral LocalDict hash/len kernels.

#include "ops/agg/grouped_agg_internal.hpp"
#include "runtime/runtime_policy.hpp"
#include "storage/block_fsst_sym_cache.hpp"
#include "storage/fixed_comp_cursor.hpp"

namespace tenzza::agg {
namespace {

// ---------------------------------------------------------------------------
// Variant A3: Strictly !seg_has_null-Gated RLE Run-Length Pre-Aggregation
// ---------------------------------------------------------------------------

__global__ void A3InsertRleRunsKernel(GaggKeySet keys, const uint32_t *d_run_lens,
                                      const uint32_t *d_run_starts_or_null, uint64_t num_runs,
                                      uint64_t *d_entries, uint64_t cap_mask,
                                      uint32_t *d_run_slots, uint32_t *d_need_grow) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t r = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; r < num_runs;
         r += stride) {
        if (d_run_lens[r] == 0u) {
            d_run_slots[r] = kEmptyRowId;
            continue;
        }
        const uint32_t key_row =
            d_run_starts_or_null ? d_run_starts_or_null[r] : static_cast<uint32_t>(r);
        const uint64_t h64 = HashKeyTuple(keys, key_row);
        const uint32_t tag = static_cast<uint32_t>(h64 >> 32u);
        const uint64_t desired =
            (static_cast<uint64_t>(tag) << 32u) | static_cast<uint64_t>(key_row);

        uint32_t matched = kEmptyRowId;
        for (uint64_t step = 0ULL; step <= cap_mask; ++step) {
            const uint64_t sl = (h64 + step) & cap_mask;
            uint64_t cur = AtomicLoadU64(&d_entries[sl]);
            if (cur == kEmptyEntryU64) {
                const uint64_t prev = AtomicCasU64(&d_entries[sl], kEmptyEntryU64, desired);
                if (prev == kEmptyEntryU64) {
                    matched = static_cast<uint32_t>(sl);
                    break;
                }
                cur = prev;
            }
            const uint32_t ctag = static_cast<uint32_t>(cur >> 32u);
            const uint32_t crow = static_cast<uint32_t>(cur & 0xFFFFFFFFULL);
            if (ctag == tag && KeyTuplesEqual(keys, crow, key_row)) {
                matched = static_cast<uint32_t>(sl);
                break;
            }
        }
        if (matched == kEmptyRowId) atomicOr(d_need_grow, 1u);
        d_run_slots[r] = matched;
    }
}

__global__ void A3CompactSlotsKernel(const uint64_t *d_entries, uint64_t cap, uint32_t *d_slot_gid,
                                     uint32_t *d_rep_rows, uint32_t *d_num_groups) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t sl = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; sl < cap;
         sl += stride) {
        const uint64_t ent = d_entries[sl];
        if (ent != kEmptyEntryU64) {
            const uint32_t g = atomicAdd(d_num_groups, 1u);
            d_slot_gid[sl] = g;
            d_rep_rows[g] = static_cast<uint32_t>(ent & 0xFFFFFFFFULL);
        }
    }
}

__global__ void A3RleWeightedAggKernel(GaggAggSet aggs, const uint32_t *d_run_lens,
                                       const uint32_t *d_run_starts_or_null, uint64_t num_runs,
                                       const uint32_t *d_run_slots, const uint32_t *d_slot_gid,
                                       AggSoaSet soa, uint32_t *d_overflow) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t r = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; r < num_runs;
         r += stride) {
        const uint32_t sl = d_run_slots[r];
        if (sl == kEmptyRowId) continue;
        const uint32_t w = d_run_lens[r];
        if (w == 0u) continue;
        const uint32_t gid = d_slot_gid[sl];
        const uint32_t start_row =
            d_run_starts_or_null ? d_run_starts_or_null[r] : static_cast<uint32_t>(r);

        for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
            const GaggAggDesc &ad = aggs.aggs[a];
            const AggSoaPtrs &p = soa.ptrs[a];
            if (ad.agg_op == TENZZA_AGG_OP_COUNT_STAR) {
                AtomicAddU64(&p.u64_a[gid], static_cast<uint64_t>(w));
                continue;
            }
            const bool val_is_run_array =
                (d_run_starts_or_null == nullptr) || (ad.val_col.row_count == num_runs);
            if (val_is_run_array) {
                const uint32_t vr = static_cast<uint32_t>(r);
                if (!ColRowValid(ad.val_col, vr)) continue;
                switch (ad.agg_op) {
                case TENZZA_AGG_OP_COUNT:
                    AtomicAddU64(&p.u64_a[gid], static_cast<uint64_t>(w));
                    break;
                case TENZZA_AGG_OP_SUM_I128: {
                    const auto base = LoadNumericAsI128(ad.val_col, vr);
                    tenzza::runtime::semantics::SignedI128 prod{};
                    if (!tenzza::runtime::semantics::CheckedMulI128(
                            base, tenzza::runtime::semantics::MakeI128FromI64(static_cast<int64_t>(w)), prod)) {
                        atomicOr(d_overflow, 1u);
                    }
                    AtomicAddI128Checked(&p.u64_a[gid], &p.u64_b[gid], &p.u64_c[gid], prod);
                    AtomicAddU64(&p.u64_d[gid], static_cast<uint64_t>(w));
                    break;
                }
                case TENZZA_AGG_OP_SUM_F64:
                    AtomicAddF64(&p.f64_a[gid],
                                 LoadNumericAsDouble(ad.val_col, vr) * static_cast<double>(w));
                    AtomicAddU64(&p.u64_b[gid], static_cast<uint64_t>(w));
                    break;
                case TENZZA_AGG_OP_AVG:
                    if (ad.is_int_avg != 0u) {
                        const auto base = LoadNumericAsI128(ad.val_col, vr);
                        tenzza::runtime::semantics::SignedI128 prod{};
                        (void)tenzza::runtime::semantics::CheckedMulI128(
                            base, tenzza::runtime::semantics::MakeI128FromI64(static_cast<int64_t>(w)), prod);
                        AtomicAddI128Checked(&p.u64_a[gid], &p.u64_b[gid], &p.u64_c[gid], prod);
                        AtomicAddU64(&p.u64_d[gid], static_cast<uint64_t>(w));
                    } else {
                        AtomicAddF64(&p.f64_a[gid], LoadNumericAsDouble(ad.val_col, vr) *
                                                        static_cast<double>(w));
                        AtomicAddU64(&p.u64_b[gid], static_cast<uint64_t>(w));
                    }
                    break;
                case TENZZA_AGG_OP_MIN:
                case TENZZA_AGG_OP_MAX: {
                    const bool is_min = (ad.agg_op == TENZZA_AGG_OP_MIN);
                    if (IsVarcharMinMaxAgg(ad)) {
                        uint64_t p0 = 0ULL;
                        uint64_t p1 = 0ULL;
                        if (ReadVarcharBe128PrefixAndValid(ad.val_col, vr, p0, p1)) {
                            AtomicMinMaxVarcharRowId(&p.row_id[gid],
                                                     p.u64_a ? &p.u64_a[gid] : nullptr,
                                                     p.u64_b ? &p.u64_b[gid] : nullptr,
                                                     p.u64_c ? &p.u64_c[gid] : nullptr,
                                                     p.u64_d ? &p.u64_d[gid] : nullptr, vr, p0, p1,
                                                     ad.val_col, is_min);
                        }
                    } else if (IsRowIdMinMaxCol(ad.val_col)) {
                        AtomicMinMaxRowId(&p.row_id[gid], vr, ad.val_col, is_min);
                    } else {
                        const uint64_t ok = EncodeTotalOrderKey64(ad.val_col, vr);
                        if (is_min) AtomicMinU64(&p.u64_a[gid], ok);
                        else AtomicMaxU64(&p.u64_a[gid], ok);
                        AtomicUpdateMinMaxTag(&p.u64_b[gid], EncodeMinMaxRowTag(ad.val_col, vr));
                    }
                    break;
                }
                case TENZZA_AGG_OP_VAR_SAMP:
                case TENZZA_AGG_OP_VAR_POP:
                case TENZZA_AGG_OP_STDDEV_SAMP:
                case TENZZA_AGG_OP_STDDEV_POP:
                    AtomicAddF64(&p.f64_a[gid],
                                 LoadNumericAsDouble(ad.val_col, vr) * static_cast<double>(w));
                    AtomicAddU64(&p.u64_b[gid], static_cast<uint64_t>(w));
                    break;
                default:
                    break;
                }
            } else {
                for (uint32_t k = 0u; k < w; ++k) {
                    AtomicAccumulateSingleAggToSoa(ad, p, gid, start_row + k);
                }
            }
        }
    }
}

__global__ void A3RleVariancePass2Kernel(GaggAggSet aggs, const uint32_t *d_run_lens,
                                         const uint32_t *d_run_starts_or_null, uint64_t num_runs,
                                         const uint32_t *d_run_slots, const uint32_t *d_slot_gid,
                                         AggSoaSet soa) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t r = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; r < num_runs;
         r += stride) {
        const uint32_t sl = d_run_slots[r];
        if (sl == kEmptyRowId) continue;
        const uint32_t w = d_run_lens[r];
        if (w == 0u) continue;
        const uint32_t gid = d_slot_gid[sl];
        const uint32_t start_row =
            d_run_starts_or_null ? d_run_starts_or_null[r] : static_cast<uint32_t>(r);

        for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
            const GaggAggDesc &ad = aggs.aggs[a];
            if (!IsVarOrStdOp(ad.agg_op)) continue;
            const AggSoaPtrs &p = soa.ptrs[a];
            const uint64_t cnt = p.u64_b[gid];
            if (cnt < 2ULL) continue;
            const double mean = p.f64_a[gid] / static_cast<double>(cnt);
            const bool compressed = !d_run_starts_or_null || ad.val_col.row_count == num_runs;
            const uint32_t count = compressed ? 1u : w;
            const double weight = compressed ? static_cast<double>(w) : 1.0;
            for (uint32_t k = 0u; k < count; ++k) {
                const uint32_t row = compressed ? static_cast<uint32_t>(r) : start_row + k;
                if (!ColRowValid(ad.val_col, row)) continue;
                const double x = LoadNumericAsDouble(ad.val_col, row);
                if (ObserveVarianceAnchor(p, gid, mean, x)) continue;
                const double d = x - mean;
                AtomicAddF64(&p.f64_b[gid], d * d * weight);
                AtomicAddF64(&p.f64_c[gid], d * weight);
            }
        }
    }
}

__global__ void SumU32ToU64Kernel(const uint32_t *src, uint64_t n, uint64_t *d_sum) {
    __shared__ uint64_t s_sum[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    uint64_t acc = 0ULL;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + tid; i < n; i += stride) {
        acc += static_cast<uint64_t>(src[i]);
    }
    s_sum[tid] = acc;
    __syncthreads();
    for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) s_sum[tid] += s_sum[tid + s];
        __syncthreads();
    }
    if (tid == 0u && s_sum[0] != 0ULL) AtomicAddU64(d_sum, s_sum[0]);
}



struct EphemDictSegPod {
    uint32_t cur_li;
    uint32_t base;
    uint32_t end;
    uint32_t num_entries;
    uint32_t empty_code;
    uint32_t bytes_len;
    uint64_t weights_off;
    const uint32_t *idx_buf;
    const uint8_t *seg_bytes;
    const uint64_t *fsst_syms;
    const uint8_t *fsst_slens;
    uint8_t is_dict_fsst;
};

static __device__ __noinline__ void LoadEphemDictSegPodDev(
    const tenzza::storage::internal::VNativeColView &vn, const uint32_t *d_ld_seg_ids,
    const uint32_t *d_ld_prefix, uint32_t num_ld_segs, uint32_t pos32, EphemDictSegPod *s_seg) {
    uint32_t li = 0u;
    if (s_seg->cur_li != 0xFFFFFFFFu && s_seg->cur_li + 1u < num_ld_segs &&
        pos32 >= s_seg->end && pos32 < d_ld_prefix[s_seg->cur_li + 2u]) {
        li = s_seg->cur_li + 1u;
    } else {
        uint32_t lo = 0u;
        uint32_t hi = num_ld_segs;
        while (lo + 1u < hi) {
            const uint32_t mid = lo + ((hi - lo) >> 1u);
            if (d_ld_prefix[mid] <= pos32) lo = mid;
            else hi = mid;
        }
        li = lo;
    }
    s_seg->cur_li = li;
    s_seg->base = d_ld_prefix[li];
    s_seg->end = d_ld_prefix[li + 1u];
    const auto &seg = vn.d_segs[d_ld_seg_ids[li]];
    s_seg->num_entries = seg.num_entries;
    s_seg->empty_code = seg.empty_code;
    s_seg->bytes_len = seg.bytes_len;
    s_seg->weights_off = seg.weights_off;
    s_seg->idx_buf = vn.d_idx ? (vn.d_idx + seg.idx_off) : nullptr;
    s_seg->seg_bytes = vn.d_bytes ? (vn.d_bytes + seg.bytes_off) : nullptr;
    const bool df =
        tenzza::storage::HasDictFsstSymtable(seg, vn.d_fsst_syms, vn.d_fsst_slens);
    s_seg->is_dict_fsst = df ? 1u : 0u;
    const uint64_t fbase = df ? (static_cast<uint64_t>(seg.fsst_seg_id) * 256ULL) : 0ULL;
    s_seg->fsst_syms = df ? (vn.d_fsst_syms + fbase) : nullptr;
    s_seg->fsst_slens = df ? (vn.d_fsst_slens + fbase) : nullptr;
}

static __device__ __noinline__ uint64_t HashLocalDictEntrySlowDev(const EphemDictSegPod *s_seg,
                                                                  uint32_t code) {
    const auto sp = tenzza::storage::VNativeDictSegView::ReadEntryFromBuffers(
        code, s_seg->num_entries, s_seg->empty_code, s_seg->bytes_len, s_seg->idx_buf,
        s_seg->seg_bytes);
    if (sp.is_null) return 0x9E3779B97F4A7C15ULL;
    if (sp.len == 0u) return 0xBF58476D1CE4E5B9ULL;
    if (s_seg->is_dict_fsst != 0u) {
        return tenzza::tl::FsstHashBytes64(sp.ptr, 0u, sp.len, s_seg->fsst_syms, s_seg->fsst_slens);
    }
    return tenzza::tl::HashBytes64(sp.ptr, 0u, sp.len);
}

static __device__ __noinline__ uint64_t HashLocalDictEntrySlowWithClassDev(
    const EphemDictSegPod *s_seg, uint32_t code, uint32_t *sp_cls_out) {
    const auto sp = tenzza::storage::VNativeDictSegView::ReadEntryFromBuffers(
        code, s_seg->num_entries, s_seg->empty_code, s_seg->bytes_len, s_seg->idx_buf,
        s_seg->seg_bytes);
    if (sp.is_null) {
        *sp_cls_out = 1u;
        return 0x9E3779B97F4A7C15ULL;
    }
    if (sp.len == 0u) {
        *sp_cls_out = 2u;
        return 0xBF58476D1CE4E5B9ULL;
    }
    *sp_cls_out = 0u;
    if (s_seg->is_dict_fsst != 0u) {
        return tenzza::tl::FsstHashBytes64(sp.ptr, 0u, sp.len, s_seg->fsst_syms, s_seg->fsst_slens);
    }
    return tenzza::tl::HashBytes64(sp.ptr, 0u, sp.len);
}

// Lightweight 64-bit-hash heavy-hitter lower-bound tracker for Pass 1 weighted CMS pruning.
// Exactness is always post-verified by A7CountGeThreshGroupsKernel over exact Pass 2 counts,
// eliminating global DRAM binary searches and string comparisons during the SMEM hashing pass.
struct EphemLocalDictHhCtx {
    uint64_t *d_hh_hash;
    uint32_t *d_hh_lb;
    uint32_t *d_hh_occupied;
    uint32_t hh_mask;
};

static __device__ __noinline__ void EphemLocalDictTrackHh(const EphemLocalDictHhCtx *ctx,
                                                          uint64_t fh, uint32_t fw) {
    const uint64_t h_nz = (fh == 0ULL) ? 1ULL : fh;
    const uint32_t hh_mask = ctx->hh_mask;
    uint64_t *d_hh_hash = ctx->d_hh_hash;
    uint32_t *d_hh_lb = ctx->d_hh_lb;
    uint32_t *d_hh_occupied = ctx->d_hh_occupied;
    uint32_t sl = static_cast<uint32_t>(h_nz) & hh_mask;
    for (uint32_t step = 0u; step < 16u; ++step) {
        const uint64_t cur = d_hh_hash[sl];
        if (cur == h_nz) {
            atomicAdd(&d_hh_lb[sl], fw);
            return;
        }
        if (cur == 0ULL) {
            if (*reinterpret_cast<const volatile uint32_t *>(d_hh_occupied) >= 2048u) return;
            const uint64_t prev = AtomicCasU64(&d_hh_hash[sl], 0ULL, h_nz);
            if (prev == 0ULL) {
                atomicAdd(d_hh_occupied, 1u);
                atomicAdd(&d_hh_lb[sl], fw);
                return;
            }
            if (prev == h_nz) {
                atomicAdd(&d_hh_lb[sl], fw);
                return;
            }
        }
        sl = (sl + 1u) & hh_mask;
    }
}

__device__ __forceinline__ uint32_t FunnelShiftR32(uint32_t lo, uint32_t hi, uint32_t sh) {
#if defined(TENZZA_GPU_BACKEND_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 320
    return __funnelshift_r(lo, hi, sh);
#else
    return (sh == 0u) ? lo : ((lo >> sh) | (hi << (32u - sh)));
#endif
}

// Branchless single-loop 32-bit funnel-shift SMEM byte-slice hash, bit-exact with
// FastHashBytes64Exact and tenzza::tl::HashBytes64 (requires >= 16 B padding past off + len).
__device__ __forceinline__ uint64_t FastHashSmemBytes64Exact(const uint8_t *s_bytes, uint32_t off,
                                                             uint32_t len) {
    uint64_t h = 0x9E3779B97F4A7C15ULL ^ (static_cast<uint64_t>(len) * 0xBF58476D1CE4E5B9ULL);
    const uint32_t *s32 = reinterpret_cast<const uint32_t *>(s_bytes);
    uint32_t widx = off >> 2u;
    const uint32_t sh = (off & 3u) << 3u;
    uint32_t n64 = len >> 3u;
    uint32_t cur = s32[widx];
    if (n64 > 0u) {
#pragma unroll 1
        while (n64-- > 0u) {
            const uint32_t mid = s32[widx + 1u];
            const uint32_t nxt = s32[widx + 2u];
            widx += 2u;
            const uint32_t lo32 = FunnelShiftR32(cur, mid, sh);
            const uint32_t hi32 = FunnelShiftR32(mid, nxt, sh);
            cur = nxt;
            h ^= (static_cast<uint64_t>(lo32) | (static_cast<uint64_t>(hi32) << 32u));
            h *= 0x9E3779B185EBCA87ULL;
            h ^= h >> 31u;
        }
    }
    uint64_t tail = 0ULL;
    uint32_t pos = len & ~7u;
    uint32_t tsh = 0u;
    if (pos + 4u <= len) {
        const uint32_t mid = s32[widx + 1u];
        const uint32_t lo32 = FunnelShiftR32(cur, mid, sh);
        tail = static_cast<uint64_t>(lo32);
        cur = mid;
        widx += 1u;
        pos += 4u;
        tsh = 32u;
    }
    const uint32_t rem = len - pos;
    if (rem > 0u) {
        const uint32_t w = FunnelShiftR32(cur, s32[widx + 1u], sh) & ((1u << (rem << 3u)) - 1u);
        tail |= static_cast<uint64_t>(w) << tsh;
    }
    h ^= tail;
    h *= 0xFF51AFD7ED558CCDULL;
    h ^= h >> 33u;
    h *= 0xC4CEB9FE1A85EC53ULL;
    h ^= h >> 33u;
    return h ? h : 1ULL;
}

constexpr uint32_t kEphemHashBlockThreads = 64u;

// Strictly per-query ephemeral hash table over unique LocalDict entries of a
// TENZZA_COL_VARCHAR_NATIVE_COMP column (11.75 KiB SMEM-tiled 2x-unrolled uint4 StreamLoadU4 loads at
// 64 threads/block = 2 warps (NVIDIA) / 1 wave64 (AMD), fitting 8 blocks/SM with MaxShared
// carveout on sm_89: ~97% active lanes on long URLs, 2-warp barrier, sliding batch advancement,
// branchless funnel-shift SMEM hash bit-exact with FastHashBytes64Exact). When kUpdateCms=true,
// fuses L2-hot weighted CMS + heavy-hitter accumulation using streaming d_dict_h64 writes.
template <bool kUpdateCms = false>
__launch_bounds__(64, 8)
__global__ void ComputeEphemeralLocalDictHashesKernel(
    tenzza::storage::internal::VNativeColView vn, const uint32_t *__restrict__ d_ld_seg_ids,
    const uint32_t *__restrict__ d_ld_prefix, uint32_t num_ld_segs, uint32_t total_entries,
    uint64_t *__restrict__ d_dict_h64, EphemLocalDictCmsParams cms) {
    constexpr uint32_t kSmemTileBytes = 12032u;
    alignas(16) __shared__ uint8_t s_bytes[kSmemTileBytes + 32u];
    __shared__ uint32_t s_warp_fail[kEphemHashBlockThreads / 32u];
    __shared__ EphemDictSegPod s_seg;
    __shared__ std::conditional_t<kUpdateCms, EphemLocalDictHhCtx, uint32_t> s_hh_ctx;

    uint64_t entry_begin64 = 0ULL;
    uint64_t entry_end64 = 0ULL;
    ComputeBlockRowChunk(static_cast<uint64_t>(total_entries), entry_begin64, entry_end64);
    uint32_t pos = static_cast<uint32_t>(entry_begin64);
    const uint32_t entry_end = static_cast<uint32_t>(entry_end64);
    const uint32_t tid = threadIdx.x;

    if (tid == 0u) {
        s_seg.cur_li = 0xFFFFFFFFu;
        s_seg.base = 0u;
        s_seg.end = 0u;
        s_seg.num_entries = 0u;
        s_seg.empty_code = 0xFFFFFFFFu;
        s_seg.bytes_len = 0u;
        s_seg.weights_off = 0ULL;
        s_seg.idx_buf = nullptr;
        s_seg.seg_bytes = nullptr;
        s_seg.fsst_syms = nullptr;
        s_seg.fsst_slens = nullptr;
        s_seg.is_dict_fsst = 0u;
        if constexpr (kUpdateCms) {
            s_hh_ctx.d_hh_hash = cms.d_hh_hash;
            s_hh_ctx.d_hh_lb = cms.d_hh_lb;
            s_hh_ctx.d_hh_occupied = cms.d_hh_occupied;
            s_hh_ctx.hh_mask = cms.hh_mask;
        }
    }
    __syncthreads();
    (void)s_hh_ctx;
    (void)cms;

    uint32_t reg_seg_base = 0u;
    uint32_t reg_seg_end = 0u;
    uint32_t reg_num_entries = 0u;
    uint32_t reg_empty_code = 0xFFFFFFFFu;
    uint32_t reg_bytes_len = 0u;
    const uint32_t *reg_idx_buf = nullptr;
    const uint8_t *reg_seg_bytes = nullptr;
    const uint32_t *reg_seg_weights = nullptr;
    (void)reg_seg_weights;

    while (pos < entry_end) {
        if (pos < reg_seg_base || pos >= reg_seg_end) {
            __syncthreads();
            if (tid == 0u) {
                LoadEphemDictSegPodDev(vn, d_ld_seg_ids, d_ld_prefix, num_ld_segs, pos, &s_seg);
            }
            __syncthreads();
            reg_seg_base = s_seg.base;
            reg_seg_end = s_seg.end;
            reg_num_entries = s_seg.num_entries;
            reg_empty_code = s_seg.empty_code;
            reg_bytes_len = s_seg.bytes_len;
            reg_idx_buf = s_seg.idx_buf;
            reg_seg_bytes = s_seg.seg_bytes;
            if constexpr (kUpdateCms) {
                reg_seg_weights = cms.d_local_weights + s_seg.weights_off;
            }
            if (reg_seg_end <= pos) break;
        }

        const uint32_t seg_limit = (entry_end < reg_seg_end) ? entry_end : reg_seg_end;
        const uint32_t rem = seg_limit - pos;
        const uint32_t batch = (rem > kEphemHashBlockThreads) ? kEphemHashBlockThreads : rem;
        const uint32_t c0 = pos - reg_seg_base;

        if (reg_idx_buf == nullptr || reg_seg_bytes == nullptr || reg_bytes_len == 0u ||
            s_seg.is_dict_fsst != 0u) {
            if (tid < batch) {
                const uint32_t code = c0 + tid;
                const uint32_t eid = pos + tid;
                if constexpr (kUpdateCms) {
                    uint32_t sp_cls = 0u;
                    const uint64_t h = HashLocalDictEntrySlowWithClassDev(&s_seg, code, &sp_cls);
                    StreamStoreU64(&d_dict_h64[eid], h);
                    const uint32_t w =
                        (code < reg_num_entries) ? StreamLoadU32(&reg_seg_weights[code]) : 0u;
                    if (w > 0u) {
                        if (sp_cls == 1u) {
                            AtomicAddU64(&cms.d_special[0], static_cast<uint64_t>(w));
                            AtomicCasU64(&cms.d_special[2], kEmptyEntryU64,
                                         static_cast<uint64_t>(eid));
                        } else if (sp_cls == 2u) {
                            AtomicAddU64(&cms.d_special[1], static_cast<uint64_t>(w));
                            AtomicCasU64(&cms.d_special[3], kEmptyEntryU64,
                                         static_cast<uint64_t>(eid));
                        } else {
                            const uint32_t i0 =
                                (static_cast<uint32_t>(h) ^ static_cast<uint32_t>(h >> 32u)) &
                                cms.cms_mask;
                            const uint32_t est = atomicAdd(&cms.d_cms[i0], w) + w;
                            if (est >= cms.hh_thresh) {
                                EphemLocalDictTrackHh(&s_hh_ctx, h, w);
                            }
                        }
                    }
                } else {
                    d_dict_h64[eid] = HashLocalDictEntrySlowDev(&s_seg, code);
                }
            }
            pos += batch;
            continue;
        }

        if (c0 == 0u) {
            if (tid == 0u) {
                if constexpr (kUpdateCms) {
                    StreamStoreU64(&d_dict_h64[pos], 0x9E3779B97F4A7C15ULL);
                    if (reg_num_entries > 0u) {
                        const uint32_t w = StreamLoadU32(&reg_seg_weights[0]);
                        if (w > 0u) {
                            AtomicAddU64(&cms.d_special[0], static_cast<uint64_t>(w));
                            AtomicCasU64(&cms.d_special[2], kEmptyEntryU64,
                                         static_cast<uint64_t>(pos));
                        }
                    }
                } else {
                    d_dict_h64[pos] = 0x9E3779B97F4A7C15ULL;
                }
            }
            pos += 1u;
            continue;
        }

        const uint32_t off_lo = ReadOnlyLoadU32(&reg_idx_buf[c0 - 1u]);
        uint32_t prev_o = 0u;
        uint32_t next_o = 0u;
        uint32_t pre_w = 0u;
        bool fail = false;
        if (tid < batch) {
            const uint32_t code = c0 + tid;
            if (code < reg_num_entries) {
                prev_o = (tid == 0u) ? off_lo : ReadOnlyLoadU32(&reg_idx_buf[code - 1u]);
                next_o = ReadOnlyLoadU32(&reg_idx_buf[code]);
                if constexpr (kUpdateCms) {
                    pre_w = StreamLoadU32(&reg_seg_weights[code]);
                }
                const bool ok = (prev_o >= off_lo) && (next_o >= prev_o) &&
                                (next_o <= reg_bytes_len) && ((next_o - off_lo) <= kSmemTileBytes);
                fail = !ok;
            } else {
                fail = true;
            }
        }
        (void)pre_w;

#if defined(TENZZA_GPU_BACKEND_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        {
            const uint32_t fmask = __ballot_sync(0xFFFFFFFFu, fail);
            if ((tid & 31u) == 0u) {
                s_warp_fail[tid >> 5u] = fmask;
            }
        }
        __syncthreads();
        uint32_t sub_hi = batch;
#pragma unroll
        for (uint32_t w = 0u; w < (kEphemHashBlockThreads / 32u); ++w) {
            const uint32_t m = s_warp_fail[w];
            if (m != 0u) {
                sub_hi = (w << 5u) + static_cast<uint32_t>(__ffs(static_cast<int>(m)) - 1);
                break;
            }
        }
#else
        if (tid == 0u) s_warp_fail[0] = batch;
        __syncthreads();
        if (fail) atomicMin(&s_warp_fail[0], tid);
        __syncthreads();
        const uint32_t sub_hi = s_warp_fail[0];
#endif

        if (sub_hi == 0u) {
            if (tid == 0u) {
                const uint32_t code = c0;
                const uint32_t eid = pos;
                if constexpr (kUpdateCms) {
                    uint32_t sp_cls = 0u;
                    const uint64_t h = HashLocalDictEntrySlowWithClassDev(&s_seg, code, &sp_cls);
                    StreamStoreU64(&d_dict_h64[eid], h);
                    const uint32_t w =
                        (code < reg_num_entries) ? StreamLoadU32(&reg_seg_weights[code]) : 0u;
                    if (w > 0u) {
                        if (sp_cls == 1u) {
                            AtomicAddU64(&cms.d_special[0], static_cast<uint64_t>(w));
                            AtomicCasU64(&cms.d_special[2], kEmptyEntryU64,
                                         static_cast<uint64_t>(eid));
                        } else if (sp_cls == 2u) {
                            AtomicAddU64(&cms.d_special[1], static_cast<uint64_t>(w));
                            AtomicCasU64(&cms.d_special[3], kEmptyEntryU64,
                                         static_cast<uint64_t>(eid));
                        } else {
                            const uint32_t i0 =
                                (static_cast<uint32_t>(h) ^ static_cast<uint32_t>(h >> 32u)) &
                                cms.cms_mask;
                            const uint32_t est = atomicAdd(&cms.d_cms[i0], w) + w;
                            if (est >= cms.hh_thresh) {
                                EphemLocalDictTrackHh(&s_hh_ctx, h, w);
                            }
                        }
                    }
                } else {
                    d_dict_h64[eid] = HashLocalDictEntrySlowDev(&s_seg, code);
                }
            }
            __syncthreads();
            pos += 1u;
            continue;
        }

        const uint32_t off_hi = ReadOnlyLoadU32(&reg_idx_buf[c0 + sub_hi - 1u]);
        const uint32_t span_bytes = off_hi - off_lo;
        uint32_t pad = 0u;
        if (span_bytes > 0u) {
            const uint8_t *base_ptr = reg_seg_bytes + (reg_bytes_len - off_hi);
            pad = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(base_ptr) & 15u);
            const uint32_t lead_raw = (16u - pad) & 15u;
            const uint32_t lead = (lead_raw < span_bytes) ? lead_raw : span_bytes;
            if (tid < lead) {
                s_bytes[pad + tid] = base_ptr[tid];
            }
            const uint32_t rem_bytes = span_bytes - lead;
            const uint32_t n16 = rem_bytes >> 4u;
            const uint4 *src16 = reinterpret_cast<const uint4 *>(base_ptr + lead);
            uint4 *dst16 = reinterpret_cast<uint4 *>(s_bytes + pad + lead);
            uint32_t wi = tid;
            for (; wi + kEphemHashBlockThreads < n16; wi += kEphemHashBlockThreads * 2u) {
                const uint4 v0 = StreamLoadU4(&src16[wi]);
                const uint4 v1 = StreamLoadU4(&src16[wi + kEphemHashBlockThreads]);
                dst16[wi] = v0;
                dst16[wi + kEphemHashBlockThreads] = v1;
            }
            if (wi < n16) {
                dst16[wi] = StreamLoadU4(&src16[wi]);
            }
            const uint32_t tail_off = lead + (n16 << 4u);
            const uint32_t tail_len = span_bytes - tail_off;
            if (tid < tail_len) {
                s_bytes[pad + tail_off + tid] = base_ptr[tail_off + tid];
            }
        }
        __syncthreads();

        if (tid < sub_hi) {
            const uint32_t code = c0 + tid;
            const uint32_t eid = pos + tid;
            uint64_t h = 0xBF58476D1CE4E5B9ULL;
            bool is_empty = true;
            if (code != reg_empty_code) {
                const uint32_t len = next_o - prev_o;
                if (len > 0u) {
                    h = FastHashSmemBytes64Exact(s_bytes, pad + (off_hi - next_o), len);
                    is_empty = false;
                }
            }
            if constexpr (kUpdateCms) {
                StreamStoreU64(&d_dict_h64[eid], h);
                const uint32_t w = pre_w;
                if (w > 0u) {
                    if (is_empty) {
                        AtomicAddU64(&cms.d_special[1], static_cast<uint64_t>(w));
                        AtomicCasU64(&cms.d_special[3], kEmptyEntryU64, static_cast<uint64_t>(eid));
                    } else {
                        const uint32_t i0 =
                            (static_cast<uint32_t>(h) ^ static_cast<uint32_t>(h >> 32u)) &
                            cms.cms_mask;
                        const uint32_t est = atomicAdd(&cms.d_cms[i0], w) + w;
                        if (est >= cms.hh_thresh) {
                            EphemLocalDictTrackHh(&s_hh_ctx, h, w);
                        }
                    }
                }
            } else {
                d_dict_h64[eid] = h;
            }
        }
        pos += sub_hi;
    }
}

static __device__ __noinline__ uint32_t CountLocalDictEntryCharLenSlowDev(
    const EphemDictSegPod *s_seg, uint32_t code, const uint8_t *s_fsst_lut) {
    const auto sp = tenzza::storage::VNativeDictSegView::ReadEntryFromBuffers(
        code, s_seg->num_entries, s_seg->empty_code, s_seg->bytes_len, s_seg->idx_buf,
        s_seg->seg_bytes);
    if (sp.is_null || sp.len == 0u) return 0u;
    if (s_seg->is_dict_fsst != 0u) {
        return tenzza::tl::FsstMeasureUtf8Len(sp.ptr, 0u, sp.len, s_fsst_lut);
    }
    return CountUtf8CodepointsSwar(sp.ptr, sp.len);
}

// Branchless 32-bit funnel-shift UTF-8 codepoint counter over SMEM tile (bit-exact with DuckDB
// STRLEN/LENGTH: counts bytes with (b & 0xC0) != 0x80; requires >= 16 B padding past off + len).
__device__ __forceinline__ uint32_t FastCountUtf8SmemSwar(const uint8_t *s_bytes, uint32_t off,
                                                          uint32_t len) {
    const uint32_t *s32 = reinterpret_cast<const uint32_t *>(s_bytes);
    uint32_t widx = off >> 2u;
    const uint32_t sh = (off & 3u) << 3u;
    uint32_t cont = 0u;
    uint32_t n64 = len >> 3u;
    if (n64 > 0u) {
        uint32_t cur = s32[widx];
#pragma unroll 1
        while (n64-- > 0u) {
            const uint32_t mid = s32[widx + 1u];
            const uint32_t nxt = s32[widx + 2u];
            widx += 2u;
            const uint32_t lo32 = FunnelShiftR32(cur, mid, sh);
            const uint32_t hi32 = FunnelShiftR32(mid, nxt, sh);
            cur = nxt;
            if (((lo32 | hi32) & 0x80808080u) != 0u) {
                const uint32_t m0 = lo32 & ~(lo32 << 1u) & 0x80808080u;
                const uint32_t m1 = hi32 & ~(hi32 << 1u) & 0x80808080u;
                cont += static_cast<uint32_t>(__popc(m0 | (m1 >> 1u)));
            }
        }
    }
    uint32_t pos = len & ~7u;
    if (pos + 4u <= len) {
        const uint32_t lo32 = FunnelShiftR32(s32[widx], s32[widx + 1u], sh);
        if ((lo32 & 0x80808080u) != 0u) {
            cont += static_cast<uint32_t>(__popc(lo32 & ~(lo32 << 1u) & 0x80808080u));
        }
        pos += 4u;
    }
#pragma unroll 1
    for (; pos < len; ++pos) {
        cont += ((s_bytes[off + pos] & 0xC0u) == 0x80u) ? 1u : 0u;
    }
    return len - cont;
}

template <bool kCharLen>
struct EphemDictLenSmemBytes {
    alignas(16) uint8_t buf[23552u + 32u];
};

template <>
struct EphemDictLenSmemBytes<false> {
    alignas(16) uint8_t buf[16u];
};

// Strictly per-query ephemeral LocalDict entry length table for inline STRLEN (kCharLen=true) or
// OCTET_LENGTH (kCharLen=false) aggregate value transforms.
// kCharLen=false reads idx_buf ONLY (zero seg_bytes loads); kCharLen=true uses 23 KiB SMEM-tiled
// StreamLoadU4 + FastCountUtf8SmemSwar with uniform register-checked segment reload (0 spills).
template <bool kCharLen>
__launch_bounds__(256, 5)
__global__ void ComputeEphemeralLocalDictLensKernel(
    tenzza::storage::internal::VNativeColView vn, const uint32_t *__restrict__ d_ld_seg_ids,
    const uint32_t *__restrict__ d_ld_prefix, uint32_t num_ld_segs, uint32_t total_entries,
    uint32_t *__restrict__ d_dict_len) {
    constexpr uint32_t kSmemTileBytes = 23552u;
    __shared__ EphemDictLenSmemBytes<kCharLen> s_bytes;
    __shared__ tenzza::storage::BlockFsstLenCache s_fsst_lut;
    __shared__ uint32_t s_off[kBlockThreads + 1u];
    __shared__ uint32_t s_warp_fail[kBlockThreads / 32u];
    __shared__ EphemDictSegPod s_seg;

    uint64_t entry_begin64 = 0ULL;
    uint64_t entry_end64 = 0ULL;
    ComputeBlockRowChunk(static_cast<uint64_t>(total_entries), entry_begin64, entry_end64);
    uint32_t pos = static_cast<uint32_t>(entry_begin64);
    const uint32_t entry_end = static_cast<uint32_t>(entry_end64);
    const uint32_t tid = threadIdx.x;

    if (tid == 0u) {
        s_seg.cur_li = 0xFFFFFFFFu;
        s_seg.base = 0u;
        s_seg.end = 0u;
        s_seg.num_entries = 0u;
        s_seg.empty_code = 0xFFFFFFFFu;
        s_seg.bytes_len = 0u;
        s_seg.weights_off = 0ULL;
        s_seg.idx_buf = nullptr;
        s_seg.seg_bytes = nullptr;
        s_seg.fsst_syms = nullptr;
        s_seg.fsst_slens = nullptr;
        s_seg.is_dict_fsst = 0u;
    }
    __syncthreads();

    uint32_t reg_seg_base = 0u;
    uint32_t reg_seg_end = 0u;
    while (pos < entry_end) {
        if (pos < reg_seg_base || pos >= reg_seg_end) {
            __syncthreads();
            if (tid == 0u) {
                LoadEphemDictSegPodDev(vn, d_ld_seg_ids, d_ld_prefix, num_ld_segs, pos, &s_seg);
            }
            __syncthreads();
            reg_seg_base = s_seg.base;
            reg_seg_end = s_seg.end;
            if (reg_seg_end <= pos) break;
            if (s_seg.is_dict_fsst != 0u) {
                if constexpr (!kCharLen) {
                    s_fsst_lut.LoadSingleShot(s_seg.fsst_slens);
                } else {
                    s_fsst_lut.LoadSingleShotTransformed(
                        s_seg.fsst_syms, s_seg.fsst_slens,
                        [](uint64_t sym, uint8_t sl) -> uint8_t {
                            uint8_t u8 = 0u;
                            for (uint32_t j = 0u; j < sl; ++j) {
                                const uint8_t b =
                                    static_cast<uint8_t>((sym >> (j << 3u)) & 0xFFu);
                                u8 += ((b & 0xC0u) != 0x80u) ? 1u : 0u;
                            }
                            return u8;
                        });
                }
            }
        }

        const uint32_t seg_limit = (entry_end < reg_seg_end) ? entry_end : reg_seg_end;
        const uint32_t rem = seg_limit - pos;
        const uint32_t batch = (rem > kBlockThreads) ? kBlockThreads : rem;
        const uint32_t c0 = pos - reg_seg_base;

        if (s_seg.idx_buf == nullptr || s_seg.bytes_len == 0u ||
            ((kCharLen || s_seg.is_dict_fsst != 0u) && s_seg.seg_bytes == nullptr)) {
            if (tid < batch) {
                d_dict_len[pos + tid] = 0u;
            }
            pos += batch;
            __syncthreads();
            continue;
        }

        {
            const uint32_t *idx_buf = s_seg.idx_buf;
            if (tid == 0u) {
                s_off[0] = (c0 > 0u) ? ReadOnlyLoadU32(&idx_buf[c0 - 1u]) : 0u;
            }
            if (tid < batch) {
                const uint32_t code = c0 + tid;
                s_off[tid + 1u] = (code < s_seg.num_entries) ? ReadOnlyLoadU32(&idx_buf[code])
                                                             : s_seg.bytes_len;
            }
        }
        __syncthreads();

        if constexpr (!kCharLen) {
            if (tid < batch) {
                const uint32_t code = c0 + tid;
                uint32_t out_len = 0u;
                if (code > 0u && code < s_seg.num_entries && code != s_seg.empty_code) {
                    const uint32_t prev_o = s_off[tid];
                    const uint32_t end_o = s_off[tid + 1u];
                    const uint32_t raw_len =
                        (end_o >= prev_o && end_o <= s_seg.bytes_len) ? (end_o - prev_o) : 0u;
                    if (s_seg.is_dict_fsst != 0u) {
                        if (raw_len > 0u) {
                            out_len = tenzza::tl::FsstMeasureLen(
                                s_seg.seg_bytes, s_seg.bytes_len - end_o, raw_len, s_fsst_lut.slen);
                        }
                    } else {
                        out_len = raw_len;
                    }
                }
                d_dict_len[pos + tid] = out_len;
            }
            __syncthreads();
            pos += batch;
            continue;
        } else {
            uint32_t sub_lo = 0u;
            if (c0 == 0u && batch > 0u) {
                if (tid == 0u) {
                    d_dict_len[pos] = 0u;
                }
                sub_lo = 1u;
            }

            while (sub_lo < batch) {
                const uint32_t off_lo = s_off[sub_lo];
                bool fail = false;
                if (tid >= sub_lo && tid < batch) {
                    const uint32_t prev_o = s_off[tid];
                    const uint32_t next_o = s_off[tid + 1u];
                    const uint32_t code = c0 + tid;
                    const bool ok = (code < s_seg.num_entries) && (next_o >= prev_o) &&
                                    (next_o <= s_seg.bytes_len) && (next_o >= off_lo) &&
                                    ((next_o - off_lo) <= kSmemTileBytes);
                    fail = !ok;
                }
#if defined(TENZZA_GPU_BACKEND_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                {
                    const uint32_t fmask = __ballot_sync(0xFFFFFFFFu, fail);
                    if ((tid & 31u) == 0u) {
                        s_warp_fail[tid >> 5u] = fmask;
                    }
                }
                __syncthreads();
                uint32_t sub_hi = batch;
#pragma unroll
                for (uint32_t w = 0u; w < (kBlockThreads / 32u); ++w) {
                    const uint32_t m = s_warp_fail[w];
                    if (m != 0u) {
                        sub_hi = (w << 5u) + static_cast<uint32_t>(__ffs(static_cast<int>(m)) - 1);
                        break;
                    }
                }
#else
                if (tid == 0u) s_warp_fail[0] = batch;
                __syncthreads();
                if (fail) atomicMin(&s_warp_fail[0], tid);
                __syncthreads();
                const uint32_t sub_hi = s_warp_fail[0];
#endif

                if (sub_hi <= sub_lo) {
                    if (tid == 0u) {
                        d_dict_len[pos + sub_lo] =
                            CountLocalDictEntryCharLenSlowDev(&s_seg, c0 + sub_lo, s_fsst_lut.slen);
                    }
                    __syncthreads();
                    sub_lo += 1u;
                    continue;
                }

                const uint32_t off_hi = s_off[sub_hi];
                const uint32_t span_bytes = off_hi - off_lo;
                uint32_t pad = 0u;
                if (span_bytes > 0u) {
                    const uint8_t *base_ptr = s_seg.seg_bytes + (s_seg.bytes_len - off_hi);
                    pad = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(base_ptr) & 15u);
                    const uint32_t lead_raw = (16u - pad) & 15u;
                    const uint32_t lead = (lead_raw < span_bytes) ? lead_raw : span_bytes;
                    if (tid < lead) {
                        s_bytes.buf[pad + tid] = base_ptr[tid];
                    }
                    const uint32_t rem_bytes = span_bytes - lead;
                    const uint32_t n16 = rem_bytes >> 4u;
                    const uint4 *src16 = reinterpret_cast<const uint4 *>(base_ptr + lead);
                    uint4 *dst16 = reinterpret_cast<uint4 *>(s_bytes.buf + pad + lead);
                    for (uint32_t w = tid; w < n16; w += kBlockThreads) {
                        dst16[w] = StreamLoadU4(&src16[w]);
                    }
                    const uint32_t tail_off = lead + (n16 << 4u);
                    const uint32_t tail_len = span_bytes - tail_off;
                    if (tid < tail_len) {
                        s_bytes.buf[pad + tail_off + tid] = base_ptr[tail_off + tid];
                    }
                }
                __syncthreads();

                const uint32_t k = sub_lo + tid;
                if (k < sub_hi) {
                    const uint32_t code = c0 + k;
                    uint32_t clen = 0u;
                    if (code > 0u && code < s_seg.num_entries && code != s_seg.empty_code) {
                        const uint32_t prev_o = s_off[k];
                        const uint32_t end_o = s_off[k + 1u];
                        const uint32_t len = (end_o >= prev_o) ? (end_o - prev_o) : 0u;
                        if (len > 0u) {
                            clen = (s_seg.is_dict_fsst != 0u)
                                       ? tenzza::tl::FsstMeasureUtf8Len(
                                             s_bytes.buf, pad + (off_hi - end_o), len,
                                             s_fsst_lut.slen)
                                       : FastCountUtf8SmemSwar(s_bytes.buf, pad + (off_hi - end_o),
                                                               len);
                        }
                    }
                    d_dict_len[pos + k] = clen;
                }
                __syncthreads();
                sub_lo = sub_hi;
            }
            pos += batch;
        }
    }
}


// ---------------------------------------------------------------------------
// 2-Pass Single-Key 100%-LocalDict Entry-Weight COUNT(*) Fast Path
// ---------------------------------------------------------------------------

__launch_bounds__(256, 4)
__global__ void LocalDictCountByEntryKernel(
    GaggDeviceCol key_col, const uint64_t *global_filter, const uint32_t *d_active_rows_or_null,
    uint64_t num_rows, uint32_t total_entries, uint64_t *d_entry_cnt, uint32_t *d_entry_rep) {
    constexpr uint32_t kCombSlots = 256u;
    constexpr uint32_t kCombMask = kCombSlots - 1u;
    __shared__ uint32_t s_slot[kCombSlots];
    __shared__ uint64_t s_cnt[kCombSlots];
    const uint32_t tid = threadIdx.x;
    s_slot[tid] = kEmptyRowId;
    s_cnt[tid] = 0ULL;
    __syncthreads();

    const GaggFlexVarcharRef &fref = *key_col.d_flex;
    VNativeSegSlot seg{};
    uint64_t row_begin = 0ULL;
    uint64_t row_end = 0ULL;
    ComputeBlockRowChunk(num_rows, row_begin, row_end);

    auto flush_run = [&](uint32_t eid, uint64_t run) {
        if (run == 0ULL) return;
        const uint32_t cs = (eid ^ (eid >> 8u)) & kCombMask;
        uint32_t cur = *reinterpret_cast<const volatile uint32_t *>(&s_slot[cs]);
        if (cur == kEmptyRowId) {
            const uint32_t prev = atomicCAS(&s_slot[cs], kEmptyRowId, eid);
            cur = (prev == kEmptyRowId) ? eid : prev;
        }
        if (cur == eid) AtomicAddU64(&s_cnt[cs], run);
        else AtomicAddU64(&d_entry_cnt[eid], run);
    };

    uint32_t prev_eid = kEmptyRowId;
    uint64_t prev_run = 0ULL;
    for (uint64_t i = row_begin + tid; i < row_end; i += kBlockThreads) {
        const uint32_t r = d_active_rows_or_null ? d_active_rows_or_null[i] : static_cast<uint32_t>(i);
        if (global_filter != nullptr && !RowIsValid(global_filter, r)) continue;
        uint64_t ur = static_cast<uint64_t>(r);
        uint32_t eid = total_entries;
        if (RemapFlexStrRow(fref.flex, ur)) {
            if (seg.seg_idx == 0xFFFFFFFFu || ur < seg.row_start || ur >= seg.row_end) {
                (void)ReloadVNativeSegSlotDev(fref, ur, seg);
            }
            if (seg.seg_idx != 0xFFFFFFFFu && seg.IsLocalDict() != 0u && seg.seg_base != 0xFFFFFFFFu) {
                const uint32_t r_in_seg = static_cast<uint32_t>(ur - seg.row_start);
                if (tenzza::tl::ValidityBitIsValid(seg.ValidKind(), seg.vwords, r_in_seg)) {
                    const uint32_t code =
                        tenzza::tl::UnpackBitpackedU32(seg.packed, r_in_seg, seg.BitWidth());
                    if (code != 0u && code < seg.num_entries) {
                        eid = seg.seg_base + code;
                    }
                }
            }
        }
        if (eid == prev_eid) {
            ++prev_run;
        } else {
            if (prev_run != 0ULL) flush_run(prev_eid, prev_run);
            if (*reinterpret_cast<const volatile uint32_t *>(&d_entry_rep[eid]) == kEmptyRowId) {
                (void)atomicCAS(&d_entry_rep[eid], kEmptyRowId, r);
            }
            prev_eid = eid;
            prev_run = 1ULL;
        }
    }
    if (prev_run != 0ULL) flush_run(prev_eid, prev_run);
    __syncthreads();
    const uint32_t sl = s_slot[tid];
    const uint64_t c = s_cnt[tid];
    if (sl != kEmptyRowId && c != 0ULL) AtomicAddU64(&d_entry_cnt[sl], c);
}

__global__ void LocalDictMergeWeightedEntriesKernel(
    GaggKeySet keys, const uint64_t *d_dict_h64, uint32_t total_entries,
    const uint64_t *d_entry_cnt, const uint32_t *d_entry_rep, uint64_t *d_entries,
    uint64_t *d_slot_cnt, uint64_t cap_mask, uint64_t max_probe, uint32_t *d_need_grow) {
    const uint32_t num_slots = total_entries + 1u;
    const uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t eid = blockIdx.x * blockDim.x + threadIdx.x; eid < num_slots; eid += stride) {
        if (*reinterpret_cast<const volatile uint32_t *>(d_need_grow) != 0u) return;
        const uint64_t w = d_entry_cnt[eid];
        if (w == 0ULL) continue;
        const uint32_t r = d_entry_rep[eid];
        if (r == kEmptyRowId) continue;
        uint64_t h64 = 0ULL;
        if (eid == total_entries) {
            h64 = CombineHash64(0x243F6A8885A308D3ULL, 0xD1B54A32D192ED03ULL);
        } else if (d_dict_h64 != nullptr) {
            h64 = CombineHash64(0x243F6A8885A308D3ULL, ReadOnlyLoadU64(&d_dict_h64[eid]));
        } else {
            h64 = HashKeyTuple(keys, r);
        }
        if (h64 == 0ULL) h64 = 1ULL;
        const uint32_t tag = static_cast<uint32_t>(h64 >> 32u);
        const uint64_t desired = (static_cast<uint64_t>(tag) << 32u) | static_cast<uint64_t>(r);
        uint32_t matched = kEmptyRowId;
        for (uint64_t step = 0ULL; step < max_probe; ++step) {
            const uint64_t sl = (h64 + step) & cap_mask;
            uint64_t cur = AtomicLoadU64(&d_entries[sl]);
            if (cur == kEmptyEntryU64) {
                const uint64_t prev = AtomicCasU64(&d_entries[sl], kEmptyEntryU64, desired);
                if (prev == kEmptyEntryU64) {
                    matched = static_cast<uint32_t>(sl);
                    break;
                }
                cur = prev;
            }
            const uint32_t ctag = static_cast<uint32_t>(cur >> 32u);
            const uint32_t crow = static_cast<uint32_t>(cur & 0xFFFFFFFFULL);
            if (ctag == tag && (crow == r || KeyTuplesEqual(keys, crow, r))) {
                matched = static_cast<uint32_t>(sl);
                break;
            }
        }
        if (matched == kEmptyRowId) {
            atomicOr(d_need_grow, 1u);
            return;
        }
        AtomicAddU64(&d_slot_cnt[matched], w);
    }
}

__global__ void LocalDictCountAndCompactSlotsKernel(
    const uint64_t *d_entries, const uint64_t *d_slot_cnt, uint64_t cap,
    uint32_t *d_rep_rows_or_null, uint64_t *d_counts_out_or_null, uint32_t *d_cursor) {
    __shared__ uint32_t s_scan[kBlockThreads];
    __shared__ uint32_t s_chunk[17];
    __shared__ uint32_t s_base;
    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t base = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; base < cap;
         base += block_stride) {
        const uint64_t sl = base + tid;
        const uint64_t ent = (sl < cap) ? d_entries[sl] : kEmptyEntryU64;
        const bool active = (sl < cap) && (ent != kEmptyEntryU64);
        const uint32_t g = BlockCompactAlloc256(active ? 1u : 0u, d_cursor, s_scan, s_chunk, s_base);
        if (active && d_rep_rows_or_null != nullptr) {
            d_rep_rows_or_null[g] = static_cast<uint32_t>(ent & 0xFFFFFFFFULL);
            d_counts_out_or_null[g] = d_slot_cnt[sl];
        }
    }
}


} // namespace

int32_t TryRunLocalDictPureCountStar(const GaggResolvedContext &ctx,
                                            const TenzzaAggPlanDesc *plan,
                                            TenzzaAggResultDesc *result, int32_t device_id,
                                            ScratchBudgetTracker &tracker, int32_t variant_tag,
                                            bool &handled_out) {
    handled_out = false;
    if (ctx.active_row_count == 0ULL || ctx.keys.num_keys != 1u ||
        !IsPureFusedCountStar(ctx.aggs)) {
        return TENZZA_AGG_OK;
    }
    if (ctx.keys.cols[0].is_flex_varchar != 1u || ctx.keys.cols[0].d_flex == nullptr ||
        ctx.key_host_vnative[0] == nullptr) {
        return TENZZA_AGG_OK;
    }
    const uint32_t num_segs = ctx.key_host_vnative[0]->num_segs;
    const uint32_t total_entries = ctx.key_ephemeral_total_entries[0];
    if (num_segs == 0u || ctx.key_ephemeral_num_ld_segs[0] != num_segs ||
        total_entries == 0u || total_entries > 2097152u ||
        ctx.key_ephemeral_hashes_deferred[0] ||
        static_cast<uint64_t>(total_entries) > ctx.active_row_count * 2ULL) {
        return TENZZA_AGG_OK;
    }

    const size_t num_slots = static_cast<size_t>(total_entries) + 1u;
    DeviceBuf d_entry_cnt, d_entry_rep;
    StreamSyncGuard p1_guard;
    if (!d_entry_cnt.Alloc(num_slots * sizeof(uint64_t), &tracker) ||
        !d_entry_rep.Alloc(num_slots * sizeof(uint32_t), &tracker)) {
        return TENZZA_AGG_OK;
    }

    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(tenzza::runtime::arena_pool::ExecLane::FAST, 4096u, device_id);
    if (!sc || !sc.Ensure(4096u, 4096u, device_id)) return TENZZA_AGG_ERR_DEVICE_ALLOC;
    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream, ctx.caller_stream)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;

    p1_guard.Arm(stream);
    if (HipFail(hipMemsetAsync(d_entry_cnt.ptr, 0, num_slots * sizeof(uint64_t), stream)) ||
        HipFail(hipMemsetAsync(d_entry_rep.ptr, 0xFF, num_slots * sizeof(uint32_t), stream))) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    const uint32_t p1_grid = std::min<uint32_t>(
        kInsertMaxBlocks, std::max<uint32_t>(1u, GridBlocksFor(ctx.active_row_count)));
    LocalDictCountByEntryKernel<<<p1_grid, kBlockThreads, 0, stream>>>(
        ctx.keys.cols[0], ctx.aggs.global_filter, ctx.d_active_rows, ctx.active_row_count,
        total_entries, d_entry_cnt.As<uint64_t>(), d_entry_rep.As<uint32_t>());
    if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;

    const uint64_t max_ht = NextPow2(std::max<uint64_t>(64ULL, static_cast<uint64_t>(num_slots) * 2ULL));
    uint64_t init_ndv =
        (plan->ndv_hint > 0ULL) ? std::min<uint64_t>(plan->ndv_hint, static_cast<uint64_t>(num_slots))
                                : std::min<uint64_t>(static_cast<uint64_t>(num_slots), 4096ULL);
    uint64_t ht_cap = NextPow2(std::max<uint64_t>(64ULL, init_ndv * 2ULL));
    auto *d_flags = reinterpret_cast<uint32_t *>(sc.d_base());

    DeviceBuf d_entries, d_slot_cnt;
    StreamSyncGuard merge_guard;
    uint32_t out_groups = 0u;
    for (;;) {
        if (!d_entries.Alloc(static_cast<size_t>(ht_cap) * sizeof(uint64_t), &tracker) ||
            !d_slot_cnt.Alloc(static_cast<size_t>(ht_cap) * sizeof(uint64_t), &tracker)) {
            return TENZZA_AGG_ERR_DEVICE_ALLOC;
        }
        merge_guard.Arm(stream);
        if (HipFail(hipMemsetAsync(d_entries.ptr, 0xFF,
                                   static_cast<size_t>(ht_cap) * sizeof(uint64_t), stream)) ||
            HipFail(hipMemsetAsync(d_slot_cnt.ptr, 0,
                                   static_cast<size_t>(ht_cap) * sizeof(uint64_t), stream)) ||
            HipFail(hipMemsetAsync(d_flags, 0, sizeof(uint32_t) * 2u, stream))) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        const uint64_t max_probe = (ht_cap >= max_ht) ? ht_cap : std::min<uint64_t>(ht_cap, 128ULL);
        const uint32_t mgrid = std::max<uint32_t>(1u, GridBlocksFor(num_slots));
        LocalDictMergeWeightedEntriesKernel<<<mgrid, kBlockThreads, 0, stream>>>(
            ctx.keys, ctx.key_ephemeral_dict_h64[0], total_entries, d_entry_cnt.As<uint64_t>(),
            d_entry_rep.As<uint32_t>(), d_entries.As<uint64_t>(), d_slot_cnt.As<uint64_t>(),
            ht_cap - 1ULL, max_probe, &d_flags[0]);
        LocalDictCountAndCompactSlotsKernel<<<std::max<uint32_t>(1u, GridBlocksFor(ht_cap)),
                                              kBlockThreads, 0, stream>>>(
            d_entries.As<uint64_t>(), d_slot_cnt.As<uint64_t>(), ht_cap, nullptr, nullptr,
            &d_flags[1]);
        uint32_t h_f[2] = {0u, 0u};
        if (HipFail(hipGetLastError()) ||
            HipFail(hipMemcpyAsync(sc.h_meta(), d_flags, sizeof(h_f), hipMemcpyDeviceToHost,
                                   stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        merge_guard.Disarm();
        p1_guard.Disarm();
        std::memcpy(h_f, sc.h_meta(), sizeof(h_f));
        ctx.pending_default_stream_work = false;
        if (h_f[0] != 0u) {
            if (ht_cap >= max_ht) return TENZZA_AGG_ERR_OVERFLOW;
            d_entries.Reset();
            d_slot_cnt.Reset();
            ht_cap = std::min<uint64_t>(max_ht, ht_cap << 2u);
            continue;
        }
        out_groups = h_f[1];
        break;
    }

    handled_out = true;
    if (out_groups == 0u) {
        return FinalizeEmptyResult(stream, ctx, variant_tag, result);
    }
    if (static_cast<uint64_t>(out_groups) > result->capacity_groups) {
        result->out_num_groups = out_groups;
        return TENZZA_AGG_ERR_BUFFER_TOO_SMALL;
    }

    DeviceBuf d_rep_rows, d_soa_buf;
    const size_t soa_bytes = EstimateAggSoaBytes(ctx.aggs, out_groups, false);
    if (!d_rep_rows.Alloc(static_cast<size_t>(out_groups) * sizeof(uint32_t), &tracker) ||
        !d_soa_buf.Alloc(soa_bytes, &tracker)) {
        return TENZZA_AGG_ERR_DEVICE_ALLOC;
    }
    BumpAlloc ba(d_soa_buf.As<uint8_t>(), d_soa_buf.bytes);
    AggSoaSet soa{};
    if (!AllocAndInitAggSoa(ctx.aggs, out_groups, ba, stream, soa, false)) {
        return TENZZA_AGG_ERR_DEVICE_ALLOC;
    }
    if (HipFail(hipMemsetAsync(&d_flags[1], 0, sizeof(uint32_t), stream))) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    StreamSyncGuard compact_guard;
    compact_guard.Arm(stream);
    LocalDictCountAndCompactSlotsKernel<<<std::max<uint32_t>(1u, GridBlocksFor(ht_cap)),
                                          kBlockThreads, 0, stream>>>(
        d_entries.As<uint64_t>(), d_slot_cnt.As<uint64_t>(), ht_cap, d_rep_rows.As<uint32_t>(),
        soa.ptrs[0].u64_a, &d_flags[1]);
    if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;

    const int32_t mrc = MaterializeFinalOutputs(stream, sc.h_meta(), ctx, out_groups,
                                                d_rep_rows.As<uint32_t>(), soa, nullptr, false,
                                                result, tracker);
    if (mrc != TENZZA_AGG_OK) return mrc;
    compact_guard.Disarm();
    result->executed_variant = variant_tag;
    result->spill_triggered = 0u;
    result->partitions_processed = 0u;
    return TENZZA_AGG_OK;
}


int32_t RunA3CompressedPreAgg(const GaggResolvedContext &ctx, const TenzzaAggPlanDesc *plan,
                              TenzzaAggResultDesc *result, int32_t device_id,
                              ScratchBudgetTracker &tracker) {
    bool any_seg_has_null = false;
    for (uint32_t k = 0u; k < plan->num_keys; ++k) {
        if (plan->keys[k].seg_has_null != 0u) any_seg_has_null = true;
    }
    const bool has_rle = (plan->num_keys > 0u && plan->keys[0].d_rle_run_lengths_or_null != nullptr &&
                          plan->keys[0].rle_num_runs > 0ULL);

    // Strictly !seg_has_null-gated RLE shortcut!
    if (any_seg_has_null) {
        if (has_rle && ctx.row_count == plan->keys[0].rle_num_runs) {
            // Verify whether input is compact-run-only (cannot safely expand per-row NULLs).
            DefaultStreamFence fence;
            auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(tenzza::runtime::arena_pool::ExecLane::FAST, 4096u,
                                                           device_id);
            if (!sc || !sc.Ensure(4096u, 256u, device_id)) return TENZZA_AGG_ERR_DEVICE_ALLOC;
            if (!fence.Wait(sc.stream())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            auto *d_sum = reinterpret_cast<uint64_t *>(sc.d_base());
            if (HipFail(hipMemsetAsync(d_sum, 0, sizeof(uint64_t), sc.stream()))) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
            SumU32ToU64Kernel<<<std::max<uint32_t>(1u, GridBlocksFor(plan->keys[0].rle_num_runs)),
                                kBlockThreads, 0, sc.stream()>>>(
                plan->keys[0].d_rle_run_lengths_or_null, plan->keys[0].rle_num_runs, d_sum);
            uint64_t h_sum = 0ULL;
            if (HipFail(hipGetLastError()) ||
                HipFail(hipMemcpyAsync(sc.h_meta(), d_sum, sizeof(uint64_t), hipMemcpyDeviceToHost,
                                       sc.stream())) ||
                HipFail(hipStreamSynchronize(sc.stream()))) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
            std::memcpy(&h_sum, sc.h_meta(), sizeof(uint64_t));
            sc.Release();
            if (h_sum > ctx.row_count) return TENZZA_AGG_ERR_UNSUPPORTED;
        }
        // Clean fallback to A4 on flat rows with exact per-row NULL validity!
        return RunA4GlobalHash(ctx, plan, result, device_id, tracker);
    }

    bool any_filter = (plan->d_global_filter_bitmask_or_null != nullptr);
    for (uint32_t a = 0u; a < plan->num_aggs; ++a) {
        if (ctx.aggs.aggs[a].has_filter != 0u) any_filter = true;
    }

    if (has_rle && !any_filter && !ctx.has_any_distinct) {
        const uint64_t num_runs = plan->keys[0].rle_num_runs;
        const uint32_t *d_lens = plan->keys[0].d_rle_run_lengths_or_null;
        const bool compact_runs = (ctx.row_count == num_runs);

        size_t scan_temp = 0u;
        if (!compact_runs) {
            if (HipFail(tenzza::runtime::prim::ExclusiveSum(nullptr, scan_temp, d_lens,
                                                    static_cast<uint32_t *>(nullptr),
                                                    static_cast<size_t>(num_runs + 1ULL),
                                                    nullptr))) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
        }
        uint64_t ht_cap = NextPow2(std::max<uint64_t>(64ULL, num_runs * 2ULL));
        const size_t need_dev =
            AlignUp(static_cast<size_t>(ht_cap) * sizeof(uint64_t)) +
            AlignUp(static_cast<size_t>(ht_cap) * sizeof(uint32_t) * 2u) +
            AlignUp(static_cast<size_t>(num_runs + 1ULL) * sizeof(uint32_t) * 2u) +
            AlignUp(scan_temp == 0u ? kScratchAlign : scan_temp) +
            EstimateAggSoaBytes(ctx.aggs, num_runs, false) + 4096u;
        const auto lane = (need_dev > tenzza::runtime::arena_pool::kFastSlotMaxResidentBytes)
                              ? tenzza::runtime::arena_pool::ExecLane::HEAVY
                              : tenzza::runtime::arena_pool::ExecLane::FAST;
        DefaultStreamFence fence;
        auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(lane, need_dev, device_id);
        if (!sc || !sc.Ensure(need_dev, 4096u, device_id)) return TENZZA_AGG_ERR_DEVICE_ALLOC;
        hipStream_t stream = sc.stream();
        if (!fence.Wait(stream)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        tracker.RecordUsed(tracker.current_bytes + need_dev);

        BumpAlloc ba(sc.d_base(), sc.d_cap());
        uint32_t *d_run_starts = nullptr;
        if (!compact_runs) {
            auto *d_len_pad = ba.Alloc<uint32_t>(num_runs + 1ULL);
            d_run_starts = ba.Alloc<uint32_t>(num_runs + 1ULL);
            void *d_temp = ba.AllocBytes(scan_temp == 0u ? kScratchAlign : scan_temp);
            if (!d_len_pad || !d_run_starts || !d_temp) return TENZZA_AGG_ERR_DEVICE_ALLOC;
            if (HipFail(hipMemcpyAsync(d_len_pad, d_lens, num_runs * sizeof(uint32_t),
                                       hipMemcpyDeviceToDevice, stream)) ||
                HipFail(hipMemsetAsync(d_len_pad + num_runs, 0, sizeof(uint32_t), stream))) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
            size_t tmp = scan_temp;
            if (HipFail(tenzza::runtime::prim::ExclusiveSum(d_temp, tmp, d_len_pad, d_run_starts,
                                                    static_cast<size_t>(num_runs + 1ULL),
                                                    stream))) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
            uint32_t total_len = 0u;
            if (HipFail(hipMemcpyAsync(sc.h_meta(), d_run_starts + num_runs, sizeof(uint32_t),
                                       hipMemcpyDeviceToHost, stream)) ||
                HipFail(hipStreamSynchronize(stream))) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
            std::memcpy(&total_len, sc.h_meta(), sizeof(uint32_t));
            if (static_cast<uint64_t>(total_len) != ctx.row_count) {
                sc.Release();
                return RunA4GlobalHash(ctx, plan, result, device_id, tracker);
            }
        }

        auto *d_entries = ba.Alloc<uint64_t>(ht_cap);
        auto *d_slot_gid = ba.Alloc<uint32_t>(ht_cap);
        auto *d_rep_rows = ba.Alloc<uint32_t>(num_runs);
        auto *d_run_slots = ba.Alloc<uint32_t>(num_runs);
        auto *d_flags = ba.Alloc<uint32_t>(3u); // [0]=grow, [1]=num_groups, [2]=overflow
        if (!d_entries || !d_slot_gid || !d_rep_rows || !d_run_slots || !d_flags) {
            return TENZZA_AGG_ERR_DEVICE_ALLOC;
        }
        if (HipFail(hipMemsetAsync(d_entries, 0xFF, ht_cap * sizeof(uint64_t), stream)) ||
            HipFail(hipMemsetAsync(d_flags, 0, sizeof(uint32_t) * 3u, stream))) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }

        A3InsertRleRunsKernel<<<std::max<uint32_t>(1u, GridBlocksFor(num_runs)), kBlockThreads, 0,
                                stream>>>(ctx.keys, d_lens, d_run_starts, num_runs, d_entries,
                                          ht_cap - 1ULL, d_run_slots, &d_flags[0]);
        if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;

        A3CompactSlotsKernel<<<std::max<uint32_t>(1u, GridBlocksFor(ht_cap)), kBlockThreads, 0,
                               stream>>>(d_entries, ht_cap, d_slot_gid, d_rep_rows, &d_flags[1]);
        if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;

        uint32_t h_flags[3] = {0u, 0u, 0u};
        if (HipFail(hipMemcpyAsync(sc.h_meta(), d_flags, sizeof(uint32_t) * 2u,
                                   hipMemcpyDeviceToHost, stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        std::memcpy(h_flags, sc.h_meta(), sizeof(uint32_t) * 2u);
        if (h_flags[0] != 0u) {
            sc.Release();
            return RunA4GlobalHash(ctx, plan, result, device_id, tracker);
        }
        const uint64_t out_groups = h_flags[1];
        if (out_groups == 0ULL) {
            return FinalizeEmptyResult(stream, ctx, TENZZA_AGG_VARIANT_A3_COMPRESSED_PREAGG, result);
        }
        if (out_groups > result->capacity_groups) {
        result->out_num_groups = out_groups;
        return TENZZA_AGG_ERR_BUFFER_TOO_SMALL;
    }

        AggSoaSet soa{};
        if (!AllocAndInitAggSoa(ctx.aggs, out_groups, ba, stream, soa, /*alloc_welford=*/false)) {
            return TENZZA_AGG_ERR_DEVICE_ALLOC;
        }
        A3RleWeightedAggKernel<<<std::max<uint32_t>(1u, GridBlocksFor(num_runs)), kBlockThreads, 0,
                                 stream>>>(ctx.aggs, d_lens, d_run_starts, num_runs, d_run_slots,
                                           d_slot_gid, soa, &d_flags[2]);
        if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;

        if (ctx.has_any_var) {
            A3RleVariancePass2Kernel<<<std::max<uint32_t>(1u, GridBlocksFor(num_runs)),
                                       kBlockThreads, 0, stream>>>(
                ctx.aggs, d_lens, d_run_starts, num_runs, d_run_slots, d_slot_gid, soa);
            if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }

        const int32_t mrc = MaterializeFinalOutputs(stream, sc.h_meta(), ctx, out_groups, d_rep_rows,
                                                    soa, nullptr, /*use_welford_soa=*/false, result,
                                                    tracker, &d_flags[2]);
        if (mrc != TENZZA_AGG_OK) return mrc;
        result->executed_variant = TENZZA_AGG_VARIANT_A3_COMPRESSED_PREAGG;
        result->spill_triggered = 0u;
        result->partitions_processed = 0u;
        return TENZZA_AGG_OK;
    }

    // LocalDict dense code pre-aggregation (when single integer/code key domain <= 4096).
    return RunDenseDirectSlotPath(ctx, plan, result, device_id, tracker, /*max_domain=*/4096u,
                                  TENZZA_AGG_VARIANT_A3_COMPRESSED_PREAGG,
                                  /*use_smem_replicated=*/false);
}


bool MaterializeDeferredLocalDictHashes(hipStream_t stream, const GaggResolvedContext &ctx,
                                        uint32_t key_idx) {
    if (key_idx >= ctx.keys.num_keys) return false;
    const auto *vn_host = ctx.key_host_vnative[key_idx];
    uint64_t *d_dict_h64 = ctx.key_ephemeral_dict_h64_mut[key_idx];
    const uint32_t *d_ld_seg_ids = ctx.key_ephemeral_ld_seg_ids[key_idx];
    const uint32_t *d_ld_prefix = ctx.key_ephemeral_ld_prefix[key_idx];
    const uint32_t num_ld_segs = ctx.key_ephemeral_num_ld_segs[key_idx];
    const uint32_t total_entries = ctx.key_ephemeral_total_entries[key_idx];
    if (!vn_host || !d_dict_h64 || !d_ld_seg_ids || !d_ld_prefix || num_ld_segs == 0u ||
        total_entries == 0u) {
        return false;
    }
    static const bool s_carve_f = []() {
        tenzzaPreferMaxSharedCarveout(ComputeEphemeralLocalDictHashesKernel<false>);
        return true;
    }();
    (void)s_carve_f;
    const auto vn_view = tenzza::storage::internal::MakeVNativeColView(*vn_host);
    const uint32_t sgrid = std::min<uint32_t>(
        kInsertMaxBlocks * 4u, std::max<uint32_t>(1u, (total_entries + 63u) / 64u));
    ComputeEphemeralLocalDictHashesKernel<false><<<sgrid, kEphemHashBlockThreads, 0, stream>>>(
        vn_view, d_ld_seg_ids, d_ld_prefix, num_ld_segs, total_entries, d_dict_h64,
        EphemLocalDictCmsParams{});
    return !HipFail(hipGetLastError());
}

bool MaterializeDeferredLocalDictHashesAndCms(hipStream_t stream, const GaggResolvedContext &ctx,
                                              uint32_t key_idx,
                                              const EphemLocalDictCmsParams &cms) {
    if (key_idx >= ctx.keys.num_keys) return false;
    const auto *vn_host = ctx.key_host_vnative[key_idx];
    uint64_t *d_dict_h64 = ctx.key_ephemeral_dict_h64_mut[key_idx];
    const uint32_t *d_ld_seg_ids = ctx.key_ephemeral_ld_seg_ids[key_idx];
    const uint32_t *d_ld_prefix = ctx.key_ephemeral_ld_prefix[key_idx];
    const uint32_t num_ld_segs = ctx.key_ephemeral_num_ld_segs[key_idx];
    const uint32_t total_entries = ctx.key_ephemeral_total_entries[key_idx];
    if (!vn_host || !d_dict_h64 || !d_ld_seg_ids || !d_ld_prefix || num_ld_segs == 0u ||
        total_entries == 0u || !cms.d_local_weights || !cms.d_cms || !cms.d_hh_slots ||
        !cms.d_hh_hash || !cms.d_hh_lb || !cms.d_hh_occupied || !cms.d_special) {
        return false;
    }
    static const bool s_carve_t = []() {
        tenzzaPreferMaxSharedCarveout(ComputeEphemeralLocalDictHashesKernel<true>);
        return true;
    }();
    (void)s_carve_t;
    const auto vn_view = tenzza::storage::internal::MakeVNativeColView(*vn_host);
    const uint32_t sgrid = std::min<uint32_t>(
        kInsertMaxBlocks * 4u, std::max<uint32_t>(1u, (total_entries + 63u) / 64u));
    ComputeEphemeralLocalDictHashesKernel<true><<<sgrid, kEphemHashBlockThreads, 0, stream>>>(
        vn_view, d_ld_seg_ids, d_ld_prefix, num_ld_segs, total_entries, d_dict_h64, cms);
    return !HipFail(hipGetLastError());
}


bool LaunchComputeEphemeralLocalDictHashes(hipStream_t stream,
                                           const tenzza::storage::internal::VNativeColView &vn,
                                           const uint32_t *d_ld_seg_ids,
                                           const uint32_t *d_ld_prefix, uint32_t local_dict_segs,
                                           uint32_t total_entries, uint64_t *d_dict_h64) {
    static const bool s_carve0 = []() {
        tenzzaPreferMaxSharedCarveout(ComputeEphemeralLocalDictHashesKernel<false>);
        return true;
    }();
    (void)s_carve0;
    const uint32_t hgrid = std::min<uint32_t>(
        kInsertMaxBlocks * 4u,
        std::max<uint32_t>(1u, static_cast<uint32_t>((total_entries + 63u) / 64u)));
    ComputeEphemeralLocalDictHashesKernel<false>
        <<<hgrid, kEphemHashBlockThreads, 0, stream>>>(vn, d_ld_seg_ids, d_ld_prefix,
                                                       local_dict_segs, total_entries, d_dict_h64,
                                                       EphemLocalDictCmsParams{});
    return !HipFail(hipGetLastError());
}

bool LaunchComputeEphemeralLocalDictLens(hipStream_t stream,
                                         const tenzza::storage::internal::VNativeColView &vn,
                                         const uint32_t *d_ld_seg_ids,
                                         const uint32_t *d_ld_prefix, uint32_t local_dict_segs,
                                         uint32_t total_entries, bool is_char_len,
                                         uint32_t *d_dict_len) {
    const uint32_t sgrid = std::min<uint32_t>(
        kInsertMaxBlocks, std::max<uint32_t>(1u, GridBlocksFor(total_entries)));
    if (is_char_len) {
        ComputeEphemeralLocalDictLensKernel<true><<<sgrid, kBlockThreads, 0, stream>>>(
            vn, d_ld_seg_ids, d_ld_prefix, local_dict_segs, total_entries, d_dict_len);
    } else {
        ComputeEphemeralLocalDictLensKernel<false><<<sgrid, kBlockThreads, 0, stream>>>(
            vn, d_ld_seg_ids, d_ld_prefix, local_dict_segs, total_entries, d_dict_len);
    }
    return !HipFail(hipGetLastError());
}

// ---------------------------------------------------------------------------
// Zero-Decode GPU RLE/CONST Weighted (run_val, run_len) Aggregation over
// Resident TENZZA_STORAGE_FIXED_COMP_REF Columns (Ungrouped A0 & Grouped 1-Key)
// ---------------------------------------------------------------------------

namespace {

namespace fcs = tenzza::storage::internal;
namespace fcc = tenzza::common::storage_views::fixed_comp;
namespace sem = tenzza::runtime::semantics;

constexpr uint32_t kRleConstChunkRows = 65536u;
constexpr uint32_t kRleMixedTileRows = 256u;
constexpr uint64_t kRleNoRow = 0xFFFFFFFFFFFFFFFFULL;
constexpr uint64_t kRleEmptyHtKey = 0xFFFFFFFFFFFFFFFFULL;

struct RleAggWorkSpec {
    int32_t agg_op = TENZZA_AGG_OP_COUNT_STAR;
    int32_t val_dtype = TENZZA_DTYPE_I64;
    int32_t out_dtype = TENZZA_DTYPE_I64;
    uint8_t is_int_avg = 0u, same_as_key = 0u, has_val_col = 0u, _pad = 0u;
    const uint64_t *agg_filter = nullptr;
    fcs::FixedCompCursorView val_fc{};
    AggSoaPtrs soa{};
    void *dst_data = nullptr;
    uint64_t *dst_valid = nullptr;
};

__host__ __device__ __forceinline__ bool IsRleWeightedSupportedOp(int32_t op) {
    return op == TENZZA_AGG_OP_COUNT_STAR || op == TENZZA_AGG_OP_COUNT ||
           op == TENZZA_AGG_OP_SUM_I128 || op == TENZZA_AGG_OP_SUM_CHECKED_I128 ||
           op == TENZZA_AGG_OP_SUM_F64 || op == TENZZA_AGG_OP_AVG ||
           op == TENZZA_AGG_OP_AVG_CHECKED_I128 || op == TENZZA_AGG_OP_MIN ||
           op == TENZZA_AGG_OP_MAX || op == TENZZA_AGG_OP_ANY_VALUE ||
           op == TENZZA_AGG_OP_BIT_AND || op == TENZZA_AGG_OP_BIT_OR || op == TENZZA_AGG_OP_BIT_XOR;
}

__host__ __device__ __forceinline__ bool IsRleIntSumOp(int32_t op, uint8_t is_int_avg) {
    return op == TENZZA_AGG_OP_SUM_I128 || op == TENZZA_AGG_OP_SUM_CHECKED_I128 ||
           ((op == TENZZA_AGG_OP_AVG || op == TENZZA_AGG_OP_AVG_CHECKED_I128) && is_int_avg != 0u);
}

__host__ __device__ __forceinline__ bool IsRleFloatSumOp(int32_t op, uint8_t is_int_avg) {
    return op == TENZZA_AGG_OP_SUM_F64 ||
           ((op == TENZZA_AGG_OP_AVG || op == TENZZA_AGG_OP_AVG_CHECKED_I128) && is_int_avg == 0u);
}

__device__ __forceinline__ uint64_t RleAtomicXorU64(uint64_t *addr, uint64_t val) {
    return static_cast<uint64_t>(atomicXor(reinterpret_cast<unsigned long long *>(addr),
                                           static_cast<unsigned long long>(val)));
}

__device__ __forceinline__ uint64_t DecodeFixedCompCanonical64(uint64_t raw, uint8_t w,
                                                               uint8_t is_signed, int32_t dt) {
    raw = fcs::cursor_detail::MaskWidthBits(raw, w);
    if (dt == TENZZA_DTYPE_F32) return raw & 0xFFFFFFFFULL;
    if (dt == TENZZA_DTYPE_F64) return raw;
    const int64_t ext = fcc::ExtendFixedRaw(raw, w, is_signed);
    if (dt == TENZZA_DTYPE_BOOL) return (ext != 0LL) ? 1ULL : 0ULL;
    if (IsSignedIntDType(dt)) return static_cast<uint64_t>(ext);
    const uint64_t u = static_cast<uint64_t>(ext);
    if (dt == TENZZA_DTYPE_U8) return u & 0xFFULL;
    if (dt == TENZZA_DTYPE_U16) return u & 0xFFFFULL;
    return (dt == TENZZA_DTYPE_U32) ? (u & 0xFFFFFFFFULL) : u;
}

__device__ __forceinline__ uint64_t CanonicalKey64ForGroup(int32_t kdt, uint64_t vb) {
    if (kdt == TENZZA_DTYPE_F32) return sem::FloatTotalOrderKey(sem::BitsToFloat(static_cast<uint32_t>(vb)));
    if (kdt == TENZZA_DTYPE_F64) return sem::DoubleTotalOrderKey(sem::BitsToDouble(vb));
    return vb;
}

__device__ __forceinline__ sem::SignedI128 Canonical64ToI128(int32_t dt, uint64_t vb) {
    return IsSignedIntDType(dt) ? sem::MakeI128FromI64(static_cast<int64_t>(vb)) : sem::SignedI128{vb, 0LL};
}

__device__ __forceinline__ double Canonical64ToDouble(int32_t dt, uint64_t vb) {
    if (dt == TENZZA_DTYPE_F32) return static_cast<double>(sem::BitsToFloat(static_cast<uint32_t>(vb)));
    if (dt == TENZZA_DTYPE_F64) return sem::BitsToDouble(vb);
    return IsSignedIntDType(dt) ? static_cast<double>(static_cast<int64_t>(vb)) : static_cast<double>(vb);
}

__device__ __forceinline__ void EncodeRleOrderKey64(int32_t dt, uint64_t vb, uint64_t fr, uint64_t &ord, uint64_t &tag) {
    tag = 1ULL;
    if (dt == TENZZA_DTYPE_I8) ord = tenzza::expr::inlined::SignedOrderBits<uint8_t>(static_cast<int8_t>(vb));
    else if (dt == TENZZA_DTYPE_I16) ord = tenzza::expr::inlined::SignedOrderBits<uint16_t>(static_cast<int16_t>(vb));
    else if (dt == TENZZA_DTYPE_I32) ord = tenzza::expr::inlined::SignedOrderBits<uint32_t>(static_cast<int32_t>(vb));
    else if (dt == TENZZA_DTYPE_I64) ord = tenzza::expr::inlined::SignedOrderBits<uint64_t>(static_cast<int64_t>(vb));
    else if (dt == TENZZA_DTYPE_U8) ord = vb & 0xFFULL;
    else if (dt == TENZZA_DTYPE_U16) ord = vb & 0xFFFFULL;
    else if (dt == TENZZA_DTYPE_U32) ord = vb & 0xFFFFFFFFULL;
    else if (dt == TENZZA_DTYPE_U64) ord = vb;
    else if (dt == TENZZA_DTYPE_BOOL) ord = (vb != 0ULL) ? 1ULL : 0ULL;
    else if (dt == TENZZA_DTYPE_F32) {
        const float f = sem::BitsToFloat(static_cast<uint32_t>(vb));
        ord = sem::FloatTotalOrderKey(f); tag = sem::MinMaxZeroTag::FromF32(f, fr, 1ULL);
    } else if (dt == TENZZA_DTYPE_F64) {
        const double d = sem::BitsToDouble(vb);
        ord = sem::DoubleTotalOrderKey(d); tag = sem::MinMaxZeroTag::FromF64(d, fr, 1ULL);
    } else ord = 0ULL;
}

__device__ __forceinline__ void StoreRleCanonical64ToDst(void *dst, int32_t dt, uint64_t idx, uint64_t bits) {
    if (dt == TENZZA_DTYPE_I8 || dt == TENZZA_DTYPE_U8 || dt == TENZZA_DTYPE_BOOL) static_cast<uint8_t *>(dst)[idx] = static_cast<uint8_t>(bits);
    else if (dt == TENZZA_DTYPE_I16 || dt == TENZZA_DTYPE_U16) static_cast<uint16_t *>(dst)[idx] = static_cast<uint16_t>(bits);
    else if (dt == TENZZA_DTYPE_I32 || dt == TENZZA_DTYPE_U32) static_cast<uint32_t *>(dst)[idx] = static_cast<uint32_t>(bits);
    else if (dt == TENZZA_DTYPE_I64 || dt == TENZZA_DTYPE_U64) static_cast<uint64_t *>(dst)[idx] = bits;
    else if (dt == TENZZA_DTYPE_F32) static_cast<float *>(dst)[idx] = sem::CanonicalizeNaNF32(sem::BitsToFloat(static_cast<uint32_t>(bits)));
    else if (dt == TENZZA_DTYPE_F64) static_cast<double *>(dst)[idx] = sem::CanonicalizeNaNF64(sem::BitsToDouble(bits));
}

// Loads 64-bit validity of `seg` aligned to global 64-row word `w` (bounds-checked, 0 OOB).
__device__ __forceinline__ uint64_t LoadSegValidWordAligned(const fcs::FixedCompSegDesc &seg,
                                                            const uint64_t *d_valid_bits, uint64_t w) {
    if (seg.encoding == TENZZA_FIXED_SEG_CONST_ALL_NULL || seg.valid_kind == TENZZA_VALID_ALL_NULL) return 0ULL;
    if (seg.valid_kind != TENZZA_VALID_BITMASK || !d_valid_bits) return ~0ULL;
    const uint64_t *sv = d_valid_bits + (seg.valid_off >> 3u);
    const uint64_t nw = (static_cast<uint64_t>(seg.row_count) + 63ULL) >> 6u;
    const uint64_t sw0 = seg.row_start >> 6u;
    const uint32_t sh = static_cast<uint32_t>(seg.row_start & 63ULL);
    if (sh == 0u) { const uint64_t lw = w - sw0; return (lw < nw) ? sv[lw] : 0ULL; }
    uint64_t vw = 0ULL;
    if (w > sw0) { const uint64_t lo = w - sw0 - 1ULL; if (lo < nw) vw |= (sv[lo] >> (64u - sh)); }
    if (w >= sw0) { const uint64_t hi = w - sw0; if (hi < nw) vw |= (sv[hi] << sh); }
    return vw;
}

__device__ __forceinline__ uint64_t RangeWordMask(uint64_t w, uint64_t w0, uint64_t w1,
                                                  uint64_t rb, uint64_t re) {
    uint64_t m = ~0ULL;
    if (w == w0) m &= (~0ULL << static_cast<uint32_t>(rb & 63ULL));
    if (w == w1) { const uint32_t eb = static_cast<uint32_t>(re & 63ULL); if (eb != 0u) m &= ((1ULL << eb) - 1ULL); }
    return m;
}

__device__ __forceinline__ void UpdateFirstRow(uint64_t &fr, uint64_t base, uint64_t bits) {
    if (fr == kRleNoRow) fr = base + static_cast<uint64_t>(__ffsll(static_cast<long long>(bits)) - 1);
}

__device__ inline void CountRangeFilterValidDev(const fcs::FixedCompSegDesc &seg, const uint64_t *sv_bits,
                                                uint64_t rb, uint64_t re, const uint64_t *gfilt, const uint64_t *afilt,
                                                uint64_t &wf, uint64_t &wv, uint64_t &fr) {
    wf = 0ULL; wv = 0ULL; fr = kRleNoRow;
    if (rb >= re) return;
    const bool all_null = (seg.encoding == TENZZA_FIXED_SEG_CONST_ALL_NULL || seg.valid_kind == TENZZA_VALID_ALL_NULL);
    const bool has_v = (!all_null && seg.valid_kind == TENZZA_VALID_BITMASK && sv_bits != nullptr);
    if (!gfilt && !afilt) {
        wf = re - rb;
        if (all_null) return;
        if (!has_v) { wv = wf; fr = rb; return; }
        const uint64_t lb = rb - seg.row_start, le = re - seg.row_start, lw0 = lb >> 6u, lw1 = (le - 1ULL) >> 6u;
        const uint64_t *sv = sv_bits + (seg.valid_off >> 3u);
        for (uint64_t lw = lw0; lw <= lw1; ++lw) {
            const uint64_t vw = sv[lw] & RangeWordMask(lw, lw0, lw1, lb, le);
            if (vw != 0ULL) { UpdateFirstRow(fr, seg.row_start + (lw << 6u), vw); wv += static_cast<uint64_t>(__popcll(static_cast<unsigned long long>(vw))); }
        }
        return;
    }
    const uint64_t w0 = rb >> 6u, w1 = (re - 1ULL) >> 6u;
    for (uint64_t w = w0; w <= w1; ++w) {
        uint64_t fw = RangeWordMask(w, w0, w1, rb, re);
        if (gfilt) fw &= gfilt[w];
        if (afilt) fw &= afilt[w];
        if (fw == 0ULL) continue;
        wf += static_cast<uint64_t>(__popcll(static_cast<unsigned long long>(fw)));
        if (!all_null) {
            const uint64_t vw = has_v ? (fw & LoadSegValidWordAligned(seg, sv_bits, w)) : fw;
            if (vw != 0ULL) { UpdateFirstRow(fr, w << 6u, vw); wv += static_cast<uint64_t>(__popcll(static_cast<unsigned long long>(vw))); }
        }
    }
}

__device__ inline void CountRangeKeyValSplitDev(const fcs::FixedCompSegDesc &kseg, const uint64_t *kv_bits,
                                                const fcs::FixedCompSegDesc &vseg, const uint64_t *vv_bits,
                                                uint64_t rb, uint64_t re, const uint64_t *gfilt, const uint64_t *afilt,
                                                uint64_t &w_kv, uint64_t &w_nv, uint64_t &fr_kv, uint64_t &fr_nv) {
    w_kv = 0ULL; w_nv = 0ULL; fr_kv = kRleNoRow; fr_nv = kRleNoRow;
    if (rb >= re || vseg.encoding == TENZZA_FIXED_SEG_CONST_ALL_NULL || vseg.valid_kind == TENZZA_VALID_ALL_NULL) return;
    const bool k_null = (kseg.encoding == TENZZA_FIXED_SEG_CONST_ALL_NULL || kseg.valid_kind == TENZZA_VALID_ALL_NULL);
    const bool k_bits = (!k_null && kseg.valid_kind == TENZZA_VALID_BITMASK && kv_bits != nullptr);
    const bool v_bits = (vseg.valid_kind == TENZZA_VALID_BITMASK && vv_bits != nullptr);
    if (!k_bits) {
        uint64_t wf = 0ULL, wv = 0ULL, fr = kRleNoRow;
        CountRangeFilterValidDev(vseg, vv_bits, rb, re, gfilt, afilt, wf, wv, fr);
        if (k_null) { w_nv = wv; fr_nv = fr; } else { w_kv = wv; fr_kv = fr; }
        return;
    }
    const uint64_t w0 = rb >> 6u, w1 = (re - 1ULL) >> 6u;
    for (uint64_t w = w0; w <= w1; ++w) {
        uint64_t fw = RangeWordMask(w, w0, w1, rb, re);
        if (gfilt) fw &= gfilt[w];
        if (afilt) fw &= afilt[w];
        if (fw == 0ULL) continue;
        const uint64_t fvw = v_bits ? (fw & LoadSegValidWordAligned(vseg, vv_bits, w)) : fw;
        if (fvw == 0ULL) continue;
        const uint64_t kw = LoadSegValidWordAligned(kseg, kv_bits, w), kv = fvw & kw, nv = fvw & (~kw);
        if (kv != 0ULL) { UpdateFirstRow(fr_kv, w << 6u, kv); w_kv += static_cast<uint64_t>(__popcll(static_cast<unsigned long long>(kv))); }
        if (nv != 0ULL) { UpdateFirstRow(fr_nv, w << 6u, nv); w_nv += static_cast<uint64_t>(__popcll(static_cast<unsigned long long>(nv))); }
    }
}

__device__ __forceinline__ void RleApplyWeightedToGroupSoa(const RleAggWorkSpec &sp, uint32_t gid,
                                                           uint64_t vb, uint64_t w, uint64_t fr,
                                                           uint32_t *d_ovf) {
    if (w == 0ULL) return;
    const AggSoaPtrs &p = sp.soa;
    if (sp.agg_op == TENZZA_AGG_OP_COUNT_STAR || sp.agg_op == TENZZA_AGG_OP_COUNT) {
        AtomicAddU64(&p.u64_a[gid], w);
    } else if (IsRleIntSumOp(sp.agg_op, sp.is_int_avg)) {
        sem::SignedI128 prod{};
        if (!sem::CheckedMulI128(Canonical64ToI128(sp.val_dtype, vb), sem::SignedI128{w, 0LL}, prod)) atomicOr(d_ovf, 1u);
        AtomicAddI128Checked(&p.u64_a[gid], &p.u64_b[gid], &p.u64_c[gid], prod);
        AtomicAddU64(&p.u64_d[gid], w);
    } else if (IsRleFloatSumOp(sp.agg_op, sp.is_int_avg)) {
        AtomicAddF64(&p.f64_a[gid], Canonical64ToDouble(sp.val_dtype, vb) * static_cast<double>(w));
        AtomicAddU64(&p.u64_b[gid], w);
    } else if (sp.agg_op == TENZZA_AGG_OP_MIN || sp.agg_op == TENZZA_AGG_OP_MAX) {
        uint64_t ord = 0ULL, tag = 1ULL;
        EncodeRleOrderKey64(sp.val_dtype, vb, fr, ord, tag);
        if (sp.agg_op == TENZZA_AGG_OP_MIN) AtomicMinU64(&p.u64_a[gid], ord);
        else AtomicMaxU64(&p.u64_a[gid], ord);
        AtomicMaxU64(&p.u64_b[gid], tag);
    } else if (sp.agg_op == TENZZA_AGG_OP_ANY_VALUE) {
        if (AtomicCasU64(&p.u64_b[gid], 0ULL, 1ULL) == 0ULL) p.u64_a[gid] = vb;
    } else if (sp.agg_op == TENZZA_AGG_OP_BIT_AND) {
        AtomicOrU64(&p.u64_a[gid], ~vb); AtomicOrU64(&p.u64_b[gid], 1ULL);
    } else if (sp.agg_op == TENZZA_AGG_OP_BIT_OR) {
        AtomicOrU64(&p.u64_a[gid], vb); AtomicOrU64(&p.u64_b[gid], 1ULL);
    } else if (sp.agg_op == TENZZA_AGG_OP_BIT_XOR) {
        if ((w & 1ULL) != 0ULL) RleAtomicXorU64(&p.u64_a[gid], vb);
        AtomicOrU64(&p.u64_b[gid], 1ULL);
    }
}

__device__ __forceinline__ void RleAdd192Local(uint64_t &lo, uint64_t &hi, uint64_t &ext, sem::SignedI128 v) {
    const uint64_t olo = lo; lo += v.lo;
    const uint64_t c0 = (lo < olo) ? 1ULL : 0ULL;
    const uint64_t ohi = hi, vh = static_cast<uint64_t>(v.hi);
    hi = ohi + vh;
    uint64_t c1 = (hi < ohi) ? 1ULL : 0ULL;
    if (c0 != 0ULL) { hi += 1ULL; if (hi == 0ULL) c1 += 1ULL; }
    ext += ((v.hi < 0) ? ~0ULL : 0ULL) + c1;
}

__device__ __forceinline__ void RleAtomicAdd192(uint64_t *d_lo, uint64_t *d_hi, uint64_t *d_ext,
                                                uint64_t lo, uint64_t hi, uint64_t ext) {
    const uint64_t olo = AtomicAddU64(d_lo, lo);
    const uint64_t c0 = ((olo + lo) < olo) ? 1ULL : 0ULL;
    uint64_t c1 = 0ULL;
    if (hi != 0ULL) { const uint64_t ohi = AtomicAddU64(d_hi, hi); if ((ohi + hi) < ohi) c1 += 1ULL; }
    if (c0 != 0ULL) { if (AtomicAddU64(d_hi, 1ULL) == 0xFFFFFFFFFFFFFFFFULL) c1 += 1ULL; }
    const uint64_t ed = ext + c1;
    if (ed != 0ULL) AtomicAddU64(d_ext, ed);
}

__device__ __forceinline__ uint32_t FindWorkSegBinary(const uint32_t *pfx, uint32_t nsegs, uint32_t wi) {
    uint32_t lo = 0u, hi = nsegs;
    while (lo + 1u < hi) { const uint32_t m = lo + ((hi - lo) >> 1u); if (pfx[m] <= wi) lo = m; else hi = m; }
    return lo;
}

__device__ __forceinline__ void SegWorkRange(const fcs::FixedCompCursorView &fc,
                                             const fcs::FixedCompSegDesc &seg, uint32_t loc_wi,
                                             uint64_t &gb, uint64_t &ge) {
    if (seg.encoding == TENZZA_FIXED_SEG_RLE && seg.valid_kind != TENZZA_VALID_ALL_NULL) {
        const uint32_t *pfx = fc.d_rle_prefix + seg.rle_prefix_off;
        gb = seg.row_start + static_cast<uint64_t>(pfx[loc_wi]);
        ge = seg.row_start + static_cast<uint64_t>(pfx[loc_wi + 1u]);
    } else {
        const uint64_t c0 = static_cast<uint64_t>(loc_wi) * kRleConstChunkRows;
        const uint64_t c1 = (c0 + kRleConstChunkRows < seg.row_count) ? (c0 + kRleConstChunkRows) : seg.row_count;
        gb = seg.row_start + c0;
        ge = seg.row_start + c1;
    }
}

__device__ __forceinline__ uint64_t SegRunRawVal(const fcs::FixedCompCursorView &fc,
                                                 const fcs::FixedCompSegDesc &seg, uint32_t loc_wi) {
    if (seg.encoding == TENZZA_FIXED_SEG_RLE) {
        return fcc::ReadUnalignedRawU(
            fc.d_payload + seg.payload_off + 8u + static_cast<size_t>(loc_wi) * seg.src_width, seg.src_width);
    }
    return static_cast<uint64_t>(seg.const_val);
}

__global__ void RlePopcountFilterKernel(const uint64_t *gfilt, const uint64_t *afilt,
                                        uint64_t rows, uint64_t *d_out) {
    __shared__ uint64_t s_cnt[kBlockThreads];
    const uint64_t nw = NumBitmaskWords(rows), stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    uint64_t lc = 0ULL;
    for (uint64_t w = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; w < nw; w += stride) {
        uint64_t b = WordTailMask(w, nw, rows);
        if (gfilt) b &= gfilt[w];
        if (afilt) b &= afilt[w];
        if (b != 0ULL) lc += static_cast<uint64_t>(__popcll(static_cast<unsigned long long>(b)));
    }
    s_cnt[threadIdx.x] = lc;
    __syncthreads();
    for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
        if (threadIdx.x < s) s_cnt[threadIdx.x] += s_cnt[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0u && s_cnt[0] != 0ULL) AtomicAddU64(d_out, s_cnt[0]);
}

__global__ void RleUngroupedAggKernel(RleAggWorkSpec sp, const uint32_t *d_pfx, uint32_t total_work,
                                      const uint64_t *gfilt, uint32_t *d_ovf) {
    const auto &fc = sp.val_fc;
    const uint32_t stride = gridDim.x * blockDim.x;
    uint64_t l_cnt = 0ULL, l_lo = 0ULL, l_hi = 0ULL, l_ext = 0ULL, l_bits = 0ULL, l_seen = 0ULL, l_tag = 0ULL;
    uint64_t l_best = (sp.agg_op == TENZZA_AGG_OP_MIN) ? ~0ULL : 0ULL;
    double l_f64 = 0.0;
    fcs::FixedCompSegmentCursor cur{};

    auto fold = [&](uint64_t vb, uint64_t w, uint64_t fr) {
        if (w == 0ULL) return;
        l_seen = 1ULL;
        if (sp.agg_op == TENZZA_AGG_OP_COUNT) { l_cnt += w; return; }
        if (IsRleIntSumOp(sp.agg_op, sp.is_int_avg)) {
            sem::SignedI128 prod{};
            if (!sem::CheckedMulI128(Canonical64ToI128(sp.val_dtype, vb), sem::SignedI128{w, 0LL}, prod)) atomicOr(d_ovf, 1u);
            RleAdd192Local(l_lo, l_hi, l_ext, prod); l_cnt += w; return;
        }
        if (IsRleFloatSumOp(sp.agg_op, sp.is_int_avg)) { l_f64 += Canonical64ToDouble(sp.val_dtype, vb) * static_cast<double>(w); l_cnt += w; return; }
        if (sp.agg_op == TENZZA_AGG_OP_MIN || sp.agg_op == TENZZA_AGG_OP_MAX) {
            uint64_t ord = 0ULL, tag = 1ULL; EncodeRleOrderKey64(sp.val_dtype, vb, fr, ord, tag);
            if (sp.agg_op == TENZZA_AGG_OP_MIN ? (ord < l_best) : (ord > l_best)) l_best = ord;
            if (tag > l_tag) l_tag = tag; return;
        }
        if (sp.agg_op == TENZZA_AGG_OP_ANY_VALUE) { if (l_cnt == 0ULL) { l_bits = vb; l_cnt = 1ULL; } return; }
        if (sp.agg_op == TENZZA_AGG_OP_BIT_AND) l_bits |= ~vb;
        else if (sp.agg_op == TENZZA_AGG_OP_BIT_OR) l_bits |= vb;
        else if (sp.agg_op == TENZZA_AGG_OP_BIT_XOR && (w & 1ULL) != 0ULL) l_bits ^= vb;
    };

    for (uint32_t wi = blockIdx.x * blockDim.x + threadIdx.x; wi < total_work; wi += stride) {
        const uint32_t sidx = FindWorkSegBinary(d_pfx, fc.num_segs, wi);
        const auto &seg = fc.d_segs[sidx];
        const uint32_t lwi = wi - d_pfx[sidx];
        if (seg.encoding == TENZZA_FIXED_SEG_RLE || seg.encoding == TENZZA_FIXED_SEG_CONST_VAL) {
            uint64_t gb = 0ULL, ge = 0ULL, wf = 0ULL, wv = 0ULL, fr = kRleNoRow;
            SegWorkRange(fc, seg, lwi, gb, ge);
            CountRangeFilterValidDev(seg, fc.d_valid_bits, gb, ge, gfilt, sp.agg_filter, wf, wv, fr);
            if (wv != 0ULL) fold(DecodeFixedCompCanonical64(SegRunRawVal(fc, seg, lwi), seg.src_width, seg.is_signed, sp.val_dtype), wv, fr);
        } else if (seg.encoding == TENZZA_FIXED_SEG_BITPACKING || seg.encoding == TENZZA_FIXED_SEG_UNCOMPRESSED) {
            const uint64_t r0 = seg.row_start + static_cast<uint64_t>(lwi) * kRleMixedTileRows;
            const uint64_t se = seg.row_start + static_cast<uint64_t>(seg.row_count);
            const uint64_t r1 = (r0 + kRleMixedTileRows < se) ? (r0 + kRleMixedTileRows) : se;
            for (uint64_t r = r0; r < r1; ++r) {
                uint64_t raw = 0ULL; uint8_t sw = seg.src_width;
                if (RowPassesFilter(gfilt, sp.agg_filter, r) && fcs::ReadFixedCompRawWithCursor(fc, r, &cur, raw, &sw)) {
                    fold(DecodeFixedCompCanonical64(raw, sw, seg.is_signed, sp.val_dtype), 1ULL, r);
                }
            }
        }
    }
    if (l_seen == 0ULL) return;
    const AggSoaPtrs &p = sp.soa;
    if (sp.agg_op == TENZZA_AGG_OP_COUNT) AtomicAddU64(&p.u64_a[0], l_cnt);
    else if (IsRleIntSumOp(sp.agg_op, sp.is_int_avg)) { RleAtomicAdd192(&p.u64_a[0], &p.u64_b[0], &p.u64_c[0], l_lo, l_hi, l_ext); AtomicAddU64(&p.u64_d[0], l_cnt); }
    else if (IsRleFloatSumOp(sp.agg_op, sp.is_int_avg)) { AtomicAddF64(&p.f64_a[0], l_f64); AtomicAddU64(&p.u64_b[0], l_cnt); }
    else if (sp.agg_op == TENZZA_AGG_OP_MIN) { AtomicMinU64(&p.u64_a[0], l_best); AtomicMaxU64(&p.u64_b[0], l_tag); }
    else if (sp.agg_op == TENZZA_AGG_OP_MAX) { AtomicMaxU64(&p.u64_a[0], l_best); AtomicMaxU64(&p.u64_b[0], l_tag); }
    else if (sp.agg_op == TENZZA_AGG_OP_ANY_VALUE) { if (AtomicCasU64(&p.u64_b[0], 0ULL, 1ULL) == 0ULL) p.u64_a[0] = l_bits; }
    else if (sp.agg_op == TENZZA_AGG_OP_BIT_AND || sp.agg_op == TENZZA_AGG_OP_BIT_OR) { AtomicOrU64(&p.u64_a[0], l_bits); AtomicOrU64(&p.u64_b[0], 1ULL); }
    else if (sp.agg_op == TENZZA_AGG_OP_BIT_XOR) { if (l_bits != 0ULL) RleAtomicXorU64(&p.u64_a[0], l_bits); AtomicOrU64(&p.u64_b[0], 1ULL); }
}

__device__ __forceinline__ bool RleHtInsertKey(uint64_t k64, uint64_t *d_ht, uint64_t mask, uint32_t *d_sp) {
    if (k64 == kRleEmptyHtKey) { atomicOr(&d_sp[1], 1u); return true; }
    const uint64_t h = SplitMix64(k64), max_steps = (mask < 255ULL) ? (mask + 1ULL) : 256ULL;
    for (uint64_t step = 0ULL; step < max_steps; ++step) {
        const uint64_t sl = (h + step) & mask;
        const uint64_t cur = AtomicLoadU64(&d_ht[sl]);
        if (cur == k64) return true;
        if (cur == kRleEmptyHtKey) {
            const uint64_t prev = AtomicCasU64(&d_ht[sl], kRleEmptyHtKey, k64);
            if (prev == kRleEmptyHtKey || prev == k64) return true;
        }
    }
    return false;
}

__device__ __forceinline__ uint32_t RleHtLookupGid(uint64_t k64, const uint64_t *d_ht, const uint32_t *d_gid,
                                                   uint64_t mask, const uint32_t *d_sp_gid) {
    if (k64 == kRleEmptyHtKey) return d_sp_gid[1];
    const uint64_t h = SplitMix64(k64);
    for (uint64_t step = 0ULL; step <= mask; ++step) {
        const uint64_t sl = (h + step) & mask;
        const uint64_t cur = d_ht[sl];
        if (cur == k64) return d_gid[sl];
        if (cur == kRleEmptyHtKey) return kInvalidGroupId;
    }
    return kInvalidGroupId;
}

__global__ void RleGroupedInsertKeysKernel(fcs::FixedCompCursorView kfc, int32_t kdt, const uint32_t *d_pfx,
                                           uint32_t total_work, const uint64_t *gfilt, uint64_t *d_ht,
                                           uint64_t mask, uint32_t *d_sp, uint32_t *d_grow) {
    const uint32_t stride = gridDim.x * blockDim.x;
    fcs::FixedCompSegmentCursor cur{};
    for (uint32_t wi = blockIdx.x * blockDim.x + threadIdx.x; wi < total_work; wi += stride) {
        const uint32_t sidx = FindWorkSegBinary(d_pfx, kfc.num_segs, wi);
        const auto &seg = kfc.d_segs[sidx];
        const uint32_t lwi = wi - d_pfx[sidx];
        if (seg.encoding == TENZZA_FIXED_SEG_RLE || seg.encoding == TENZZA_FIXED_SEG_CONST_VAL ||
            seg.encoding == TENZZA_FIXED_SEG_CONST_ALL_NULL || seg.valid_kind == TENZZA_VALID_ALL_NULL) {
            uint64_t gb = 0ULL, ge = 0ULL, wf = 0ULL, wv = 0ULL, fr = kRleNoRow;
            SegWorkRange(kfc, seg, lwi, gb, ge);
            CountRangeFilterValidDev(seg, kfc.d_valid_bits, gb, ge, gfilt, nullptr, wf, wv, fr);
            if (wf > wv) atomicOr(&d_sp[0], 1u);
            if (wv != 0ULL) {
                const uint64_t k64 = CanonicalKey64ForGroup(
                    kdt, DecodeFixedCompCanonical64(SegRunRawVal(kfc, seg, lwi), seg.src_width, seg.is_signed, kdt));
                if (!RleHtInsertKey(k64, d_ht, mask, d_sp)) atomicOr(d_grow, 1u);
            }
        } else if (seg.encoding == TENZZA_FIXED_SEG_BITPACKING || seg.encoding == TENZZA_FIXED_SEG_UNCOMPRESSED) {
            const uint64_t r0 = seg.row_start + static_cast<uint64_t>(lwi) * kRleMixedTileRows;
            const uint64_t se = seg.row_start + static_cast<uint64_t>(seg.row_count);
            const uint64_t r1 = (r0 + kRleMixedTileRows < se) ? (r0 + kRleMixedTileRows) : se;
            for (uint64_t r = r0; r < r1; ++r) {
                if (gfilt && !RowIsValid(gfilt, r)) continue;
                uint64_t raw = 0ULL; uint8_t sw = seg.src_width;
                if (!fcs::ReadFixedCompRawWithCursor(kfc, r, &cur, raw, &sw)) { atomicOr(&d_sp[0], 1u); continue; }
                const uint64_t k64 = CanonicalKey64ForGroup(kdt, DecodeFixedCompCanonical64(raw, sw, seg.is_signed, kdt));
                if (!RleHtInsertKey(k64, d_ht, mask, d_sp)) atomicOr(d_grow, 1u);
            }
        }
    }
}

__global__ void RleGroupedCompactKeysKernel(const uint64_t *d_ht, uint64_t ht_cap, const uint32_t *d_sp_seen,
                                            uint32_t *d_slot_gid, uint32_t *d_sp_gid, uint64_t *d_gk,
                                            uint8_t *d_gv, uint32_t *d_ng, uint64_t cap_g) {
    if (blockIdx.x == 0u && threadIdx.x == 0u) {
        d_sp_gid[0] = kInvalidGroupId; d_sp_gid[1] = kInvalidGroupId;
        for (uint32_t s = 0u; s < 2u; ++s) if (d_sp_seen[s] != 0u) {
            const uint32_t g = atomicAdd(d_ng, 1u); d_sp_gid[s] = g;
            if (static_cast<uint64_t>(g) < cap_g) { d_gk[g] = (s == 0u) ? 0ULL : kRleEmptyHtKey; d_gv[g] = static_cast<uint8_t>(s); }
        }
    }
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t sl = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; sl < ht_cap; sl += stride) {
        const uint64_t k64 = d_ht[sl];
        if (k64 != kRleEmptyHtKey) {
            const uint32_t g = atomicAdd(d_ng, 1u); d_slot_gid[sl] = g;
            if (static_cast<uint64_t>(g) < cap_g) { d_gk[g] = k64; d_gv[g] = 1u; }
        }
    }
}

__device__ inline void RleAccumDistinctValRange(const RleAggWorkSpec &sp, const fcs::FixedCompSegDesc &kseg,
                                                const uint64_t *kv_bits, uint64_t gb, uint64_t ge,
                                                uint32_t gid_v, uint32_t gid_n, const uint64_t *gfilt, uint32_t *d_ovf) {
    const auto &vfc = sp.val_fc;
    if (vfc.num_segs == 0u || gb >= ge) return;
    uint32_t vs = fcs::cursor_detail::FindSegmentBinary(vfc.d_segs, vfc.num_segs, gb);
    fcs::FixedCompSegmentCursor vcur{};
    auto emit_kv = [&](uint64_t vb, uint64_t wkv, uint64_t wnv, uint64_t fkv, uint64_t fnv) {
        if (wkv != 0ULL && gid_v != kInvalidGroupId) RleApplyWeightedToGroupSoa(sp, gid_v, vb, wkv, fkv, d_ovf);
        if (wnv != 0ULL && gid_n != kInvalidGroupId) RleApplyWeightedToGroupSoa(sp, gid_n, vb, wnv, fnv, d_ovf);
    };
    for (uint64_t pos = gb; pos < ge && vs < vfc.num_segs;) {
        const auto &vseg = vfc.d_segs[vs];
        const uint64_t vse = vseg.row_start + static_cast<uint64_t>(vseg.row_count);
        if (vse <= pos) { ++vs; continue; }
        const uint64_t sb = pos, se = (vse < ge) ? vse : ge;
        if (vseg.encoding == TENZZA_FIXED_SEG_CONST_ALL_NULL || vseg.valid_kind == TENZZA_VALID_ALL_NULL) { pos = se; ++vs; continue; }
        if (vseg.encoding == TENZZA_FIXED_SEG_CONST_VAL) {
            uint64_t wkv = 0ULL, wnv = 0ULL, fkv = kRleNoRow, fnv = kRleNoRow;
            CountRangeKeyValSplitDev(kseg, kv_bits, vseg, vfc.d_valid_bits, sb, se, gfilt, sp.agg_filter, wkv, wnv, fkv, fnv);
            emit_kv(DecodeFixedCompCanonical64(static_cast<uint64_t>(vseg.const_val), vseg.src_width, vseg.is_signed, sp.val_dtype), wkv, wnv, fkv, fnv);
        } else if (vseg.encoding == TENZZA_FIXED_SEG_RLE) {
            const uint32_t *vpfx = vfc.d_rle_prefix + vseg.rle_prefix_off;
            const uint32_t lb = static_cast<uint32_t>(sb - vseg.row_start), le = static_cast<uint32_t>(se - vseg.row_start);
            for (uint32_t vr = fcs::cursor_detail::FindRleRunBinary(vpfx, vseg.entry_count, lb); vr < vseg.entry_count && vpfx[vr] < le; ++vr) {
                const uint64_t ob = vseg.row_start + static_cast<uint64_t>(vpfx[vr] > lb ? vpfx[vr] : lb);
                const uint64_t oe = vseg.row_start + static_cast<uint64_t>(vpfx[vr + 1u] < le ? vpfx[vr + 1u] : le);
                uint64_t wkv = 0ULL, wnv = 0ULL, fkv = kRleNoRow, fnv = kRleNoRow;
                CountRangeKeyValSplitDev(kseg, kv_bits, vseg, vfc.d_valid_bits, ob, oe, gfilt, sp.agg_filter, wkv, wnv, fkv, fnv);
                if (wkv != 0ULL || wnv != 0ULL) emit_kv(DecodeFixedCompCanonical64(SegRunRawVal(vfc, vseg, vr), vseg.src_width, vseg.is_signed, sp.val_dtype), wkv, wnv, fkv, fnv);
            }
        } else {
            for (uint64_t r = sb; r < se; ++r) {
                uint64_t raw = 0ULL; uint8_t sw = vseg.src_width;
                if (!RowPassesFilter(gfilt, sp.agg_filter, r) || !fcs::ReadFixedCompRawWithCursor(vfc, r, &vcur, raw, &sw)) continue;
                const uint32_t g = fcc::SegRowValid(kseg, kv_bits, static_cast<uint32_t>(r - kseg.row_start)) ? gid_v : gid_n;
                if (g != kInvalidGroupId) RleApplyWeightedToGroupSoa(sp, g, DecodeFixedCompCanonical64(raw, sw, vseg.is_signed, sp.val_dtype), 1ULL, r, d_ovf);
            }
        }
        pos = se; if (pos >= vse) ++vs;
    }
}

__global__ void RleGroupedAccumKernel(fcs::FixedCompCursorView kfc, int32_t kdt, const uint32_t *d_pfx,
                                      uint32_t total_work, const uint64_t *gfilt, const uint64_t *d_ht,
                                      const uint32_t *d_gid, uint64_t mask, const uint32_t *d_sp_gid,
                                      const RleAggWorkSpec *d_specs, uint32_t num_aggs, uint32_t *d_ovf) {
    const uint32_t stride = gridDim.x * blockDim.x, gid_n = d_sp_gid[0];
    fcs::FixedCompSegmentCursor kcur{}, vcur{};
    for (uint32_t wi = blockIdx.x * blockDim.x + threadIdx.x; wi < total_work; wi += stride) {
        const uint32_t sidx = FindWorkSegBinary(d_pfx, kfc.num_segs, wi);
        const auto &kseg = kfc.d_segs[sidx];
        const uint32_t lwi = wi - d_pfx[sidx];
        if (kseg.encoding == TENZZA_FIXED_SEG_RLE || kseg.encoding == TENZZA_FIXED_SEG_CONST_VAL ||
            kseg.encoding == TENZZA_FIXED_SEG_CONST_ALL_NULL || kseg.valid_kind == TENZZA_VALID_ALL_NULL) {
            uint64_t gb = 0ULL, ge = 0ULL, wf0 = 0ULL, wv0 = 0ULL, fr0 = kRleNoRow;
            SegWorkRange(kfc, kseg, lwi, gb, ge);
            CountRangeFilterValidDev(kseg, kfc.d_valid_bits, gb, ge, gfilt, nullptr, wf0, wv0, fr0);
            if (wf0 == 0ULL) continue;
            uint64_t kvb = 0ULL; uint32_t gid_v = kInvalidGroupId;
            if (wv0 != 0ULL) {
                kvb = DecodeFixedCompCanonical64(SegRunRawVal(kfc, kseg, lwi), kseg.src_width, kseg.is_signed, kdt);
                gid_v = RleHtLookupGid(CanonicalKey64ForGroup(kdt, kvb), d_ht, d_gid, mask, d_sp_gid);
            }
            for (uint32_t a = 0u; a < num_aggs; ++a) {
                const RleAggWorkSpec &sp = d_specs[a];
                if (sp.agg_op == TENZZA_AGG_OP_COUNT_STAR) {
                    uint64_t wf = wf0, wv = wv0, fr = fr0;
                    if (sp.agg_filter) CountRangeFilterValidDev(kseg, kfc.d_valid_bits, gb, ge, gfilt, sp.agg_filter, wf, wv, fr);
                    if (wv != 0ULL && gid_v != kInvalidGroupId) AtomicAddU64(&sp.soa.u64_a[gid_v], wv);
                    if (wf > wv && gid_n != kInvalidGroupId) AtomicAddU64(&sp.soa.u64_a[gid_n], wf - wv);
                } else if (sp.same_as_key != 0u) {
                    if (wv0 == 0ULL || gid_v == kInvalidGroupId) continue;
                    uint64_t wf = wf0, wv = wv0, fr = fr0;
                    if (sp.agg_filter) CountRangeFilterValidDev(kseg, kfc.d_valid_bits, gb, ge, gfilt, sp.agg_filter, wf, wv, fr);
                    RleApplyWeightedToGroupSoa(sp, gid_v, kvb, wv, fr, d_ovf);
                } else {
                    RleAccumDistinctValRange(sp, kseg, kfc.d_valid_bits, gb, ge, gid_v, gid_n, gfilt, d_ovf);
                }
            }
        } else if (kseg.encoding == TENZZA_FIXED_SEG_BITPACKING || kseg.encoding == TENZZA_FIXED_SEG_UNCOMPRESSED) {
            const uint64_t r0 = kseg.row_start + static_cast<uint64_t>(lwi) * kRleMixedTileRows;
            const uint64_t se = kseg.row_start + static_cast<uint64_t>(kseg.row_count);
            const uint64_t r1 = (r0 + kRleMixedTileRows < se) ? (r0 + kRleMixedTileRows) : se;
            for (uint64_t r = r0; r < r1; ++r) {
                if (gfilt && !RowIsValid(gfilt, r)) continue;
                uint64_t kraw = 0ULL; uint8_t ksw = kseg.src_width;
                const bool kv = fcs::ReadFixedCompRawWithCursor(kfc, r, &kcur, kraw, &ksw);
                const uint64_t kvb = kv ? DecodeFixedCompCanonical64(kraw, ksw, kseg.is_signed, kdt) : 0ULL;
                const uint32_t g = kv ? RleHtLookupGid(CanonicalKey64ForGroup(kdt, kvb), d_ht, d_gid, mask, d_sp_gid) : gid_n;
                if (g == kInvalidGroupId) continue;
                for (uint32_t a = 0u; a < num_aggs; ++a) {
                    const RleAggWorkSpec &sp = d_specs[a];
                    if (sp.agg_filter && !RowIsValid(sp.agg_filter, r)) continue;
                    if (sp.agg_op == TENZZA_AGG_OP_COUNT_STAR) AtomicAddU64(&sp.soa.u64_a[g], 1ULL);
                    else if (sp.same_as_key != 0u) { if (kv) RleApplyWeightedToGroupSoa(sp, g, kvb, 1ULL, r, d_ovf); }
                    else {
                        uint64_t vraw = 0ULL; uint8_t vsw = sp.val_fc.src_width; vcur.Reset();
                        if (fcs::ReadFixedCompRawWithCursor(sp.val_fc, r, &vcur, vraw, &vsw)) {
                            const uint8_t vsgn = (vcur.seg_idx < sp.val_fc.num_segs) ? sp.val_fc.d_segs[vcur.seg_idx].is_signed : sp.val_fc.is_signed;
                            RleApplyWeightedToGroupSoa(sp, g, DecodeFixedCompCanonical64(vraw, vsw, vsgn, sp.val_dtype), 1ULL, r, d_ovf);
                        }
                    }
                }
            }
        }
    }
}

__global__ void RleWriteKeysKernel(const uint64_t *d_gk, const uint8_t *d_gv, uint64_t out_g,
                                   int32_t kdt, void *dst, uint64_t *dst_v, uint32_t *d_any_null) {
    __shared__ uint8_t s_v[kBlockThreads];
    const uint64_t bstr = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < out_g; br += bstr) {
        const uint64_t g = br + threadIdx.x; uint8_t vf = 0u;
        if (g < out_g) {
            vf = d_gv[g];
            if (vf == 0u) StoreRleCanonical64ToDst(dst, kdt, g, 0ULL);
            else if (IsFloatDType(kdt)) DecodeTotalOrderKey64(dst, kdt, g, d_gk[g]);
            else StoreRleCanonical64ToDst(dst, kdt, g, d_gk[g]);
        }
        PackBlockValidBits(s_v, vf, br, out_g, dst_v, d_any_null);
    }
}

__global__ void RleFinalizeSingleAggKernel(RleAggWorkSpec sp, uint64_t out_g, uint32_t *d_any_null, uint32_t *d_ovf) {
    __shared__ uint8_t s_v[kBlockThreads];
    const uint64_t bstr = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    const AggSoaPtrs &p = sp.soa;
    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < out_g; br += bstr) {
        const uint64_t g = br + threadIdx.x; uint8_t vf = 0u;
        if (g < out_g) {
            if (sp.agg_op == TENZZA_AGG_OP_COUNT_STAR || sp.agg_op == TENZZA_AGG_OP_COUNT) {
                static_cast<int64_t *>(sp.dst_data)[g] = static_cast<int64_t>(p.u64_a[g]); vf = 1u;
            } else if (IsRleIntSumOp(sp.agg_op, sp.is_int_avg)) {
                const uint64_t cnt = p.u64_d[g];
                const bool is_avg = (sp.agg_op == TENZZA_AGG_OP_AVG || sp.agg_op == TENZZA_AGG_OP_AVG_CHECKED_I128);
                if (cnt == 0ULL) {
                    if (is_avg) static_cast<double *>(sp.dst_data)[g] = 0.0;
                    else static_cast<TenzzaI128 *>(sp.dst_data)[g] = TenzzaI128{0ULL, 0LL};
                } else {
                    const int64_t hi = static_cast<int64_t>(p.u64_b[g]);
                    if (p.u64_c[g] != ((hi < 0LL) ? ~0ULL : 0ULL)) atomicOr(d_ovf, 1u);
                    if (is_avg) static_cast<double *>(sp.dst_data)[g] = DivI128ByU64ToDoubleExact(sem::SignedI128{p.u64_a[g], hi}, cnt);
                    else static_cast<TenzzaI128 *>(sp.dst_data)[g] = TenzzaI128{p.u64_a[g], hi};
                    vf = 1u;
                }
            } else if (IsRleFloatSumOp(sp.agg_op, sp.is_int_avg)) {
                const uint64_t cnt = p.u64_b[g];
                const bool is_avg = (sp.agg_op == TENZZA_AGG_OP_AVG || sp.agg_op == TENZZA_AGG_OP_AVG_CHECKED_I128);
                static_cast<double *>(sp.dst_data)[g] = (cnt == 0ULL) ? 0.0 : sem::CanonicalizeNaNF64(is_avg ? (p.f64_a[g] / static_cast<double>(cnt)) : p.f64_a[g]);
                vf = (cnt != 0ULL) ? 1u : 0u;
            } else if (p.u64_b[g] == 0ULL) {
                StoreRleCanonical64ToDst(sp.dst_data, sp.out_dtype, g, 0ULL);
            } else if (sp.agg_op == TENZZA_AGG_OP_MIN || sp.agg_op == TENZZA_AGG_OP_MAX) {
                DecodeMinMaxOrderKey64(sp.dst_data, sp.out_dtype, g, p.u64_a[g], p.u64_b[g]); vf = 1u;
            } else {
                StoreRleCanonical64ToDst(sp.dst_data, sp.out_dtype, g, (sp.agg_op == TENZZA_AGG_OP_BIT_AND) ? ~p.u64_a[g] : p.u64_a[g]); vf = 1u;
            }
        }
        PackBlockValidBits(s_v, vf, br, out_g, sp.dst_valid, d_any_null);
    }
}

bool ResolveFixedCompEntryNoUnpack(const TenzzaColumnView &cv, uint64_t rows, int32_t dev,
                                   std::shared_ptr<fcs::GpuColEntry> &pin_out,
                                   fcs::FixedCompCursorView &fcv_out, bool &has_rle_out) {
    pin_out.reset(); fcv_out = fcs::FixedCompCursorView{}; has_rle_out = false;
    if (dev != 0 || cv.storage_kind != TENZZA_STORAGE_FIXED_COMP_REF || cv.d_indexed_row_ids != nullptr ||
        !IsFixed64EncodableDType(cv.dtype)) return false;
    const uint64_t ref_rows = (cv.store_table_rows != 0ULL) ? cv.store_table_rows : rows;
    if (ref_rows != rows) return false;
    auto entry = fcs::Store().Find(TenzzaColKey{cv.store_table_hash, ref_rows, cv.store_col_idx, 0u});
    if (!entry || entry->layout != TENZZA_COL_FIXED_COMP || !entry->fixed_comp ||
        entry->fixed_comp->total_rows != rows || !fcs::TryBuildFixedCompCursorView(entry->fixed_comp, fcv_out, true)) {
        return false;
    }
    for (const auto &seg : entry->fixed_comp->h_segs) {
        if (seg.encoding != TENZZA_FIXED_SEG_CONST_ALL_NULL && seg.valid_kind != TENZZA_VALID_ALL_NULL &&
            ((cv.dtype == TENZZA_DTYPE_F32 && seg.src_width != 4u) ||
             (cv.dtype == TENZZA_DTYPE_F64 && seg.src_width != 8u))) return false;
        if (seg.encoding == TENZZA_FIXED_SEG_RLE || seg.encoding == TENZZA_FIXED_SEG_CONST_VAL ||
            seg.encoding == TENZZA_FIXED_SEG_CONST_ALL_NULL) has_rle_out = true;
    }
    pin_out = std::move(entry);
    return true;
}

void BuildSegWorkPrefix(const fcs::GpuFixedCompCol &fc, bool inc_null, std::vector<uint32_t> &pfx, uint64_t &est) {
    pfx.clear(); pfx.reserve(fc.h_segs.size() + 1u); pfx.push_back(0u);
    uint32_t acc = 0u; est = 0ULL;
    for (const auto &s : fc.h_segs) {
        uint32_t it = 0u;
        if (s.encoding == TENZZA_FIXED_SEG_CONST_ALL_NULL || s.valid_kind == TENZZA_VALID_ALL_NULL) {
            if (inc_null && s.row_count > 0u) { it = (s.row_count + kRleConstChunkRows - 1u) / kRleConstChunkRows; est += 1ULL; }
        } else if (s.encoding == TENZZA_FIXED_SEG_RLE) { it = s.entry_count; est += s.entry_count; }
        else if (s.encoding == TENZZA_FIXED_SEG_CONST_VAL) { it = (s.row_count + kRleConstChunkRows - 1u) / kRleConstChunkRows; est += 1ULL; }
        else if (s.encoding == TENZZA_FIXED_SEG_BITPACKING || s.encoding == TENZZA_FIXED_SEG_UNCOMPRESSED) {
            it = (s.row_count + kRleMixedTileRows - 1u) / kRleMixedTileRows; est += std::min<uint64_t>(s.row_count, 65536ULL);
        }
        acc += it; pfx.push_back(acc);
    }
}

bool ValidateRleOutputDType(int32_t op, int32_t vdt, int32_t odt) {
    if (op == TENZZA_AGG_OP_COUNT_STAR || op == TENZZA_AGG_OP_COUNT) return odt == TENZZA_DTYPE_I64;
    if (op == TENZZA_AGG_OP_SUM_I128 || op == TENZZA_AGG_OP_SUM_CHECKED_I128)
        return odt == TENZZA_DTYPE_I128 && (IsIntegerDType(vdt) || vdt == TENZZA_DTYPE_BOOL);
    if (op == TENZZA_AGG_OP_SUM_F64 || op == TENZZA_AGG_OP_AVG || op == TENZZA_AGG_OP_AVG_CHECKED_I128)
        return odt == TENZZA_DTYPE_F64 && IsFixed64EncodableDType(vdt);
    if (op == TENZZA_AGG_OP_BIT_AND || op == TENZZA_AGG_OP_BIT_OR || op == TENZZA_AGG_OP_BIT_XOR)
        return odt == vdt && IsIntegerDType(vdt);
    return odt == vdt && IsFixed64EncodableDType(vdt);
}

size_t EstimateRleBatchSoaBytes(const std::vector<RleAggWorkSpec> &specs, uint64_t out_g) {
    size_t total = kScratchAlign, g = static_cast<size_t>(out_g);
    for (const auto &sp : specs) {
        const size_t n = (sp.agg_op == TENZZA_AGG_OP_COUNT_STAR || sp.agg_op == TENZZA_AGG_OP_COUNT)
                             ? 1u : (IsRleIntSumOp(sp.agg_op, sp.is_int_avg) ? 4u : 2u);
        total += n * AlignUp(g * sizeof(uint64_t));
    }
    return total;
}

bool AllocAndInitRleBatchSoa(std::vector<RleAggWorkSpec> &specs, uint64_t out_g, BumpAlloc &ba, hipStream_t stream) {
    const size_t g = static_cast<size_t>(out_g), z0 = ba.off;
    if (g == 0u) return true;
    for (auto &sp : specs) {
        sp.soa = AggSoaPtrs{};
        if (sp.agg_op == TENZZA_AGG_OP_COUNT_STAR || sp.agg_op == TENZZA_AGG_OP_COUNT) {
            if (!(sp.soa.u64_a = ba.Alloc<uint64_t>(g))) return false;
        } else if (IsRleIntSumOp(sp.agg_op, sp.is_int_avg)) {
            if (!(sp.soa.u64_a = ba.Alloc<uint64_t>(g)) || !(sp.soa.u64_b = ba.Alloc<uint64_t>(g)) ||
                !(sp.soa.u64_c = ba.Alloc<uint64_t>(g)) || !(sp.soa.u64_d = ba.Alloc<uint64_t>(g))) return false;
        } else if (IsRleFloatSumOp(sp.agg_op, sp.is_int_avg)) {
            if (!(sp.soa.f64_a = ba.Alloc<double>(g)) || !(sp.soa.u64_b = ba.Alloc<uint64_t>(g))) return false;
        } else if (sp.agg_op == TENZZA_AGG_OP_MIN) {
            if (!(sp.soa.u64_b = ba.Alloc<uint64_t>(g))) return false;
        } else {
            if (!(sp.soa.u64_a = ba.Alloc<uint64_t>(g)) || !(sp.soa.u64_b = ba.Alloc<uint64_t>(g))) return false;
        }
    }
    if (ba.off > z0 && HipFail(hipMemsetAsync(ba.base + z0, 0x00, ba.off - z0, stream))) return false;
    const size_t ff0 = ba.off;
    for (auto &sp : specs) {
        if (sp.agg_op == TENZZA_AGG_OP_MIN && !(sp.soa.u64_a = ba.Alloc<uint64_t>(g))) return false;
    }
    return !(ba.off > ff0 && HipFail(hipMemsetAsync(ba.base + ff0, 0xFF, ba.off - ff0, stream)));
}

bool ResolveRleWeightedPlan(const TenzzaTableDesc *tbl, const TenzzaAggPlanDesc *plan, const TenzzaAggResultDesc *res_opt,
                            int32_t dev, std::shared_ptr<fcs::GpuColEntry> &key_pin, fcs::FixedCompCursorView &key_fcv,
                            int32_t &key_dt, std::vector<std::shared_ptr<fcs::GpuColEntry>> &agg_pins,
                            std::vector<RleAggWorkSpec> &specs, int32_t *invalid_err_out) {
    if (invalid_err_out) *invalid_err_out = TENZZA_AGG_OK;
    if (!tbl || !plan || dev != 0 || plan->num_keys > 1u || plan->num_aggs == 0u || plan->num_aggs > TENZZA_AGG_MAX_AGGS ||
        plan->has_limit != 0u || !plan->aggs || (res_opt && res_opt->d_rep_row_ids_out != nullptr)) return false;
    if (plan->variant_hint != TENZZA_AGG_VARIANT_AUTO &&
        !(plan->num_keys == 0u && plan->variant_hint == TENZZA_AGG_VARIANT_A0_TREE_RLE) &&
        !(plan->num_keys == 1u && plan->variant_hint == TENZZA_AGG_VARIANT_A4_GLOBAL_HASH)) return false;
    const uint64_t rows = tbl->row_count;
    if (rows == 0ULL || rows >= static_cast<uint64_t>(kEmptyRowId) || (tbl->num_cols > 0u && !tbl->cols)) return false;
    bool any_rle = false, all_cs = true;
    if (plan->num_keys == 1u) {
        if (!plan->keys || plan->keys[0].is_expr != 0u || plan->keys[0].collation_is_non_binary != 0u ||
            plan->keys[0].d_rle_run_lengths_or_null != nullptr || plan->keys[0].col_idx >= tbl->num_cols) return false;
        const auto &kcv = tbl->cols[plan->keys[0].col_idx];
        if (res_opt && (!res_opt->out_key_cols || !res_opt->out_key_cols[0].d_data || res_opt->out_key_cols[0].dtype != kcv.dtype)) return false;
        bool krle = false;
        if (!ResolveFixedCompEntryNoUnpack(kcv, rows, dev, key_pin, key_fcv, krle) || !krle) return false;
        key_dt = kcv.dtype; any_rle = true;
    }
    agg_pins.assign(plan->num_aggs, nullptr); specs.assign(plan->num_aggs, RleAggWorkSpec{});
    for (uint32_t a = 0u; a < plan->num_aggs; ++a) {
        const TenzzaAggSpec &as = plan->aggs[a]; RleAggWorkSpec &sp = specs[a];
        if (!IsRleWeightedSupportedOp(as.agg_op) || as.has_expr_input != 0u || as.collation_is_non_binary != 0u || as.val_transform != TENZZA_AGG_VAL_IDENTITY) return false;
        if (as.has_filter_mask != 0u && as.d_filter_bitmask_or_null == nullptr) {
            if (invalid_err_out) *invalid_err_out = TENZZA_AGG_ERR_INVALID_ARG;
            return false;
        }
        sp.agg_op = as.agg_op; sp.agg_filter = (as.has_filter_mask != 0u) ? as.d_filter_bitmask_or_null : nullptr;
        if (res_opt) {
            if (!res_opt->out_agg_cols || !res_opt->out_agg_cols[a].d_data) return false;
            sp.out_dtype = res_opt->out_agg_cols[a].dtype; sp.dst_data = res_opt->out_agg_cols[a].d_data; sp.dst_valid = res_opt->out_agg_cols[a].d_valid_bits;
        }
        if (as.agg_op != TENZZA_AGG_OP_COUNT_STAR) {
            all_cs = false; if (as.value_col_idx >= tbl->num_cols) return false;
            const auto &vcv = tbl->cols[as.value_col_idx]; bool vrle = false;
            if ((res_opt && !ValidateRleOutputDType(as.agg_op, vcv.dtype, sp.out_dtype)) ||
                !ResolveFixedCompEntryNoUnpack(vcv, rows, dev, agg_pins[a], sp.val_fc, vrle)) return false;
            if (vrle) any_rle = true;
            sp.has_val_col = 1u; sp.val_dtype = vcv.dtype;
            sp.is_int_avg = (IsIntegerDType(vcv.dtype) || vcv.dtype == TENZZA_DTYPE_BOOL) ? 1u : 0u;
            sp.same_as_key = (plan->num_keys == 1u && as.value_col_idx == plan->keys[0].col_idx) ? 1u : 0u;
        } else if (res_opt && !ValidateRleOutputDType(as.agg_op, TENZZA_DTYPE_I64, sp.out_dtype)) return false;
    }
    if (!any_rle && plan->num_keys == 0u && all_cs && tbl->cols) {
        for (uint32_t c = 0u; c < tbl->num_cols && !any_rle; ++c) {
            std::shared_ptr<fcs::GpuColEntry> tp; fcs::FixedCompCursorView tf{}; bool tr = false;
            if (ResolveFixedCompEntryNoUnpack(tbl->cols[c], rows, dev, tp, tf, tr) && tr) any_rle = true;
        }
    }
    return any_rle;
}

} // namespace

bool CanRunFixedCompRleWeightedAgg(const TenzzaTableDesc *input_table,
                                   const TenzzaAggPlanDesc *plan, int32_t device_id) {
    std::shared_ptr<fcs::GpuColEntry> kpin; fcs::FixedCompCursorView kfcv{}; int32_t kdt = 0;
    std::vector<std::shared_ptr<fcs::GpuColEntry>> apins; std::vector<RleAggWorkSpec> specs;
    return ResolveRleWeightedPlan(input_table, plan, nullptr, device_id, kpin, kfcv, kdt, apins, specs, nullptr);
}

int32_t RunFixedCompRleWeightedAgg(const TenzzaTableDesc *input_table,
                                   const TenzzaAggPlanDesc *plan, TenzzaAggResultDesc *result,
                                   int32_t device_id, hipStream_t caller_stream_or_null,
                                   ScratchBudgetTracker &tracker, bool &handled_out) {
    handled_out = false;
    std::shared_ptr<fcs::GpuColEntry> key_pin; fcs::FixedCompCursorView key_fcv{}; int32_t key_dtype = TENZZA_DTYPE_I64;
    std::vector<std::shared_ptr<fcs::GpuColEntry>> agg_pins; std::vector<RleAggWorkSpec> specs; int32_t inv_err = TENZZA_AGG_OK;
    if (!result || !ResolveRleWeightedPlan(input_table, plan, result, device_id, key_pin, key_fcv, key_dtype, agg_pins, specs, &inv_err)) {
        if (inv_err != TENZZA_AGG_OK) { handled_out = true; return inv_err; }
        return TENZZA_AGG_OK;
    }
    if (const int32_t drc = ValidateDevice(device_id); drc != TENZZA_AGG_OK) { handled_out = true; return drc; }

    const uint64_t rows = input_table->row_count;
    const uint64_t *gfilt = plan->d_global_filter_bitmask_or_null;
    const int32_t out_var = tenzza::runtime::IsSpecializationsDisabledEffective(nullptr)
                                ? TENZZA_AGG_VARIANT_A4_GLOBAL_HASH
                                : ((plan->num_keys == 0u) ? TENZZA_AGG_VARIANT_A0_TREE_RLE : TENZZA_AGG_VARIANT_A4_GLOBAL_HASH);

    if (plan->num_keys == 0u) {
        if (result->capacity_groups < 1ULL) { handled_out = true; result->out_num_groups = 1ULL; return TENZZA_AGG_ERR_BUFFER_TOO_SMALL; }
        std::vector<uint32_t> flat_pfx; std::vector<size_t> pfx_offs(plan->num_aggs, 0u); std::vector<uint32_t> tws(plan->num_aggs, 0u);
        for (uint32_t a = 0u; a < plan->num_aggs; ++a) if (specs[a].has_val_col != 0u) {
            std::vector<uint32_t> tmp; uint64_t unused = 0ULL; BuildSegWorkPrefix(*agg_pins[a]->fixed_comp, false, tmp, unused);
            pfx_offs[a] = flat_pfx.size(); tws[a] = tmp.empty() ? 0u : tmp.back(); flat_pfx.insert(flat_pfx.end(), tmp.begin(), tmp.end());
        }
        const size_t need = EstimateRleBatchSoaBytes(specs, 1ULL) + AlignUp(std::max<size_t>(1u, flat_pfx.size()) * sizeof(uint32_t)) + 4096u;
        if (!tracker.CanReserve(need)) return TENZZA_AGG_OK;
        auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(tenzza::runtime::arena_pool::ExecLane::FAST, need, device_id);
        if (!sc || !sc.Ensure(need, 256u, device_id)) return TENZZA_AGG_OK;
        tracker.RecordUsed(need); hipStream_t stream = sc.stream(); DefaultStreamFence fence; StreamSyncGuard u_guard;
        if (!fence.Wait(stream, caller_stream_or_null)) { handled_out = true; return TENZZA_AGG_ERR_KERNEL_LAUNCH; }
        u_guard.Arm(stream); BumpAlloc ba(sc.d_base(), sc.d_cap());
        if (!AllocAndInitRleBatchSoa(specs, 1ULL, ba, stream)) return TENZZA_AGG_OK;
        auto *d_flags = ba.Alloc<uint32_t>(plan->num_aggs + 1u), *d_pfx = ba.Alloc<uint32_t>(std::max<size_t>(1u, flat_pfx.size()));
        if (!d_flags || !d_pfx) return TENZZA_AGG_OK;
        handled_out = true;
        if (HipFail(hipMemsetAsync(d_flags, 0, sizeof(uint32_t) * (plan->num_aggs + 1u), stream)) ||
            (!flat_pfx.empty() && HipFail(hipMemcpyAsync(d_pfx, flat_pfx.data(), flat_pfx.size() * sizeof(uint32_t), hipMemcpyHostToDevice, stream)))) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        for (uint32_t a = 0u; a < plan->num_aggs; ++a) {
            const auto &sp = specs[a];
            if (sp.agg_op == TENZZA_AGG_OP_COUNT_STAR) {
                if (!gfilt && !sp.agg_filter) { if (HipFail(hipMemcpyAsync(sp.soa.u64_a, &rows, sizeof(uint64_t), hipMemcpyHostToDevice, stream))) return TENZZA_AGG_ERR_KERNEL_LAUNCH; }
                else { RlePopcountFilterKernel<<<std::min<uint32_t>(512u, std::max<uint32_t>(1u, GridBlocksFor(NumBitmaskWords(rows)))), kBlockThreads, 0, stream>>>(gfilt, sp.agg_filter, rows, sp.soa.u64_a); }
            } else if (tws[a] > 0u) {
                RleUngroupedAggKernel<<<std::min<uint32_t>(512u, std::max<uint32_t>(1u, GridBlocksFor(tws[a]))), kBlockThreads, 0, stream>>>(sp, d_pfx + pfx_offs[a], tws[a], gfilt, &d_flags[0]);
            }
            if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            RleFinalizeSingleAggKernel<<<1u, kBlockThreads, 0, stream>>>(sp, 1ULL, &d_flags[1u + a], &d_flags[0]);
            if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        const size_t fbytes = sizeof(uint32_t) * (plan->num_aggs + 1u);
        if (HipFail(hipMemcpyAsync(sc.h_meta(), d_flags, fbytes, hipMemcpyDeviceToHost, stream)) || HipFail(hipStreamSynchronize(stream))) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        u_guard.Disarm(); uint32_t hf[TENZZA_AGG_MAX_AGGS + 1u]{}; std::memcpy(hf, sc.h_meta(), fbytes);
        if (hf[0] != 0u) return TENZZA_AGG_ERR_OVERFLOW;
        result->out_num_groups = 1ULL; result->executed_variant = out_var;
        for (uint32_t a = 0u; a < plan->num_aggs; ++a) { result->out_agg_cols[a].row_count = 1ULL; result->out_agg_cols[a].has_nulls = (hf[1u + a] != 0u) ? 1u : 0u; }
        return TENZZA_AGG_OK;
    }

    // Grouped 1-key path: keep handled_out=false until Phase-1 HT + Phase-2 SoA allocations succeed (allows A5 spill fallback).
    std::vector<uint32_t> h_kpfx; uint64_t est_g = 0ULL;
    BuildSegWorkPrefix(*key_pin->fixed_comp, true, h_kpfx, est_g);
    const uint32_t total_kwork = h_kpfx.empty() ? 0u : h_kpfx.back();
    const uint64_t max_ht = NextPow2(std::max<uint64_t>(64ULL, rows * 2ULL));
    uint64_t ht_cap = NextPow2(std::max<uint64_t>(64ULL, std::min<uint64_t>(est_g * 2ULL, max_ht)));
    for (int attempt = 0; attempt < 16; ++attempt) {
        const size_t cap_g = static_cast<size_t>(std::max<uint64_t>(1ULL, result->capacity_groups));
        const size_t p1_need = AlignUp(std::max<size_t>(1u, h_kpfx.size()) * sizeof(uint32_t)) +
                               AlignUp(static_cast<size_t>(ht_cap) * sizeof(uint64_t)) + AlignUp(static_cast<size_t>(ht_cap) * sizeof(uint32_t)) +
                               AlignUp(cap_g * sizeof(uint64_t)) + AlignUp(cap_g * sizeof(uint8_t)) + 4096u;
        if (!tracker.CanReserve(p1_need)) return TENZZA_AGG_OK;
        const auto lane = (p1_need <= tenzza::runtime::arena_pool::kFastSlotMaxResidentBytes) ? tenzza::runtime::arena_pool::ExecLane::FAST : tenzza::runtime::arena_pool::ExecLane::HEAVY;
        auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(lane, p1_need, device_id);
        if (!sc || !sc.Ensure(p1_need, 256u, device_id)) return TENZZA_AGG_OK;
        tracker.RecordUsed(p1_need); hipStream_t stream = sc.stream(); DefaultStreamFence fence; StreamSyncGuard p1_guard;
        if (!fence.Wait(stream, caller_stream_or_null)) { handled_out = true; return TENZZA_AGG_ERR_KERNEL_LAUNCH; }
        p1_guard.Arm(stream); BumpAlloc ba(sc.d_base(), sc.d_cap());
        auto *d_kpfx = ba.Alloc<uint32_t>(std::max<size_t>(1u, h_kpfx.size())), *d_sgid = ba.Alloc<uint32_t>(static_cast<size_t>(ht_cap)), *d_meta = ba.Alloc<uint32_t>(6u);
        auto *d_ht = ba.Alloc<uint64_t>(static_cast<size_t>(ht_cap)), *d_gk = ba.Alloc<uint64_t>(cap_g);
        auto *d_gv = ba.Alloc<uint8_t>(cap_g);
        if (!d_kpfx || !d_ht || !d_sgid || !d_gk || !d_gv || !d_meta) return TENZZA_AGG_OK;
        if (HipFail(hipMemcpyAsync(d_kpfx, h_kpfx.data(), h_kpfx.size() * sizeof(uint32_t), hipMemcpyHostToDevice, stream)) ||
            HipFail(hipMemsetAsync(d_ht, 0xFF, static_cast<size_t>(ht_cap) * sizeof(uint64_t), stream)) ||
            HipFail(hipMemsetAsync(d_meta, 0, sizeof(uint32_t) * 6u, stream))) { handled_out = true; return TENZZA_AGG_ERR_KERNEL_LAUNCH; }
        if (total_kwork > 0u) {
            RleGroupedInsertKeysKernel<<<std::min<uint32_t>(1024u, std::max<uint32_t>(1u, GridBlocksFor(total_kwork))), kBlockThreads, 0, stream>>>(
                key_fcv, key_dtype, d_kpfx, total_kwork, gfilt, d_ht, ht_cap - 1ULL, &d_meta[0], &d_meta[4]);
            if (HipFail(hipGetLastError())) { handled_out = true; return TENZZA_AGG_ERR_KERNEL_LAUNCH; }
        }
        RleGroupedCompactKeysKernel<<<std::max<uint32_t>(1u, GridBlocksFor(ht_cap)), kBlockThreads, 0, stream>>>(
            d_ht, ht_cap, &d_meta[0], d_sgid, &d_meta[2], d_gk, d_gv, &d_meta[5], result->capacity_groups);
        uint32_t hm[6]{};
        if (HipFail(hipGetLastError()) || HipFail(hipMemcpyAsync(sc.h_meta(), d_meta, sizeof(hm), hipMemcpyDeviceToHost, stream)) ||
            HipFail(hipStreamSynchronize(stream))) { handled_out = true; return TENZZA_AGG_ERR_KERNEL_LAUNCH; }
        p1_guard.Disarm(); std::memcpy(hm, sc.h_meta(), sizeof(hm));
        if (hm[4] != 0u) { if (ht_cap >= max_ht) return TENZZA_AGG_OK; ht_cap = std::min<uint64_t>(max_ht, ht_cap * 2ULL); continue; }
        const uint64_t out_g = hm[5];
        if (out_g == 0ULL) {
            handled_out = true; result->out_num_groups = 0ULL; result->executed_variant = out_var;
            result->out_key_cols[0].row_count = 0ULL; result->out_key_cols[0].has_nulls = 0u;
            for (uint32_t a = 0u; a < plan->num_aggs; ++a) { result->out_agg_cols[a].row_count = 0ULL; result->out_agg_cols[a].has_nulls = 0u; }
            return TENZZA_AGG_OK;
        }
        if (out_g > result->capacity_groups) { handled_out = true; result->out_num_groups = out_g; return TENZZA_AGG_ERR_BUFFER_TOO_SMALL; }
        const size_t soa_need = EstimateRleBatchSoaBytes(specs, out_g) + AlignUp(specs.size() * sizeof(RleAggWorkSpec)) + AlignUp(sizeof(uint32_t) * (plan->num_aggs + 2u)) + 1024u;
        DeviceBuf d_soa(stream); StreamSyncGuard sync_guard;
        if (!tracker.CanReserve(p1_need + soa_need) || !d_soa.Alloc(soa_need, &tracker, stream)) return TENZZA_AGG_OK;
        sync_guard.Arm(stream); BumpAlloc sba(d_soa.As<uint8_t>(), d_soa.bytes);
        if (!AllocAndInitRleBatchSoa(specs, out_g, sba, stream)) return TENZZA_AGG_OK;
        auto *d_specs = sba.Alloc<RleAggWorkSpec>(specs.size()); auto *d_flags = sba.Alloc<uint32_t>(plan->num_aggs + 2u);
        if (!d_specs || !d_flags) return TENZZA_AGG_OK;
        handled_out = true;
        if (HipFail(hipMemcpyAsync(d_specs, specs.data(), specs.size() * sizeof(RleAggWorkSpec), hipMemcpyHostToDevice, stream)) ||
            HipFail(hipMemsetAsync(d_flags, 0, sizeof(uint32_t) * (plan->num_aggs + 2u), stream))) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        if (total_kwork > 0u) {
            RleGroupedAccumKernel<<<std::min<uint32_t>(1024u, std::max<uint32_t>(1u, GridBlocksFor(total_kwork))), kBlockThreads, 0, stream>>>(
                key_fcv, key_dtype, d_kpfx, total_kwork, gfilt, d_ht, d_sgid, ht_cap - 1ULL, &d_meta[2], d_specs, plan->num_aggs, &d_flags[0]);
            if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        const uint32_t fgrid = std::max<uint32_t>(1u, GridBlocksFor(out_g));
        RleWriteKeysKernel<<<fgrid, kBlockThreads, 0, stream>>>(d_gk, d_gv, out_g, key_dtype, result->out_key_cols[0].d_data, result->out_key_cols[0].d_valid_bits, &d_flags[1]);
        if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        for (uint32_t a = 0u; a < plan->num_aggs; ++a) {
            RleFinalizeSingleAggKernel<<<fgrid, kBlockThreads, 0, stream>>>(specs[a], out_g, &d_flags[2u + a], &d_flags[0]);
            if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        const size_t fbytes = sizeof(uint32_t) * (plan->num_aggs + 2u);
        if (HipFail(hipMemcpyAsync(sc.h_meta(), d_flags, fbytes, hipMemcpyDeviceToHost, stream)) || HipFail(hipStreamSynchronize(stream))) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        sync_guard.Disarm(); d_soa.MarkSynced();
        uint32_t hf[TENZZA_AGG_MAX_AGGS + 2u]{}; std::memcpy(hf, sc.h_meta(), fbytes);
        if (hf[0] != 0u) return TENZZA_AGG_ERR_OVERFLOW;
        result->out_num_groups = out_g; result->executed_variant = out_var;
        result->out_key_cols[0].row_count = out_g; result->out_key_cols[0].has_nulls = (hf[1] != 0u) ? 1u : 0u;
        for (uint32_t a = 0u; a < plan->num_aggs; ++a) { result->out_agg_cols[a].row_count = out_g; result->out_agg_cols[a].has_nulls = (hf[2u + a] != 0u) ? 1u : 0u; }
        return TENZZA_AGG_OK;
    }
    return TENZZA_AGG_OK;
}

} // namespace tenzza::agg
