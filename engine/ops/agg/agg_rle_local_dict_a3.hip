// SPDX-License-Identifier: Apache-2.0
// Variant A3 RLE pre-aggregation, LocalDict entry-weight COUNT(*) fast path, and ephemeral LocalDict hash/len kernels.

#include "ops/agg/grouped_agg_internal.hpp"
#include "storage/block_fsst_sym_cache.hpp"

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
    const bool df = (seg.encoding == TENZZA_VNATIVE_SEG_DICT_FSST && seg.has_symtable != 0u &&
                     vn.d_fsst_syms != nullptr && vn.d_fsst_slens != nullptr);
    s_seg->is_dict_fsst = df ? 1u : 0u;
    const uint64_t fbase = static_cast<uint64_t>(seg.fsst_seg_id) * 256ULL;
    s_seg->fsst_syms = df ? (vn.d_fsst_syms + fbase) : nullptr;
    s_seg->fsst_slens = df ? (vn.d_fsst_slens + fbase) : nullptr;
}

static __device__ __noinline__ uint64_t HashLocalDictEntrySlowDev(const EphemDictSegPod *s_seg,
                                                                  uint32_t code) {
    const auto sp = tenzza::tl::VarcharNativeReadLocalDictEntry(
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
    const auto sp = tenzza::tl::VarcharNativeReadLocalDictEntry(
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
    const auto sp = tenzza::tl::VarcharNativeReadLocalDictEntry(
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

} // namespace tenzza::agg
