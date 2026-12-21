// SPDX-License-Identifier: Apache-2.0
// Variant A7 Stage -1: Weighted LocalDict-Entry Exact Top-K Fast Path.

#include "ops/agg/agg_bloom_device_helpers.hpp"

namespace tenzza::agg {

// Minimal descending COUNT(*) comparator for LocalDict Top-K (placed in named namespace so
// CUB/rocPRIM MergeSortPairs avoids internal-linkage warnings and skips general A7GroupOrderLess).
struct A7CountDescLess {
    const uint64_t *cnts;

    __host__ __device__ inline bool operator()(uint32_t ga, uint32_t gb) const {
        const uint64_t a = cnts[ga];
        const uint64_t b = cnts[gb];
        if (a != b) return a > b;
        return ga < gb;
    }
};

namespace {

// ---------------------------------------------------------------------------
// Weighted LocalDict-Entry Exact Top-K Fast Path Helpers & Kernels
// ---------------------------------------------------------------------------

// Early-exit check verifying whether every row in `col` equals row 0 (including all-NULL).
__global__ void CheckColAllEqualKernel(GaggDeviceCol col, uint64_t num_rows,
                                       uint32_t *d_not_const) {
    if (num_rows <= 1ULL) return;
    const bool v0 = ColRowValid(col, 0ULL);
    const bool is_flat_varchar = (col.dtype == TENZZA_DTYPE_VARCHAR && col.is_flex_varchar == 0u);
    const uint64_t k0 = (!is_flat_varchar && v0) ? EncodeTotalOrderKey64Fixed(col, 0ULL) : 0ULL;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    uint32_t iter = 0u;
    for (uint64_t r = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; r < num_rows;
         r += stride, ++iter) {
        if ((iter & 15u) == 0u &&
            *reinterpret_cast<const volatile uint32_t *>(d_not_const) != 0u) {
            return;
        }
        const bool vr = ColRowValid(col, r);
        if (vr != v0) {
            atomicOr(d_not_const, 1u);
            return;
        }
        if (vr) {
            const bool eq = is_flat_varchar ? VarcharRowsEqual(col, 0ULL, r)
                                            : (EncodeTotalOrderKey64Fixed(col, r) == k0);
            if (!eq) {
                atomicOr(d_not_const, 1u);
                return;
            }
        }
    }
}

__device__ inline uint32_t VNativeLocalDictFindSegDev(const uint32_t *d_ld_prefix,
                                                      uint32_t num_segs, uint32_t eid) {
    uint32_t lo = 0u;
    uint32_t hi = num_segs;
    while (lo + 1u < hi) {
        const uint32_t mid = lo + ((hi - lo) >> 1u);
        if (d_ld_prefix[mid] <= eid) lo = mid;
        else hi = mid;
    }
    return lo;
}

__device__ inline bool VNativeLocalDictEntriesEqualRawDev(
    const tenzza::storage::internal::VarcharNativeSegDesc *d_segs, const uint32_t *d_idx,
    const uint8_t *d_bytes, const uint32_t *d_ld_prefix, uint32_t num_segs, uint32_t eid_a,
    uint32_t eid_b) {
    if (eid_a == eid_b) return true;
    const uint32_t seg_a = VNativeLocalDictFindSegDev(d_ld_prefix, num_segs, eid_a);
    const uint32_t seg_b = VNativeLocalDictFindSegDev(d_ld_prefix, num_segs, eid_b);
    const uint32_t code_a = eid_a - d_ld_prefix[seg_a];
    const uint32_t code_b = eid_b - d_ld_prefix[seg_b];
    if (seg_a == seg_b && code_a == code_b) return true;
    const auto &sa = d_segs[seg_a];
    const auto &sb = d_segs[seg_b];
    const auto sp_a = tenzza::tl::VarcharNativeReadLocalDictEntry(
        code_a, sa.num_entries, sa.empty_code, sa.bytes_len, d_idx ? (d_idx + sa.idx_off) : nullptr,
        d_bytes ? (d_bytes + sa.bytes_off) : nullptr);
    const auto sp_b = tenzza::tl::VarcharNativeReadLocalDictEntry(
        code_b, sb.num_entries, sb.empty_code, sb.bytes_len, d_idx ? (d_idx + sb.idx_off) : nullptr,
        d_bytes ? (d_bytes + sb.bytes_off) : nullptr);
    return tenzza::storage::internal::VNativeSpansEqualDev(sp_a, nullptr, nullptr, sp_b, nullptr,
                                                         nullptr);
}

__device__ inline bool VNativeLocalDictEntriesEqualDev(
    const tenzza::storage::internal::VNativeColView &vn, const uint32_t *d_ld_prefix,
    uint32_t num_segs, uint32_t eid_a, uint32_t eid_b) {
    return VNativeLocalDictEntriesEqualRawDev(vn.d_segs, vn.d_idx, vn.d_bytes, d_ld_prefix,
                                              num_segs, eid_a, eid_b);
}

struct A7LocalDictHhCtx {
    const tenzza::storage::internal::VarcharNativeSegDesc *d_segs;
    const uint32_t *d_idx;
    const uint8_t *d_bytes;
    const uint32_t *d_ld_prefix;
    uint64_t *d_hh_slots;
    uint64_t *d_hh_hash;
    uint32_t *d_hh_lb;
    uint32_t *d_hh_occupied;
    uint32_t num_segs;
};

struct A7LocalDictSegSmemPod {
    uint32_t cur_s;
    uint32_t base;
    uint32_t end;
    uint32_t num_entries;
    uint32_t empty_code;
    uint32_t bytes_len;
    uint64_t weights_off;
    const uint32_t *idx_buf;
    const uint8_t *seg_bytes;
};

static __device__ __noinline__ void LoadLocalDictSegMetaDev(
    const A7LocalDictHhCtx *ctx, uint32_t pos32, A7LocalDictSegSmemPod *s_seg) {
    uint32_t s = 0u;
    if (s_seg->cur_s != 0xFFFFFFFFu && s_seg->cur_s + 1u < ctx->num_segs &&
        pos32 >= s_seg->end && pos32 < ctx->d_ld_prefix[s_seg->cur_s + 2u]) {
        s = s_seg->cur_s + 1u;
    } else {
        s = VNativeLocalDictFindSegDev(ctx->d_ld_prefix, ctx->num_segs, pos32);
    }
    s_seg->cur_s = s;
    s_seg->base = ctx->d_ld_prefix[s];
    s_seg->end = ctx->d_ld_prefix[s + 1u];
    const auto &seg = ctx->d_segs[s];
    s_seg->num_entries = seg.num_entries;
    s_seg->empty_code = seg.empty_code;
    s_seg->bytes_len = seg.bytes_len;
    s_seg->weights_off = seg.weights_off;
    s_seg->idx_buf = ctx->d_idx ? (ctx->d_idx + seg.idx_off) : nullptr;
    s_seg->seg_bytes = ctx->d_bytes ? (ctx->d_bytes + seg.bytes_off) : nullptr;
}

static __device__ __noinline__ uint32_t CheckLocalDictSpecialDev(const A7LocalDictSegSmemPod *s_seg,
                                                                 uint32_t code) {
    const auto sp = tenzza::tl::VarcharNativeReadLocalDictEntry(
        code, s_seg->num_entries, s_seg->empty_code, s_seg->bytes_len, s_seg->idx_buf,
        s_seg->seg_bytes);
    if (sp.is_null != 0u) return 1u;
    if (sp.len == 0u) return 2u;
    return 0u;
}

static __device__ __noinline__ void A7LocalDictTrackHh(const A7LocalDictHhCtx *ctx, uint64_t fh,
                                                       uint32_t feid, uint32_t fw) {
    (void)feid;
    const uint64_t h_nz = (fh == 0ULL) ? 1ULL : fh;
    uint64_t *d_hh_hash = ctx->d_hh_hash;
    uint32_t *d_hh_lb = ctx->d_hh_lb;
    uint32_t *d_hh_occupied = ctx->d_hh_occupied;
    uint32_t sl = static_cast<uint32_t>(h_nz) & kCmsHhMask;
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
        sl = (sl + 1u) & kCmsHhMask;
    }
}

// Ultra-lean weighted CMS Pass 1 over pre-hashed LocalDict entries (d_dict_h64 + d_local_weights).
// Decoupled from ComputeEphemeralLocalDictHashesKernel so HBM string streaming runs at full
// bandwidth (~900 GB/s), while this pure-integer pass runs with <= 32 regs, 0 stack, 0 spills,
// block-shared segment metadata, and zero per-tile barriers inside each segment.
// d_special[0] = null_total, [1] = empty_total, [2] = null_eid, [3] = empty_eid.
__launch_bounds__(256)
__global__ void A7LocalDictWeightedCmsFromHashesKernel(
    tenzza::storage::internal::VNativeColView vn, const uint32_t *d_local_weights,
    const uint64_t *d_dict_h64, const uint32_t *d_ld_prefix, uint32_t num_segs,
    uint32_t total_entries, uint32_t hh_thresh, uint32_t *d_cms, uint32_t cms_mask,
    uint64_t *d_hh_slots, uint64_t *d_hh_hash, uint32_t *d_hh_lb, uint32_t *d_hh_occupied,
    uint64_t *d_special) {
    __shared__ A7LocalDictHhCtx s_hh_ctx;
    __shared__ A7LocalDictSegSmemPod s_seg;
    const uint32_t tid = threadIdx.x;
    if (tid == 0u) {
        s_hh_ctx.d_segs = vn.d_segs;
        s_hh_ctx.d_idx = vn.d_idx;
        s_hh_ctx.d_bytes = vn.d_bytes;
        s_hh_ctx.d_ld_prefix = d_ld_prefix;
        s_hh_ctx.d_hh_slots = d_hh_slots;
        s_hh_ctx.d_hh_hash = d_hh_hash;
        s_hh_ctx.d_hh_lb = d_hh_lb;
        s_hh_ctx.d_hh_occupied = d_hh_occupied;
        s_hh_ctx.num_segs = num_segs;
        s_seg.cur_s = 0xFFFFFFFFu;
        s_seg.base = 0u;
        s_seg.end = 0u;
        s_seg.num_entries = 0u;
        s_seg.empty_code = 0xFFFFFFFFu;
        s_seg.bytes_len = 0u;
        s_seg.weights_off = 0ULL;
        s_seg.idx_buf = nullptr;
        s_seg.seg_bytes = nullptr;
    }
    __syncthreads();

    uint64_t entry_begin = 0ULL;
    uint64_t entry_end = 0ULL;
    ComputeBlockRowChunk(static_cast<uint64_t>(total_entries), entry_begin, entry_end);

    uint64_t local_null_w = 0ULL;
    uint64_t local_empty_w = 0ULL;
    uint32_t local_null_eid = kEmptyRowId;
    uint32_t local_empty_eid = kEmptyRowId;

    uint64_t pos = entry_begin;
    while (pos < entry_end) {
        const uint32_t pos32 = static_cast<uint32_t>(pos);
        if (tid == 0u) {
            LoadLocalDictSegMetaDev(&s_hh_ctx, pos32, &s_seg);
        }
        __syncthreads();

        const uint64_t seg_limit = (entry_end < static_cast<uint64_t>(s_seg.end))
                                       ? entry_end
                                       : static_cast<uint64_t>(s_seg.end);
        const uint32_t seg_base = s_seg.base;
        const uint32_t seg_num_entries = s_seg.num_entries;
        const uint32_t seg_empty_code = s_seg.empty_code;
        const uint32_t *seg_weights = d_local_weights + s_seg.weights_off;

        for (uint64_t e64 = pos + tid; e64 < seg_limit; e64 += kBlockThreads) {
            const uint32_t eid = static_cast<uint32_t>(e64);
            const uint32_t code = eid - seg_base;
            if (code >= seg_num_entries) continue;
            const uint32_t w = StreamLoadU32(&seg_weights[code]);
            if (w == 0u) continue;
            if (code == 0u) {
                local_null_w += static_cast<uint64_t>(w);
                if (local_null_eid == kEmptyRowId) local_null_eid = eid;
                continue;
            }
            if (code == seg_empty_code) {
                local_empty_w += static_cast<uint64_t>(w);
                if (local_empty_eid == kEmptyRowId) local_empty_eid = eid;
                continue;
            }
            const uint64_t h64 = StreamLoadU64(&d_dict_h64[eid]);
            if (h64 == 0xBF58476D1CE4E5B9ULL) {
                const uint32_t sp_cls = CheckLocalDictSpecialDev(&s_seg, code);
                if (sp_cls == 1u) {
                    local_null_w += static_cast<uint64_t>(w);
                    if (local_null_eid == kEmptyRowId) local_null_eid = eid;
                    continue;
                }
                if (sp_cls == 2u) {
                    local_empty_w += static_cast<uint64_t>(w);
                    if (local_empty_eid == kEmptyRowId) local_empty_eid = eid;
                    continue;
                }
            }
            const uint32_t i0 = Cms1IndexFromHash(h64, cms_mask);
            const uint32_t est = atomicAdd(&d_cms[i0], w) + w;
            if (est >= hh_thresh) {
                A7LocalDictTrackHh(&s_hh_ctx, h64, eid, w);
            }
        }
        __syncthreads();
        pos = seg_limit;
    }

    if (local_null_w != 0ULL) {
        AtomicAddU64(&d_special[0], local_null_w);
        if (local_null_eid != kEmptyRowId) {
            AtomicCasU64(&d_special[2], kEmptyEntryU64, static_cast<uint64_t>(local_null_eid));
        }
    }
    if (local_empty_w != 0ULL) {
        AtomicAddU64(&d_special[1], local_empty_w);
        if (local_empty_eid != kEmptyRowId) {
            AtomicCasU64(&d_special[3], kEmptyEntryU64, static_cast<uint64_t>(local_empty_eid));
        }
    }
}

__global__ void A7LocalDictFilterCandidatesKernel(
    tenzza::storage::internal::VNativeColView vn, const uint32_t *d_local_weights,
    const uint64_t *d_dict_h64, const uint32_t *d_ld_prefix, uint32_t num_segs,
    uint32_t total_entries, uint32_t t_lb, const uint32_t *d_cms, uint32_t cms_mask,
    uint32_t max_out, uint32_t *d_cand_eids, uint32_t *d_cand_weights, uint32_t *d_cand_cnt) {
    __shared__ uint32_t s_tile_cnt;
    __shared__ uint32_t s_tile_base;
    uint64_t entry_begin = 0ULL;
    uint64_t entry_end = 0ULL;
    ComputeBlockRowChunk(static_cast<uint64_t>(total_entries), entry_begin, entry_end);
    const uint32_t tid = threadIdx.x;

    uint32_t cur_s = 0xFFFFFFFFu;
    uint32_t cur_base = 0u;
    uint32_t cur_end = 0u;
    uint32_t cur_num_entries = 0u;
    uint32_t cur_empty_code = 0xFFFFFFFFu;
    uint32_t cur_bytes_len = 0u;
    uint64_t cur_weights_off = 0ULL;
    const uint32_t *cur_idx_buf = nullptr;
    const uint8_t *cur_seg_bytes = nullptr;

    for (uint64_t base = entry_begin; base < entry_end; base += kBlockThreads) {
        if (tid == 0u) s_tile_cnt = 0u;
        __syncthreads();
        const uint64_t e64 = base + tid;
        bool keep = false;
        uint32_t eid_keep = 0u;
        uint32_t w_keep = 0u;
        uint32_t local_off = 0u;
        if (e64 < entry_end) {
            const uint32_t eid = static_cast<uint32_t>(e64);
            if (cur_s == 0xFFFFFFFFu || eid < cur_base || eid >= cur_end) {
                uint32_t s = 0u;
                if (cur_s != 0xFFFFFFFFu && cur_s + 1u < num_segs && eid >= cur_end &&
                    eid < d_ld_prefix[cur_s + 2u]) {
                    s = cur_s + 1u;
                } else {
                    s = VNativeLocalDictFindSegDev(d_ld_prefix, num_segs, eid);
                }
                cur_s = s;
                cur_base = d_ld_prefix[s];
                cur_end = d_ld_prefix[s + 1u];
                const auto &seg = vn.d_segs[s];
                cur_num_entries = seg.num_entries;
                cur_empty_code = seg.empty_code;
                cur_bytes_len = seg.bytes_len;
                cur_weights_off = seg.weights_off;
                cur_idx_buf = vn.d_idx ? (vn.d_idx + seg.idx_off) : nullptr;
                cur_seg_bytes = vn.d_bytes ? (vn.d_bytes + seg.bytes_off) : nullptr;
            }
            const uint32_t code = eid - cur_base;
            if (code > 0u && code < cur_num_entries) {
                const uint32_t w = StreamLoadU32(&d_local_weights[cur_weights_off + code]);
                if (w > 0u) {
                    const uint64_t h64 = StreamLoadU64(&d_dict_h64[eid]);
                    bool skip_special = false;
                    if (code == cur_empty_code || h64 == 0xBF58476D1CE4E5B9ULL) {
                        const auto sp = tenzza::tl::VarcharNativeReadLocalDictEntry(
                            code, cur_num_entries, cur_empty_code, cur_bytes_len, cur_idx_buf,
                            cur_seg_bytes);
                        if (sp.is_null != 0u || sp.len == 0u) skip_special = true;
                    }
                    if (!skip_special) {
                        const uint32_t i0 = Cms1IndexFromHash(h64, cms_mask);
                        if (ReadOnlyLoadU32(&d_cms[i0]) >= t_lb) {
                            keep = true;
                            eid_keep = eid;
                            w_keep = w;
                            local_off = atomicAdd(&s_tile_cnt, 1u);
                        }
                    }
                }
            }
        }
        __syncthreads();
        if (tid == 0u && s_tile_cnt != 0u) {
            s_tile_base = atomicAdd(d_cand_cnt, s_tile_cnt);
        }
        __syncthreads();
        if (keep) {
            const uint32_t pos = s_tile_base + local_off;
            if (pos < max_out) {
                d_cand_eids[pos] = eid_keep;
                d_cand_weights[pos] = w_keep;
            }
        }
    }
}

__global__ void A7LocalDictAggCandsKernel(
    tenzza::storage::internal::VNativeColView vn, const uint64_t *d_dict_h64,
    const uint32_t *d_ld_prefix, uint32_t num_segs, const uint32_t *d_cand_eids,
    const uint32_t *d_cand_weights, uint64_t cand_cnt, uint64_t *d_entries, uint64_t *d_slot_cnt,
    uint64_t cap_mask, uint64_t max_probe, uint32_t *d_need_grow) {
    __shared__ uint32_t s_comb_slot[kFusedCountCombSlots];
    __shared__ uint64_t s_comb_cnt[kFusedCountCombSlots];
    FusedCountCombInit(s_comb_slot, s_comb_cnt);

    uint64_t row_begin = 0ULL;
    uint64_t row_end = 0ULL;
    ComputeBlockRowChunk(cand_cnt, row_begin, row_end);
    bool aborted = false;

    for (uint64_t i = row_begin + threadIdx.x; i < row_end; i += kBlockThreads) {
        if (*reinterpret_cast<const volatile uint32_t *>(d_need_grow) != 0u) {
            aborted = true;
            break;
        }
        const uint32_t eid = d_cand_eids[i];
        const uint64_t w = static_cast<uint64_t>(d_cand_weights[i]);
        const uint64_t h64 = ReadOnlyLoadU64(&d_dict_h64[eid]);
        const uint32_t tag = static_cast<uint32_t>(h64 >> 32u);
        const uint64_t desired = (static_cast<uint64_t>(tag) << 32u) | static_cast<uint64_t>(eid);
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
            const uint32_t ceid = static_cast<uint32_t>(cur & 0xFFFFFFFFULL);
            if (ctag == tag && VNativeLocalDictEntriesEqualDev(vn, d_ld_prefix, num_segs, ceid, eid)) {
                matched = static_cast<uint32_t>(sl);
                break;
            }
        }
        if (matched == kEmptyRowId) {
            atomicOr(d_need_grow, 1u);
            aborted = true;
            break;
        }
        FusedCountCombAdd(s_comb_slot, s_comb_cnt, d_slot_cnt, matched, w);
    }
    if (!aborted) {
        FusedCountCombFlush(s_comb_slot, s_comb_cnt, d_slot_cnt, d_need_grow);
    } else {
        __syncthreads();
    }
}

__global__ void A7CollectGeThreshGidsKernel(const uint64_t *d_counts, uint64_t num_groups,
                                            uint64_t thresh, uint32_t max_out, uint32_t *d_gids,
                                            uint32_t *d_cursor) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t g = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; g < num_groups;
         g += stride) {
        if (d_counts[g] >= thresh) {
            const uint32_t pos = atomicAdd(d_cursor, 1u);
            if (pos < max_out) d_gids[pos] = static_cast<uint32_t>(g);
        }
    }
}

__global__ void A7GatherWinEidsAndCntsKernel(const uint32_t *d_grp_eids, const uint64_t *d_grp_cnts,
                                             const uint32_t *d_sel_gids, uint64_t out_groups,
                                             uint32_t *d_win_eids, uint64_t *d_win_cnts) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t j = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; j < out_groups;
         j += stride) {
        const uint32_t g = d_sel_gids[j];
        d_win_eids[j] = d_grp_eids[g];
        d_win_cnts[j] = d_grp_cnts[g];
    }
}

// Finds one exact real input row ID inside the winning LocalDict segment for each winning group.
// Launches 1 block per winning group (<= 2048); stops as soon as the first matching row is found.
__global__ void A7LocalDictFindRepRowsKernel(
    tenzza::storage::internal::VNativeColView vn, const uint32_t *d_ld_prefix, uint32_t num_segs,
    const uint32_t *d_win_eids, uint32_t out_groups, uint32_t *d_sel_reps, uint32_t *d_miss_flag) {
    __shared__ uint32_t s_found;
    const uint32_t j = blockIdx.x;
    if (j >= out_groups) return;
    const uint32_t tid = threadIdx.x;
    if (tid == 0u) s_found = kEmptyRowId;
    __syncthreads();

    const uint32_t eid = d_win_eids[j];
    const uint32_t s = VNativeLocalDictFindSegDev(d_ld_prefix, num_segs, eid);
    const uint32_t target_code = eid - d_ld_prefix[s];
    const auto &seg = vn.d_segs[s];
    const uint8_t *packed = vn.d_packed ? (vn.d_packed + seg.packed_off) : nullptr;
    const uint64_t *vwords =
        (seg.valid_kind == TENZZA_VALID_BITMASK && vn.d_valid_bits != nullptr)
            ? (vn.d_valid_bits + (seg.valid_off >> 3u))
            : nullptr;

    for (uint32_t r = tid; r < seg.row_count; r += kBlockThreads) {
        if (*reinterpret_cast<const volatile uint32_t *>(&s_found) != kEmptyRowId) break;
        const bool is_valid = tenzza::tl::ValidityBitIsValid(seg.valid_kind, vwords, r);
        uint32_t c = is_valid ? tenzza::tl::UnpackBitpackedU32(packed, r, seg.bit_width) : 0u;
        if (c >= seg.num_entries) c = 0u;
        if (c == target_code) {
            atomicCAS(&s_found, kEmptyRowId, static_cast<uint32_t>(seg.row_start + r));
            break;
        }
    }
    __syncthreads();
    if (tid == 0u) {
        d_sel_reps[j] = s_found;
        if (s_found == kEmptyRowId) atomicOr(d_miss_flag, 1u);
    }
}

// Builds a 512-slot read-only hash probe table for P <= 256 distinct heavy-hitter candidate groups
// used to obtain an exact lower bound T_d on COUNT(DISTINCT val) before CMS pruning.

} // namespace

int32_t TryRunA7LocalDictTopK(A7StageContext &st, bool &handled_out) {
    handled_out = false;
    const GaggResolvedContext &ctx = st.ctx;
    const TenzzaAggPlanDesc *plan = st.plan;
    TenzzaAggResultDesc *result = st.result;
    ScratchBudgetTracker &tracker = st.tracker;
    hipStream_t stream = st.stream;
    uint8_t *h_meta = st.h_meta;
    uint8_t *const d_sc_stage = st.d_sc_stage;
    const size_t d_sc_stage_cap = st.d_sc_stage_cap;
    const uint64_t active_rows = st.active_rows;
    const uint32_t *d_act_rows = st.d_act_rows;
    const bool limit_sum_safe = st.limit_sum_safe;
    const uint64_t needed_window = st.needed_window;

    bool all_unfiltered_cstar = (ctx.aggs.num_aggs > 0u);
    for (uint32_t a = 0u; a < ctx.aggs.num_aggs; ++a) {
        if (ctx.aggs.aggs[a].agg_op != TENZZA_AGG_OP_COUNT_STAR ||
            ctx.aggs.aggs[a].has_filter != 0u) {
            all_unfiltered_cstar = false;
            break;
        }
    }
    bool &deferred_ld_hashes_computed = st.deferred_ld_hashes_computed;
    deferred_ld_hashes_computed = false;
    if (all_unfiltered_cstar && plan->d_global_filter_bitmask_or_null == nullptr &&
        ctx.aggs.global_filter == nullptr && d_act_rows == nullptr &&
        active_rows == ctx.row_count && limit_sum_safe && needed_window >= 1ULL &&
        needed_window <= 2048ULL && ((plan->order_desc & 0x01u) != 0u) && active_rows >= 262144ULL &&
        (plan->vram_budget_bytes == 0ULL || plan->vram_budget_bytes >= (64ULL << 20))) {
        int32_t k_ld = -1;
        bool ld_eligible = (ctx.keys.num_keys >= 1u);
        for (uint32_t k = 0u; k < ctx.keys.num_keys && ld_eligible; ++k) {
            const auto *vn = ctx.key_host_vnative[k];
            if (vn != nullptr && ctx.key_ephemeral_dict_h64[k] != nullptr &&
                ctx.key_ephemeral_ld_prefix[k] != nullptr &&
                ctx.key_ephemeral_total_entries[k] > 0u) {
                if (k_ld >= 0 || vn->d_local_weights == nullptr || vn->total_rows != ctx.row_count ||
                    vn->num_segs == 0u || vn->h_segs.size() != vn->num_segs ||
                    ctx.key_ephemeral_num_ld_segs[k] != vn->num_segs ||
                    static_cast<uint64_t>(ctx.key_ephemeral_total_entries[k]) >= ctx.row_count) {
                    ld_eligible = false;
                    break;
                }
                uint64_t sum_rows = 0ULL;
                for (uint32_t s = 0u; s < vn->num_segs; ++s) {
                    const auto &seg = vn->h_segs[s];
                    if (seg.encoding != TENZZA_VNATIVE_SEG_LOCAL_DICT ||
                        seg.num_entries == 0u) {
                        ld_eligible = false;
                        break;
                    }
                    sum_rows += static_cast<uint64_t>(seg.row_count);
                }
                if (sum_rows != vn->total_rows) {
                    ld_eligible = false;
                    break;
                }
                k_ld = static_cast<int32_t>(k);
            } else {
                const GaggDeviceCol &col = ctx.keys.cols[k];
                const bool can_check_const =
                    ctx.key_is_known_const[k] ||
                    (col.is_flex_varchar == 0u &&
                     ((col.data != nullptr && IsFixed64EncodableDType(col.dtype)) ||
                      col.dtype == TENZZA_DTYPE_VARCHAR));
                if (!can_check_const) {
                    ld_eligible = false;
                    break;
                }
            }
        }
        if (k_ld < 0) ld_eligible = false;

        // Verify any non-metadata-proven sibling keys are truly constant across all rows.
        if (ld_eligible && ctx.keys.num_keys > 1u) {
            bool need_const_buf = false;
            for (uint32_t k = 0u; k < ctx.keys.num_keys; ++k) {
                if (static_cast<int32_t>(k) != k_ld && !ctx.key_is_known_const[k]) {
                    need_const_buf = true;
                    break;
                }
            }
            if (need_const_buf) {
                if (d_sc_stage_cap < sizeof(uint32_t)) {
                    ld_eligible = false;
                } else {
                    auto *d_not_const = reinterpret_cast<uint32_t *>(d_sc_stage);
                    const uint32_t cgrid = std::min<uint32_t>(
                        kInsertMaxBlocks, std::max<uint32_t>(1u, GridBlocksFor(active_rows)));
                    for (uint32_t k = 0u; k < ctx.keys.num_keys && ld_eligible; ++k) {
                        if (static_cast<int32_t>(k) == k_ld || ctx.key_is_known_const[k]) continue;
                        if (HipFail(hipMemsetAsync(d_not_const, 0, sizeof(uint32_t), stream))) {
                            ld_eligible = false;
                            break;
                        }
                        CheckColAllEqualKernel<<<cgrid, kBlockThreads, 0, stream>>>(
                            ctx.keys.cols[k], active_rows, d_not_const);
                        uint32_t h_nc = 1u;
                        if (HipFail(hipGetLastError()) ||
                            HipFail(hipMemcpyAsync(h_meta, d_not_const, sizeof(uint32_t),
                                                   hipMemcpyDeviceToHost, stream)) ||
                            !SyncStream(stream)) {
                            ld_eligible = false;
                            break;
                        }
                        std::memcpy(&h_nc, h_meta, sizeof(uint32_t));
                        if (h_nc != 0u) ld_eligible = false;
                    }
                }
            }
        }

        if (ld_eligible) {
            const uint32_t k_idx = static_cast<uint32_t>(k_ld);
            const auto *vn_host = ctx.key_host_vnative[k_idx];
            const auto vn_view = tenzza::storage::internal::MakeVNativeColView(*vn_host);
            const uint32_t num_segs = vn_host->num_segs;
            const uint32_t total_entries = ctx.key_ephemeral_total_entries[k_idx];
            const uint64_t *d_dict_h64 = ctx.key_ephemeral_dict_h64[k_idx];
            const uint32_t *d_ld_prefix = ctx.key_ephemeral_ld_prefix[k_idx];
            const uint32_t *d_local_weights = vn_host->d_local_weights;

            uint32_t cms_width = kCms1WidthSmall;
            if (active_rows >= 32000000ULL &&
                (plan->vram_budget_bytes == 0ULL || plan->vram_budget_bytes >= (128ULL << 20))) {
                cms_width = kCms1WidthLarge;
            } else if (active_rows >= 8000000ULL &&
                       (plan->vram_budget_bytes == 0ULL ||
                        plan->vram_budget_bytes >= (96ULL << 20))) {
                cms_width = kCms1WidthMed;
            }
            const size_t hh_slots_bytes = static_cast<size_t>(kCmsHhCap) * sizeof(uint64_t);
            const size_t hh_hash_bytes = static_cast<size_t>(kCmsHhCap) * sizeof(uint64_t);
            const size_t hh_lb_bytes = static_cast<size_t>(kCmsHhCap) * sizeof(uint32_t);
            const size_t hh_meta_reserve = hh_slots_bytes + hh_hash_bytes + hh_lb_bytes + 8192u;
            while (cms_width > kCms1WidthSmall &&
                   !tracker.CanReserve(static_cast<size_t>(cms_width) * sizeof(uint32_t) +
                                       hh_meta_reserve)) {
                cms_width >>= 1u;
            }
            const size_t cms_bytes = static_cast<size_t>(cms_width) * sizeof(uint32_t);
            const uint32_t cms_mask = cms_width - 1u;
            BumpAlloc st1_ba(d_sc_stage, d_sc_stage_cap);
            auto *d_hh_slots_ptr = st1_ba.Alloc<uint64_t>(kCmsHhCap);
            const size_t st1_z_start = st1_ba.off;
            auto *d_hh_hash_ptr = st1_ba.Alloc<uint64_t>(kCmsHhCap);
            auto *d_hh_lb_ptr = st1_ba.Alloc<uint32_t>(kCmsHhCap);
            auto *d_hh_occ_ptr = st1_ba.Alloc<uint32_t>(1u);
            const size_t st1_z_bytes = st1_ba.off - st1_z_start;
            auto *d_special_ptr = st1_ba.Alloc<uint64_t>(4u);
            DeviceBuf d_cms;
            if (d_hh_slots_ptr && d_hh_hash_ptr && d_hh_lb_ptr && d_hh_occ_ptr && d_special_ptr &&
                tracker.CanReserve(cms_bytes + hh_meta_reserve) &&
                d_cms.Alloc(cms_bytes, &tracker)) {
                uint64_t init_spec[4] = {0ULL, 0ULL, kEmptyEntryU64, kEmptyEntryU64};
                std::memcpy(h_meta, init_spec, sizeof(init_spec));
                if (!HipFail(hipMemsetAsync(d_cms.ptr, 0, cms_bytes, stream)) &&
                    !HipFail(hipMemsetAsync(d_hh_slots_ptr, 0xFF, hh_slots_bytes, stream)) &&
                    !HipFail(hipMemsetAsync(d_sc_stage + st1_z_start, 0, st1_z_bytes, stream)) &&
                    !HipFail(hipMemcpyAsync(d_special_ptr, h_meta, sizeof(init_spec),
                                            hipMemcpyHostToDevice, stream))) {
                    const uint32_t egrid = std::min<uint32_t>(
                        kInsertMaxBlocks, std::max<uint32_t>(1u, GridBlocksFor(total_entries)));
                    uint32_t *d_cms_ptr = d_cms.As<uint32_t>();
                    const uint32_t cms_mean =
                        static_cast<uint32_t>(active_rows / static_cast<uint64_t>(cms_width));
                    const uint32_t hh_thresh =
                        std::min<uint32_t>(128u, std::max<uint32_t>(16u, cms_mean * 2u + 12u));
                    bool ld_hash_ok = true;
                    bool fused_ld_cms_done = false;
                    if (ctx.key_ephemeral_hashes_deferred[k_idx] &&
                        ctx.key_ephemeral_dict_h64_mut[k_idx] != nullptr) {
                        EphemLocalDictCmsParams cms_params{};
                        cms_params.d_local_weights = d_local_weights;
                        cms_params.d_cms = d_cms_ptr;
                        cms_params.d_hh_slots = d_hh_slots_ptr;
                        cms_params.d_hh_hash = d_hh_hash_ptr;
                        cms_params.d_hh_lb = d_hh_lb_ptr;
                        cms_params.d_hh_occupied = d_hh_occ_ptr;
                        cms_params.d_special = d_special_ptr;
                        cms_params.cms_mask = cms_mask;
                        cms_params.hh_thresh = hh_thresh;
                        cms_params.hh_mask = kCmsHhMask;
                        ld_hash_ok =
                            MaterializeDeferredLocalDictHashesAndCms(stream, ctx, k_idx, cms_params);
                        if (ld_hash_ok) {
                            deferred_ld_hashes_computed = true;
                            fused_ld_cms_done = true;
                        }
                    }
                    if (ld_hash_ok && !fused_ld_cms_done) {
                        A7LocalDictWeightedCmsFromHashesKernel<<<egrid, kBlockThreads, 0, stream>>>(
                            vn_view, d_local_weights, d_dict_h64, d_ld_prefix, num_segs,
                            total_entries, hh_thresh, d_cms_ptr, cms_mask, d_hh_slots_ptr,
                            d_hh_hash_ptr, d_hh_lb_ptr, d_hh_occ_ptr, d_special_ptr);
                    }

                    uint64_t h_spec[4] = {0ULL, 0ULL, kEmptyEntryU64, kEmptyEntryU64};
                    if (ld_hash_ok && !HipFail(hipGetLastError()) &&
                        !HipFail(hipMemcpyAsync(h_meta + 64u, d_hh_lb_ptr, hh_lb_bytes,
                                                hipMemcpyDeviceToHost, stream)) &&
                        !HipFail(hipMemcpyAsync(h_meta, d_special_ptr, sizeof(h_spec),
                                                hipMemcpyDeviceToHost, stream)) &&
                        SyncStream(stream)) {
                        ctx.pending_default_stream_work = false;
                        std::memcpy(h_spec, h_meta, sizeof(h_spec));
                        const auto *p_hh_lb = reinterpret_cast<const uint32_t *>(h_meta + 64u);

                        const uint64_t null_total = h_spec[0];
                        const uint64_t empty_total = h_spec[1];
                        const uint64_t null_eid = h_spec[2];
                        const uint64_t empty_eid = h_spec[3];
                        const bool has_null_grp = (null_total > 0ULL && null_eid != kEmptyEntryU64);
                        const bool has_empty_grp =
                            (empty_total > 0ULL && empty_eid != kEmptyEntryU64);

                        std::vector<uint64_t> lb_vals;
                        lb_vals.reserve(256u);
                        for (uint32_t si = 0u; si < kCmsHhCap; ++si) {
                            const uint32_t v = p_hh_lb[si];
                            if (v > 0u) lb_vals.push_back(static_cast<uint64_t>(v));
                        }
                        if (has_null_grp) lb_vals.push_back(null_total);
                        if (has_empty_grp) lb_vals.push_back(empty_total);

                        uint64_t t_lb64 = 0ULL;
                        if (lb_vals.size() >= static_cast<size_t>(needed_window)) {
                            std::nth_element(lb_vals.begin(),
                                             lb_vals.begin() + static_cast<ptrdiff_t>(needed_window - 1ULL),
                                             lb_vals.end(), std::greater<uint64_t>{});
                            t_lb64 = lb_vals[static_cast<size_t>(needed_window - 1ULL)];
                        }

                        if (t_lb64 >= 8ULL) {
                            const uint32_t t_lb =
                                (t_lb64 > 0xFFFFFFFFULL) ? 0xFFFFFFFFu : static_cast<uint32_t>(t_lb64);
                            uint32_t cand_cap = static_cast<uint32_t>(std::min<uint64_t>(
                                static_cast<uint64_t>(total_entries),
                                std::max<uint64_t>(524288ULL,
                                                   static_cast<uint64_t>(total_entries) / 16ULL)));
                            const size_t cand_bytes =
                                static_cast<size_t>(cand_cap) * sizeof(uint32_t);
                            DeviceBuf d_cand_eids;
                            DeviceBuf d_cand_weights;
                            DeviceBuf d_cand_cnt;
                            if (tracker.CanReserve(cand_bytes * 2u + 4096u) &&
                                d_cand_eids.Alloc(cand_bytes, &tracker) &&
                                d_cand_weights.Alloc(cand_bytes, &tracker) &&
                                d_cand_cnt.Alloc(sizeof(uint32_t), &tracker) &&
                                !HipFail(hipMemsetAsync(d_cand_cnt.ptr, 0, sizeof(uint32_t),
                                                        stream))) {
                                A7LocalDictFilterCandidatesKernel<<<egrid, kBlockThreads, 0,
                                                                    stream>>>(
                                    vn_view, d_local_weights, d_dict_h64, d_ld_prefix, num_segs,
                                    total_entries, t_lb, d_cms_ptr, cms_mask, cand_cap,
                                    d_cand_eids.As<uint32_t>(), d_cand_weights.As<uint32_t>(),
                                    d_cand_cnt.As<uint32_t>());
                                uint32_t cand_cnt = 0u;
                                bool filter_ok =
                                    !HipFail(hipGetLastError()) &&
                                    !HipFail(hipMemcpyAsync(h_meta, d_cand_cnt.ptr,
                                                            sizeof(uint32_t), hipMemcpyDeviceToHost,
                                                            stream)) &&
                                    SyncStream(stream);
                                if (filter_ok) {
                                    std::memcpy(&cand_cnt, h_meta, sizeof(uint32_t));
                                    if (cand_cnt > cand_cap) {
                                        const size_t exact_bytes =
                                            static_cast<size_t>(cand_cnt) * sizeof(uint32_t);
                                        d_cand_eids.Reset();
                                        d_cand_weights.Reset();
                                        filter_ok =
                                            tracker.CanReserve(exact_bytes * 2u + 4096u) &&
                                            d_cand_eids.Alloc(exact_bytes, &tracker) &&
                                            d_cand_weights.Alloc(exact_bytes, &tracker) &&
                                            !HipFail(hipMemsetAsync(d_cand_cnt.ptr, 0,
                                                                    sizeof(uint32_t), stream));
                                        if (filter_ok) {
                                            A7LocalDictFilterCandidatesKernel<<<egrid, kBlockThreads,
                                                                                0, stream>>>(
                                                vn_view, d_local_weights, d_dict_h64, d_ld_prefix,
                                                num_segs, total_entries, t_lb, d_cms_ptr, cms_mask,
                                                cand_cnt, d_cand_eids.As<uint32_t>(),
                                                d_cand_weights.As<uint32_t>(),
                                                d_cand_cnt.As<uint32_t>());
                                            filter_ok = !HipFail(hipGetLastError()) &&
                                                        SyncStream(stream);
                                        }
                                    }
                                }
                                if (filter_ok) {
                                    d_cms.Reset();
                                    d_cand_cnt.Reset();

                                    uint64_t ng_reg = 0ULL;
                                    DeviceBuf d_entries;
                                    DeviceBuf d_slot_cnt;
                                    DeviceBuf d_flags;
                                    uint64_t ht_cap = 0ULL;
                                    bool agg_ok = true;
                                    if (cand_cnt > 0u) {
                                        agg_ok = false;
                                        if (d_flags.Alloc(sizeof(uint32_t) * 2u, &tracker)) {
                                            const uint64_t init_ndv = std::min<uint64_t>(
                                                static_cast<uint64_t>(cand_cnt),
                                                std::max<uint64_t>(
                                                    needed_window * 4ULL,
                                                    std::min<uint64_t>(
                                                        65536ULL, (active_rows / t_lb64) * 2ULL)));
                                            ht_cap = NextPow2(std::max<uint64_t>(64ULL, init_ndv * 2ULL));
                                            const uint64_t max_ht = NextPow2(std::max<uint64_t>(
                                                128ULL, static_cast<uint64_t>(cand_cnt) * 4ULL));
                                            const uint32_t agrid = std::min<uint32_t>(
                                                kInsertMaxBlocks,
                                                std::max<uint32_t>(1u, GridBlocksFor(cand_cnt)));
                                            while (ht_cap <= max_ht) {
                                                const size_t eb =
                                                    static_cast<size_t>(ht_cap) * sizeof(uint64_t);
                                                if (!tracker.CanReserve(eb * 2u + 4096u) ||
                                                    !d_entries.Alloc(eb, &tracker) ||
                                                    !d_slot_cnt.Alloc(eb, &tracker)) {
                                                    break;
                                                }
                                                auto *flags = d_flags.As<uint32_t>();
                                                const uint64_t max_probe =
                                                    (ht_cap >= max_ht)
                                                        ? ht_cap
                                                        : std::min<uint64_t>(ht_cap, 256ULL);
                                                if (HipFail(hipMemsetAsync(d_entries.ptr, 0xFF, eb,
                                                                           stream)) ||
                                                    HipFail(hipMemsetAsync(d_slot_cnt.ptr, 0, eb,
                                                                           stream)) ||
                                                    HipFail(hipMemsetAsync(flags, 0,
                                                                           sizeof(uint32_t) * 2u,
                                                                           stream))) {
                                                    break;
                                                }
                                                A7LocalDictAggCandsKernel<<<agrid, kBlockThreads, 0,
                                                                            stream>>>(
                                                    vn_view, d_dict_h64, d_ld_prefix, num_segs,
                                                    d_cand_eids.As<uint32_t>(),
                                                    d_cand_weights.As<uint32_t>(), cand_cnt,
                                                    d_entries.As<uint64_t>(),
                                                    d_slot_cnt.As<uint64_t>(), ht_cap - 1ULL,
                                                    max_probe, &flags[0]);
                                                uint32_t hf[2] = {0u, 0u};
                                                if (!LaunchLocalCountOccupied(
                                                        stream,
                                                        std::max<uint32_t>(1u,
                                                                           GridBlocksFor(ht_cap)),
                                                        d_entries.As<uint64_t>(), ht_cap,
                                                        &flags[1]) ||
                                                    HipFail(hipMemcpyAsync(h_meta, flags,
                                                                           sizeof(hf),
                                                                           hipMemcpyDeviceToHost,
                                                                           stream)) ||
                                                    !SyncStream(stream)) {
                                                    break;
                                                }
                                                std::memcpy(hf, h_meta, sizeof(hf));
                                                if (hf[0] != 0u) {
                                                    d_entries.Reset();
                                                    d_slot_cnt.Reset();
                                                    const uint64_t gsh =
                                                        (ht_cap * 4ULL <= max_ht && ht_cap < cand_cnt)
                                                            ? 2u
                                                            : 1u;
                                                    ht_cap <<= gsh;
                                                    continue;
                                                }
                                                ng_reg = hf[1];
                                                agg_ok = true;
                                                break;
                                            }
                                        }
                                    }
                                    d_cand_eids.Reset();
                                    d_cand_weights.Reset();

                                    const uint64_t num_spec_grps =
                                        (has_empty_grp ? 1ULL : 0ULL) + (has_null_grp ? 1ULL : 0ULL);
                                    const uint64_t total_ld_groups = ng_reg + num_spec_grps;
                                    if (agg_ok && total_ld_groups >= needed_window) {
                                        DeviceBuf d_grp_eids;
                                        DeviceBuf d_grp_cnts;
                                        DeviceBuf d_ge_t;
                                        if (d_grp_eids.Alloc(static_cast<size_t>(total_ld_groups) *
                                                                 sizeof(uint32_t),
                                                             &tracker) &&
                                            d_grp_cnts.Alloc(static_cast<size_t>(total_ld_groups) *
                                                                 sizeof(uint64_t),
                                                             &tracker) &&
                                            d_ge_t.Alloc(sizeof(uint32_t) * 2u, &tracker) &&
                                            !HipFail(hipMemsetAsync(d_ge_t.ptr, 0,
                                                                    sizeof(uint32_t) * 2u,
                                                                    stream))) {
                                            bool compact_ok = true;
                                            if (ng_reg > 0ULL) {
                                                if (!LaunchLocalCompactSlotsWithCount(
                                                        stream,
                                                        std::max<uint32_t>(1u,
                                                                           GridBlocksFor(ht_cap)),
                                                        d_entries.As<uint64_t>(),
                                                        d_slot_cnt.As<uint64_t>(), ht_cap,
                                                        d_grp_eids.As<uint32_t>(),
                                                        d_grp_cnts.As<uint64_t>(),
                                                        d_ge_t.As<uint32_t>() + 1u)) {
                                                    compact_ok = false;
                                                }
                                            }
                                            if (compact_ok && num_spec_grps > 0ULL) {
                                                uint32_t spec_eids[2] = {0u, 0u};
                                                uint64_t spec_cnts[2] = {0ULL, 0ULL};
                                                uint32_t si = 0u;
                                                if (has_empty_grp) {
                                                    spec_eids[si] = static_cast<uint32_t>(empty_eid);
                                                    spec_cnts[si] = empty_total;
                                                    ++si;
                                                }
                                                if (has_null_grp) {
                                                    spec_eids[si] = static_cast<uint32_t>(null_eid);
                                                    spec_cnts[si] = null_total;
                                                    ++si;
                                                }
                                                std::memcpy(h_meta, spec_eids,
                                                            static_cast<size_t>(si) *
                                                                sizeof(uint32_t));
                                                std::memcpy(h_meta + 16u, spec_cnts,
                                                            static_cast<size_t>(si) *
                                                                sizeof(uint64_t));
                                                if (HipFail(hipMemcpyAsync(
                                                        d_grp_eids.As<uint32_t>() + ng_reg,
                                                        h_meta,
                                                        static_cast<size_t>(si) * sizeof(uint32_t),
                                                        hipMemcpyHostToDevice, stream)) ||
                                                    HipFail(hipMemcpyAsync(
                                                        d_grp_cnts.As<uint64_t>() + ng_reg,
                                                        h_meta + 16u,
                                                        static_cast<size_t>(si) * sizeof(uint64_t),
                                                        hipMemcpyHostToDevice, stream))) {
                                                    compact_ok = false;
                                                }
                                            }
                                            if (compact_ok) {
                                                uint32_t ge_t = 0u;
                                                if (LaunchA7CountGeThreshGroups(
                                                        stream,
                                                        std::max<uint32_t>(
                                                            1u, GridBlocksFor(total_ld_groups)),
                                                        d_grp_cnts.As<uint64_t>(), total_ld_groups,
                                                        t_lb64, d_ge_t.As<uint32_t>()) &&
                                                    !HipFail(hipMemcpyAsync(
                                                        h_meta, d_ge_t.ptr, sizeof(uint32_t),
                                                        hipMemcpyDeviceToHost, stream)) &&
                                                    SyncStream(stream)) {
                                                    std::memcpy(&ge_t, h_meta,
                                                                sizeof(uint32_t));
                                                    d_entries.Reset();
                                                    d_slot_cnt.Reset();
                                                    d_flags.Reset();
                                                    if (static_cast<uint64_t>(ge_t) >=
                                                        needed_window) {
                                                        const uint64_t offset = plan->offset_m;
                                                        const uint64_t out_groups = plan->limit_k;
                                                        if (out_groups > result->capacity_groups) {
                                                            result->out_num_groups = out_groups;
                                                            handled_out = true;
                                                            return TENZZA_AGG_ERR_BUFFER_TOO_SMALL;
                                                        }
                                                        DeviceBuf d_sel_ids;
                                                        DeviceBuf d_dummy;
                                                        DeviceBuf d_win_eids;
                                                        DeviceBuf d_win_cnts;
                                                        DeviceBuf d_sel_reps;
                                                        DeviceBuf d_miss;
                                                        if (d_sel_ids.Alloc(
                                                                static_cast<size_t>(ge_t) *
                                                                    sizeof(uint32_t),
                                                                &tracker) &&
                                                            d_dummy.Alloc(static_cast<size_t>(ge_t),
                                                                          &tracker) &&
                                                            d_win_eids.Alloc(
                                                                static_cast<size_t>(out_groups) *
                                                                    sizeof(uint32_t),
                                                                &tracker) &&
                                                            d_win_cnts.Alloc(
                                                                static_cast<size_t>(out_groups) *
                                                                    sizeof(uint64_t),
                                                                &tracker) &&
                                                            d_sel_reps.Alloc(
                                                                static_cast<size_t>(out_groups) *
                                                                    sizeof(uint32_t),
                                                                &tracker) &&
                                                            d_miss.Alloc(sizeof(uint32_t),
                                                                         &tracker) &&
                                                            !HipFail(hipMemsetAsync(
                                                                d_ge_t.ptr, 0, sizeof(uint32_t),
                                                                stream)) &&
                                                            !HipFail(hipMemsetAsync(
                                                                d_miss.ptr, 0, sizeof(uint32_t),
                                                                stream))) {
                                                            A7CollectGeThreshGidsKernel<<<
                                                                std::max<uint32_t>(
                                                                    1u,
                                                                    GridBlocksFor(total_ld_groups)),
                                                                kBlockThreads, 0, stream>>>(
                                                                d_grp_cnts.As<uint64_t>(),
                                                                total_ld_groups, t_lb64, ge_t,
                                                                d_sel_ids.As<uint32_t>(),
                                                                d_ge_t.As<uint32_t>());
                                                            A7CountDescLess ld_cmp{
                                                                d_grp_cnts.As<uint64_t>()};
                                                            size_t stmp = 0u;
                                                            bool sort_ok =
                                                                !HipFail(hipGetLastError()) &&
                                                                !HipFail(tenzza::runtime::prim::MergeSortPairs(
                                                                    nullptr, stmp,
                                                                    d_sel_ids.As<uint32_t>(),
                                                                    d_dummy.As<uint8_t>(),
                                                                    static_cast<size_t>(ge_t),
                                                                    ld_cmp, nullptr));
                                                            DeviceBuf d_tmp;
                                                            if (sort_ok &&
                                                                d_tmp.Alloc(
                                                                    std::max<size_t>(kScratchAlign,
                                                                                     stmp),
                                                                    &tracker)) {
                                                                size_t ex = d_tmp.bytes;
                                                                sort_ok = !HipFail(
                                                                    tenzza::runtime::prim::MergeSortPairs(
                                                                        d_tmp.ptr, ex,
                                                                        d_sel_ids.As<uint32_t>(),
                                                                        d_dummy.As<uint8_t>(),
                                                                        static_cast<size_t>(ge_t),
                                                                        ld_cmp, stream));
                                                            } else {
                                                                sort_ok = false;
                                                            }
                                                            if (sort_ok) {
                                                                const uint32_t og_grid =
                                                                    std::max<uint32_t>(
                                                                        1u,
                                                                        GridBlocksFor(out_groups));
                                                                A7GatherWinEidsAndCntsKernel<<<
                                                                    og_grid, kBlockThreads, 0,
                                                                    stream>>>(
                                                                    d_grp_eids.As<uint32_t>(),
                                                                    d_grp_cnts.As<uint64_t>(),
                                                                    d_sel_ids.As<uint32_t>() +
                                                                        offset,
                                                                    out_groups,
                                                                    d_win_eids.As<uint32_t>(),
                                                                    d_win_cnts.As<uint64_t>());
                                                                A7LocalDictFindRepRowsKernel<<<
                                                                    static_cast<uint32_t>(
                                                                        out_groups),
                                                                    kBlockThreads, 0, stream>>>(
                                                                    vn_view, d_ld_prefix, num_segs,
                                                                    d_win_eids.As<uint32_t>(),
                                                                    static_cast<uint32_t>(
                                                                        out_groups),
                                                                    d_sel_reps.As<uint32_t>(),
                                                                    d_miss.As<uint32_t>());
                                                                uint32_t h_miss = 1u;
                                                                if (!HipFail(hipGetLastError()) &&
                                                                    !HipFail(hipMemcpyAsync(
                                                                        h_meta, d_miss.ptr,
                                                                        sizeof(uint32_t),
                                                                        hipMemcpyDeviceToHost,
                                                                        stream)) &&
                                                                    SyncStream(stream)) {
                                                                    std::memcpy(&h_miss, h_meta,
                                                                                sizeof(uint32_t));
                                                                    if (h_miss == 0u) {
                                                                        DeviceBuf d_ld_soa_buf;
                                                                        AggSoaSet ld_soa{};
                                                                        const size_t ld_soa_bytes =
                                                                            EstimateAggSoaBytes(
                                                                                ctx.aggs,
                                                                                out_groups, false);
                                                                        if (d_ld_soa_buf.Alloc(
                                                                                ld_soa_bytes,
                                                                                &tracker)) {
                                                                            BumpAlloc lba(
                                                                                d_ld_soa_buf
                                                                                    .As<uint8_t>(),
                                                                                d_ld_soa_buf.bytes);
                                                                            if (AllocAndInitAggSoa(
                                                                                    ctx.aggs,
                                                                                    out_groups, lba,
                                                                                    stream, ld_soa,
                                                                                    false)) {
                                                                                bool cp_ok = true;
                                                                                for (uint32_t a = 0u;
                                                                                     a <
                                                                                     ctx.aggs
                                                                                         .num_aggs;
                                                                                     ++a) {
                                                                                    if (HipFail(hipMemcpyAsync(
                                                                                            ld_soa
                                                                                                .ptrs[a]
                                                                                                .u64_a,
                                                                                            d_win_cnts
                                                                                                .ptr,
                                                                                            static_cast<
                                                                                                size_t>(
                                                                                                out_groups) *
                                                                                                sizeof(
                                                                                                    uint64_t),
                                                                                            hipMemcpyDeviceToDevice,
                                                                                            stream))) {
                                                                                        cp_ok =
                                                                                            false;
                                                                                        break;
                                                                                    }
                                                                                }
                                                                                if (cp_ok) {
                                                                                    const int32_t
                                                                                        mrc =
                                                                                            MaterializeFinalOutputs(
                                                                                                stream,
                                                                                                h_meta,
                                                                                                ctx,
                                                                                                out_groups,
                                                                                                d_sel_reps
                                                                                                    .As<uint32_t>(),
                                                                                                ld_soa,
                                                                                                nullptr,
                                                                                                false,
                                                                                                result,
                                                                                                tracker);
                                                                                    handled_out =
                                                                                        true;
                                                                                    if (mrc !=
                                                                                        TENZZA_AGG_OK) {
                                                                                        return mrc;
                                                                                    }
                                                                                    result->executed_variant =
                                                                                        TENZZA_AGG_VARIANT_A7_BLOOM_TOPK;
                                                                                    result->spill_triggered =
                                                                                        0u;
                                                                                    result->partitions_processed =
                                                                                        0u;
                                                                                    return TENZZA_AGG_OK;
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
    return TENZZA_AGG_OK;
}

} // namespace tenzza::agg
