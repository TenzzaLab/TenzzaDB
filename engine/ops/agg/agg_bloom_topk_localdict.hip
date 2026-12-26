// SPDX-License-Identifier: Apache-2.0
// Variant A7 Stage -1: Weighted LocalDict-Entry Exact Top-K Fast Path.

#include "ops/agg/agg_bloom_device_helpers.hpp"
#include "storage/block_fsst_sym_cache.hpp"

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

__device__ inline bool VNativeLocalDictEntriesEqualDev(
    const tenzza::storage::internal::VNativeColView &vn, const uint32_t *d_ld_prefix,
    uint32_t num_segs, uint32_t eid_a, uint32_t eid_b) {
    if (eid_a == eid_b) return true;
    const uint32_t seg_a = VNativeLocalDictFindSegDev(d_ld_prefix, num_segs, eid_a);
    const uint32_t seg_b = VNativeLocalDictFindSegDev(d_ld_prefix, num_segs, eid_b);
    const uint32_t code_a = eid_a - d_ld_prefix[seg_a];
    const uint32_t code_b = eid_b - d_ld_prefix[seg_b];
    if (seg_a == seg_b && code_a == code_b) return true;
    const uint64_t *sym_a = nullptr;
    const uint8_t *slen_a = nullptr;
    const uint64_t *sym_b = nullptr;
    const uint8_t *slen_b = nullptr;
    const auto sp_a = ReadVNativeDictSpanByCodeWithSym(vn, seg_a, code_a, sym_a, slen_a);
    const auto sp_b = ReadVNativeDictSpanByCodeWithSym(vn, seg_b, code_b, sym_b, slen_b);
    return tenzza::storage::internal::VNativeSpansEqualDev(sp_a, sym_a, slen_a, sp_b, sym_b,
                                                           slen_b);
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
    const auto sp = tenzza::storage::VNativeDictSegView::ReadEntryFromBuffers(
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
                        const auto sp = tenzza::storage::VNativeDictSegView::ReadEntryFromBuffers(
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

// Single-segment globally-deduplicated DICT_FSST direct-weights Top-K kernels:
// every entry code in [0..n-1] with w > 0 is an exact unique group with COUNT(*) == w.
__global__ void A7DictFsstWeightLogHistKernel(const uint32_t *__restrict__ d_w, uint32_t n,
                                              uint32_t *__restrict__ d_hist32) {
    __shared__ uint32_t s_h[32];
    const uint32_t tid = threadIdx.x;
    if (tid < 32u) s_h[tid] = 0u;
    __syncthreads();
    uint64_t b0 = 0ULL, b1 = 0ULL;
    ComputeBlockRowChunk(static_cast<uint64_t>(n), b0, b1);
    for (uint64_t i = b0 + tid; i < b1; i += kBlockThreads) {
        const uint32_t w = StreamLoadU32(&d_w[i]);
        if (w > 0u) {
            const uint32_t bin = 31u - static_cast<uint32_t>(__clz(static_cast<int>(w)));
            atomicAdd(&s_h[bin], 1u);
        }
    }
    __syncthreads();
    if (tid < 32u && s_h[tid] != 0u) atomicAdd(&d_hist32[tid], s_h[tid]);
}

__global__ void A7DictFsstWeightSubHistKernel(const uint32_t *__restrict__ d_w, uint32_t n,
                                              uint32_t range_lo, uint32_t range_hi, uint32_t step,
                                              uint32_t *__restrict__ d_hist256) {
    __shared__ uint32_t s_h[256];
    const uint32_t tid = threadIdx.x;
    for (uint32_t si = tid; si < 256u; si += kBlockThreads) s_h[si] = 0u;
    __syncthreads();
    uint64_t b0 = 0ULL, b1 = 0ULL;
    ComputeBlockRowChunk(static_cast<uint64_t>(n), b0, b1);
    for (uint64_t i = b0 + tid; i < b1; i += kBlockThreads) {
        const uint32_t w = StreamLoadU32(&d_w[i]);
        if (w >= range_lo && w <= range_hi) {
            uint32_t bin = (w - range_lo) / step;
            if (bin > 255u) bin = 255u;
            atomicAdd(&s_h[bin], 1u);
        }
    }
    __syncthreads();
    for (uint32_t si = tid; si < 256u; si += kBlockThreads) {
        if (s_h[si] != 0u) atomicAdd(&d_hist256[si], s_h[si]);
    }
}

// Direct single-segment DICT_FSST winning-code string decode kernels (eliminates O(N) row scan).
__global__ void A7DictFsstWinKeyMetaKernel(tenzza::storage::internal::VNativeColView vn,
                                           const uint32_t *__restrict__ d_win_codes,
                                           uint64_t out_groups, uint32_t *__restrict__ d_lens,
                                           uint64_t *__restrict__ d_valid_bits,
                                           uint32_t *__restrict__ d_any_null) {
    __shared__ tenzza::storage::BlockFsstLenCache s_len;
    __shared__ uint8_t s_valid[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    const auto seg = vn.d_segs[0];
    const auto sv = tenzza::storage::VNativeDictSegView::FromColView(vn, seg);
    const bool is_fsst = tenzza::storage::HasDictFsstSlenTable(seg, vn.d_fsst_slens);
    if (is_fsst) {
        s_len.LoadSingleShot(vn.d_fsst_slens, sv.fsst_seg_id);
    }
    const uint64_t bstride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t b0 = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; b0 < out_groups;
         b0 += bstride) {
        const uint64_t j = b0 + tid;
        uint8_t vf = 0u;
        if (j < out_groups) {
            const uint32_t code = d_win_codes[j];
            uint32_t len = 0u;
            if (!sv.IsNullCode(code)) {
                if (sv.IsEmptyCode(code)) {
                    vf = 1u;
                } else {
                    const auto sp = sv.ReadEntryRaw(code);
                    if (sp.is_null == 0u) {
                        vf = 1u;
                        if (sp.len > 0u && sp.ptr != nullptr) {
                            len = is_fsst ? tenzza::tl::FsstMeasureLen(
                                                sv.seg_bytes,
                                                static_cast<uint32_t>(sp.ptr - sv.seg_bytes),
                                                sp.len, s_len.slen)
                                          : sp.len;
                        }
                    }
                }
            }
            d_lens[j] = len;
        }
        PackBlockValidBits(s_valid, vf, b0, out_groups, d_valid_bits, d_any_null);
    }
}

__global__ void A7DictFsstWinKeyCopyKernel(tenzza::storage::internal::VNativeColView vn,
                                           const uint32_t *__restrict__ d_win_codes,
                                           uint64_t out_groups, const uint32_t *__restrict__ d_offs,
                                           uint8_t *__restrict__ d_dst_bytes) {
    __shared__ tenzza::storage::BlockFsstSymCache s_fsst;
    const uint32_t tid = threadIdx.x;
    const auto seg = vn.d_segs[0];
    const auto sv = tenzza::storage::VNativeDictSegView::FromColView(vn, seg);
    const bool is_fsst =
        tenzza::storage::HasDictFsstSymtable(seg, vn.d_fsst_syms, vn.d_fsst_slens);
    if (is_fsst) {
        s_fsst.LoadSingleShot(vn.d_fsst_syms, vn.d_fsst_slens, sv.fsst_seg_id);
    }
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t j = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + tid; j < out_groups;
         j += stride) {
        const uint32_t off = d_offs[j];
        const uint32_t len = d_offs[j + 1ULL] - off;
        if (len == 0u) continue;
        const uint32_t code = d_win_codes[j];
        const auto sp = sv.ReadEntryRaw(code);
        if (sp.is_null != 0u || sp.len == 0u || sp.ptr == nullptr) continue;
        if (is_fsst) {
            (void)tenzza::tl::FsstDecompressTo(sv.seg_bytes,
                                               static_cast<uint32_t>(sp.ptr - sv.seg_bytes), sp.len,
                                               s_fsst.sym, s_fsst.slen, d_dst_bytes, off);
        } else {
            uint8_t *dp = d_dst_bytes + off;
            for (uint32_t b = 0u; b < len; ++b) dp[b] = sp.ptr[b];
        }
    }
}

__global__ void A7DictFsstCollectTopWeightsKernel(
    const uint32_t *__restrict__ d_w, uint32_t n, uint8_t is_asc, uint8_t inclusive_bound,
    uint32_t t_bound, uint32_t t_eq, uint32_t rem_eq, uint32_t max_out,
    uint32_t *__restrict__ d_out_codes, uint32_t *__restrict__ d_out_weights,
    uint32_t *__restrict__ d_out_cnt, uint32_t *__restrict__ d_eq_cnt) {
    const bool asc_eq_only = (is_asc != 0u && inclusive_bound == 0u && t_bound <= 1u);
    uint64_t b0 = 0ULL, b1 = 0ULL;
    ComputeBlockRowChunk(static_cast<uint64_t>(n), b0, b1);
    for (uint64_t i = b0 + threadIdx.x; i < b1; i += kBlockThreads) {
        if (asc_eq_only &&
            *reinterpret_cast<const volatile uint32_t *>(d_eq_cnt) >= rem_eq) {
            break;
        }
        const uint32_t w = StreamLoadU32(&d_w[i]);
        bool keep = false;
        if (is_asc == 0u) {
            keep = (inclusive_bound != 0u) ? (w >= t_bound) : (w > t_bound);
        } else {
            keep = (w > 0u) && ((inclusive_bound != 0u) ? (w <= t_bound) : (w < t_bound));
        }
        if (!keep && rem_eq > 0u && w == t_eq) {
            if (*reinterpret_cast<const volatile uint32_t *>(d_eq_cnt) < rem_eq) {
                keep = (atomicAdd(d_eq_cnt, 1u) < rem_eq);
            }
        }
        if (keep) {
            const uint32_t p = atomicAdd(d_out_cnt, 1u);
            if (p < max_out) {
                d_out_codes[p] = static_cast<uint32_t>(i);
                d_out_weights[p] = w;
            }
        }
    }
}

__global__ void A7DictFsstCompactWinRowsKernel(
    tenzza::storage::internal::VNativeColView vn, const uint64_t *__restrict__ d_ht,
    uint32_t tbl_cap, uint32_t tbl_mask, uint64_t num_rows, uint64_t max_out,
    uint32_t *__restrict__ d_match_rows, uint32_t *__restrict__ d_match_gids,
    uint32_t *__restrict__ d_sel_reps, uint32_t *__restrict__ d_out_cnt) {
    __shared__ uint64_t s_ht[4096u];
    const uint32_t tid = threadIdx.x;
    for (uint32_t i = tid; i < tbl_cap; i += kBlockThreads) s_ht[i] = d_ht[i];
    __syncthreads();
    const auto seg = vn.d_segs[0];
    const auto sv = tenzza::storage::VNativeDictSegView::FromColView(vn, seg);
    uint64_t b0 = 0ULL, b1 = 0ULL;
    ComputeBlockRowChunk(num_rows, b0, b1);
    for (uint64_t r64 = b0 + tid; r64 < b1; r64 += kBlockThreads) {
        const uint32_t r = static_cast<uint32_t>(r64);
        uint32_t code = 0u;
        if (!sv.ReadCode(r, code)) code = 0u;
        uint32_t sl = static_cast<uint32_t>(SplitMix64(static_cast<uint64_t>(code))) & tbl_mask;
        for (uint32_t p = 0u; p < tbl_cap; ++p) {
            const uint64_t entry = s_ht[sl];
            if (entry == 0xFFFFFFFFFFFFFFFFULL) break;
            if (static_cast<uint32_t>(entry >> 32u) == code) {
                const uint32_t gid = static_cast<uint32_t>(entry);
                const uint32_t pos = atomicAdd(d_out_cnt, 1u);
                if (static_cast<uint64_t>(pos) < max_out) {
                    d_match_rows[pos] = r;
                    d_match_gids[pos] = gid;
                }
                if (*reinterpret_cast<const volatile uint32_t *>(&d_sel_reps[gid]) == kEmptyRowId) {
                    atomicCAS(&d_sel_reps[gid], kEmptyRowId, r);
                }
                break;
            }
            sl = (sl + 1u) & tbl_mask;
        }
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
    const bool order_is_unfiltered_cstar =
        (st.order_idx < ctx.aggs.num_aggs &&
         ctx.aggs.aggs[st.order_idx].agg_op == TENZZA_AGG_OP_COUNT_STAR &&
         ctx.aggs.aggs[st.order_idx].has_filter == 0u &&
         ctx.inline_exprs.inline_key_mask == 0u);
    bool &deferred_ld_hashes_computed = st.deferred_ld_hashes_computed;
    deferred_ld_hashes_computed = false;
    const bool order_desc = ((plan->order_desc & 0x01u) != 0u);
    if ((all_unfiltered_cstar || order_is_unfiltered_cstar) &&
        plan->d_global_filter_bitmask_or_null == nullptr &&
        ctx.aggs.global_filter == nullptr && d_act_rows == nullptr &&
        active_rows == ctx.row_count && limit_sum_safe && needed_window >= 1ULL &&
        needed_window <= 2048ULL && active_rows >= 262144ULL &&
        (plan->vram_budget_bytes == 0ULL || plan->vram_budget_bytes >= (64ULL << 20))) {
        int32_t k_ld = -1;
        bool is_single_unique_df = false;
        bool ld_eligible = (ctx.keys.num_keys >= 1u);
        for (uint32_t k = 0u; k < ctx.keys.num_keys && ld_eligible; ++k) {
            const auto *vn = ctx.key_host_vnative[k];
            const bool single_df =
                (vn != nullptr && vn->h_segs.size() == 1u &&
                 tenzza::storage::IsSingleSegDictFsst(*vn) &&
                 vn->h_segs[0].num_entries > 0u && vn->d_local_weights != nullptr &&
                 vn->total_rows == ctx.row_count && vn->total_rows <= 0xFFFFFFFEULL &&
                 static_cast<uint64_t>(vn->h_segs[0].row_count) == vn->total_rows);
            if (single_df) {
                if (k_ld >= 0) {
                    ld_eligible = false;
                    break;
                }
                k_ld = static_cast<int32_t>(k);
                is_single_unique_df = true;
            } else if (order_desc && vn != nullptr && ctx.key_ephemeral_dict_h64[k] != nullptr &&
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
                    if (!tenzza::storage::IsStrictDictSeg(seg, vn->d_fsst_syms,
                                                          vn->d_fsst_slens) ||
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

        if (ld_eligible && is_single_unique_df) {
            const uint32_t k_idx = static_cast<uint32_t>(k_ld);
            const auto *vn_host = ctx.key_host_vnative[k_idx];
            const auto vn_view = tenzza::storage::internal::MakeVNativeColView(*vn_host);
            const uint32_t num_entries = vn_host->h_segs[0].num_entries;
            const uint32_t *d_w = vn_host->d_local_weights + vn_host->h_segs[0].weights_off;
            const uint32_t egrid = std::min<uint32_t>(
                kInsertMaxBlocks, std::max<uint32_t>(1u, GridBlocksFor(num_entries)));
            constexpr uint32_t kMaxCand = 65536u;
            DeviceBuf d_hist_buf;
            if (d_hist_buf.Alloc(256u * sizeof(uint32_t), &tracker) &&
                !HipFail(hipMemsetAsync(d_hist_buf.ptr, 0, 32u * sizeof(uint32_t), stream))) {
                A7DictFsstWeightLogHistKernel<<<egrid, kBlockThreads, 0, stream>>>(
                    d_w, num_entries, d_hist_buf.As<uint32_t>());
                uint32_t h_hist32[32] = {};
                if (!HipFail(hipGetLastError()) &&
                    !HipFail(hipMemcpyAsync(h_meta, d_hist_buf.ptr, sizeof(h_hist32),
                                            hipMemcpyDeviceToHost, stream)) &&
                    SyncStream(stream)) {
                    ctx.pending_default_stream_work = false;
                    std::memcpy(h_hist32, h_meta, sizeof(h_hist32));
                    uint64_t total_nz = 0ULL;
                    for (uint32_t b = 0u; b < 32u; ++b) total_nz += h_hist32[b];
                    if (total_nz == 0ULL || plan->offset_m >= total_nz) {
                        handled_out = true;
                        return FinalizeEmptyResult(stream, ctx, TENZZA_AGG_VARIANT_A7_BLOOM_TOPK,
                                                   result);
                    }
                    uint64_t prefix_cnt = 0ULL;
                    uint64_t bin_cnt = 0ULL;
                    uint32_t b_cut = 0u;
                    if (order_desc) {
                        for (int32_t b = 31; b >= 0; --b) {
                            const uint64_t c = h_hist32[b];
                            if (prefix_cnt + c >= needed_window || b == 0) {
                                b_cut = static_cast<uint32_t>(b);
                                bin_cnt = c;
                                break;
                            }
                            prefix_cnt += c;
                        }
                    } else {
                        for (uint32_t b = 0u; b < 32u; ++b) {
                            const uint64_t c = h_hist32[b];
                            if (prefix_cnt + c >= needed_window || b == 31u) {
                                b_cut = b;
                                bin_cnt = c;
                                break;
                            }
                            prefix_cnt += c;
                        }
                    }
                    uint32_t r_lo = (1u << b_cut);
                    uint32_t r_hi =
                        (b_cut == 31u) ? 0xFFFFFFFFu : ((1u << (b_cut + 1u)) - 1u);
                    bool refine_ok = true;
                    while (refine_ok && r_lo < r_hi && prefix_cnt + bin_cnt > kMaxCand) {
                        const uint32_t step = static_cast<uint32_t>(
                            (static_cast<uint64_t>(r_hi - r_lo) >> 8u) + 1ULL);
                        if (HipFail(hipMemsetAsync(d_hist_buf.ptr, 0, 256u * sizeof(uint32_t),
                                                   stream))) {
                            refine_ok = false;
                            break;
                        }
                        A7DictFsstWeightSubHistKernel<<<egrid, kBlockThreads, 0, stream>>>(
                            d_w, num_entries, r_lo, r_hi, step, d_hist_buf.As<uint32_t>());
                        uint32_t h_sub[256] = {};
                        if (HipFail(hipGetLastError()) ||
                            HipFail(hipMemcpyAsync(h_meta, d_hist_buf.ptr, sizeof(h_sub),
                                                   hipMemcpyDeviceToHost, stream)) ||
                            !SyncStream(stream)) {
                            refine_ok = false;
                            break;
                        }
                        std::memcpy(h_sub, h_meta, sizeof(h_sub));
                        uint32_t cut_bi = 0u;
                        if (order_desc) {
                            for (int32_t bi = 255; bi >= 0; --bi) {
                                const uint64_t c = h_sub[bi];
                                if (prefix_cnt + c >= needed_window || bi == 0) {
                                    cut_bi = static_cast<uint32_t>(bi);
                                    bin_cnt = c;
                                    break;
                                }
                                prefix_cnt += c;
                            }
                        } else {
                            for (uint32_t bi = 0u; bi < 256u; ++bi) {
                                const uint64_t c = h_sub[bi];
                                if (prefix_cnt + c >= needed_window || bi == 255u) {
                                    cut_bi = bi;
                                    bin_cnt = c;
                                    break;
                                }
                                prefix_cnt += c;
                            }
                        }
                        const uint64_t new_lo =
                            static_cast<uint64_t>(r_lo) + static_cast<uint64_t>(cut_bi) * step;
                        const uint64_t new_hi =
                            std::min<uint64_t>(static_cast<uint64_t>(r_hi), new_lo + step - 1ULL);
                        r_lo = static_cast<uint32_t>(new_lo);
                        r_hi = static_cast<uint32_t>(new_hi);
                    }
                    d_hist_buf.Reset();

                    if (refine_ok) {
                        const bool exact_tie_cut = (prefix_cnt + bin_cnt > kMaxCand);
                        const uint8_t is_asc = order_desc ? 0u : 1u;
                        const uint8_t inclusive_bound = exact_tie_cut ? 0u : 1u;
                        const uint32_t t_bound = order_desc ? r_lo : (exact_tie_cut ? r_lo : r_hi);
                        const uint32_t t_eq = exact_tie_cut ? r_lo : 0u;
                        const uint32_t rem_eq =
                            (exact_tie_cut && needed_window > prefix_cnt)
                                ? static_cast<uint32_t>(needed_window - prefix_cnt)
                                : 0u;
                        const uint32_t cand_cap = static_cast<uint32_t>(std::min<uint64_t>(
                            static_cast<uint64_t>(kMaxCand),
                            exact_tie_cut ? needed_window : (prefix_cnt + bin_cnt)));
                        DeviceBuf d_c_codes, d_c_weights, d_c_meta;
                        if (cand_cap > 0u &&
                            d_c_codes.Alloc(static_cast<size_t>(cand_cap) * sizeof(uint32_t),
                                            &tracker) &&
                            d_c_weights.Alloc(static_cast<size_t>(cand_cap) * sizeof(uint32_t),
                                              &tracker) &&
                            d_c_meta.Alloc(2u * sizeof(uint32_t), &tracker) &&
                            !HipFail(hipMemsetAsync(d_c_meta.ptr, 0, 2u * sizeof(uint32_t),
                                                    stream))) {
                            A7DictFsstCollectTopWeightsKernel<<<egrid, kBlockThreads, 0, stream>>>(
                                d_w, num_entries, is_asc, inclusive_bound, t_bound, t_eq, rem_eq,
                                cand_cap, d_c_codes.As<uint32_t>(), d_c_weights.As<uint32_t>(),
                                d_c_meta.As<uint32_t>(), d_c_meta.As<uint32_t>() + 1u);
                            uint32_t h_cc[2] = {0u, 0u};
                            if (!HipFail(hipGetLastError()) &&
                                !HipFail(hipMemcpyAsync(h_meta, d_c_meta.ptr, sizeof(h_cc),
                                                        hipMemcpyDeviceToHost, stream)) &&
                                SyncStream(stream)) {
                                std::memcpy(h_cc, h_meta, sizeof(h_cc));
                                const uint32_t got = std::min<uint32_t>(h_cc[0], cand_cap);
                                std::vector<uint32_t> h_codes(got);
                                std::vector<uint32_t> h_weights(got);
                                if (got > 0u &&
                                    !HipFail(hipMemcpyAsync(
                                        h_codes.data(), d_c_codes.ptr,
                                        static_cast<size_t>(got) * sizeof(uint32_t),
                                        hipMemcpyDeviceToHost, stream)) &&
                                    !HipFail(hipMemcpyAsync(
                                        h_weights.data(), d_c_weights.ptr,
                                        static_cast<size_t>(got) * sizeof(uint32_t),
                                        hipMemcpyDeviceToHost, stream)) &&
                                    SyncStream(stream)) {
                                    d_c_codes.Reset();
                                    d_c_weights.Reset();
                                    d_c_meta.Reset();
                                    std::vector<uint32_t> ord(got);
                                    for (uint32_t i = 0u; i < got; ++i) ord[i] = i;
                                    const size_t keep_n = std::min<size_t>(
                                        static_cast<size_t>(needed_window), ord.size());
                                    std::partial_sort(
                                        ord.begin(), ord.begin() + static_cast<ptrdiff_t>(keep_n),
                                        ord.end(), [&](uint32_t a, uint32_t b) {
                                            if (h_weights[a] != h_weights[b]) {
                                                return order_desc ? (h_weights[a] > h_weights[b])
                                                                  : (h_weights[a] < h_weights[b]);
                                            }
                                            return h_codes[a] < h_codes[b];
                                        });
                                    const uint64_t offset = plan->offset_m;
                                    if (offset >= static_cast<uint64_t>(keep_n)) {
                                        handled_out = true;
                                        return FinalizeEmptyResult(
                                            stream, ctx, TENZZA_AGG_VARIANT_A7_BLOOM_TOPK, result);
                                    }
                                    const uint64_t out_groups = std::min<uint64_t>(
                                        plan->limit_k, static_cast<uint64_t>(keep_n) - offset);
                                    if (out_groups > result->capacity_groups) {
                                        result->out_num_groups = out_groups;
                                        handled_out = true;
                                        return TENZZA_AGG_ERR_BUFFER_TOO_SMALL;
                                    }
                                    std::vector<uint32_t> h_win_eids(out_groups);
                                    std::vector<uint64_t> h_win_cnts(out_groups);
                                    for (uint64_t j = 0ULL; j < out_groups; ++j) {
                                        const uint32_t idx =
                                            ord[static_cast<size_t>(offset + j)];
                                        h_win_eids[j] = h_codes[idx];
                                        h_win_cnts[j] = static_cast<uint64_t>(h_weights[idx]);
                                    }
                                    uint32_t h_pfx[2] = {0u, num_entries};
                                    DeviceBuf d_pfx, d_win_eids, d_win_cnts, d_sel_reps, d_miss;
                                    if (d_pfx.Alloc(sizeof(h_pfx), &tracker) &&
                                        d_win_eids.Alloc(
                                            static_cast<size_t>(out_groups) * sizeof(uint32_t),
                                            &tracker) &&
                                        d_win_cnts.Alloc(
                                            static_cast<size_t>(out_groups) * sizeof(uint64_t),
                                            &tracker) &&
                                        d_sel_reps.Alloc(
                                            static_cast<size_t>(out_groups) * sizeof(uint32_t),
                                            &tracker) &&
                                        d_miss.Alloc(sizeof(uint32_t), &tracker) &&
                                        !HipFail(hipMemcpyAsync(d_pfx.ptr, h_pfx, sizeof(h_pfx),
                                                                hipMemcpyHostToDevice, stream)) &&
                                        !HipFail(hipMemcpyAsync(
                                            d_win_eids.ptr, h_win_eids.data(),
                                            static_cast<size_t>(out_groups) * sizeof(uint32_t),
                                            hipMemcpyHostToDevice, stream)) &&
                                        !HipFail(hipMemcpyAsync(
                                            d_win_cnts.ptr, h_win_cnts.data(),
                                            static_cast<size_t>(out_groups) * sizeof(uint64_t),
                                            hipMemcpyHostToDevice, stream)) &&
                                        !HipFail(hipMemsetAsync(d_miss.ptr, 0, sizeof(uint32_t),
                                                                stream))) {
                                        const bool direct_code_decode =
                                            (result->d_rep_row_ids_out == nullptr &&
                                             result->out_key_cols != nullptr &&
                                             (ctx.inline_exprs.inline_key_mask & (1u << k_idx)) == 0u &&
                                             ctx.keys.cols[k_idx].dtype == TENZZA_DTYPE_VARCHAR);
                                        TenzzaColumnView *kdst_direct =
                                            direct_code_decode ? &result->out_key_cols[k_idx]
                                                               : nullptr;
                                        const uint64_t orig_kdst_cap =
                                            kdst_direct ? kdst_direct->byte_count : 0ULL;
                                        bool kdst_mutated = false;
                                        StreamSyncGuard sg_direct;
                                        uint32_t h_miss = 1u;
                                        int32_t direct_skip_key = -1;
                                        if (direct_code_decode) {
                                            TenzzaColumnView *kdst = kdst_direct;
                                            if (kdst->d_offs != nullptr && kdst->d_lens != nullptr &&
                                                !HipFail(hipMemsetAsync(
                                                    d_sel_reps.ptr, 0,
                                                    static_cast<size_t>(out_groups) *
                                                        sizeof(uint32_t),
                                                    stream)) &&
                                                !HipFail(hipMemsetAsync(kdst->d_offs, 0,
                                                                        sizeof(uint32_t),
                                                                        stream))) {
                                                const uint32_t wgrid = std::max<uint32_t>(
                                                    1u, GridBlocksFor(out_groups));
                                                A7DictFsstWinKeyMetaKernel<<<
                                                    wgrid, kBlockThreads, 0, stream>>>(
                                                    vn_view, d_win_eids.As<uint32_t>(), out_groups,
                                                    kdst->d_lens, kdst->d_valid_bits,
                                                    d_miss.As<uint32_t>());
                                                size_t scan_tmp_b = 0u;
                                                DeviceBuf d_scan_tmp;
                                                if (!HipFail(hipGetLastError()) &&
                                                    !HipFail(tenzza::runtime::prim::InclusiveSum(
                                                        nullptr, scan_tmp_b, kdst->d_lens,
                                                        kdst->d_offs + 1,
                                                        static_cast<size_t>(out_groups),
                                                        stream)) &&
                                                    d_scan_tmp.Alloc(std::max<size_t>(scan_tmp_b, 16u),
                                                                     &tracker) &&
                                                    !HipFail(tenzza::runtime::prim::InclusiveSum(
                                                        d_scan_tmp.ptr, scan_tmp_b, kdst->d_lens,
                                                        kdst->d_offs + 1,
                                                        static_cast<size_t>(out_groups),
                                                        stream)) &&
                                                    !HipFail(hipMemcpyAsync(
                                                        h_meta, kdst->d_offs + out_groups,
                                                        sizeof(uint32_t), hipMemcpyDeviceToHost,
                                                        stream)) &&
                                                    !HipFail(hipMemcpyAsync(
                                                        h_meta + 16u, d_miss.ptr, sizeof(uint32_t),
                                                        hipMemcpyDeviceToHost, stream)) &&
                                                    SyncStream(stream)) {
                                                    uint32_t total_b = 0u, any_null = 0u;
                                                    std::memcpy(&total_b, h_meta, sizeof(uint32_t));
                                                    std::memcpy(&any_null, h_meta + 16u,
                                                                sizeof(uint32_t));
                                                    const uint64_t avail_b = kdst->byte_count;
                                                    kdst->row_count = out_groups;
                                                    kdst->byte_count = static_cast<uint64_t>(total_b);
                                                    kdst->has_nulls = (any_null != 0u) ? 1u : 0u;
                                                    kdst_mutated = true;
                                                    if (avail_b > 0ULL &&
                                                        static_cast<uint64_t>(total_b) > avail_b) {
                                                        result->out_num_groups = out_groups;
                                                        handled_out = true;
                                                        return TENZZA_AGG_ERR_BUFFER_TOO_SMALL;
                                                    }
                                                    bool copy_ok = true;
                                                    if (total_b > 0u) {
                                                        if (!kdst->d_data) {
                                                            copy_ok = false;
                                                        } else {
                                                            sg_direct.Arm(stream);
                                                            A7DictFsstWinKeyCopyKernel<<<
                                                                wgrid, kBlockThreads, 0, stream>>>(
                                                                vn_view, d_win_eids.As<uint32_t>(),
                                                                out_groups, kdst->d_offs,
                                                                static_cast<uint8_t *>(
                                                                    kdst->d_data));
                                                            copy_ok = !HipFail(hipGetLastError());
                                                        }
                                                    }
                                                    if (copy_ok) {
                                                        h_miss = 0u;
                                                        direct_skip_key =
                                                            static_cast<int32_t>(k_idx);
                                                    }
                                                }
                                            }
                                        }
                                        if (h_miss != 0u && all_unfiltered_cstar) {
                                            if (!HipFail(hipMemsetAsync(d_miss.ptr, 0,
                                                                        sizeof(uint32_t),
                                                                        stream))) {
                                                A7LocalDictFindRepRowsKernel<<<
                                                    static_cast<uint32_t>(out_groups),
                                                    kBlockThreads, 0, stream>>>(
                                                    vn_view, d_pfx.As<uint32_t>(), 1u,
                                                    d_win_eids.As<uint32_t>(),
                                                    static_cast<uint32_t>(out_groups),
                                                    d_sel_reps.As<uint32_t>(),
                                                    d_miss.As<uint32_t>());
                                                if (!HipFail(hipGetLastError()) &&
                                                    !HipFail(hipMemcpyAsync(
                                                        h_meta, d_miss.ptr, sizeof(uint32_t),
                                                        hipMemcpyDeviceToHost, stream)) &&
                                                    SyncStream(stream)) {
                                                    std::memcpy(&h_miss, h_meta, sizeof(uint32_t));
                                                }
                                            }
                                        }
                                        if (all_unfiltered_cstar && h_miss == 0u) {
                                            DeviceBuf d_ld_soa_buf;
                                            StreamSyncGuard sg_cstar;
                                            AggSoaSet ld_soa{};
                                            const size_t ld_soa_bytes =
                                                EstimateAggSoaBytes(ctx.aggs, out_groups, false);
                                            if (d_ld_soa_buf.Alloc(ld_soa_bytes, &tracker)) {
                                                BumpAlloc lba(d_ld_soa_buf.As<uint8_t>(),
                                                              d_ld_soa_buf.bytes);
                                                if (AllocAndInitAggSoa(ctx.aggs, out_groups, lba,
                                                                       stream, ld_soa, false)) {
                                                    sg_cstar.Arm(stream);
                                                    bool cp_ok = true;
                                                    for (uint32_t a = 0u; a < ctx.aggs.num_aggs;
                                                         ++a) {
                                                        if (HipFail(hipMemcpyAsync(
                                                                ld_soa.ptrs[a].u64_a,
                                                                d_win_cnts.ptr,
                                                                static_cast<size_t>(out_groups) *
                                                                    sizeof(uint64_t),
                                                                hipMemcpyDeviceToDevice, stream))) {
                                                            cp_ok = false;
                                                            break;
                                                        }
                                                    }
                                                    if (cp_ok) {
                                                        const int32_t mrc = MaterializeFinalOutputs(
                                                            stream, h_meta, ctx, out_groups,
                                                            d_sel_reps.As<uint32_t>(), ld_soa,
                                                            nullptr, false, result, tracker,
                                                            nullptr, nullptr, direct_skip_key);
                                                        handled_out = true;
                                                        if (mrc != TENZZA_AGG_OK) return mrc;
                                                        sg_cstar.Disarm();
                                                        sg_direct.Disarm();
                                                        result->executed_variant =
                                                            TENZZA_AGG_VARIANT_A7_BLOOM_TOPK;
                                                        result->spill_triggered = 0u;
                                                        result->partitions_processed = 0u;
                                                        return TENZZA_AGG_OK;
                                                    }
                                                }
                                            }
                                        } else if (!all_unfiltered_cstar) {
                                            uint64_t total_match_rows = 0ULL;
                                            for (uint64_t j = 0ULL; j < out_groups; ++j) {
                                                total_match_rows += h_win_cnts[j];
                                            }
                                            const uint64_t match_bytes =
                                                total_match_rows * (2ULL * sizeof(uint32_t));
                                            if (total_match_rows > 0ULL &&
                                                total_match_rows <= active_rows &&
                                                match_bytes <= (256ULL << 20) &&
                                                (tracker.budget_bytes == 0ULL ||
                                                 tracker.CanReserve(match_bytes + (32ULL << 20)))) {
                                                const uint32_t tbl_cap = static_cast<uint32_t>(
                                                    NextPow2(std::max<uint64_t>(16ULL,
                                                                                out_groups * 2ULL)));
                                                if (tbl_cap <= 4096u) {
                                                    const uint32_t tbl_mask = tbl_cap - 1u;
                                                    std::vector<uint64_t> h_ht(
                                                        tbl_cap, 0xFFFFFFFFFFFFFFFFULL);
                                                    for (uint64_t j = 0ULL; j < out_groups; ++j) {
                                                        const uint32_t code = h_win_eids[j];
                                                        uint32_t sl = static_cast<uint32_t>(
                                                                          SplitMix64(code)) &
                                                                      tbl_mask;
                                                        while (h_ht[sl] != 0xFFFFFFFFFFFFFFFFULL) {
                                                            sl = (sl + 1u) & tbl_mask;
                                                        }
                                                        h_ht[sl] = (static_cast<uint64_t>(code)
                                                                    << 32u) |
                                                                   static_cast<uint64_t>(j);
                                                    }
                                                    DeviceBuf d_ht, d_mrows, d_mgids, d_mcnt,
                                                        d_id_map, d_ld_soa_buf;
                                                    StreamSyncGuard sg;
                                                    const size_t ld_soa_bytes = EstimateAggSoaBytes(
                                                        ctx.aggs, out_groups, false);
                                                    if (d_ht.Alloc(tbl_cap * sizeof(uint64_t),
                                                                   &tracker) &&
                                                        d_mrows.Alloc(
                                                            static_cast<size_t>(total_match_rows) *
                                                                sizeof(uint32_t),
                                                            &tracker) &&
                                                        d_mgids.Alloc(
                                                            static_cast<size_t>(total_match_rows) *
                                                                sizeof(uint32_t),
                                                            &tracker) &&
                                                        d_mcnt.Alloc(sizeof(uint32_t), &tracker) &&
                                                        d_id_map.Alloc(
                                                            static_cast<size_t>(out_groups) *
                                                                sizeof(uint32_t),
                                                            &tracker) &&
                                                        d_ld_soa_buf.Alloc(ld_soa_bytes, &tracker) &&
                                                        !HipFail(hipMemcpyAsync(
                                                            d_ht.ptr, h_ht.data(),
                                                            tbl_cap * sizeof(uint64_t),
                                                            hipMemcpyHostToDevice, stream)) &&
                                                        !HipFail(hipMemsetAsync(
                                                            d_mcnt.ptr, 0, sizeof(uint32_t),
                                                            stream)) &&
                                                        !HipFail(hipMemsetAsync(
                                                            d_sel_reps.ptr, 0xFF,
                                                            static_cast<size_t>(out_groups) *
                                                                sizeof(uint32_t),
                                                            stream))) {
                                                        sg.Arm(stream);
                                                        const uint32_t sgrid = std::min<uint32_t>(
                                                            kInsertMaxBlocks,
                                                            std::max<uint32_t>(
                                                                1u, GridBlocksFor(active_rows)));
                                                        A7DictFsstCompactWinRowsKernel<<<
                                                            sgrid, kBlockThreads, 0, stream>>>(
                                                            vn_view, d_ht.As<uint64_t>(), tbl_cap,
                                                            tbl_mask, active_rows, total_match_rows,
                                                            d_mrows.As<uint32_t>(),
                                                            d_mgids.As<uint32_t>(),
                                                            d_sel_reps.As<uint32_t>(),
                                                            d_mcnt.As<uint32_t>());
                                                        uint32_t h_written = 0u;
                                                        if (!HipFail(hipGetLastError()) &&
                                                            !HipFail(hipMemcpyAsync(
                                                                h_meta, d_mcnt.ptr,
                                                                sizeof(uint32_t),
                                                                hipMemcpyDeviceToHost, stream)) &&
                                                            SyncStream(stream)) {
                                                            std::memcpy(&h_written, h_meta,
                                                                        sizeof(uint32_t));
                                                        }
                                                        sg.Disarm();
                                                        if (static_cast<uint64_t>(h_written) ==
                                                            total_match_rows) {
                                                            AggSoaSet ld_soa{};
                                                            BumpAlloc lba(
                                                                d_ld_soa_buf.As<uint8_t>(),
                                                                d_ld_soa_buf.bytes);
                                                            if (AllocAndInitAggSoa(
                                                                    ctx.aggs, out_groups, lba,
                                                                    stream, ld_soa, false) &&
                                                                LaunchFillArangeU32(
                                                                    stream,
                                                                    std::max<uint32_t>(
                                                                        1u,
                                                                        GridBlocksFor(out_groups)),
                                                                    d_id_map.As<uint32_t>(),
                                                                    out_groups)) {
                                                                sg.Arm(stream);
                                                                const uint32_t mgrid =
                                                                    std::min<uint32_t>(
                                                                        kInsertMaxBlocks,
                                                                        std::max<uint32_t>(
                                                                            1u,
                                                                            GridBlocksFor(
                                                                                total_match_rows)));
                                                                bool agg_ok = true;
                                                                if (HasAnyNonDistinctAgg(ctx.aggs)) {
                                                                    agg_ok = LaunchA4AggregateRows(
                                                                        stream, mgrid, ctx.aggs,
                                                                        d_mrows.As<uint32_t>(),
                                                                        d_mgids.As<uint32_t>(),
                                                                        d_id_map.As<uint32_t>(),
                                                                        total_match_rows,
                                                                        out_groups, ld_soa);
                                                                }
                                                                if (agg_ok && ctx.has_any_var) {
                                                                    agg_ok = LaunchA4VariancePass2(
                                                                        stream, mgrid, ctx.aggs,
                                                                        d_mrows.As<uint32_t>(),
                                                                        d_mgids.As<uint32_t>(),
                                                                        d_id_map.As<uint32_t>(),
                                                                        total_match_rows, ld_soa);
                                                                }
                                                                if (agg_ok && ctx.has_any_distinct) {
                                                                    for (uint32_t a = 0u;
                                                                         a < ctx.aggs.num_aggs;
                                                                         ++a) {
                                                                        if (ctx.aggs.aggs[a]
                                                                                .agg_op !=
                                                                            TENZZA_AGG_OP_COUNT_DISTINCT) {
                                                                            continue;
                                                                        }
                                                                        const int32_t drc =
                                                                            ComputeCountDistinctForGroups(
                                                                                stream, h_meta,
                                                                                ctx.aggs.aggs[a],
                                                                                nullptr,
                                                                                d_mrows.As<uint32_t>(),
                                                                                d_mgids.As<uint32_t>(),
                                                                                total_match_rows,
                                                                                out_groups,
                                                                                ld_soa.ptrs[a].u64_a,
                                                                                tracker);
                                                                        if (drc != TENZZA_AGG_OK) {
                                                                            agg_ok = false;
                                                                            break;
                                                                        }
                                                                    }
                                                                }
                                                                if (agg_ok) {
                                                                    const int32_t mrc =
                                                                        MaterializeFinalOutputs(
                                                                            stream, h_meta, ctx,
                                                                            out_groups,
                                                                            d_sel_reps
                                                                                .As<uint32_t>(),
                                                                            ld_soa, nullptr, false,
                                                                            result, tracker,
                                                                            nullptr, nullptr,
                                                                            direct_skip_key);
                                                                    handled_out = true;
                                                                    if (mrc != TENZZA_AGG_OK) {
                                                                        return mrc;
                                                                    }
                                                                    sg.Disarm();
                                                                    sg_direct.Disarm();
                                                                    result->executed_variant =
                                                                        TENZZA_AGG_VARIANT_A7_BLOOM_TOPK;
                                                                    result->spill_triggered = 0u;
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
                                        if (kdst_mutated && kdst_direct != nullptr) {
                                            kdst_direct->byte_count = orig_kdst_cap;
                                            kdst_direct->row_count = 0ULL;
                                            kdst_direct->has_nulls = 0u;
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
        if (ld_eligible && all_unfiltered_cstar && order_desc) {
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
