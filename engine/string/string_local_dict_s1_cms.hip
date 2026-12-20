// SPDX-License-Identifier: Apache-2.0
// S1 LocalDict Count-Min Sketch Pass-1 pre-filter and CMS-cached Pass-2
// heavy-hitter grouped slice aggregation kernels.
// Portable across NVIDIA CUDA and AMD ROCm HIP (wave32/wave64 safe).

#include "string/string_local_dict_s1_common.hpp"

namespace tenzza::string::s1 {
namespace {

// Pass 1 lightweight Count-Min Sketch pre-filter for HAVING COUNT(*) >= K grouped aggregations.
// Streams dictionary bytes once via a 22 KiB 2x-unrolled coalesced uint4 StreamLoadU4 SMEM tile
// loader (fitting 4 blocks/SM on sm_89 with sliding batch advancement eliminating tail sub-tiles
// and 2 barriers/batch), hashes slices via 32-bit funnel-shift SMEM loads (bit-exact with
// HashBytes64), streams (h64, packed_span) cache writes (__stcs) so 600 MB cache output does not
// evict the 32 MiB L2-hot CMS, and accumulates weights through a 128-slot SMEM pre-combiner.
template <bool WriteCache>
__launch_bounds__(256, 4)
__global__ void LocalDictSliceCmsPass1Kernel(NativeS1View v, const SegTile *__restrict__ tiles,
                                             uint32_t num_tiles, int32_t xform_op_kind,
                                             SliceParamsDev sp_desc, uint8_t filter_neq_empty,
                                             const uint8_t *__restrict__ d_epred, uint32_t cms_mask,
                                             uint32_t cms_thresh, uint32_t *__restrict__ d_cms,
                                             uint64_t *__restrict__ d_entry_h64,
                                             uint32_t *__restrict__ d_entry_span) {
    alignas(16) __shared__ uint8_t s_bytes[kCmsSmemTileBytes + 32u];
    __shared__ uint32_t s_cms_h0[kCmsSmemSlots];
    __shared__ uint32_t s_cms_cnt[kCmsSmemSlots];
    __shared__ uint32_t s_stage_h0[kCmsSmemSlots];
    __shared__ uint32_t s_warp_fail[kBlockThreads / 32u];
    __shared__ uint64_t s_seg_woff;

    const uint32_t tid = threadIdx.x;

    if (tid < kCmsSmemSlots) {
        s_cms_h0[tid] = kCmsEmpty32;
        s_stage_h0[tid] = kCmsEmpty32;
        s_cms_cnt[tid] = 0u;
    }
    __syncthreads();

    auto sync_publish = [&](bool evict_cold) {
        if (tid < kCmsSmemSlots) {
            if (evict_cold && s_cms_h0[tid] != kCmsEmpty32 && s_cms_cnt[tid] == 0u) {
                s_cms_h0[tid] = kCmsEmpty32;
            }
            const uint32_t st_h0 = s_stage_h0[tid];
            if (st_h0 != kCmsEmpty32) {
                if (s_cms_h0[tid] == kCmsEmpty32) {
                    s_cms_h0[tid] = st_h0;
                }
                s_stage_h0[tid] = kCmsEmpty32;
            }
        }
    };

    auto record_cms = [&](uint64_t eid, uint32_t w, const uint8_t *src_ptr, uint32_t src_len,
                          bool from_smem, uint32_t smem_src_off) {
        uint32_t rel_off = 0u, key_len = 0u;
        if (src_len > 0u) {
            FlatTransformSlice(xform_op_kind, src_ptr, src_len, sp_desc, rel_off, key_len);
        }
        uint64_t h = 0ULL;
        if (key_len == 0u) {
            h = HashBytes64(nullptr, 0u);
        } else if (from_smem) {
            h = HashSmemBytes64Exact(s_bytes, smem_src_off + rel_off, key_len);
        } else {
            h = HashBytes64(src_ptr + rel_off, key_len);
        }
        if constexpr (WriteCache) {
            StreamStoreU64(&d_entry_h64[eid], h);
            const uint32_t packed_span =
                (rel_off <= kCmsSpanMaxRelOff && key_len <= kCmsSpanMaxLen)
                    ? ((rel_off << 16u) | key_len)
                    : kCmsSpanRecompute;
            StreamStoreU32(&d_entry_span[eid], packed_span);
        }
        const uint32_t h0 =
            (static_cast<uint32_t>(h) ^ static_cast<uint32_t>(h >> 32u)) & cms_mask;
        const uint32_t w_add = (w >= cms_thresh) ? cms_thresh : w;

        const uint32_t c = h0 & kCmsSmemMask;
        const uint32_t cur_h0 = s_cms_h0[c];
        if (cur_h0 == h0) {
            if (VolatileLoadU32(&s_cms_cnt[c]) < cms_thresh) {
                atomicAdd(&s_cms_cnt[c], w_add);
            }
            return;
        }

        if (VolatileLoadU32(&d_cms[h0]) < cms_thresh) {
            atomicAdd(&d_cms[h0], w_add);
        }

        if (cur_h0 == kCmsEmpty32 && VolatileLoadU32(&s_stage_h0[c]) == kCmsEmpty32) {
            (void)atomicCAS(&s_stage_h0[c], kCmsEmpty32, h0);
        }
    };

    for (uint32_t t = blockIdx.x; t < num_tiles; t += gridDim.x) {
        const SegTile tile = tiles[t];
        const auto seg = v.d_segs[tile.seg_idx];
        __syncthreads();
        if (tid == 0u) s_seg_woff = seg.weights_off;
        sync_publish(t != blockIdx.x);
        __syncthreads();
        if (seg.valid_kind == TENZZA_VALID_ALL_NULL) continue;

        const uint64_t reg_seg_woff = s_seg_woff;
        const uint32_t *idx = v.d_idx ? (v.d_idx + seg.idx_off) : nullptr;
        const uint8_t *seg_bytes = v.d_bytes ? (v.d_bytes + seg.bytes_off) : nullptr;
        const uint32_t eff_bytes_len = (idx && seg_bytes) ? seg.bytes_len : 0u;

        uint32_t c_off = 0u;
        while (c_off < tile.count) {
            const uint32_t c0 = tile.start + c_off;
            const uint32_t rem = tile.count - c_off;
            const uint32_t batch = (rem > kBlockThreads) ? kBlockThreads : rem;

            if (c0 == 0u) {
                if constexpr (WriteCache) {
                    if (tid == 0u) {
                        const uint32_t w0 = StreamLoadU32(&v.d_local_weights[reg_seg_woff]);
                        StreamStoreU32(&d_entry_span[reg_seg_woff],
                                       (w0 > 0u && filter_neq_empty == 0u && d_epred == nullptr)
                                           ? kCmsSpanNull
                                           : kCmsSpanSkip);
                    }
                }
                c_off += 1u;
                continue;
            }

            const uint32_t off_lo =
                (eff_bytes_len > 0u && c0 <= seg.num_entries) ? ReadOnlyLoadU32(&idx[c0 - 1u]) : 0u;
            uint32_t prev_o = 0u;
            uint32_t next_o = 0u;
            bool fail = false;
            if (tid < batch) {
                const uint32_t code = c0 + tid;
                if (eff_bytes_len > 0u && code < seg.num_entries) {
                    prev_o = (tid == 0u) ? off_lo : ReadOnlyLoadU32(&idx[code - 1u]);
                    next_o = ReadOnlyLoadU32(&idx[code]);
                    const bool ok = (prev_o >= off_lo) && (next_o >= prev_o) &&
                                    (next_o <= eff_bytes_len) &&
                                    ((next_o - off_lo) <= kCmsSmemTileBytes);
                    fail = !ok;
                } else {
                    fail = true;
                }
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

            if (sub_hi == 0u) {
                if (tid == 0u) {
                    const uint32_t code = c0;
                    const uint64_t eid = reg_seg_woff + static_cast<uint64_t>(code);
                    const uint32_t w = StreamLoadU32(&v.d_local_weights[eid]);
                    if (w == 0u) {
                        if constexpr (WriteCache) StreamStoreU32(&d_entry_span[eid], kCmsSpanSkip);
                    } else if (code == 0u || code >= seg.num_entries) {
                        if constexpr (WriteCache) {
                            StreamStoreU32(&d_entry_span[eid],
                                           (filter_neq_empty == 0u && d_epred == nullptr)
                                               ? kCmsSpanNull
                                               : kCmsSpanSkip);
                        }
                    } else if (d_epred != nullptr && d_epred[eid] == 0u) {
                        if constexpr (WriteCache) StreamStoreU32(&d_entry_span[eid], kCmsSpanSkip);
                    } else {
                        const auto sp = VarcharNativeReadLocalDictEntry(
                            code, seg.num_entries, seg.empty_code, eff_bytes_len, idx, seg_bytes);
                        if (sp.is_null) {
                            if constexpr (WriteCache) {
                                StreamStoreU32(&d_entry_span[eid],
                                               (filter_neq_empty == 0u && d_epred == nullptr)
                                                   ? kCmsSpanNull
                                                   : kCmsSpanSkip);
                            }
                        } else if (filter_neq_empty != 0u && sp.len == 0u) {
                            if constexpr (WriteCache) {
                                StreamStoreU32(&d_entry_span[eid], kCmsSpanSkip);
                            }
                        } else if (sp.len > kMaxSliceLen || (sp.len > 0u && !sp.ptr)) {
                            if constexpr (WriteCache) {
                                StreamStoreU32(&d_entry_span[eid], kCmsSpanUnsupported);
                            }
                        } else {
                            record_cms(eid, w, sp.ptr, sp.len, false, 0u);
                        }
                    }
                }
                __syncthreads();
                c_off += 1u;
                continue;
            }

            if (c_off > 0u) sync_publish(false);
            const uint32_t off_hi = ReadOnlyLoadU32(&idx[c0 + sub_hi - 1u]);
            const uint32_t span_bytes = off_hi - off_lo;
            uint32_t pad = 0u;
            if (span_bytes > 0u) {
                const uint8_t *base_ptr = seg_bytes + (eff_bytes_len - off_hi);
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
                for (; wi + kBlockThreads < n16; wi += kBlockThreads * 2u) {
                    const uint4 v0 = StreamLoadU4(&src16[wi]);
                    const uint4 v1 = StreamLoadU4(&src16[wi + kBlockThreads]);
                    dst16[wi] = v0;
                    dst16[wi + kBlockThreads] = v1;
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
                const uint64_t eid = reg_seg_woff + static_cast<uint64_t>(code);
                const uint32_t w = StreamLoadU32(&v.d_local_weights[eid]);
                if (w > 0u && (d_epred == nullptr || d_epred[eid] != 0u)) {
                    uint32_t src_len = 0u;
                    uint32_t src_smem_off = 0u;
                    const uint8_t *src_ptr = nullptr;
                    if (code != seg.empty_code) {
                        src_len = next_o - prev_o;
                        if (src_len > 0u) {
                            src_smem_off = pad + (off_hi - next_o);
                            src_ptr = s_bytes + src_smem_off;
                        }
                    }
                    if (!(filter_neq_empty != 0u && src_len == 0u)) {
                        record_cms(eid, w, src_ptr, src_len, true, src_smem_off);
                    } else if constexpr (WriteCache) {
                        StreamStoreU32(&d_entry_span[eid], kCmsSpanSkip);
                    }
                } else if constexpr (WriteCache) {
                    StreamStoreU32(&d_entry_span[eid], kCmsSpanSkip);
                }
            }
            c_off += sub_hi;
        }
    }

    __syncthreads();
    if (tid < kCmsSmemSlots) {
        const uint32_t h0 = s_cms_h0[tid];
        const uint32_t cnt = s_cms_cnt[tid];
        if (h0 != kCmsEmpty32 && cnt > 0u) {
            const uint32_t add = (cnt >= cms_thresh) ? cms_thresh : cnt;
            if (VolatileLoadU32(&d_cms[h0]) < cms_thresh) {
                atomicAdd(&d_cms[h0], add);
            }
        }
    }
}

// Pass 2 ultra-fast CMS-cached aggregator: reads only compact per-entry (span, h64) cache and
// L2-resident CMS to skip >98% of low-frequency entries without ever touching dictionary bytes
// or re-running transforms. Only surviving heavy-hitter candidates dereference v.d_bytes and
// insert into the compact L2-resident hash table (with SMEM pre-combining).
template <int SumLenMode, bool WantMin, bool WantMax>
__launch_bounds__(256)
__global__ void LocalDictSliceAggFromCmsCacheKernel(
    NativeS1View v, const SegTile *__restrict__ tiles, uint32_t num_tiles, int32_t xform_op_kind,
    SliceParamsDev sp_desc, uint8_t filter_neq_empty, const uint8_t *__restrict__ d_epred,
    uint64_t extra_all_null_rows, uint32_t ht_cap, uint64_t *__restrict__ d_ht_slice,
    uint64_t *__restrict__ d_ht_counts, uint64_t *__restrict__ d_ht_sum_len,
    uint64_t *__restrict__ d_ht_min_src, uint64_t *__restrict__ d_ht_min_pref,
    uint64_t *__restrict__ d_ht_max_src, uint64_t *__restrict__ d_ht_max_pref,
    uint32_t *__restrict__ d_overflow, const uint32_t *__restrict__ d_cms, uint32_t cms_mask,
    uint32_t cms_thresh, const uint64_t *__restrict__ d_entry_h64,
    const uint32_t *__restrict__ d_entry_span) {
    constexpr uint32_t kCacheCombSlots = (!WantMin && !WantMax) ? 256u : kAggSmemCombSlots;
    constexpr uint32_t kCacheCombMask = kCacheCombSlots - 1u;
    __shared__ uint64_t s_desc[kCacheCombSlots];
    __shared__ uint64_t s_k0[kCacheCombSlots];
    __shared__ uint64_t s_k1[kCacheCombSlots];
    __shared__ uint64_t s_cnt[kCacheCombSlots];
    __shared__ uint32_t s_gslot[kCacheCombSlots];
    __shared__ uint32_t s_stage_gslot[kCacheCombSlots];
    __shared__ uint64_t s_null_acc[kBlockThreads];
    __shared__ uint32_t s_abort;
    using SumSmemT = std::conditional_t<SumLenMode != 0, AggSmemSumT<kCacheCombSlots>, AggSmemEmpty>;
    using MinSmemT = std::conditional_t<WantMin, AggSmemMinMax, AggSmemEmpty>;
    using MaxSmemT = std::conditional_t<WantMax, AggSmemMinMax, AggSmemEmpty>;
    __shared__ SumSmemT s_sum_st;
    __shared__ MinSmemT s_min_st;
    __shared__ MaxSmemT s_max_st;

    const uint32_t tid = threadIdx.x;
    const uint32_t ht_mask = ht_cap - 1u;
    uint64_t loc_null_w = 0ULL;
    if (blockIdx.x == 0u && tid == 0u && extra_all_null_rows > 0ULL &&
        filter_neq_empty == 0u && d_epred == nullptr) {
        loc_null_w += extra_all_null_rows;
    }

    if (tid < kCacheCombSlots) {
        s_gslot[tid] = kAggSmemEmptySlot;
        s_stage_gslot[tid] = kAggSmemEmptySlot;
        s_cnt[tid] = 0ULL;
        if constexpr (SumLenMode != 0) s_sum_st.sum[tid] = 0ULL;
        if constexpr (WantMin) {
            s_min_st.src[tid] = kEmptySliceDesc;
            s_min_st.pref0[tid] = 0xFFFFFFFFFFFFFFFFULL;
            s_min_st.pref1[tid] = 0xFFFFFFFFFFFFFFFFULL;
            s_min_st.dirty[tid] = 0u;
        }
        if constexpr (WantMax) {
            s_max_st.src[tid] = kEmptySliceDesc;
            s_max_st.pref0[tid] = 0ULL;
            s_max_st.pref1[tid] = 0ULL;
            s_max_st.dirty[tid] = 0u;
        }
    }
    if (tid == 0u) s_abort = 0u;
    __syncthreads();

    auto sync_publish = [&](bool evict_cold) {
        if (tid < kCacheCombSlots) {
            if (evict_cold && s_gslot[tid] != kAggSmemEmptySlot && s_cnt[tid] == 0ULL) {
                s_gslot[tid] = kAggSmemEmptySlot;
            }
            const uint32_t st = s_stage_gslot[tid];
            if (st != kAggSmemEmptySlot) {
                s_gslot[tid] = st;
                s_stage_gslot[tid] = kAggSmemEmptySlot;
            }
            if constexpr (WantMin) {
                if (s_min_st.dirty[tid] != 0u) {
                    const uint64_t d = s_min_st.src[tid];
                    if (d != kEmptySliceDesc) {
                        const uint32_t ml = UnpackSliceLen(d);
                        const uint8_t *mp = (ml > 0u) ? (v.d_bytes + UnpackSliceOff(d)) : nullptr;
                        s_min_st.pref0[tid] = ReadBe64Prefix(mp, ml);
                        s_min_st.pref1[tid] =
                            (ml > 8u) ? ReadBe64Prefix(mp + 8u, ml - 8u) : 0ULL;
                    }
                    s_min_st.dirty[tid] = 0u;
                }
            }
            if constexpr (WantMax) {
                if (s_max_st.dirty[tid] != 0u) {
                    const uint64_t d = s_max_st.src[tid];
                    if (d != kEmptySliceDesc) {
                        const uint32_t xl = UnpackSliceLen(d);
                        const uint8_t *xp = (xl > 0u) ? (v.d_bytes + UnpackSliceOff(d)) : nullptr;
                        s_max_st.pref0[tid] = ReadBe64Prefix(xp, xl);
                        s_max_st.pref1[tid] =
                            (xl > 8u) ? ReadBe64Prefix(xp + 8u, xl - 8u) : 0ULL;
                    }
                    s_max_st.dirty[tid] = 0u;
                }
            }
        }
    };

    // Per-thread 1-slot register coalescer for SMEM combiner hits: LocalDict entries inside each
    // segment are sorted lexicographically so runs of identical slices (e.g., domains) coalesce
    // in registers before a single SMEM atomic, cutting 256-way SMEM bank contention cleanly.
    uint32_t rc_slot = kCacheCombSlots;
    uint64_t rc_cnt = 0ULL;
    uint64_t rc_sum = 0ULL;
    auto flush_rc = [&]() {
        if (rc_slot < kCacheCombSlots) {
            if (rc_cnt != 0ULL) AtomicAddU64(&s_cnt[rc_slot], rc_cnt);
            if constexpr (SumLenMode != 0) {
                if (rc_sum != 0ULL) AtomicAddU64(&s_sum_st.sum[rc_slot], rc_sum);
            }
            rc_slot = kCacheCombSlots;
            rc_cnt = 0ULL;
            rc_sum = 0ULL;
        }
    };

    auto insert_survivor = [&](uint64_t h, uint32_t rel_off, uint32_t key_len,
                               const uint8_t *src_ptr, uint32_t src_len, uint64_t src_abs_off,
                               uint32_t w) {
        const uint8_t *key_ptr = (key_len > 0u) ? (src_ptr + rel_off) : nullptr;
        const uint64_t key_abs_off =
            (key_len > 0u) ? (src_abs_off + static_cast<uint64_t>(rel_off)) : 0ULL;
        const uint64_t key_desc = PackSliceDesc(key_abs_off, key_len);

        uint64_t k0 = 0ULL, k1 = 0ULL;
        ReadKeyPrefix16(key_ptr, key_len, k0, k1);

        const uint32_t c = static_cast<uint32_t>(h) & kCacheCombMask;
        const uint32_t gs = s_gslot[c];
        bool smem_hit = false;
        uint32_t gslot = 0u;
        if (gs < ht_cap) {
            const uint64_t ex_desc = s_desc[c];
            if (UnpackSliceLen(ex_desc) == key_len && s_k0[c] == k0 && s_k1[c] == k1 &&
                (key_len <= 16u ||
                 BytesEqFast8(v.d_bytes + UnpackSliceOff(ex_desc) + 16u, key_ptr + 16u,
                              key_len - 16u))) {
                smem_hit = true;
                gslot = gs;
            }
        }

        if (smem_hit) {
            if (rc_slot != c) {
                flush_rc();
                rc_slot = c;
            }
            rc_cnt += static_cast<uint64_t>(w);
            if constexpr (SumLenMode == 1) {
                const uint32_t ulen = (src_len > 0u) ? CountUtf8Swar(src_ptr, src_len) : 0u;
                rc_sum += static_cast<uint64_t>(ulen) * static_cast<uint64_t>(w);
            } else if constexpr (SumLenMode == 2) {
                rc_sum += static_cast<uint64_t>(src_len) * static_cast<uint64_t>(w);
            }
            if constexpr (WantMin || WantMax) {
                const uint64_t src_pref0 = ReadBe64Prefix(src_ptr, src_len);
                if constexpr (WantMin) {
                    const uint64_t sp0 = s_min_st.pref0[c];
                    if (src_pref0 <= sp0) {
                        const uint64_t src_pref1 =
                            (src_len > 8u) ? ReadBe64Prefix(src_ptr + 8u, src_len - 8u) : 0ULL;
                        if ((src_pref0 < sp0 || src_pref1 <= s_min_st.pref1[c]) &&
                            src_pref0 <= ReadOnlyLoadU64(&d_ht_min_pref[gslot])) {
                            const uint64_t src_desc = PackSliceDesc(src_abs_off, src_len);
                            if (AtomicMinMaxSliceSmem<true>(&s_min_st.src[c], src_desc, src_pref0,
                                                            src_pref1, v.d_bytes, src_ptr,
                                                            src_len)) {
                                s_min_st.dirty[c] = 1u;
                            }
                        }
                    }
                }
                if constexpr (WantMax) {
                    const uint64_t xp0 = s_max_st.pref0[c];
                    if (src_pref0 >= xp0) {
                        const uint64_t src_pref1 =
                            (src_len > 8u) ? ReadBe64Prefix(src_ptr + 8u, src_len - 8u) : 0ULL;
                        if ((src_pref0 > xp0 || src_pref1 >= s_max_st.pref1[c]) &&
                            src_pref0 >= ReadOnlyLoadU64(&d_ht_max_pref[gslot])) {
                            const uint64_t src_desc = PackSliceDesc(src_abs_off, src_len);
                            if (AtomicMinMaxSliceSmem<false>(&s_max_st.src[c], src_desc, src_pref0,
                                                             src_pref1, v.d_bytes, src_ptr,
                                                             src_len)) {
                                s_max_st.dirty[c] = 1u;
                            }
                        }
                    }
                }
            }
            return;
        }
        flush_rc();

        uint32_t slot = static_cast<uint32_t>(h) & ht_mask;
        bool found = false;
        constexpr uint32_t kMaxProbe = 256u;
        for (uint32_t probe = 0u; probe < kMaxProbe; ++probe) {
            uint64_t existing = AtomicLoadU64(&d_ht_slice[slot]);
            if (existing == kEmptySliceDesc) {
                const uint64_t prev =
                    AtomicCasU64(&d_ht_slice[slot], kEmptySliceDesc, key_desc);
                if (prev == kEmptySliceDesc) {
                    found = true;
                    break;
                }
                existing = prev;
            }
            if (existing == key_desc) {
                found = true;
                break;
            }
            if (UnpackSliceLen(existing) == key_len &&
                (key_len == 0u ||
                 BytesEqFast8(v.d_bytes + UnpackSliceOff(existing), key_ptr, key_len))) {
                found = true;
                break;
            }
            slot = (slot + 1u) & ht_mask;
        }
        if (!found) {
            atomicOr(d_overflow, 1u);
            return;
        }
        gslot = slot;
        if (gs == kAggSmemEmptySlot &&
            atomicCAS(&s_stage_gslot[c], kAggSmemEmptySlot, gslot) == kAggSmemEmptySlot) {
            s_desc[c] = key_desc;
            s_k0[c] = k0;
            s_k1[c] = k1;
        }
        AtomicAddU64(&d_ht_counts[gslot], static_cast<uint64_t>(w));
        if constexpr (SumLenMode == 1) {
            const uint32_t ulen = (src_len > 0u) ? CountUtf8Swar(src_ptr, src_len) : 0u;
            const uint64_t add_len = static_cast<uint64_t>(ulen) * static_cast<uint64_t>(w);
            if (add_len > 0ULL) AtomicAddU64(&d_ht_sum_len[gslot], add_len);
        } else if constexpr (SumLenMode == 2) {
            const uint64_t add_len = static_cast<uint64_t>(src_len) * static_cast<uint64_t>(w);
            if (add_len > 0ULL) AtomicAddU64(&d_ht_sum_len[gslot], add_len);
        }
        if constexpr (WantMin || WantMax) {
            const uint64_t src_pref0 = ReadBe64Prefix(src_ptr, src_len);
            const uint64_t src_pref1 =
                (src_len > 8u) ? ReadBe64Prefix(src_ptr + 8u, src_len - 8u) : 0ULL;
            const uint64_t src_desc = PackSliceDesc(src_abs_off, src_len);
            if constexpr (WantMin) {
                AtomicMinMaxSlice<true>(&d_ht_min_src[gslot], &d_ht_min_pref[gslot], src_desc,
                                        src_pref0, src_pref1, v.d_bytes, src_ptr, src_len);
            }
            if constexpr (WantMax) {
                AtomicMinMaxSlice<false>(&d_ht_max_src[gslot], &d_ht_max_pref[gslot], src_desc,
                                         src_pref0, src_pref1, v.d_bytes, src_ptr, src_len);
            }
        }
    };

    for (uint32_t t = blockIdx.x; t < num_tiles; t += gridDim.x) {
        if (tid == 0u) {
            s_abort = (VolatileLoadU32(d_overflow) != 0u) ? 1u : 0u;
        }
        sync_publish(t != blockIdx.x);
        __syncthreads();
        if (s_abort != 0u) break;

        const SegTile tile = tiles[t];
        const auto seg = v.d_segs[tile.seg_idx];
        const uint32_t *weights = v.d_local_weights + seg.weights_off;
        if (seg.valid_kind == TENZZA_VALID_ALL_NULL) {
            if (filter_neq_empty == 0u && d_epred == nullptr) {
                for (uint32_t k = tid; k < tile.count; k += kBlockThreads) {
                    loc_null_w += static_cast<uint64_t>(weights[tile.start + k]);
                }
            }
            continue;
        }

        const uint32_t *idx = v.d_idx ? (v.d_idx + seg.idx_off) : nullptr;
        const uint8_t *seg_bytes = v.d_bytes ? (v.d_bytes + seg.bytes_off) : nullptr;
        const uint32_t eff_bytes_len = (idx && seg_bytes) ? seg.bytes_len : 0u;
        const uint64_t *seg_h64 = d_entry_h64 + seg.weights_off;
        const uint32_t *seg_span = d_entry_span + seg.weights_off;

        for (uint32_t k = tid; k < tile.count; k += kBlockThreads) {
            const uint32_t code = tile.start + k;
            const uint32_t span = StreamLoadU32(&seg_span[code]);
            if (span == kCmsSpanSkip) continue;
            if (span == kCmsSpanNull) {
                loc_null_w += static_cast<uint64_t>(weights[code]);
                continue;
            }
            if (span == kCmsSpanUnsupported) {
                atomicOr(d_overflow, 2u);
                continue;
            }

            const uint64_t h = StreamLoadU64(&seg_h64[code]);
            const uint32_t h0 =
                (static_cast<uint32_t>(h) ^ static_cast<uint32_t>(h >> 32u)) & cms_mask;
            if (ReadOnlyLoadU32(&d_cms[h0]) < cms_thresh) continue;

            const uint32_t w = StreamLoadU32(&weights[code]);
            tenzza::tl::VarcharNativeRowSpan sp{};
            if (code != seg.empty_code && eff_bytes_len > 0u) {
                sp = VarcharNativeReadLocalDictEntry(code, seg.num_entries, seg.empty_code,
                                                     eff_bytes_len, idx, seg_bytes);
            }
            const uint8_t *src_ptr = sp.ptr;
            const uint32_t src_len = sp.len;
            const uint64_t src_abs_off =
                (src_len > 0u && src_ptr != nullptr)
                    ? static_cast<uint64_t>(src_ptr - v.d_bytes)
                    : 0ULL;

            uint32_t rel_off = 0u, key_len = 0u;
            if (span == kCmsSpanRecompute) {
                if (src_len > 0u) {
                    FlatTransformSlice(xform_op_kind, src_ptr, src_len, sp_desc, rel_off, key_len);
                }
            } else {
                rel_off = span >> 16u;
                key_len = span & 0xFFFFu;
            }
            insert_survivor(h, rel_off, key_len, src_ptr, src_len, src_abs_off, w);
        }
        flush_rc();
        __syncthreads();
    }

    __syncthreads();
    if (s_abort == 0u) {
        if (tid < kCacheCombSlots) {
            const uint32_t gs = s_gslot[tid];
            const uint64_t cnt = s_cnt[tid];
            if (gs < ht_cap && cnt > 0ULL) {
                AtomicAddU64(&d_ht_counts[gs], cnt);
                if constexpr (SumLenMode != 0) {
                    const uint64_t sl = s_sum_st.sum[tid];
                    if (sl > 0ULL) AtomicAddU64(&d_ht_sum_len[gs], sl);
                }
                if constexpr (WantMin) {
                    const uint64_t md = s_min_st.src[tid];
                    if (md != kEmptySliceDesc) {
                        const uint32_t ml = UnpackSliceLen(md);
                        const uint8_t *mp = (ml > 0u) ? (v.d_bytes + UnpackSliceOff(md)) : nullptr;
                        const uint64_t p0 = ReadBe64Prefix(mp, ml);
                        const uint64_t p1 = (ml > 8u) ? ReadBe64Prefix(mp + 8u, ml - 8u) : 0ULL;
                        AtomicMinMaxSlice<true>(&d_ht_min_src[gs], &d_ht_min_pref[gs], md, p0, p1,
                                                v.d_bytes, mp, ml);
                    }
                }
                if constexpr (WantMax) {
                    const uint64_t xd = s_max_st.src[tid];
                    if (xd != kEmptySliceDesc) {
                        const uint32_t xl = UnpackSliceLen(xd);
                        const uint8_t *xp = (xl > 0u) ? (v.d_bytes + UnpackSliceOff(xd)) : nullptr;
                        const uint64_t p0 = ReadBe64Prefix(xp, xl);
                        const uint64_t p1 = (xl > 8u) ? ReadBe64Prefix(xp + 8u, xl - 8u) : 0ULL;
                        AtomicMinMaxSlice<false>(&d_ht_max_src[gs], &d_ht_max_pref[gs], xd, p0, p1,
                                                 v.d_bytes, xp, xl);
                    }
                }
            }
        }
        BlockAccumBytes(s_null_acc, loc_null_w,
                        reinterpret_cast<unsigned long long *>(&d_ht_counts[ht_cap]));
    }
}

} // namespace

int32_t LaunchLocalDictSliceCmsPass1Async(
    bool use_cms_cache, uint32_t cms_grid, const NativeS1View &nv, const SegTile *d_agg_tiles,
    uint32_t num_tiles, int32_t xform_op_kind, const SliceParamsDev &sp_desc,
    uint8_t filter_neq_empty, const uint8_t *d_epred, uint32_t cms_buckets, uint32_t cms_mask,
    uint32_t cms_thresh, uint32_t *d_cms, uint64_t *d_entry_h64, uint32_t *d_entry_span,
    hipStream_t stream) {
    const size_t cms_bytes = static_cast<size_t>(cms_buckets) * sizeof(uint32_t);
    if (HipFail(hipMemsetAsync(d_cms, 0, cms_bytes, stream))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    static const bool s_cms_carve = []() {
        tenzzaPreferMaxSharedCarveout(LocalDictSliceCmsPass1Kernel<true>);
        tenzzaPreferMaxSharedCarveout(LocalDictSliceCmsPass1Kernel<false>);
        return true;
    }();
    (void)s_cms_carve;
    if (use_cms_cache) {
        LocalDictSliceCmsPass1Kernel<true><<<cms_grid, kBlockThreads, 0, stream>>>(
            nv, d_agg_tiles, num_tiles, xform_op_kind, sp_desc, filter_neq_empty, d_epred,
            cms_mask, cms_thresh, d_cms, d_entry_h64, d_entry_span);
    } else {
        LocalDictSliceCmsPass1Kernel<false><<<cms_grid, kBlockThreads, 0, stream>>>(
            nv, d_agg_tiles, num_tiles, xform_op_kind, sp_desc, filter_neq_empty, d_epred,
            cms_mask, cms_thresh, d_cms, nullptr, nullptr);
    }
    return HipFail(hipGetLastError()) ? TENZZA_STRING_ERR_KERNEL_LAUNCH : TENZZA_STRING_OK;
}

void LaunchLocalDictSliceAggFromCmsCacheAsync(
    int sum_len_mode, bool want_min, bool want_max, uint32_t cms_grid, const NativeS1View &nv,
    const SegTile *d_agg_tiles, uint32_t num_tiles, int32_t xform_op_kind,
    const SliceParamsDev &sp_desc, uint8_t filter_neq_empty, const uint8_t *d_epred,
    uint64_t extra_all_null_rows, uint32_t ht_cap, uint64_t *d_ht_slice, uint64_t *d_ht_counts,
    uint64_t *d_ht_sum_len, uint64_t *d_ht_min_src, uint64_t *d_ht_min_pref,
    uint64_t *d_ht_max_src, uint64_t *d_ht_max_pref, uint32_t *d_overflow,
    const uint32_t *d_cms, uint32_t cms_mask, uint32_t cms_thresh, const uint64_t *d_entry_h64,
    const uint32_t *d_entry_span, hipStream_t stream) {
    auto launch = [&](auto sum_tag, auto min_tag, auto max_tag) {
        constexpr int kSumMode = decltype(sum_tag)::value;
        constexpr bool kMin = decltype(min_tag)::value;
        constexpr bool kMax = decltype(max_tag)::value;
        LocalDictSliceAggFromCmsCacheKernel<kSumMode, kMin, kMax>
            <<<cms_grid, kBlockThreads, 0, stream>>>(
                nv, d_agg_tiles, num_tiles, xform_op_kind, sp_desc, filter_neq_empty, d_epred,
                extra_all_null_rows, ht_cap, d_ht_slice, d_ht_counts, d_ht_sum_len, d_ht_min_src,
                d_ht_min_pref, d_ht_max_src, d_ht_max_pref, d_overflow, d_cms, cms_mask,
                cms_thresh, d_entry_h64, d_entry_span);
    };
    auto dispatch_mm = [&](auto sum_tag) {
        if (want_min) {
            if (want_max) launch(sum_tag, std::true_type{}, std::true_type{});
            else launch(sum_tag, std::true_type{}, std::false_type{});
        } else {
            if (want_max) launch(sum_tag, std::false_type{}, std::true_type{});
            else launch(sum_tag, std::false_type{}, std::false_type{});
        }
    };
    if (sum_len_mode == 1) dispatch_mm(std::integral_constant<int, 1>{});
    else if (sum_len_mode == 2) dispatch_mm(std::integral_constant<int, 2>{});
    else dispatch_mm(std::integral_constant<int, 0>{});
}

} // namespace tenzza::string::s1
