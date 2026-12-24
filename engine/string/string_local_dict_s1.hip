// SPDX-License-Identifier: Apache-2.0
// S1 LocalDict zero-copy slice grouped aggregation kernels, group compaction /
// materialization, and C ABI entry point.
// Portable across NVIDIA CUDA and AMD ROCm HIP (wave32/wave64 safe).

#include "storage/block_fsst_sym_cache.hpp"
#include "string/string_local_dict_s1_common.hpp"

namespace tenzza::string::s1 {
namespace {

template <int SumLenMode, bool WantMin, bool WantMax>
__launch_bounds__(256, 4)
__global__ void LocalDictSliceAggKernel(NativeS1View v, const SegTile *__restrict__ tiles,
                                        uint32_t num_tiles, int32_t xform_op_kind,
                                        SliceParamsDev sp_desc, uint8_t filter_neq_empty,
                                        const uint8_t *__restrict__ d_epred,
                                        uint64_t extra_all_null_rows, uint32_t ht_cap,
                                        uint64_t *__restrict__ d_ht_slice,
                                        uint64_t *__restrict__ d_ht_counts,
                                        uint64_t *__restrict__ d_ht_sum_len,
                                        uint64_t *__restrict__ d_ht_min_src,
                                        uint64_t *__restrict__ d_ht_min_pref,
                                        uint64_t *__restrict__ d_ht_max_src,
                                        uint64_t *__restrict__ d_ht_max_pref,
                                        uint32_t *__restrict__ d_overflow,
                                        const uint32_t *__restrict__ d_cms, uint32_t cms_mask,
                                        uint32_t cms_thresh) {
    alignas(16) __shared__ uint8_t s_bytes[kAggSmemTileBytes + 32u];
    __shared__ uint32_t s_off[kBlockThreads + 1u];
    __shared__ uint64_t s_desc[kAggSmemCombSlots];
    __shared__ uint64_t s_k0[kAggSmemCombSlots];
    __shared__ uint64_t s_k1[kAggSmemCombSlots];
    __shared__ uint64_t s_cnt[kAggSmemCombSlots];
    __shared__ uint32_t s_gslot[kAggSmemCombSlots];
    __shared__ uint32_t s_stage_gslot[kAggSmemCombSlots];
    __shared__ uint32_t s_stop;
    __shared__ uint32_t s_abort;
    using SumSmemT = std::conditional_t<SumLenMode != 0, AggSmemSum, AggSmemEmpty>;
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

    if (tid < kAggSmemCombSlots) {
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
        if (tid < kAggSmemCombSlots) {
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

    auto process_entry = [&](const uint8_t *src_ptr, uint32_t src_len, uint64_t src_abs_off,
                             uint32_t w) {
        uint32_t rel_off = 0u, key_len = 0u;
        if (src_len > 0u) {
            FlatTransformSlice(xform_op_kind, src_ptr, src_len, sp_desc, rel_off, key_len);
        }
        const uint8_t *key_ptr = (key_len > 0u) ? (src_ptr + rel_off) : nullptr;
        const uint64_t h = HashBytes64(key_ptr, key_len);
        if (d_cms != nullptr) {
            const uint32_t h0 =
                (static_cast<uint32_t>(h) ^ static_cast<uint32_t>(h >> 32u)) & cms_mask;
            if (ReadOnlyLoadU32(&d_cms[h0]) < cms_thresh) {
                return;
            }
        }
        const uint64_t key_abs_off =
            (key_len > 0u) ? (src_abs_off + static_cast<uint64_t>(rel_off)) : 0ULL;
        const uint64_t key_desc = PackSliceDesc(key_abs_off, key_len);

        uint64_t k0 = 0ULL, k1 = 0ULL;
        ReadKeyPrefix16(key_ptr, key_len, k0, k1);

        const uint32_t c = static_cast<uint32_t>(h) & kAggSmemCombMask;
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
            AtomicAddU64(&s_cnt[c], static_cast<uint64_t>(w));
            if constexpr (SumLenMode == 1) {
                const uint32_t ulen = (src_len > 0u) ? CountUtf8Swar(src_ptr, src_len) : 0u;
                const uint64_t add_len = static_cast<uint64_t>(ulen) * static_cast<uint64_t>(w);
                if (add_len > 0ULL) AtomicAddU64(&s_sum_st.sum[c], add_len);
            } else if constexpr (SumLenMode == 2) {
                const uint64_t add_len = static_cast<uint64_t>(src_len) * static_cast<uint64_t>(w);
                if (add_len > 0ULL) AtomicAddU64(&s_sum_st.sum[c], add_len);
            }
            if constexpr (WantMin || WantMax) {
                const uint64_t src_pref0 = ReadBe64Prefix(src_ptr, src_len);
                const uint64_t src_pref1 =
                    (src_len > 8u) ? ReadBe64Prefix(src_ptr + 8u, src_len - 8u) : 0ULL;
                const uint64_t src_desc = PackSliceDesc(src_abs_off, src_len);
                if constexpr (WantMin) {
                    const uint64_t sp0 = s_min_st.pref0[c];
                    if ((src_pref0 < sp0 ||
                         (src_pref0 == sp0 && src_pref1 <= s_min_st.pref1[c])) &&
                        src_pref0 <= ReadOnlyLoadU64(&d_ht_min_pref[gslot])) {
                        if (AtomicMinMaxSliceSmem<true>(&s_min_st.src[c], src_desc, src_pref0,
                                                        src_pref1, v.d_bytes, src_ptr, src_len)) {
                            s_min_st.dirty[c] = 1u;
                        }
                    }
                }
                if constexpr (WantMax) {
                    const uint64_t xp0 = s_max_st.pref0[c];
                    if ((src_pref0 > xp0 ||
                         (src_pref0 == xp0 && src_pref1 >= s_max_st.pref1[c])) &&
                        src_pref0 >= ReadOnlyLoadU64(&d_ht_max_pref[gslot])) {
                        if (AtomicMinMaxSliceSmem<false>(&s_max_st.src[c], src_desc, src_pref0,
                                                         src_pref1, v.d_bytes, src_ptr, src_len)) {
                            s_max_st.dirty[c] = 1u;
                        }
                    }
                }
            }
            return;
        }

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
            s_abort = (*reinterpret_cast<const volatile uint32_t *>(d_overflow) != 0u) ? 1u : 0u;
        }
        sync_publish(t != blockIdx.x);
        __syncthreads();
        if (s_abort != 0u) break;

        const SegTile tile = tiles[t];
        const auto seg = v.d_segs[tile.seg_idx];
        const uint32_t *idx = v.d_idx ? (v.d_idx + seg.idx_off) : nullptr;
        const uint8_t *seg_bytes = v.d_bytes ? (v.d_bytes + seg.bytes_off) : nullptr;
        const uint32_t eff_bytes_len = (idx && seg_bytes) ? seg.bytes_len : 0u;
        const uint32_t *weights = v.d_local_weights + seg.weights_off;
        const uint8_t *seg_epred = d_epred ? (d_epred + seg.weights_off) : nullptr;
        const bool seg_all_null = (seg.valid_kind == TENZZA_VALID_ALL_NULL);

        if (seg_all_null) {
            if (filter_neq_empty == 0u && seg_epred == nullptr) {
                for (uint32_t k = tid; k < tile.count; k += kBlockThreads) {
                    loc_null_w += static_cast<uint64_t>(weights[tile.start + k]);
                }
            }
            __syncthreads();
            continue;
        }

        for (uint32_t c_off = 0u; c_off < tile.count; c_off += kBlockThreads) {
            const uint32_t c0 = tile.start + c_off;
            const uint32_t batch =
                (tile.count - c_off > kBlockThreads) ? kBlockThreads : (tile.count - c_off);

            if (tid == 0u) s_off[0] = (eff_bytes_len > 0u && c0 > 0u) ? idx[c0 - 1u] : 0u;
            if (tid < batch) {
                const uint32_t code = c0 + tid;
                s_off[tid + 1u] =
                    (eff_bytes_len > 0u && code < seg.num_entries) ? idx[code] : eff_bytes_len;
            }
            __syncthreads();

            uint32_t sub_lo = 0u;
            if (c0 == 0u && batch > 0u) {
                if (tid == 0u && filter_neq_empty == 0u && seg_epred == nullptr) {
                    loc_null_w += static_cast<uint64_t>(weights[0]);
                }
                sub_lo = 1u;
            }

            while (sub_lo < batch) {
                const uint32_t off_lo = s_off[sub_lo];
                if (tid == 0u) {
                    s_stop = (off_lo <= eff_bytes_len) ? batch : sub_lo;
                    if (*reinterpret_cast<const volatile uint32_t *>(d_overflow) != 0u) {
                        s_abort = 1u;
                    }
                }
                sync_publish(false);
                __syncthreads();
                if (s_abort != 0u) break;

                if (tid >= sub_lo && tid < batch) {
                    const uint32_t prev_o = s_off[tid];
                    const uint32_t next_o = s_off[tid + 1u];
                    const uint32_t code = c0 + tid;
                    const bool ok = (code < seg.num_entries) && (next_o >= prev_o) &&
                                    (next_o <= eff_bytes_len) && (next_o >= off_lo) &&
                                    ((next_o - off_lo) <= kAggSmemTileBytes);
                    if (!ok) atomicMin(&s_stop, tid);
                }
                __syncthreads();
                const uint32_t sub_hi = s_stop;

                bool has_item = false;
                const uint8_t *item_ptr = nullptr;
                uint32_t item_len = 0u;
                uint32_t item_w = 0u;
                uint64_t item_abs_off = 0ULL;
                uint32_t next_sub_lo = sub_hi;

                if (sub_hi <= sub_lo) {
                    next_sub_lo = sub_lo + 1u;
                    if (tid == 0u) {
                        const uint32_t code = c0 + sub_lo;
                        const uint32_t w = weights[code];
                        if (w > 0u) {
                            if (code == 0u || code >= seg.num_entries) {
                                if (filter_neq_empty == 0u && seg_epred == nullptr) {
                                    loc_null_w += static_cast<uint64_t>(w);
                                }
                            } else if (seg_epred == nullptr || seg_epred[code] != 0u) {
                                const auto sp = VarcharNativeReadLocalDictEntry(
                                    code, seg.num_entries, seg.empty_code, eff_bytes_len, idx,
                                    seg_bytes);
                                if (sp.is_null) {
                                    if (filter_neq_empty == 0u && seg_epred == nullptr) {
                                        loc_null_w += static_cast<uint64_t>(w);
                                    }
                                } else if (!(filter_neq_empty != 0u && sp.len == 0u)) {
                                    if (sp.len > kMaxSliceLen || (sp.len > 0u && !sp.ptr)) {
                                        atomicOr(d_overflow, 2u);
                                    } else {
                                        has_item = true;
                                        item_ptr = sp.ptr;
                                        item_len = sp.len;
                                        item_w = w;
                                        item_abs_off =
                                            (sp.len > 0u)
                                                ? static_cast<uint64_t>(sp.ptr - v.d_bytes)
                                                : 0ULL;
                                    }
                                }
                            }
                        }
                    }
                } else {
                    const uint32_t off_hi = s_off[sub_hi];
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
                        for (uint32_t wi = tid; wi < n16; wi += kBlockThreads) {
                            dst16[wi] = src16[wi];
                        }
                        const uint32_t tail_off = lead + (n16 << 4u);
                        const uint32_t tail_len = span_bytes - tail_off;
                        if (tid < tail_len) {
                            s_bytes[pad + tail_off + tid] = base_ptr[tail_off + tid];
                        }
                    }
                    __syncthreads();

                    const uint32_t k = sub_lo + tid;
                    if (k < sub_hi) {
                        const uint32_t code = c0 + k;
                        const uint32_t w = weights[code];
                        if (w > 0u && (seg_epred == nullptr || seg_epred[code] != 0u)) {
                            uint32_t src_len = 0u;
                            const uint8_t *src_ptr = nullptr;
                            uint64_t src_abs_off = 0ULL;
                            if (code != seg.empty_code) {
                                const uint32_t prev_o = s_off[k];
                                const uint32_t end_o = s_off[k + 1u];
                                src_len = end_o - prev_o;
                                if (src_len > 0u) {
                                    src_ptr = s_bytes + pad + (off_hi - end_o);
                                    src_abs_off =
                                        seg.bytes_off +
                                        static_cast<uint64_t>(eff_bytes_len - end_o);
                                }
                            }
                            if (!(filter_neq_empty != 0u && src_len == 0u)) {
                                has_item = true;
                                item_ptr = src_ptr;
                                item_len = src_len;
                                item_w = w;
                                item_abs_off = src_abs_off;
                            }
                        }
                    }
                }

                if (has_item) {
                    process_entry(item_ptr, item_len, item_abs_off, item_w);
                }
                __syncthreads();
                sub_lo = next_sub_lo;
            }
            if (s_abort != 0u) break;
        }
        const bool do_abort = (s_abort != 0u);
        __syncthreads();
        if (do_abort) break;
    }

    __syncthreads();
    if (s_abort == 0u) {
        if (tid < kAggSmemCombSlots) {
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
        auto *s_null_acc = reinterpret_cast<uint64_t *>(s_bytes);
        BlockAccumBytes(s_null_acc, loc_null_w,
                        reinterpret_cast<unsigned long long *>(&d_ht_counts[ht_cap]));
    }
}

__launch_bounds__(256)
__global__ void DictFsstCmsPass1Kernel(NativeS1View v, const SegTile *__restrict__ tiles,
                                       uint32_t num_tiles, int32_t xform_op_kind,
                                       SliceParamsDev sp_desc, uint8_t filter_neq_empty,
                                       const uint8_t *__restrict__ d_epred, uint32_t cms_mask,
                                       uint32_t cms_thresh, uint32_t *__restrict__ d_cms,
                                       uint64_t *__restrict__ d_entry_h64,
                                       uint32_t *__restrict__ d_entry_span) {
    constexpr uint32_t kPass1SmemBytes = kBlockThreads * kDfPass1FastBytes;
    alignas(16) __shared__ uint8_t s_dec[kPass1SmemBytes];
    __shared__ tenzza::storage::BlockFsstSymCache s_fsst;
    __shared__ uint64_t s_has_nl[4];
    __shared__ uint16_t s_long_slot[kBlockThreads];
    __shared__ uint16_t s_long_len[kBlockThreads];
    __shared__ uint32_t s_long_off[kBlockThreads];
    __shared__ uint32_t s_long_cnt;
    __shared__ uint32_t s_long_end;
    __shared__ uint32_t s_cms_bkt[kCmsSmemSlots];
    __shared__ uint32_t s_cms_w[kCmsSmemSlots];

    const uint32_t tid = threadIdx.x;
    if (tid < kCmsSmemSlots) {
        s_cms_bkt[tid] = kCmsEmpty32;
        s_cms_w[tid] = 0u;
    }
    __syncthreads();

    auto cms_add = [&](uint32_t bkt, uint32_t w) {
        const uint32_t w_add = (w >= cms_thresh) ? cms_thresh : w;
        const uint32_t cs = (bkt ^ (bkt >> 7u)) & kCmsSmemMask;
        uint32_t cur = VolatileLoadU32(&s_cms_bkt[cs]);
        if (cur == kCmsEmpty32) {
            const uint32_t prev = atomicCAS(&s_cms_bkt[cs], kCmsEmpty32, bkt);
            cur = (prev == kCmsEmpty32) ? bkt : prev;
        }
        if (cur == bkt) {
            if (VolatileLoadU32(&s_cms_w[cs]) < cms_thresh) {
                atomicAdd(&s_cms_w[cs], w_add);
            }
        } else if (VolatileLoadU32(&d_cms[bkt]) < cms_thresh) {
            atomicAdd(&d_cms[bkt], w_add);
        }
    };

    auto record_slice_h = [&](uint32_t eid, uint32_t w, uint64_t h, uint32_t rel_off,
                              uint32_t key_len) {
        const uint32_t h0 =
            (static_cast<uint32_t>(h) ^ static_cast<uint32_t>(h >> 32u)) & cms_mask;
        cms_add(h0, w);
        if (d_entry_h64 != nullptr && d_entry_span != nullptr) {
            StreamStoreU64(&d_entry_h64[eid], h);
            const uint32_t packed =
                (rel_off < kCmsSpanMaxRelOff && key_len <= kCmsSpanMaxLen)
                    ? ((rel_off << 16u) | key_len)
                    : kCmsSpanRecompute;
            StreamStoreU32(&d_entry_span[eid], packed);
        }
    };

    auto record_slice = [&](uint32_t eid, uint32_t w, const uint8_t *key_ptr, uint32_t rel_off,
                            uint32_t key_len) {
        record_slice_h(eid, w, HashBytes64(key_ptr, key_len), rel_off, key_len);
    };

    uint8_t *const my_dec = s_dec + tid * kDfPass1FastBytes;
    uint32_t loaded_fsst_seg = tenzza::storage::BlockFsstSymCache::kUnloadedSeg;

    for (uint32_t t = blockIdx.x; t < num_tiles; t += gridDim.x) {
        const SegTile tile = tiles[t];
        const auto seg = v.d_segs[tile.seg_idx];
        const bool is_df = (seg.encoding == TENZZA_VNATIVE_SEG_DICT_FSST && seg.has_symtable);
        const bool has_nl_tbl = (is_df && v.d_fsst_has_nl != nullptr);
        if (is_df) {
            s_fsst.LoadWith(v.d_fsst_syms, v.d_fsst_slens, seg.fsst_seg_id, loaded_fsst_seg,
                            [&](uint32_t i, uint64_t, uint8_t) {
                                if (has_nl_tbl && i < 4u) {
                                    s_has_nl[i] = v.d_fsst_has_nl[
                                        static_cast<size_t>(seg.fsst_seg_id) * 4u + i];
                                }
                            });
        }

        const uint32_t *idx = v.d_idx ? (v.d_idx + seg.idx_off) : nullptr;
        const uint8_t *seg_bytes = v.d_bytes ? (v.d_bytes + seg.bytes_off) : nullptr;
        const uint32_t *weights = v.d_local_weights + seg.weights_off;
        const uint8_t *seg_epred = d_epred ? (d_epred + seg.weights_off) : nullptr;
        const bool seg_all_null = (seg.valid_kind == TENZZA_VALID_ALL_NULL);

        if (seg_all_null) {
            if (d_entry_span != nullptr) {
                for (uint32_t k = tid; k < tile.count; k += kBlockThreads) {
                    const uint32_t eid = static_cast<uint32_t>(seg.weights_off) + tile.start + k;
                    StreamStoreU32(&d_entry_span[eid], kCmsSpanNull);
                }
            }
            __syncthreads();
            continue;
        }

        const bool try_host_early =
            (is_df && has_nl_tbl && xform_op_kind == TENZZA_STR_OP_HOST_EXTRACT &&
             sp_desc.cap_use_stop_set == 0u);
        const bool seg_has_nl_sym =
            has_nl_tbl && ((s_has_nl[0] | s_has_nl[1] | s_has_nl[2] | s_has_nl[3]) != 0ULL);

        for (uint32_t c_off = 0u; c_off < tile.count; c_off += kBlockThreads) {
            const uint32_t c0 = tile.start + c_off;
            const uint32_t batch =
                (tile.count - c_off > kBlockThreads) ? kBlockThreads : (tile.count - c_off);

            uint8_t my_long = 0u;
            if (tid < batch) {
                const uint32_t code = c0 + tid;
                const uint32_t eid = static_cast<uint32_t>(seg.weights_off) + code;
                const uint32_t w = (code < seg.num_entries) ? StreamLoadU32(&weights[code]) : 0u;
                if (code == 0u || code >= seg.num_entries) {
                    if (d_entry_span != nullptr && code < seg.num_entries) {
                        StreamStoreU32(&d_entry_span[eid], kCmsSpanNull);
                    }
                } else if (w == 0u || (seg_epred != nullptr && seg_epred[code] == 0u)) {
                    if (d_entry_span != nullptr) StreamStoreU32(&d_entry_span[eid], kCmsSpanSkip);
                } else {
                    const auto sp = VarcharNativeReadLocalDictEntry(
                        code, seg.num_entries, seg.empty_code, seg.bytes_len, idx, seg_bytes);
                    if (sp.is_null != 0u) {
                        if (d_entry_span != nullptr) {
                            StreamStoreU32(&d_entry_span[eid], kCmsSpanNull);
                        }
                    } else if (sp.len == 0u || sp.ptr == nullptr) {
                        if (filter_neq_empty != 0u) {
                            if (d_entry_span != nullptr) {
                                StreamStoreU32(&d_entry_span[eid], kCmsSpanSkip);
                            }
                        } else {
                            record_slice(eid, w, nullptr, 0u, 0u);
                        }
                    } else if (!is_df) {
                        uint32_t rel_off = 0u, key_len = 0u;
                        FlatTransformSlice(xform_op_kind, sp.ptr, sp.len, sp_desc, rel_off,
                                           key_len);
                        record_slice(eid, w, (key_len > 0u) ? (sp.ptr + rel_off) : nullptr, rel_off,
                                     key_len);
                    } else {
                        uint32_t rel_off = 0u, key_len = 0u, h_dlen = 0u;
                        uint64_t h_fast = 0ULL;
                        if (try_host_early &&
                            FsstHostExtractAndHash(sp.ptr, sp.len, s_fsst.sym, s_fsst.slen,
                                                   s_has_nl, seg_has_nl_sym, sp_desc, my_dec,
                                                   kDfPass1FastBytes, rel_off, key_len, h_fast,
                                                   h_dlen)) {
                            if (filter_neq_empty != 0u && h_dlen == 0u) {
                                if (d_entry_span != nullptr) {
                                    StreamStoreU32(&d_entry_span[eid], kCmsSpanSkip);
                                }
                            } else {
                                record_slice_h(eid, w, h_fast, rel_off, key_len);
                            }
                        } else {
                            uint32_t dlen = 0u;
                            if (FsstDecodePrefixCapped(sp.ptr, sp.len, s_fsst.sym, s_fsst.slen,
                                                       my_dec, kDfPass1FastBytes, dlen)) {
                                if (filter_neq_empty != 0u && dlen == 0u) {
                                    if (d_entry_span != nullptr) {
                                        StreamStoreU32(&d_entry_span[eid], kCmsSpanSkip);
                                    }
                                } else {
                                    if (dlen > 0u) {
                                        FlatTransformSlice(xform_op_kind, my_dec, dlen, sp_desc,
                                                           rel_off, key_len);
                                    }
                                    record_slice(eid, w,
                                                 (key_len > 0u) ? (my_dec + rel_off) : nullptr,
                                                 rel_off, key_len);
                                }
                            } else {
                                my_long = 1u;
                            }
                        }
                    }
                }
            }

            if (__syncthreads_or(my_long != 0u)) {
                if (tid == 0u) s_long_cnt = 0u;
                __syncthreads();
                if (my_long != 0u) {
                    const uint32_t li = atomicAdd(&s_long_cnt, 1u);
                    s_long_slot[li] = static_cast<uint16_t>(tid);
                }
                __syncthreads();
                const uint32_t n_long = s_long_cnt;
                if (tid < n_long) {
                    const uint32_t code = c0 + static_cast<uint32_t>(s_long_slot[tid]);
                    const auto sp = VarcharNativeReadLocalDictEntry(
                        code, seg.num_entries, seg.empty_code, seg.bytes_len, idx, seg_bytes);
                    const uint32_t dlen = FsstMeasureLen(
                        seg_bytes, static_cast<uint32_t>(sp.ptr - seg_bytes), sp.len, s_fsst.slen);
                    if (dlen > kDfColdSmemDecBytes) {
                        const uint32_t eid = static_cast<uint32_t>(seg.weights_off) + code;
                        if (d_entry_span != nullptr) {
                            StreamStoreU32(&d_entry_span[eid], kCmsSpanUnsupported);
                        }
                        s_long_len[tid] = 0xFFFFu;
                    } else {
                        s_long_len[tid] = static_cast<uint16_t>(dlen);
                    }
                }
                __syncthreads();
                uint32_t done = 0u;
                while (done < n_long) {
                    if (tid == 0u) {
                        uint32_t used = 0u;
                        uint32_t end = done;
                        while (end < n_long) {
                            const uint16_t L = s_long_len[end];
                            if (L == 0xFFFFu) {
                                s_long_off[end] = 0xFFFFFFFFu;
                                ++end;
                                continue;
                            }
                            const uint32_t aligned_L = (static_cast<uint32_t>(L) + 3u) & ~3u;
                            if (used > 0u && used + aligned_L > kPass1SmemBytes) break;
                            s_long_off[end] = used;
                            used += aligned_L;
                            ++end;
                        }
                        s_long_end = end;
                    }
                    __syncthreads();
                    const uint32_t end = s_long_end;
                    const uint32_t sub_i = done + tid;
                    if (sub_i < end) {
                        const uint32_t boff = s_long_off[sub_i];
                        if (boff != 0xFFFFFFFFu) {
                            const uint32_t code = c0 + static_cast<uint32_t>(s_long_slot[sub_i]);
                            const uint32_t eid = static_cast<uint32_t>(seg.weights_off) + code;
                            const uint32_t w = StreamLoadU32(&weights[code]);
                            const uint32_t dlen = static_cast<uint32_t>(s_long_len[sub_i]);
                            const auto sp = VarcharNativeReadLocalDictEntry(
                                code, seg.num_entries, seg.empty_code, seg.bytes_len, idx,
                                seg_bytes);
                            if (dlen > 0u) {
                                (void)FsstDecompressTo(seg_bytes,
                                                       static_cast<uint32_t>(sp.ptr - seg_bytes),
                                                       sp.len, s_fsst.sym, s_fsst.slen,
                                                       s_dec + boff, 0u);
                            }
                            if (filter_neq_empty != 0u && dlen == 0u) {
                                if (d_entry_span != nullptr) {
                                    StreamStoreU32(&d_entry_span[eid], kCmsSpanSkip);
                                }
                            } else {
                                uint32_t rel_off = 0u, key_len = 0u;
                                if (dlen > 0u) {
                                    FlatTransformSlice(xform_op_kind, s_dec + boff, dlen, sp_desc,
                                                       rel_off, key_len);
                                }
                                record_slice(eid, w,
                                             (key_len > 0u) ? (s_dec + boff + rel_off) : nullptr,
                                             rel_off, key_len);
                            }
                        }
                    }
                    __syncthreads();
                    done = end;
                }
            }
        }
        __syncthreads();
    }

    if (tid < kCmsSmemSlots) {
        const uint32_t bkt = s_cms_bkt[tid];
        const uint32_t w = s_cms_w[tid];
        if (bkt != kCmsEmpty32 && w != 0u && VolatileLoadU32(&d_cms[bkt]) < cms_thresh) {
            atomicAdd(&d_cms[bkt], (w >= cms_thresh) ? cms_thresh : w);
        }
    }
}

template <int SumLenMode, bool WantMin, bool WantMax>
__launch_bounds__(256)
__global__ void DictFsstSliceAggKernel(
    NativeS1View v, const SegTile *__restrict__ tiles, uint32_t num_tiles, int32_t xform_op_kind,
    SliceParamsDev sp_desc, uint8_t filter_neq_empty, const uint8_t *__restrict__ d_epred,
    uint64_t extra_all_null_rows, uint32_t ht_cap, uint64_t *__restrict__ d_ht_slice,
    uint64_t *__restrict__ d_ht_counts, uint64_t *__restrict__ d_ht_sum_len,
    uint64_t *__restrict__ d_ht_min_src, uint64_t *__restrict__ d_ht_min_pref,
    uint64_t *__restrict__ d_ht_max_src, uint64_t *__restrict__ d_ht_max_pref,
    uint32_t *__restrict__ d_overflow, const uint32_t *__restrict__ d_cms, uint32_t cms_mask,
    uint32_t cms_thresh, const uint64_t *__restrict__ d_entry_h64,
    const uint32_t *__restrict__ d_entry_span) {
    constexpr uint32_t kAggSmemBytes = kBlockThreads * kDfAggTailStride;
    alignas(16) __shared__ uint8_t s_dec[kAggSmemBytes];
    __shared__ tenzza::storage::BlockFsstSymCache s_fsst;
    __shared__ uint8_t s_utf8[256];
    __shared__ uint16_t s_long_slot[kBlockThreads];
    __shared__ uint16_t s_long_len[kBlockThreads];
    __shared__ uint32_t s_long_off[kBlockThreads];
    __shared__ uint32_t s_long_cnt;
    __shared__ uint32_t s_long_end;
    __shared__ uint64_t s_desc[kDfAggSmemCombSlots];
    __shared__ uint64_t s_k0[kDfAggSmemCombSlots];
    __shared__ uint64_t s_k1[kDfAggSmemCombSlots];
    __shared__ uint64_t s_cnt[kDfAggSmemCombSlots];
    __shared__ uint32_t s_gslot[kDfAggSmemCombSlots];
    __shared__ uint32_t s_stage_gslot[kDfAggSmemCombSlots];
    __shared__ uint32_t s_abort;
    using SumSmemT = std::conditional_t<SumLenMode != 0, DfAggSmemSum, AggSmemEmpty>;
    using MinSmemT = std::conditional_t<WantMin, DfAggSmemMinMax, AggSmemEmpty>;
    using MaxSmemT = std::conditional_t<WantMax, DfAggSmemMinMax, AggSmemEmpty>;
    __shared__ SumSmemT s_sum_st;
    __shared__ MinSmemT s_min_st;
    __shared__ MaxSmemT s_max_st;

    const uint32_t tid = threadIdx.x;
    const uint32_t ht_mask = ht_cap - 1u;
    const bool use_cache = (d_cms != nullptr && d_entry_h64 != nullptr && d_entry_span != nullptr);
    uint64_t loc_null_w = 0ULL;
    if (blockIdx.x == 0u && tid == 0u && extra_all_null_rows > 0ULL && filter_neq_empty == 0u &&
        d_epred == nullptr) {
        loc_null_w = extra_all_null_rows;
    }

    if (tid < kDfAggSmemCombSlots) {
        s_gslot[tid] = kAggSmemEmptySlot;
        s_stage_gslot[tid] = kAggSmemEmptySlot;
        s_cnt[tid] = 0ULL;
        if constexpr (SumLenMode != 0) s_sum_st.sum[tid] = 0ULL;
        if constexpr (WantMin) {
            s_min_st.src[tid] = kEmptySliceDesc;
            s_min_st.pref0[tid] = 0xFFFFFFFFFFFFFFFFULL;
            s_min_st.pref1[tid] = 0xFFFFFFFFFFFFFFFFULL;
            s_min_st.pref2[tid] = 0xFFFFFFFFFFFFFFFFULL;
            s_min_st.pref3[tid] = 0xFFFFFFFFFFFFFFFFULL;
            s_min_st.dirty[tid] = 0u;
        }
        if constexpr (WantMax) {
            s_max_st.src[tid] = kEmptySliceDesc;
            s_max_st.pref0[tid] = 0ULL;
            s_max_st.pref1[tid] = 0ULL;
            s_max_st.pref2[tid] = 0ULL;
            s_max_st.pref3[tid] = 0ULL;
            s_max_st.dirty[tid] = 0u;
        }
    }
    if (tid == 0u) s_abort = 0u;
    __syncthreads();

    auto sync_publish = [&](bool evict_cold, uint32_t cur_seg_idx) {
        if (tid < kDfAggSmemCombSlots) {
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
                        uint64_t p0 = 0ULL, p1 = 0ULL, p2 = 0ULL, p3 = 0ULL;
                        DfSrcReadBe256Prefix(v, d, cur_seg_idx, s_fsst.sym, s_fsst.slen, p0, p1,
                                             p2, p3);
                        s_min_st.pref0[tid] = p0;
                        s_min_st.pref1[tid] = p1;
                        s_min_st.pref2[tid] = p2;
                        s_min_st.pref3[tid] = p3;
                    }
                    s_min_st.dirty[tid] = 0u;
                }
            }
            if constexpr (WantMax) {
                if (s_max_st.dirty[tid] != 0u) {
                    const uint64_t d = s_max_st.src[tid];
                    if (d != kEmptySliceDesc) {
                        uint64_t p0 = 0ULL, p1 = 0ULL, p2 = 0ULL, p3 = 0ULL;
                        DfSrcReadBe256Prefix(v, d, cur_seg_idx, s_fsst.sym, s_fsst.slen, p0, p1,
                                             p2, p3);
                        s_max_st.pref0[tid] = p0;
                        s_max_st.pref1[tid] = p1;
                        s_max_st.pref2[tid] = p2;
                        s_max_st.pref3[tid] = p3;
                    }
                    s_max_st.dirty[tid] = 0u;
                }
            }
        }
    };

    auto accumulate_entry = [&](uint32_t eid, uint32_t cur_seg_idx, const uint8_t *full_src_ptr,
                                uint32_t src_len, uint32_t ulen, uint64_t k0, uint64_t k1,
                                const uint8_t *key_tail_ptr, uint32_t rel_off, uint32_t key_len,
                                uint64_t h, uint64_t src_pref0, uint64_t src_pref1,
                                uint64_t src_pref2, uint64_t src_pref3, uint32_t w,
                                bool check_cms_here) {
        if (check_cms_here && d_cms != nullptr) {
            const uint32_t h0 =
                (static_cast<uint32_t>(h) ^ static_cast<uint32_t>(h >> 32u)) & cms_mask;
            if (ReadOnlyLoadU32(&d_cms[h0]) < cms_thresh) return;
        }
        if (eid > kDfMaxEid || rel_off > kDfMaxSliceField || key_len > kDfMaxSliceField) {
            atomicOr(d_overflow, 2u);
            return;
        }
        const uint64_t key_desc = PackDfSliceDesc(eid, rel_off, key_len);

        const uint32_t c = static_cast<uint32_t>(h) & kDfAggSmemCombMask;
        const uint32_t gs = s_gslot[c];
        bool smem_hit = false;
        uint32_t gslot = 0u;
        if (gs < ht_cap) {
            const uint64_t ex_desc = s_desc[c];
            if (UnpackDfKeyLen(ex_desc) == key_len && s_k0[c] == k0 && s_k1[c] == k1 &&
                (key_len <= 16u ||
                 DfSliceEqualsFlat(v, ex_desc, key_tail_ptr, key_len - 16u, 16u, cur_seg_idx,
                                   s_fsst.sym, s_fsst.slen))) {
                smem_hit = true;
                gslot = gs;
            }
        }

        if (smem_hit) {
            AtomicAddU64(&s_cnt[c], static_cast<uint64_t>(w));
            if constexpr (SumLenMode == 1) {
                const uint64_t add_len = static_cast<uint64_t>(ulen) * static_cast<uint64_t>(w);
                if (add_len > 0ULL) AtomicAddU64(&s_sum_st.sum[c], add_len);
            } else if constexpr (SumLenMode == 2) {
                const uint64_t add_len = static_cast<uint64_t>(src_len) * static_cast<uint64_t>(w);
                if (add_len > 0ULL) AtomicAddU64(&s_sum_st.sum[c], add_len);
            }
            if constexpr (WantMin || WantMax) {
                const uint64_t src_desc = PackDfSrcDesc(eid, src_len);
                if constexpr (WantMin) {
                    if (ComparePref256(src_pref0, src_pref1, src_pref2, src_pref3,
                                       s_min_st.pref0[c], s_min_st.pref1[c], s_min_st.pref2[c],
                                       s_min_st.pref3[c]) <= 0 &&
                        src_pref0 <= ReadOnlyLoadU64(&d_ht_min_pref[gslot])) {
                        if (DfAtomicMinMaxSrcSmem<true>(&s_min_st.src[c], src_desc, src_pref0,
                                                        src_pref1, v, full_src_ptr, src_len,
                                                        cur_seg_idx, s_fsst.sym, s_fsst.slen)) {
                            atomicExch(&s_min_st.dirty[c], 1u);
                        }
                    }
                }
                if constexpr (WantMax) {
                    if (ComparePref256(src_pref0, src_pref1, src_pref2, src_pref3,
                                       s_max_st.pref0[c], s_max_st.pref1[c], s_max_st.pref2[c],
                                       s_max_st.pref3[c]) >= 0 &&
                        src_pref0 >= ReadOnlyLoadU64(&d_ht_max_pref[gslot])) {
                        if (DfAtomicMinMaxSrcSmem<false>(&s_max_st.src[c], src_desc, src_pref0,
                                                         src_pref1, v, full_src_ptr, src_len,
                                                         cur_seg_idx, s_fsst.sym, s_fsst.slen)) {
                            atomicExch(&s_max_st.dirty[c], 1u);
                        }
                    }
                }
            }
            return;
        }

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
            if (UnpackDfKeyLen(existing) == key_len &&
                (key_len == 0u ||
                 DfSliceEqualsK16Tail(v, existing, k0, k1, key_tail_ptr, key_len, cur_seg_idx,
                                      s_fsst.sym, s_fsst.slen))) {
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
            const uint64_t add_len = static_cast<uint64_t>(ulen) * static_cast<uint64_t>(w);
            if (add_len > 0ULL) AtomicAddU64(&d_ht_sum_len[gslot], add_len);
        } else if constexpr (SumLenMode == 2) {
            const uint64_t add_len = static_cast<uint64_t>(src_len) * static_cast<uint64_t>(w);
            if (add_len > 0ULL) AtomicAddU64(&d_ht_sum_len[gslot], add_len);
        }
        if constexpr (WantMin || WantMax) {
            const uint64_t src_desc = PackDfSrcDesc(eid, src_len);
            if constexpr (WantMin) {
                DfAtomicMinMaxSrcFlat<true>(&d_ht_min_src[gslot], &d_ht_min_pref[gslot], src_desc,
                                            src_pref0, src_pref1, v, full_src_ptr, src_len,
                                            cur_seg_idx, s_fsst.sym, s_fsst.slen);
            }
            if constexpr (WantMax) {
                DfAtomicMinMaxSrcFlat<false>(&d_ht_max_src[gslot], &d_ht_max_pref[gslot], src_desc,
                                             src_pref0, src_pref1, v, full_src_ptr, src_len,
                                             cur_seg_idx, s_fsst.sym, s_fsst.slen);
            }
        }
    };

    auto process_full_flat = [&](uint32_t eid, uint32_t cur_seg_idx, const uint8_t *src_ptr,
                                 uint32_t src_len, uint32_t w) {
        uint32_t rel_off = 0u, key_len = 0u;
        if (src_len > 0u) {
            FlatTransformSlice(xform_op_kind, src_ptr, src_len, sp_desc, rel_off, key_len);
        }
        const uint8_t *key_ptr = (key_len > 0u) ? (src_ptr + rel_off) : nullptr;
        const uint64_t h = HashBytes64(key_ptr, key_len);
        const uint32_t ulen =
            (SumLenMode == 1 && src_len > 0u) ? CountUtf8Swar(src_ptr, src_len) : 0u;
        const uint64_t p0 = (WantMin || WantMax) ? ReadBe64Prefix(src_ptr, src_len) : 0ULL;
        const uint64_t p1 = ((WantMin || WantMax) && src_len > 8u)
                                ? ReadBe64Prefix(src_ptr + 8u, src_len - 8u)
                                : 0ULL;
        const uint64_t p2 = ((WantMin || WantMax) && src_len > 16u)
                                ? ReadBe64Prefix(src_ptr + 16u, src_len - 16u)
                                : 0ULL;
        const uint64_t p3 = ((WantMin || WantMax) && src_len > 24u)
                                ? ReadBe64Prefix(src_ptr + 24u, src_len - 24u)
                                : 0ULL;
        uint64_t k0 = 0ULL, k1 = 0ULL;
        ReadKeyPrefix16(key_ptr, key_len, k0, k1);
        const uint8_t *ktail = (key_len > 16u) ? (key_ptr + 16u) : nullptr;
        accumulate_entry(eid, cur_seg_idx, src_ptr, src_len, ulen, k0, k1, ktail, rel_off, key_len,
                         h, p0, p1, p2, p3, w, true);
    };

    uint8_t *const my_ktail = s_dec + tid * kDfAggTailStride;
    uint32_t loaded_fsst_seg = tenzza::storage::BlockFsstSymCache::kUnloadedSeg;

    for (uint32_t t = blockIdx.x; t < num_tiles; t += gridDim.x) {
        if (tid == 0u) {
            s_abort = (*reinterpret_cast<const volatile uint32_t *>(d_overflow) != 0u) ? 1u : 0u;
        }
        const SegTile tile = tiles[t];
        const auto seg = v.d_segs[tile.seg_idx];
        const bool is_df = (seg.encoding == TENZZA_VNATIVE_SEG_DICT_FSST && seg.has_symtable);
        const bool has_utf8_lut = (is_df && v.d_fsst_utf8_lens != nullptr);
        bool reloaded = false;
        if (is_df) {
            const size_t fbase = static_cast<size_t>(seg.fsst_seg_id) * 256u;
            reloaded = s_fsst.LoadWith(v.d_fsst_syms, v.d_fsst_slens, seg.fsst_seg_id,
                                       loaded_fsst_seg, [&](uint32_t i, uint64_t, uint8_t) {
                                           if constexpr (SumLenMode == 1) {
                                               if (has_utf8_lut) {
                                                   s_utf8[i] = v.d_fsst_utf8_lens[fbase + i];
                                               }
                                           }
                                       });
        }
        if (!reloaded) __syncthreads();
        if (s_abort != 0u) break;
        sync_publish(t != blockIdx.x, is_df ? tile.seg_idx : 0xFFFFFFFFu);
        __syncthreads();

        const uint32_t *idx = v.d_idx ? (v.d_idx + seg.idx_off) : nullptr;
        const uint8_t *seg_bytes = v.d_bytes ? (v.d_bytes + seg.bytes_off) : nullptr;
        const uint32_t *weights = v.d_local_weights + seg.weights_off;
        const uint8_t *seg_epred = d_epred ? (d_epred + seg.weights_off) : nullptr;
        const bool seg_all_null = (seg.valid_kind == TENZZA_VALID_ALL_NULL);
        const uint32_t cur_seg_arg = is_df ? tile.seg_idx : 0xFFFFFFFFu;

        if (seg_all_null) {
            if (filter_neq_empty == 0u && seg_epred == nullptr) {
                for (uint32_t k = tid; k < tile.count; k += kBlockThreads) {
                    loc_null_w += static_cast<uint64_t>(StreamLoadU32(&weights[tile.start + k]));
                }
            }
            __syncthreads();
            continue;
        }

        for (uint32_t c_off = 0u; c_off < tile.count; c_off += kBlockThreads) {
            const uint32_t c0 = tile.start + c_off;
            const uint32_t batch =
                (tile.count - c_off > kBlockThreads) ? kBlockThreads : (tile.count - c_off);

            if (c_off > 0u) {
                if (tid == 0u && *reinterpret_cast<const volatile uint32_t *>(d_overflow) != 0u) {
                    s_abort = 1u;
                }
                sync_publish(false, cur_seg_arg);
                __syncthreads();
                if (s_abort != 0u) break;
            }

            uint8_t my_long = 0u;
            if (tid < batch) {
                const uint32_t code = c0 + tid;
                const uint32_t eid = static_cast<uint32_t>(seg.weights_off) + code;
                const uint32_t w = (code < seg.num_entries) ? StreamLoadU32(&weights[code]) : 0u;
                if (code == 0u || code >= seg.num_entries) {
                    if (w > 0u && filter_neq_empty == 0u && seg_epred == nullptr) {
                        loc_null_w += static_cast<uint64_t>(w);
                    }
                } else if (w > 0u && (seg_epred == nullptr || seg_epred[code] != 0u)) {
                    bool pass_cms = true;
                    bool have_cached = false;
                    uint64_t cached_h = 0ULL;
                    uint32_t cached_rel = 0u, cached_klen = 0u;
                    if (use_cache) {
                        const uint32_t sp_code = StreamLoadU32(&d_entry_span[eid]);
                        if (sp_code == kCmsSpanSkip) {
                            pass_cms = false;
                        } else if (sp_code == kCmsSpanNull) {
                            if (filter_neq_empty == 0u && seg_epred == nullptr) {
                                loc_null_w += static_cast<uint64_t>(w);
                            }
                            pass_cms = false;
                        } else if (sp_code == kCmsSpanUnsupported) {
                            atomicOr(d_overflow, 2u);
                            pass_cms = false;
                        } else if (sp_code != kCmsSpanRecompute) {
                            cached_h = StreamLoadU64(&d_entry_h64[eid]);
                            const uint32_t h0 =
                                (static_cast<uint32_t>(cached_h) ^
                                 static_cast<uint32_t>(cached_h >> 32u)) &
                                cms_mask;
                            if (ReadOnlyLoadU32(&d_cms[h0]) < cms_thresh) {
                                pass_cms = false;
                            } else {
                                cached_rel = sp_code >> 16u;
                                cached_klen = sp_code & 0xFFFFu;
                                have_cached = true;
                            }
                        }
                    }
                    if (pass_cms) {
                        const auto sp = VarcharNativeReadLocalDictEntry(
                            code, seg.num_entries, seg.empty_code, seg.bytes_len, idx, seg_bytes);
                        if (sp.is_null != 0u) {
                            if (filter_neq_empty == 0u && seg_epred == nullptr) {
                                loc_null_w += static_cast<uint64_t>(w);
                            }
                        } else if (sp.len == 0u || sp.ptr == nullptr) {
                            if (filter_neq_empty == 0u) {
                                process_full_flat(eid, cur_seg_arg, nullptr, 0u, w);
                            }
                        } else if (!is_df) {
                            if (have_cached) {
                                const uint32_t ulen =
                                    (SumLenMode == 1) ? CountUtf8Swar(sp.ptr, sp.len) : 0u;
                                const uint64_t p0 =
                                    (WantMin || WantMax) ? ReadBe64Prefix(sp.ptr, sp.len) : 0ULL;
                                const uint64_t p1 = ((WantMin || WantMax) && sp.len > 8u)
                                                        ? ReadBe64Prefix(sp.ptr + 8u, sp.len - 8u)
                                                        : 0ULL;
                                const uint64_t p2 = ((WantMin || WantMax) && sp.len > 16u)
                                                        ? ReadBe64Prefix(sp.ptr + 16u, sp.len - 16u)
                                                        : 0ULL;
                                const uint64_t p3 = ((WantMin || WantMax) && sp.len > 24u)
                                                        ? ReadBe64Prefix(sp.ptr + 24u, sp.len - 24u)
                                                        : 0ULL;
                                const uint8_t *kp =
                                    (cached_klen > 0u) ? (sp.ptr + cached_rel) : nullptr;
                                uint64_t k0 = 0ULL, k1 = 0ULL;
                                ReadKeyPrefix16(kp, cached_klen, k0, k1);
                                const uint8_t *ktail = (cached_klen > 16u) ? (kp + 16u) : nullptr;
                                accumulate_entry(eid, cur_seg_arg, sp.ptr, sp.len, ulen, k0, k1,
                                                 ktail, cached_rel, cached_klen, cached_h, p0, p1,
                                                 p2, p3, w, false);
                            } else {
                                process_full_flat(eid, cur_seg_arg, sp.ptr, sp.len, w);
                            }
                        } else if (have_cached && cached_klen <= kDfAggFastMaxKeyLen &&
                                   (SumLenMode != 1 || has_utf8_lut)) {
                            uint32_t dlen = 0u, ulen = 0u, i = 0u;
                            uint64_t p0 = 0ULL, p1 = 0ULL, p2 = 0ULL, p3 = 0ULL;
                            uint64_t k0 = 0ULL, k1 = 0ULL;
                            const uint32_t k_beg = cached_rel;
                            const uint32_t k_end = cached_rel + cached_klen;
                            const uint32_t min_lim = (filter_neq_empty != 0u) ? 1u : 0u;
                            const uint32_t pref_lim = (WantMin || WantMax) ? 32u : min_lim;
                            const uint32_t byte_lim = (k_end > pref_lim) ? k_end : pref_lim;

                            while (i < sp.len && dlen < byte_lim) {
                                const uint8_t c = sp.ptr[i];
                                if (c == 255u) {
                                    if (i + 1u >= sp.len) break;
                                    const uint8_t lit = sp.ptr[i + 1u];
                                    if constexpr (WantMin || WantMax) {
                                        if (dlen < 32u) {
                                            const uint64_t bv = static_cast<uint64_t>(lit);
                                            const uint32_t sh = 56u - ((dlen & 7u) << 3u);
                                            if (dlen < 8u) p0 |= bv << sh;
                                            else if (dlen < 16u) p1 |= bv << sh;
                                            else if (dlen < 24u) p2 |= bv << sh;
                                            else p3 |= bv << sh;
                                        }
                                    }
                                    if (dlen >= k_beg && dlen < k_end) {
                                        const uint32_t kp = dlen - k_beg;
                                        if (kp < 8u) k0 |= static_cast<uint64_t>(lit) << (kp << 3u);
                                        else if (kp < 16u) {
                                            k1 |= static_cast<uint64_t>(lit) << ((kp - 8u) << 3u);
                                        } else {
                                            my_ktail[kp - 16u] = lit;
                                        }
                                    }
                                    ++dlen;
                                    if constexpr (SumLenMode == 1) {
                                        if ((lit & 0xC0u) != 0x80u) ++ulen;
                                    }
                                    i += 2u;
                                } else {
                                    const uint32_t L = static_cast<uint32_t>(s_fsst.slen[c]);
                                    if constexpr (SumLenMode == 1) {
                                        ulen += static_cast<uint32_t>(s_utf8[c]);
                                    }
                                    const bool can_skip_sym =
                                        (!WantMin && !WantMax) ? (dlen + L <= k_beg)
                                                               : (dlen >= 32u && dlen + L <= k_beg);
                                    if (can_skip_sym) {
                                        dlen += L;
                                    } else {
                                        uint64_t sym = s_fsst.sym[c];
                                        for (uint32_t b = 0u; b < L; ++b) {
                                            const uint8_t ch = static_cast<uint8_t>(sym & 0xFFu);
                                            sym >>= 8u;
                                            if constexpr (WantMin || WantMax) {
                                                if (dlen < 32u) {
                                                    const uint64_t bv = static_cast<uint64_t>(ch);
                                                    const uint32_t sh = 56u - ((dlen & 7u) << 3u);
                                                    if (dlen < 8u) p0 |= bv << sh;
                                                    else if (dlen < 16u) p1 |= bv << sh;
                                                    else if (dlen < 24u) p2 |= bv << sh;
                                                    else p3 |= bv << sh;
                                                }
                                            }
                                            if (dlen >= k_beg && dlen < k_end) {
                                                const uint32_t kp = dlen - k_beg;
                                                if (kp < 8u) {
                                                    k0 |= static_cast<uint64_t>(ch) << (kp << 3u);
                                                } else if (kp < 16u) {
                                                    k1 |= static_cast<uint64_t>(ch)
                                                          << ((kp - 8u) << 3u);
                                                } else {
                                                    my_ktail[kp - 16u] = ch;
                                                }
                                            }
                                            ++dlen;
                                        }
                                    }
                                    ++i;
                                }
                            }
                            if constexpr (SumLenMode != 0 || WantMin || WantMax) {
                                while (i < sp.len) {
                                    const uint8_t c = sp.ptr[i];
                                    if (c == 255u) {
                                        if (i + 1u >= sp.len) break;
                                        ++dlen;
                                        if constexpr (SumLenMode == 1) {
                                            if ((sp.ptr[i + 1u] & 0xC0u) != 0x80u) ++ulen;
                                        }
                                        i += 2u;
                                    } else {
                                        dlen += static_cast<uint32_t>(s_fsst.slen[c]);
                                        if constexpr (SumLenMode == 1) {
                                            ulen += static_cast<uint32_t>(s_utf8[c]);
                                        }
                                        ++i;
                                    }
                                }
                            }
                            if (!(filter_neq_empty != 0u && dlen == 0u)) {
                                accumulate_entry(eid, cur_seg_arg, nullptr, dlen, ulen, k0, k1,
                                                 (cached_klen > 16u) ? my_ktail : nullptr,
                                                 cached_rel, cached_klen, cached_h, p0, p1, p2, p3,
                                                 w, false);
                            }
                        } else {
                            my_long = 1u;
                        }
                    }
                }
            }

            if (__syncthreads_or(my_long != 0u)) {
                if (tid == 0u) s_long_cnt = 0u;
                __syncthreads();
                if (my_long != 0u) {
                    const uint32_t li = atomicAdd(&s_long_cnt, 1u);
                    s_long_slot[li] = static_cast<uint16_t>(tid);
                }
                __syncthreads();
                const uint32_t n_long = s_long_cnt;
                if (tid < n_long) {
                    const uint32_t code = c0 + static_cast<uint32_t>(s_long_slot[tid]);
                    const auto sp = VarcharNativeReadLocalDictEntry(
                        code, seg.num_entries, seg.empty_code, seg.bytes_len, idx, seg_bytes);
                    const uint32_t dlen = FsstMeasureLen(
                        seg_bytes, static_cast<uint32_t>(sp.ptr - seg_bytes), sp.len, s_fsst.slen);
                    if (dlen > kDfColdSmemDecBytes) {
                        atomicOr(d_overflow, 2u);
                        s_long_len[tid] = 0xFFFFu;
                    } else {
                        s_long_len[tid] = static_cast<uint16_t>(dlen);
                    }
                }
                __syncthreads();
                uint32_t done = 0u;
                while (done < n_long) {
                    if (tid == 0u) {
                        uint32_t used = 0u;
                        uint32_t end = done;
                        while (end < n_long) {
                            const uint16_t L = s_long_len[end];
                            if (L == 0xFFFFu) {
                                s_long_off[end] = 0xFFFFFFFFu;
                                ++end;
                                continue;
                            }
                            const uint32_t aligned_L = (static_cast<uint32_t>(L) + 3u) & ~3u;
                            if (used > 0u && used + aligned_L > kAggSmemBytes) break;
                            s_long_off[end] = used;
                            used += aligned_L;
                            ++end;
                        }
                        s_long_end = end;
                    }
                    __syncthreads();
                    const uint32_t end = s_long_end;
                    const uint32_t sub_i = done + tid;
                    if (sub_i < end) {
                        const uint32_t boff = s_long_off[sub_i];
                        if (boff != 0xFFFFFFFFu) {
                            const uint32_t code = c0 + static_cast<uint32_t>(s_long_slot[sub_i]);
                            const uint32_t eid = static_cast<uint32_t>(seg.weights_off) + code;
                            const uint32_t w = StreamLoadU32(&weights[code]);
                            const uint32_t dlen = static_cast<uint32_t>(s_long_len[sub_i]);
                            const auto sp = VarcharNativeReadLocalDictEntry(
                                code, seg.num_entries, seg.empty_code, seg.bytes_len, idx,
                                seg_bytes);
                            if (dlen > 0u) {
                                (void)FsstDecompressTo(seg_bytes,
                                                       static_cast<uint32_t>(sp.ptr - seg_bytes),
                                                       sp.len, s_fsst.sym, s_fsst.slen,
                                                       s_dec + boff, 0u);
                            }
                            if (!(filter_neq_empty != 0u && dlen == 0u)) {
                                process_full_flat(eid, cur_seg_arg,
                                                  (dlen > 0u) ? (s_dec + boff) : nullptr, dlen, w);
                            }
                        }
                    }
                    __syncthreads();
                    done = end;
                }
            }
        }
        const bool do_abort = (s_abort != 0u);
        __syncthreads();
        if (do_abort) break;
    }

    __syncthreads();
    if (s_abort == 0u) {
        if (tid < kDfAggSmemCombSlots) {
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
                        uint64_t p0 = 0ULL, p1 = 0ULL, p2 = 0ULL, p3 = 0ULL;
                        DfSrcReadBe256Prefix(v, md, 0xFFFFFFFFu, nullptr, nullptr, p0, p1, p2, p3);
                        DfAtomicMinMaxSrcByDesc<true>(&d_ht_min_src[gs], &d_ht_min_pref[gs], md,
                                                      p0, v);
                    }
                }
                if constexpr (WantMax) {
                    const uint64_t xd = s_max_st.src[tid];
                    if (xd != kEmptySliceDesc) {
                        uint64_t p0 = 0ULL, p1 = 0ULL, p2 = 0ULL, p3 = 0ULL;
                        DfSrcReadBe256Prefix(v, xd, 0xFFFFFFFFu, nullptr, nullptr, p0, p1, p2, p3);
                        DfAtomicMinMaxSrcByDesc<false>(&d_ht_max_src[gs], &d_ht_max_pref[gs], xd,
                                                       p0, v);
                    }
                }
            }
        }
        if (loc_null_w > 0ULL) AtomicAddU64(&d_ht_counts[ht_cap], loc_null_w);
    }
}

__global__ void DictFsstCopyGroupSlicesKernel(NativeS1View v,
                                              const uint32_t *__restrict__ d_surv_slots,
                                              uint64_t num_groups, uint32_t ht_cap,
                                              uint8_t check_key_slot,
                                              const uint64_t *__restrict__ d_ht_desc,
                                              uint32_t *__restrict__ dst_offsets,
                                              uint32_t total_bytes, uint8_t *__restrict__ dst_chars) {
    if (blockIdx.x == 0u && threadIdx.x == 0u) {
        dst_offsets[num_groups] = total_bytes;
    }
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t g = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x;
         g < num_groups; g += stride) {
        const uint32_t s = d_surv_slots[g];
        if (check_key_slot != 0u && s >= ht_cap) continue;
        const uint64_t desc = d_ht_desc[s];
        if (desc == kEmptySliceDesc) continue;
        const uint32_t len = check_key_slot ? UnpackDfKeyLen(desc) : UnpackDfSrcLen(desc);
        if (len == 0u) continue;
        const uint32_t eid = check_key_slot ? UnpackDfEid(desc) : UnpackDfSrcEid(desc);
        const uint32_t rel = check_key_slot ? UnpackDfRelOff(desc) : 0u;
        const uint64_t *sym = nullptr;
        const uint8_t *slen = nullptr;
        const auto sp = ReadDfEntryByEid(v, eid, 0xFFFFFFFFu, nullptr, nullptr, sym, slen);
        if (sp.is_null != 0u || sp.ptr == nullptr) continue;
        uint8_t *dp = dst_chars + dst_offsets[g];
        if (sp.is_fsst == 0u) {
            for (uint32_t i = 0u; i < len; ++i) dp[i] = sp.ptr[rel + i];
        } else if (rel == 0u && !check_key_slot) {
            (void)FsstDecompressTo(sp.ptr, 0u, sp.len, sym, slen, dp, 0u);
        } else {
            uint32_t dec_pos = 0u;
            uint32_t out_pos = 0u;
            for (uint32_t i = 0u; i < sp.len && out_pos < len;) {
                const uint8_t c = sp.ptr[i];
                if (c == 255u) {
                    if (i + 1u >= sp.len) break;
                    if (dec_pos >= rel) dp[out_pos++] = sp.ptr[i + 1u];
                    ++dec_pos;
                    i += 2u;
                } else {
                    const uint32_t L = static_cast<uint32_t>(slen[c]);
                    if (dec_pos + L <= rel) {
                        dec_pos += L;
                    } else {
                        uint64_t w = sym[c];
                        for (uint32_t b = 0u; b < L && out_pos < len; ++b) {
                            if (dec_pos >= rel) dp[out_pos++] = static_cast<uint8_t>(w & 0xFFu);
                            w >>= 8u;
                            ++dec_pos;
                        }
                    }
                    ++i;
                }
            }
        }
    }
}

template <bool kDictFsst = false>
__launch_bounds__(256)
__global__ void CompactSurvivingSlotsKernel(uint32_t ht_cap, uint64_t min_group_count,
                                            const uint32_t *__restrict__ d_overflow,
                                            const uint64_t *__restrict__ d_ht_counts,
                                            const uint64_t *__restrict__ d_ht_slice,
                                            const uint64_t *__restrict__ d_ht_min_src,
                                            const uint64_t *__restrict__ d_ht_max_src,
                                            uint32_t *__restrict__ d_surv_slots,
                                            CompactMetaDev *__restrict__ d_meta) {
    if (*d_overflow != 0u) return;
    __shared__ uint32_t s_scan[kBlockThreads];
    __shared__ uint32_t s_base;
    __shared__ uint64_t s_acc[kBlockThreads];

    const uint32_t tid = threadIdx.x;
    const uint64_t total_slots = static_cast<uint64_t>(ht_cap) + 1ULL;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;

    uint64_t loc_key_bytes = 0ULL;
    uint64_t loc_min_bytes = 0ULL;
    uint64_t loc_max_bytes = 0ULL;
    uint32_t loc_has_null = 0u;

    for (uint64_t base = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; base < total_slots;
         base += stride) {
        const uint64_t s = base + tid;
        uint32_t keep = 0u;
        if (s < total_slots) {
            const uint64_t cnt = d_ht_counts[s];
            if (cnt > 0ULL && cnt >= min_group_count) keep = 1u;
        }
        if (!__syncthreads_or(keep != 0u)) continue;

        s_scan[tid] = keep;
        __syncthreads();
        for (uint32_t off = 1u; off < kBlockThreads; off <<= 1u) {
            const uint32_t add = (tid >= off) ? s_scan[tid - off] : 0u;
            __syncthreads();
            s_scan[tid] += add;
            __syncthreads();
        }
        const uint32_t block_cnt = s_scan[kBlockThreads - 1u];
        if (tid == 0u) {
            s_base = static_cast<uint32_t>(
                atomicAdd(&d_meta->num_groups, static_cast<unsigned long long>(block_cnt)));
        }
        __syncthreads();
        if (keep != 0u) {
            const uint32_t out_idx = s_base + (s_scan[tid] - 1u);
            d_surv_slots[out_idx] = static_cast<uint32_t>(s);
            if (s == static_cast<uint64_t>(ht_cap)) {
                loc_has_null = 1u;
            } else {
                const uint64_t kdesc = d_ht_slice[s];
                if (kdesc != kEmptySliceDesc) {
                    loc_key_bytes += static_cast<uint64_t>(
                        kDictFsst ? UnpackDfKeyLen(kdesc) : UnpackSliceLen(kdesc));
                }
                if (d_ht_min_src) {
                    const uint64_t mdesc = d_ht_min_src[s];
                    if (mdesc != kEmptySliceDesc) {
                        loc_min_bytes += static_cast<uint64_t>(
                            kDictFsst ? UnpackDfSrcLen(mdesc) : UnpackSliceLen(mdesc));
                    }
                }
                if (d_ht_max_src) {
                    const uint64_t xdesc = d_ht_max_src[s];
                    if (xdesc != kEmptySliceDesc) {
                        loc_max_bytes += static_cast<uint64_t>(
                            kDictFsst ? UnpackDfSrcLen(xdesc) : UnpackSliceLen(xdesc));
                    }
                }
            }
        }
        __syncthreads();
    }

    BlockAccumBytes(s_acc, loc_key_bytes, &d_meta->total_key_bytes);
    if (d_ht_min_src) {
        __syncthreads();
        BlockAccumBytes(s_acc, loc_min_bytes, &d_meta->total_min_bytes);
    }
    if (d_ht_max_src) {
        __syncthreads();
        BlockAccumBytes(s_acc, loc_max_bytes, &d_meta->total_max_bytes);
    }
    if (loc_has_null != 0u) {
        atomicOr(&d_meta->has_null_group, 1u);
    }
}

template <bool kDictFsst = false>
__launch_bounds__(256)
__global__ void GatherGroupMetaKernel(const uint32_t *__restrict__ d_surv_slots, uint64_t num_groups,
                                      uint32_t ht_cap, const uint64_t *__restrict__ d_ht_counts,
                                      const uint64_t *__restrict__ d_ht_sum_len,
                                      const uint64_t *__restrict__ d_ht_slice,
                                      const uint64_t *__restrict__ d_ht_min_src,
                                      const uint64_t *__restrict__ d_ht_max_src,
                                      uint64_t *__restrict__ d_out_counts,
                                      uint64_t *__restrict__ d_out_sum_len,
                                      uint32_t *__restrict__ d_key_lens,
                                      uint32_t *__restrict__ d_min_lens,
                                      uint32_t *__restrict__ d_max_lens) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t g = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x;
         g < num_groups; g += stride) {
        const uint32_t s = d_surv_slots[g];
        d_out_counts[g] = d_ht_counts[s];
        if (d_out_sum_len) d_out_sum_len[g] = d_ht_sum_len[s];
        if (s < ht_cap) {
            const uint64_t kdesc = d_ht_slice[s];
            d_key_lens[g] =
                (kdesc != kEmptySliceDesc)
                    ? (kDictFsst ? UnpackDfKeyLen(kdesc) : UnpackSliceLen(kdesc))
                    : 0u;
        } else {
            d_key_lens[g] = 0u;
        }
        if (d_min_lens) {
            const uint64_t mdesc = d_ht_min_src[s];
            d_min_lens[g] =
                (mdesc != kEmptySliceDesc)
                    ? (kDictFsst ? UnpackDfSrcLen(mdesc) : UnpackSliceLen(mdesc))
                    : 0u;
        }
        if (d_max_lens) {
            const uint64_t xdesc = d_ht_max_src[s];
            d_max_lens[g] =
                (xdesc != kEmptySliceDesc)
                    ? (kDictFsst ? UnpackDfSrcLen(xdesc) : UnpackSliceLen(xdesc))
                    : 0u;
        }
    }
}

__launch_bounds__(256)
__global__ void PackGroupValidBitsKernel(const uint32_t *__restrict__ d_surv_slots,
                                         uint64_t num_groups, uint32_t ht_cap,
                                         const uint64_t *__restrict__ d_ht_min_src,
                                         const uint64_t *__restrict__ d_ht_max_src,
                                         uint64_t *__restrict__ out_key_valid,
                                         uint64_t *__restrict__ out_min_valid,
                                         uint64_t *__restrict__ out_max_valid) {
    const uint64_t num_words = (num_groups + 63ULL) >> 6u;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t w = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x;
         w < num_words; w += stride) {
        const uint64_t base = w << 6u;
        const uint64_t lim = (num_groups - base < 64ULL) ? (num_groups - base) : 64ULL;
        uint64_t kw = 0ULL, mw = 0ULL, xw = 0ULL;
        for (uint64_t b = 0u; b < lim; ++b) {
            const uint32_t s = d_surv_slots[base + b];
            const uint64_t bit = 1ULL << b;
            if (s < ht_cap) kw |= bit;
            if (out_min_valid && d_ht_min_src[s] != kEmptySliceDesc) mw |= bit;
            if (out_max_valid && d_ht_max_src[s] != kEmptySliceDesc) xw |= bit;
        }
        out_key_valid[w] = kw;
        if (out_min_valid) out_min_valid[w] = mw;
        if (out_max_valid) out_max_valid[w] = xw;
    }
}

__launch_bounds__(256)
__global__ void CopyGroupSlicesKernel(const uint8_t *__restrict__ v_d_bytes,
                                      const uint32_t *__restrict__ d_surv_slots,
                                      uint64_t num_groups, uint32_t ht_cap, uint8_t check_key_slot,
                                      const uint64_t *__restrict__ d_ht_desc,
                                      uint32_t *__restrict__ dst_offsets,
                                      uint32_t total_bytes, uint8_t *__restrict__ dst_chars) {
    if (blockIdx.x == 0u && threadIdx.x == 0u) {
        dst_offsets[num_groups] = total_bytes;
    }
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t g = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x;
         g < num_groups; g += stride) {
        const uint32_t s = d_surv_slots[g];
        if (check_key_slot != 0u && s >= ht_cap) continue;
        const uint64_t desc = d_ht_desc[s];
        if (desc == kEmptySliceDesc) continue;
        const uint32_t len = UnpackSliceLen(desc);
        if (len == 0u) continue;
        const uint8_t *sp = v_d_bytes + UnpackSliceOff(desc);
        uint8_t *dp = dst_chars + dst_offsets[g];
        CopyBytesBulk(dp, sp, len, v_d_bytes);
    }
}

int32_t MaterializeSingleNullGroup(uint64_t null_count, bool want_sum_len, bool want_min,
                                   bool want_max, uint64_t *h_out_num_groups,
                                   TenzzaColumnView *out_key_col, uint64_t **d_out_counts_u64,
                                   uint64_t **d_out_sum_len_u64_or_null,
                                   TenzzaColumnView *out_min_col_or_null,
                                   TenzzaColumnView *out_max_col_or_null, int32_t device_id) {
    ScopedDeviceBuf b_key_off(device_id), b_key_len(device_id), b_key_val(device_id);
    ScopedDeviceBuf b_cnt(device_id), b_sum(device_id);
    ScopedDeviceBuf b_min_off(device_id), b_min_len(device_id), b_min_val(device_id);
    ScopedDeviceBuf b_max_off(device_id), b_max_len(device_id), b_max_val(device_id);

    if (!b_key_off.Alloc(2u * sizeof(uint32_t)) || !b_key_len.Alloc(sizeof(uint32_t)) ||
        !b_key_val.Alloc(sizeof(uint64_t)) || !b_cnt.Alloc(sizeof(uint64_t)) ||
        (want_sum_len && !b_sum.Alloc(sizeof(uint64_t))) ||
        (want_min && (!b_min_off.Alloc(2u * sizeof(uint32_t)) || !b_min_len.Alloc(sizeof(uint32_t)) ||
                      !b_min_val.Alloc(sizeof(uint64_t)))) ||
        (want_max && (!b_max_off.Alloc(2u * sizeof(uint32_t)) || !b_max_len.Alloc(sizeof(uint32_t)) ||
                      !b_max_val.Alloc(sizeof(uint64_t))))) {
        return TENZZA_STRING_ERR_DEVICE_ALLOC;
    }

    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(tenzza::runtime::arena_pool::ExecLane::FAST, kScratchAlign,
                                                   device_id);
    if (!sc || !sc.Ensure(kScratchAlign, kScratchAlign, device_id)) {
        return TENZZA_STRING_ERR_DEVICE_ALLOC;
    }
    hipStream_t stream = sc.stream();
    StreamSyncGuard guard(stream);
    if (!fence.Wait(stream)) return TENZZA_STRING_ERR_KERNEL_LAUNCH;

    guard.dirty = true;
    auto *h_cnt = reinterpret_cast<uint64_t *>(sc.h_meta());
    *h_cnt = null_count;
    if (HipFail(hipMemsetAsync(b_key_off.ptr, 0, 2u * sizeof(uint32_t), stream)) ||
        HipFail(hipMemsetAsync(b_key_len.ptr, 0, sizeof(uint32_t), stream)) ||
        HipFail(hipMemsetAsync(b_key_val.ptr, 0, sizeof(uint64_t), stream)) ||
        HipFail(hipMemcpyAsync(b_cnt.ptr, h_cnt, sizeof(uint64_t), hipMemcpyHostToDevice, stream)) ||
        (want_sum_len && HipFail(hipMemsetAsync(b_sum.ptr, 0, sizeof(uint64_t), stream))) ||
        (want_min && (HipFail(hipMemsetAsync(b_min_off.ptr, 0, 2u * sizeof(uint32_t), stream)) ||
                      HipFail(hipMemsetAsync(b_min_len.ptr, 0, sizeof(uint32_t), stream)) ||
                      HipFail(hipMemsetAsync(b_min_val.ptr, 0, sizeof(uint64_t), stream)))) ||
        (want_max && (HipFail(hipMemsetAsync(b_max_off.ptr, 0, 2u * sizeof(uint32_t), stream)) ||
                      HipFail(hipMemsetAsync(b_max_len.ptr, 0, sizeof(uint32_t), stream)) ||
                      HipFail(hipMemsetAsync(b_max_val.ptr, 0, sizeof(uint64_t), stream)))) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    guard.dirty = false;

    out_key_col->d_data = nullptr;
    out_key_col->d_offs = static_cast<uint32_t *>(b_key_off.Release());
    out_key_col->d_lens = static_cast<uint32_t *>(b_key_len.Release());
    out_key_col->d_valid_bits = static_cast<uint64_t *>(b_key_val.Release());
    out_key_col->row_count = 1ULL;
    out_key_col->byte_count = 0ULL;
    out_key_col->dtype = TENZZA_DTYPE_VARCHAR;
    out_key_col->storage_kind = TENZZA_STORAGE_FLAT;
    out_key_col->has_nulls = 1u;
    *d_out_counts_u64 = static_cast<uint64_t *>(b_cnt.Release());
    if (want_sum_len) *d_out_sum_len_u64_or_null = static_cast<uint64_t *>(b_sum.Release());
    if (want_min) {
        out_min_col_or_null->d_data = nullptr;
        out_min_col_or_null->d_offs = static_cast<uint32_t *>(b_min_off.Release());
        out_min_col_or_null->d_lens = static_cast<uint32_t *>(b_min_len.Release());
        out_min_col_or_null->d_valid_bits = static_cast<uint64_t *>(b_min_val.Release());
        out_min_col_or_null->row_count = 1ULL;
        out_min_col_or_null->byte_count = 0ULL;
        out_min_col_or_null->dtype = TENZZA_DTYPE_VARCHAR;
        out_min_col_or_null->storage_kind = TENZZA_STORAGE_FLAT;
        out_min_col_or_null->has_nulls = 1u;
    }
    if (want_max) {
        out_max_col_or_null->d_data = nullptr;
        out_max_col_or_null->d_offs = static_cast<uint32_t *>(b_max_off.Release());
        out_max_col_or_null->d_lens = static_cast<uint32_t *>(b_max_len.Release());
        out_max_col_or_null->d_valid_bits = static_cast<uint64_t *>(b_max_val.Release());
        out_max_col_or_null->row_count = 1ULL;
        out_max_col_or_null->byte_count = 0ULL;
        out_max_col_or_null->dtype = TENZZA_DTYPE_VARCHAR;
        out_max_col_or_null->storage_kind = TENZZA_STORAGE_FLAT;
        out_max_col_or_null->has_nulls = 1u;
    }
    *h_out_num_groups = 1ULL;
    return TENZZA_STRING_OK;
}

int32_t EvalLocalDictSliceGroupAgg(const GpuVarcharNativeCompCol &col,
                                   const LocalDictEligibility &elig,
                                   const TenzzaLocalDictSliceAggSpec *spec,
                                   const SliceParamsDev &sp_desc, bool has_pred,
                                   HostPreparedPattern &hp, uint64_t *h_out_num_groups,
                                   TenzzaColumnView *out_key_col, uint64_t **d_out_counts_u64,
                                   uint64_t **d_out_sum_len_u64_or_null,
                                   TenzzaColumnView *out_min_col_or_null,
                                   TenzzaColumnView *out_max_col_or_null, int32_t device_id) {
    if (col.bytes_len > kSliceOffMask) return TENZZA_STRING_ERR_UNSUPPORTED_OP;
    if (elig.has_any_dict_fsst &&
        (!elig.weights_dense || col.total_local_entries > static_cast<uint64_t>(kDfMaxEid))) {
        return TENZZA_STRING_ERR_UNSUPPORTED_OP;
    }
    if (col.total_rows == 0ULL) return TENZZA_STRING_OK;

    const bool want_sum_utf8 = ((spec->agg_flags & TENZZA_LD_AGG_FLAG_SUM_LEN_UTF8) != 0u) &&
                               (d_out_sum_len_u64_or_null != nullptr);
    const bool want_sum_bytes = ((spec->agg_flags & TENZZA_LD_AGG_FLAG_SUM_LEN_BYTES) != 0u) &&
                                (d_out_sum_len_u64_or_null != nullptr);
    const int sum_len_mode = want_sum_utf8 ? 1 : (want_sum_bytes ? 2 : 0);
    const bool want_sum_len = (sum_len_mode != 0);
    const bool want_min =
        ((spec->agg_flags & TENZZA_LD_AGG_FLAG_MIN_SRC) != 0u) && (out_min_col_or_null != nullptr);
    const bool want_max =
        ((spec->agg_flags & TENZZA_LD_AGG_FLAG_MAX_SRC) != 0u) && (out_max_col_or_null != nullptr);
    const bool filter_neq_empty = ((spec->agg_flags & TENZZA_LD_AGG_FLAG_FILTER_NEQ_EMPTY) != 0u);

    if (!elig.has_any_local_dict || col.total_local_entries == 0ULL) {
        if (!filter_neq_empty && !has_pred && elig.extra_all_null_rows > 0ULL &&
            elig.extra_all_null_rows >= spec->min_group_count) {
            return MaterializeSingleNullGroup(elig.extra_all_null_rows, want_sum_len, want_min,
                                              want_max, h_out_num_groups, out_key_col,
                                              d_out_counts_u64, d_out_sum_len_u64_or_null,
                                              out_min_col_or_null, out_max_col_or_null, device_id);
        }
        return TENZZA_STRING_OK;
    }

    const size_t total_dict = static_cast<size_t>(col.total_local_entries);
    uint64_t active_local_entries = 0ULL;
    std::vector<SegTile> agg_tiles;
    agg_tiles.reserve(static_cast<size_t>(total_dict / kSliceAggEntryTile) + col.num_segs + 16u);
    for (uint32_t s = 0u; s < col.num_segs; ++s) {
        const auto &seg = col.h_segs[s];
        if (seg.encoding != TENZZA_VNATIVE_SEG_LOCAL_DICT &&
            seg.encoding != TENZZA_VNATIVE_SEG_DICT_FSST) {
            continue;
        }
        if (seg.valid_kind != TENZZA_VALID_ALL_NULL) {
            active_local_entries += static_cast<uint64_t>(seg.num_entries);
        }
        for (uint32_t o = 0u; o < seg.num_entries; o += kSliceAggEntryTile) {
            agg_tiles.push_back({s, o, std::min(kSliceAggEntryTile, seg.num_entries - o), 0u});
        }
    }
    if (agg_tiles.empty()) {
        if (!filter_neq_empty && !has_pred && elig.extra_all_null_rows > 0ULL &&
            elig.extra_all_null_rows >= spec->min_group_count) {
            return MaterializeSingleNullGroup(elig.extra_all_null_rows, want_sum_len, want_min,
                                              want_max, h_out_num_groups, out_key_col,
                                              d_out_counts_u64, d_out_sum_len_u64_or_null,
                                              out_min_col_or_null, out_max_col_or_null, device_id);
        }
        return TENZZA_STRING_OK;
    }

    LocalDictPredPlan pred_plan;
    if (has_pred) {
        BuildLocalDictPredPlan(col, spec->pred_op_kind, hp, pred_plan);
    }

    const uint64_t doubled = (col.total_local_entries >= 4194304ULL)
                                 ? 8388608ULL
                                 : (col.total_local_entries * 2ULL);
    const uint32_t full_ht_cap = NextPow2U32(std::max<uint64_t>(4096ULL, doubled));
    const bool use_cms = (spec->min_group_count >= kCmsMinGroupCount) &&
                         (active_local_entries >= kCmsMinActiveEntries);
    const uint32_t cms_thresh =
        use_cms ? static_cast<uint32_t>(std::min<uint64_t>(spec->min_group_count,
                                                           static_cast<uint64_t>(kCmsMaxThresh)))
                : 0u;
    const uint32_t cms_buckets =
        use_cms ? ((active_local_entries >= 1048576ULL) ? 8388608u : 2097152u) : 0u;
    const uint32_t cms_mask = use_cms ? (cms_buckets - 1u) : 0u;
    const bool alias_surv_from_pref = want_min || want_max;
    bool use_cms_cache = use_cms && (col.total_local_entries <= kCmsCacheMaxEntries);

    auto calc_aux_need = [&](bool with_cache, size_t &need_out) -> bool {
        need_out = kScratchAlign;
        return AddAligned(need_out, agg_tiles.size(), sizeof(SegTile)) &&
               (!use_cms ||
                AddAligned(need_out, static_cast<size_t>(cms_buckets), sizeof(uint32_t))) &&
               (!with_cache || (AddAligned(need_out, total_dict, sizeof(uint64_t)) &&
                                AddAligned(need_out, total_dict, sizeof(uint32_t)))) &&
               (!has_pred ||
                (AddPatternScratch(need_out, hp) && AddAligned(need_out, total_dict, 1u) &&
                 (pred_plan.dict_swar_t.empty() ||
                  AddAligned(need_out, pred_plan.dict_swar_t.size(), sizeof(SegTile))) &&
                 (pred_plan.dict_et.empty() ||
                  AddAligned(need_out, pred_plan.dict_et.size(), sizeof(SegTile))) &&
                 (pred_plan.dict_fsst_et.empty() ||
                  AddAligned(need_out, pred_plan.dict_fsst_et.size(), sizeof(SegTile)))));
    };

    uint32_t ht_cap = use_cms ? std::min<uint32_t>(full_ht_cap, kCmsCompactHtCap) : full_ht_cap;
    auto calc_ht_need = [&](uint32_t cap, size_t &need_out) -> bool {
        const size_t slots_p1 = static_cast<size_t>(cap) + 1u;
        need_out = kScratchAlign * 2u;
        return AddAligned(need_out, static_cast<size_t>(cap), sizeof(uint64_t)) &&
               AddAligned(need_out, slots_p1, sizeof(uint64_t)) &&
               (!want_sum_len || AddAligned(need_out, slots_p1, sizeof(uint64_t))) &&
               (!want_min || (AddAligned(need_out, slots_p1, sizeof(uint64_t)) &&
                              AddAligned(need_out, slots_p1, sizeof(uint64_t)))) &&
               (!want_max || (AddAligned(need_out, slots_p1, sizeof(uint64_t)) &&
                              AddAligned(need_out, slots_p1, sizeof(uint64_t)))) &&
               (alias_surv_from_pref || AddAligned(need_out, slots_p1, sizeof(uint32_t)));
    };
    size_t ht_need = 0u;
    if (!calc_ht_need(ht_cap, ht_need)) return TENZZA_STRING_ERR_DEVICE_ALLOC;

    // Allocate auxiliary (tiles, optional CMS + per-entry cache, optional pred) and initial HT
    // scratch from DevicePool BEFORE acquiring ExecContextSlot / StreamSyncGuard so LIFO destruction
    // syncs stream first and Pass 1 -> Pass 2 enqueue back-to-back with zero host allocator stalls.
    size_t aux_need = 0u;
    ScopedDeviceBuf aux_scratch(device_id);
    if (use_cms_cache) {
        if (!calc_aux_need(true, aux_need) || !aux_scratch.Alloc(static_cast<uint64_t>(aux_need))) {
            use_cms_cache = false;
        }
    }
    if (!use_cms_cache) {
        if (!calc_aux_need(false, aux_need) || !aux_scratch.Alloc(static_cast<uint64_t>(aux_need))) {
            return TENZZA_STRING_ERR_DEVICE_ALLOC;
        }
    }
    ScopedDeviceBuf ht_scratch(device_id);
    if (!ht_scratch.Alloc(static_cast<uint64_t>(ht_need))) {
        return TENZZA_STRING_ERR_DEVICE_ALLOC;
    }

    // Output buffers declared BEFORE StreamSyncGuard so error paths sync before freeing.
    ScopedDeviceBuf b_key_off(device_id), b_key_len(device_id), b_key_data(device_id),
        b_key_val(device_id);
    ScopedDeviceBuf b_counts(device_id), b_sum_len(device_id);
    ScopedDeviceBuf b_min_off(device_id), b_min_len(device_id), b_min_data(device_id),
        b_min_val(device_id);
    ScopedDeviceBuf b_max_off(device_id), b_max_len(device_id), b_max_data(device_id),
        b_max_val(device_id);
    ScopedDeviceBuf b_scan_tmp(device_id);

    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(tenzza::runtime::arena_pool::ExecLane::FAST, kScratchAlign,
                                                   device_id);
    if (!sc || !sc.Ensure(kScratchAlign, kScratchAlign, device_id)) {
        return TENZZA_STRING_ERR_DEVICE_ALLOC;
    }
    hipStream_t stream = sc.stream();
    StreamSyncGuard guard(stream);
    if (!fence.Wait(stream)) return TENZZA_STRING_ERR_KERNEL_LAUNCH;

    BumpAlloc aux_ba(static_cast<uint8_t *>(aux_scratch.ptr), aux_need);
    SegTile *d_agg_tiles = aux_ba.Alloc<SegTile>(agg_tiles.size());
    uint32_t *d_cms =
        use_cms ? aux_ba.Alloc<uint32_t>(static_cast<size_t>(cms_buckets)) : nullptr;
    uint64_t *d_entry_h64 = use_cms_cache ? aux_ba.Alloc<uint64_t>(total_dict) : nullptr;
    uint32_t *d_entry_span = use_cms_cache ? aux_ba.Alloc<uint32_t>(total_dict) : nullptr;
    uint8_t *d_epred = has_pred ? aux_ba.Alloc<uint8_t>(total_dict) : nullptr;
    if (!d_agg_tiles || (use_cms && !d_cms) ||
        (use_cms_cache && (!d_entry_h64 || !d_entry_span)) || (has_pred && !d_epred)) {
        return TENZZA_STRING_ERR_DEVICE_ALLOC;
    }

    guard.dirty = true;
    if (HipFail(hipMemcpyAsync(d_agg_tiles, agg_tiles.data(), agg_tiles.size() * sizeof(SegTile),
                               hipMemcpyHostToDevice, stream))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }

    const NativeS1View nv = MakeNativeS1View(col);
    if (has_pred) {
        const int32_t prc = LaunchLocalDictPredEval(
            col, nv, spec->pred_op_kind, hp, pred_plan, elig.has_all_null_local_dict, aux_ba,
            stream, d_epred);
        if (prc != TENZZA_STRING_OK) return prc;
    }

    const uint32_t agg_grid = std::min<uint32_t>(TileGrid(agg_tiles.size()), 2048u);
    const uint32_t cms_grid = std::min<uint32_t>(TileGrid(agg_tiles.size()), 2048u);
    const bool use_dict_fsst_path = elig.has_any_dict_fsst;
    if (use_cms) {
        if (use_dict_fsst_path) {
            if (HipFail(hipMemsetAsync(d_cms, 0, static_cast<size_t>(cms_buckets) * sizeof(uint32_t),
                                       stream))) {
                return TENZZA_STRING_ERR_KERNEL_LAUNCH;
            }
            DictFsstCmsPass1Kernel<<<cms_grid, kBlockThreads, 0, stream>>>(
                nv, d_agg_tiles, static_cast<uint32_t>(agg_tiles.size()), spec->xform_op_kind,
                sp_desc, filter_neq_empty ? 1u : 0u, d_epred, cms_mask, cms_thresh, d_cms,
                d_entry_h64, d_entry_span);
            if (HipFail(hipGetLastError())) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        } else {
            const int32_t cms_rc = LaunchLocalDictSliceCmsPass1Async(
                use_cms_cache, cms_grid, nv, d_agg_tiles, static_cast<uint32_t>(agg_tiles.size()),
                spec->xform_op_kind, sp_desc, filter_neq_empty ? 1u : 0u, d_epred, cms_buckets,
                cms_mask, cms_thresh, d_cms, d_entry_h64, d_entry_span, stream);
            if (cms_rc != TENZZA_STRING_OK) return cms_rc;
        }
    }

    struct HostCompactOut {
        uint32_t overflow;
        uint32_t _pad;
        CompactMetaDev meta;
    };
    auto *h_out = reinterpret_cast<HostCompactOut *>(sc.h_meta());

    uint64_t *d_ht_slice = nullptr;
    uint64_t *d_ht_counts = nullptr;
    uint64_t *d_ht_sum_len = nullptr;
    uint64_t *d_ht_min_src = nullptr;
    uint64_t *d_ht_max_src = nullptr;
    uint32_t *d_surv_slots = nullptr;

    for (;;) {
        const size_t ht_slots_plus1 = static_cast<size_t>(ht_cap) + 1u;
        BumpAlloc ba(static_cast<uint8_t *>(ht_scratch.ptr), ht_need);
        uint32_t *d_overflow = ba.Alloc<uint32_t>(1u);
        auto *d_meta = ba.Alloc<CompactMetaDev>(1u);
        d_ht_slice = ba.Alloc<uint64_t>(static_cast<size_t>(ht_cap));
        d_ht_counts = ba.Alloc<uint64_t>(ht_slots_plus1);
        d_ht_sum_len = want_sum_len ? ba.Alloc<uint64_t>(ht_slots_plus1) : nullptr;
        d_ht_min_src = want_min ? ba.Alloc<uint64_t>(ht_slots_plus1) : nullptr;
        uint64_t *d_ht_min_pref = want_min ? ba.Alloc<uint64_t>(ht_slots_plus1) : nullptr;
        d_ht_max_src = want_max ? ba.Alloc<uint64_t>(ht_slots_plus1) : nullptr;
        uint64_t *d_ht_max_pref = want_max ? ba.Alloc<uint64_t>(ht_slots_plus1) : nullptr;
        d_surv_slots =
            alias_surv_from_pref
                ? reinterpret_cast<uint32_t *>(d_ht_min_pref ? d_ht_min_pref : d_ht_max_pref)
                : ba.Alloc<uint32_t>(ht_slots_plus1);
        if (!d_overflow || !d_meta || !d_ht_slice || !d_ht_counts || !d_surv_slots ||
            (want_sum_len && !d_ht_sum_len) || (want_min && (!d_ht_min_src || !d_ht_min_pref)) ||
            (want_max && (!d_ht_max_src || !d_ht_max_pref))) {
            return TENZZA_STRING_ERR_DEVICE_ALLOC;
        }

        guard.dirty = true;
        const size_t ht_bytes = static_cast<size_t>(ht_cap) * sizeof(uint64_t);
        const size_t ht_p1_bytes = ht_slots_plus1 * sizeof(uint64_t);
        if (HipFail(hipMemsetAsync(d_overflow, 0, sizeof(uint32_t), stream)) ||
            HipFail(hipMemsetAsync(d_meta, 0, sizeof(CompactMetaDev), stream)) ||
            HipFail(hipMemsetAsync(d_ht_slice, 0xFF, ht_bytes, stream)) ||
            HipFail(hipMemsetAsync(d_ht_counts, 0, ht_p1_bytes, stream)) ||
            (want_sum_len && HipFail(hipMemsetAsync(d_ht_sum_len, 0, ht_p1_bytes, stream))) ||
            (want_min && (HipFail(hipMemsetAsync(d_ht_min_src, 0xFF, ht_p1_bytes, stream)) ||
                          HipFail(hipMemsetAsync(d_ht_min_pref, 0xFF, ht_p1_bytes, stream)))) ||
            (want_max && (HipFail(hipMemsetAsync(d_ht_max_src, 0xFF, ht_p1_bytes, stream)) ||
                          HipFail(hipMemsetAsync(d_ht_max_pref, 0, ht_p1_bytes, stream))))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }

        if (use_dict_fsst_path) {
            auto launch_df_agg = [&](auto sum_tag, auto min_tag, auto max_tag) {
                constexpr int kSumMode = decltype(sum_tag)::value;
                constexpr bool kMin = decltype(min_tag)::value;
                constexpr bool kMax = decltype(max_tag)::value;
                DictFsstSliceAggKernel<kSumMode, kMin, kMax>
                    <<<agg_grid, kBlockThreads, 0, stream>>>(
                        nv, d_agg_tiles, static_cast<uint32_t>(agg_tiles.size()),
                        spec->xform_op_kind, sp_desc, filter_neq_empty ? 1u : 0u, d_epred,
                        elig.extra_all_null_rows, ht_cap, d_ht_slice, d_ht_counts, d_ht_sum_len,
                        d_ht_min_src, d_ht_min_pref, d_ht_max_src, d_ht_max_pref, d_overflow, d_cms,
                        cms_mask, cms_thresh, use_cms_cache ? d_entry_h64 : nullptr,
                        use_cms_cache ? d_entry_span : nullptr);
            };
            auto dispatch_df_mm = [&](auto sum_tag) {
                if (want_min) {
                    if (want_max) launch_df_agg(sum_tag, std::true_type{}, std::true_type{});
                    else launch_df_agg(sum_tag, std::true_type{}, std::false_type{});
                } else {
                    if (want_max) launch_df_agg(sum_tag, std::false_type{}, std::true_type{});
                    else launch_df_agg(sum_tag, std::false_type{}, std::false_type{});
                }
            };
            if (sum_len_mode == 1) dispatch_df_mm(std::integral_constant<int, 1>{});
            else if (sum_len_mode == 2) dispatch_df_mm(std::integral_constant<int, 2>{});
            else dispatch_df_mm(std::integral_constant<int, 0>{});
        } else if (use_cms_cache) {
            LaunchLocalDictSliceAggFromCmsCacheAsync(
                sum_len_mode, want_min, want_max, cms_grid, nv, d_agg_tiles,
                static_cast<uint32_t>(agg_tiles.size()), spec->xform_op_kind, sp_desc,
                filter_neq_empty ? 1u : 0u, d_epred, elig.extra_all_null_rows, ht_cap, d_ht_slice,
                d_ht_counts, d_ht_sum_len, d_ht_min_src, d_ht_min_pref, d_ht_max_src,
                d_ht_max_pref, d_overflow, d_cms, cms_mask, cms_thresh, d_entry_h64, d_entry_span,
                stream);
        } else {
            auto launch_agg = [&](auto sum_tag, auto min_tag, auto max_tag) {
                constexpr int kSumMode = decltype(sum_tag)::value;
                constexpr bool kMin = decltype(min_tag)::value;
                constexpr bool kMax = decltype(max_tag)::value;
                LocalDictSliceAggKernel<kSumMode, kMin, kMax>
                    <<<agg_grid, kBlockThreads, 0, stream>>>(
                        nv, d_agg_tiles, static_cast<uint32_t>(agg_tiles.size()),
                        spec->xform_op_kind, sp_desc, filter_neq_empty ? 1u : 0u, d_epred,
                        elig.extra_all_null_rows, ht_cap, d_ht_slice, d_ht_counts, d_ht_sum_len,
                        d_ht_min_src, d_ht_min_pref, d_ht_max_src, d_ht_max_pref, d_overflow, d_cms,
                        cms_mask, cms_thresh);
            };
            auto dispatch_mm = [&](auto sum_tag) {
                if (want_min) {
                    if (want_max) launch_agg(sum_tag, std::true_type{}, std::true_type{});
                    else launch_agg(sum_tag, std::true_type{}, std::false_type{});
                } else {
                    if (want_max) launch_agg(sum_tag, std::false_type{}, std::true_type{});
                    else launch_agg(sum_tag, std::false_type{}, std::false_type{});
                }
            };
            if (sum_len_mode == 1) dispatch_mm(std::integral_constant<int, 1>{});
            else if (sum_len_mode == 2) dispatch_mm(std::integral_constant<int, 2>{});
            else dispatch_mm(std::integral_constant<int, 0>{});
        }

        const uint32_t cmp_grid =
            std::max<uint32_t>(1u, std::min<uint32_t>(512u, GridBlocksFor(ht_slots_plus1)));
        if (use_dict_fsst_path) {
            CompactSurvivingSlotsKernel<true><<<cmp_grid, kBlockThreads, 0, stream>>>(
                ht_cap, spec->min_group_count, d_overflow, d_ht_counts, d_ht_slice, d_ht_min_src,
                d_ht_max_src, d_surv_slots, d_meta);
        } else {
            CompactSurvivingSlotsKernel<false><<<cmp_grid, kBlockThreads, 0, stream>>>(
                ht_cap, spec->min_group_count, d_overflow, d_ht_counts, d_ht_slice, d_ht_min_src,
                d_ht_max_src, d_surv_slots, d_meta);
        }

        *h_out = HostCompactOut{};
        if (HipFail(hipGetLastError()) ||
            HipFail(hipMemcpyAsync(&h_out->overflow, d_overflow, sizeof(uint32_t),
                                   hipMemcpyDeviceToHost, stream)) ||
            HipFail(hipMemcpyAsync(&h_out->meta, d_meta, sizeof(CompactMetaDev),
                                   hipMemcpyDeviceToHost, stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        guard.dirty = false;

        if ((h_out->overflow & 2u) != 0u) return TENZZA_STRING_ERR_UNSUPPORTED_OP;
        if ((h_out->overflow & 1u) != 0u) {
            if (ht_cap < full_ht_cap) {
                ht_cap = (ht_cap <= (full_ht_cap >> 2u)) ? (ht_cap << 2u) : full_ht_cap;
                if (!calc_ht_need(ht_cap, ht_need) ||
                    !ht_scratch.Alloc(static_cast<uint64_t>(ht_need))) {
                    return TENZZA_STRING_ERR_DEVICE_ALLOC;
                }
                continue;
            }
            return TENZZA_STRING_ERR_BUFFER_TOO_SMALL;
        }
        break;
    }
    aux_scratch.Reset();

    const uint64_t G = static_cast<uint64_t>(h_out->meta.num_groups);
    if (G == 0ULL) return TENZZA_STRING_OK;

    const uint64_t total_key_bytes = static_cast<uint64_t>(h_out->meta.total_key_bytes);
    const uint64_t total_min_bytes =
        want_min ? static_cast<uint64_t>(h_out->meta.total_min_bytes) : 0ULL;
    const uint64_t total_max_bytes =
        want_max ? static_cast<uint64_t>(h_out->meta.total_max_bytes) : 0ULL;
    if (total_key_bytes > kMaxU32 || total_min_bytes > kMaxU32 || total_max_bytes > kMaxU32) {
        return TENZZA_STRING_ERR_BUFFER_TOO_SMALL;
    }
    const bool has_null_group = (h_out->meta.has_null_group != 0u);
    const uint64_t valid_bytes = has_null_group ? (((G + 63ULL) >> 6u) * sizeof(uint64_t)) : 0ULL;

    const bool need_scan = (total_key_bytes > 0ULL || total_min_bytes > 0ULL || total_max_bytes > 0ULL);
    size_t scan_temp = 0u;
    if (need_scan) {
        if (HipFail(tenzza::runtime::prim::ExclusiveSum(nullptr, scan_temp,
                                                static_cast<const uint32_t *>(nullptr),
                                                static_cast<uint32_t *>(nullptr),
                                                static_cast<size_t>(G), nullptr))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
    }
    const size_t scan_alloc = need_scan ? AlignUp(scan_temp == 0u ? kScratchAlign : scan_temp) : 0u;

    if (!b_key_off.Alloc((G + 1ULL) * sizeof(uint32_t)) ||
        !b_key_len.Alloc(G * sizeof(uint32_t)) ||
        (total_key_bytes > 0ULL && !b_key_data.Alloc(total_key_bytes)) ||
        (has_null_group && !b_key_val.Alloc(valid_bytes)) ||
        !b_counts.Alloc(G * sizeof(uint64_t)) ||
        (want_sum_len && !b_sum_len.Alloc(G * sizeof(uint64_t))) ||
        (want_min && (!b_min_off.Alloc((G + 1ULL) * sizeof(uint32_t)) ||
                      !b_min_len.Alloc(G * sizeof(uint32_t)) ||
                      (total_min_bytes > 0ULL && !b_min_data.Alloc(total_min_bytes)) ||
                      (has_null_group && !b_min_val.Alloc(valid_bytes)))) ||
        (want_max && (!b_max_off.Alloc((G + 1ULL) * sizeof(uint32_t)) ||
                      !b_max_len.Alloc(G * sizeof(uint32_t)) ||
                      (total_max_bytes > 0ULL && !b_max_data.Alloc(total_max_bytes)) ||
                      (has_null_group && !b_max_val.Alloc(valid_bytes)))) ||
        (scan_alloc > 0u && !b_scan_tmp.Alloc(static_cast<uint64_t>(scan_alloc)))) {
        return TENZZA_STRING_ERR_DEVICE_ALLOC;
    }

    guard.dirty = true;
    const uint32_t g_grid = GridBlocksFor(G);
    if (use_dict_fsst_path) {
        GatherGroupMetaKernel<true><<<g_grid, kBlockThreads, 0, stream>>>(
            d_surv_slots, G, ht_cap, d_ht_counts, d_ht_sum_len, d_ht_slice, d_ht_min_src,
            d_ht_max_src, static_cast<uint64_t *>(b_counts.ptr),
            static_cast<uint64_t *>(b_sum_len.ptr), static_cast<uint32_t *>(b_key_len.ptr),
            static_cast<uint32_t *>(b_min_len.ptr), static_cast<uint32_t *>(b_max_len.ptr));
    } else {
        GatherGroupMetaKernel<false><<<g_grid, kBlockThreads, 0, stream>>>(
            d_surv_slots, G, ht_cap, d_ht_counts, d_ht_sum_len, d_ht_slice, d_ht_min_src,
            d_ht_max_src, static_cast<uint64_t *>(b_counts.ptr),
            static_cast<uint64_t *>(b_sum_len.ptr), static_cast<uint32_t *>(b_key_len.ptr),
            static_cast<uint32_t *>(b_min_len.ptr), static_cast<uint32_t *>(b_max_len.ptr));
    }

    if (has_null_group) {
        PackGroupValidBitsKernel<<<GridBlocksFor((G + 63ULL) >> 6u), kBlockThreads, 0, stream>>>(
            d_surv_slots, G, ht_cap, d_ht_min_src, d_ht_max_src,
            static_cast<uint64_t *>(b_key_val.ptr), static_cast<uint64_t *>(b_min_val.ptr),
            static_cast<uint64_t *>(b_max_val.ptr));
    }

    auto materialize_varchar = [&](const uint64_t *d_ht_desc, uint8_t check_key_slot,
                                   uint64_t total_b, uint32_t *d_lens, uint32_t *d_offs,
                                   uint8_t *d_chars) -> int32_t {
        if (total_b == 0ULL) {
            if (HipFail(hipMemsetAsync(d_offs, 0, static_cast<size_t>(G + 1ULL) * sizeof(uint32_t),
                                       stream))) {
                return TENZZA_STRING_ERR_KERNEL_LAUNCH;
            }
            return TENZZA_STRING_OK;
        }
        size_t exec_temp = scan_alloc;
        if (HipFail(tenzza::runtime::prim::ExclusiveSum(b_scan_tmp.ptr, exec_temp, d_lens, d_offs,
                                                static_cast<size_t>(G), stream))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        if (use_dict_fsst_path) {
            DictFsstCopyGroupSlicesKernel<<<g_grid, kBlockThreads, 0, stream>>>(
                nv, d_surv_slots, G, ht_cap, check_key_slot, d_ht_desc, d_offs,
                static_cast<uint32_t>(total_b), d_chars);
        } else {
            CopyGroupSlicesKernel<<<g_grid, kBlockThreads, 0, stream>>>(
                nv.d_bytes, d_surv_slots, G, ht_cap, check_key_slot, d_ht_desc, d_offs,
                static_cast<uint32_t>(total_b), d_chars);
        }
        return HipFail(hipGetLastError()) ? TENZZA_STRING_ERR_KERNEL_LAUNCH : TENZZA_STRING_OK;
    };

    int32_t mrc = materialize_varchar(d_ht_slice, 1u, total_key_bytes,
                                      static_cast<uint32_t *>(b_key_len.ptr),
                                      static_cast<uint32_t *>(b_key_off.ptr),
                                      static_cast<uint8_t *>(b_key_data.ptr));
    if (mrc == TENZZA_STRING_OK && want_min) {
        mrc = materialize_varchar(d_ht_min_src, 0u, total_min_bytes,
                                  static_cast<uint32_t *>(b_min_len.ptr),
                                  static_cast<uint32_t *>(b_min_off.ptr),
                                  static_cast<uint8_t *>(b_min_data.ptr));
    }
    if (mrc == TENZZA_STRING_OK && want_max) {
        mrc = materialize_varchar(d_ht_max_src, 0u, total_max_bytes,
                                  static_cast<uint32_t *>(b_max_len.ptr),
                                  static_cast<uint32_t *>(b_max_off.ptr),
                                  static_cast<uint8_t *>(b_max_data.ptr));
    }
    if (mrc != TENZZA_STRING_OK) return mrc;

    if (HipFail(hipGetLastError()) || HipFail(hipStreamSynchronize(stream))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    guard.dirty = false;

    out_key_col->d_data = b_key_data.Release();
    out_key_col->d_offs = static_cast<uint32_t *>(b_key_off.Release());
    out_key_col->d_lens = static_cast<uint32_t *>(b_key_len.Release());
    out_key_col->d_valid_bits = static_cast<uint64_t *>(b_key_val.Release());
    out_key_col->row_count = G;
    out_key_col->byte_count = total_key_bytes;
    out_key_col->dtype = TENZZA_DTYPE_VARCHAR;
    out_key_col->storage_kind = TENZZA_STORAGE_FLAT;
    out_key_col->has_nulls = has_null_group ? 1u : 0u;

    *d_out_counts_u64 = static_cast<uint64_t *>(b_counts.Release());
    if (want_sum_len) {
        *d_out_sum_len_u64_or_null = static_cast<uint64_t *>(b_sum_len.Release());
    }
    if (want_min) {
        out_min_col_or_null->d_data = b_min_data.Release();
        out_min_col_or_null->d_offs = static_cast<uint32_t *>(b_min_off.Release());
        out_min_col_or_null->d_lens = static_cast<uint32_t *>(b_min_len.Release());
        out_min_col_or_null->d_valid_bits = static_cast<uint64_t *>(b_min_val.Release());
        out_min_col_or_null->row_count = G;
        out_min_col_or_null->byte_count = total_min_bytes;
        out_min_col_or_null->dtype = TENZZA_DTYPE_VARCHAR;
        out_min_col_or_null->storage_kind = TENZZA_STORAGE_FLAT;
        out_min_col_or_null->has_nulls = has_null_group ? 1u : 0u;
    }
    if (want_max) {
        out_max_col_or_null->d_data = b_max_data.Release();
        out_max_col_or_null->d_offs = static_cast<uint32_t *>(b_max_off.Release());
        out_max_col_or_null->d_lens = static_cast<uint32_t *>(b_max_len.Release());
        out_max_col_or_null->d_valid_bits = static_cast<uint64_t *>(b_max_val.Release());
        out_max_col_or_null->row_count = G;
        out_max_col_or_null->byte_count = total_max_bytes;
        out_max_col_or_null->dtype = TENZZA_DTYPE_VARCHAR;
        out_max_col_or_null->storage_kind = TENZZA_STORAGE_FLAT;
        out_max_col_or_null->has_nulls = has_null_group ? 1u : 0u;
    }
    *h_out_num_groups = G;
    return TENZZA_STRING_OK;
}


} // namespace
} // namespace tenzza::string::s1

extern "C" {

int32_t tenzza_string_local_dict_slice_group_agg(
    const TenzzaColumnView *str_col, const TenzzaLocalDictSliceAggSpec *spec,
    uint64_t *h_out_num_groups, TenzzaColumnView *out_key_col, uint64_t **d_out_counts_u64,
    uint64_t **d_out_sum_len_u64_or_null, TenzzaColumnView *out_min_col_or_null,
    TenzzaColumnView *out_max_col_or_null, int32_t device_id) {
    using namespace tenzza::string::s1;
    if (!str_col || !spec || !h_out_num_groups || !out_key_col || !d_out_counts_u64) {
        return TENZZA_STRING_ERR_INVALID_ARG;
    }
    *h_out_num_groups = 0ULL;
    *out_key_col = TenzzaColumnView{};
    out_key_col->dtype = TENZZA_DTYPE_VARCHAR;
    out_key_col->storage_kind = TENZZA_STORAGE_FLAT;
    *d_out_counts_u64 = nullptr;
    if (d_out_sum_len_u64_or_null) *d_out_sum_len_u64_or_null = nullptr;
    if (out_min_col_or_null) {
        *out_min_col_or_null = TenzzaColumnView{};
        out_min_col_or_null->dtype = TENZZA_DTYPE_VARCHAR;
        out_min_col_or_null->storage_kind = TENZZA_STORAGE_FLAT;
    }
    if (out_max_col_or_null) {
        *out_max_col_or_null = TenzzaColumnView{};
        out_max_col_or_null->dtype = TENZZA_DTYPE_VARCHAR;
        out_max_col_or_null->storage_kind = TENZZA_STORAGE_FLAT;
    }

    if (spec->collation_is_non_binary != 0u ||
        (spec->slice_or_null && spec->slice_or_null->collation_is_non_binary != 0u) ||
        (spec->pred_op_kind >= 0 && spec->pred_pattern_or_null &&
         spec->pred_pattern_or_null->collation_is_non_binary != 0u)) {
        return TENZZA_STRING_ERR_NON_BINARY_COLLATION;
    }
    if (str_col->dtype != TENZZA_DTYPE_VARCHAR) return TENZZA_STRING_ERR_INVALID_ARG;
    if (!IsSliceXformOp(spec->xform_op_kind) || IsTrimCharsOp(spec->xform_op_kind)) {
        return TENZZA_STRING_ERR_UNSUPPORTED_OP;
    }

    constexpr uint32_t kAllAggFlags =
        TENZZA_LD_AGG_FLAG_SUM_LEN_UTF8 | TENZZA_LD_AGG_FLAG_SUM_LEN_BYTES |
        TENZZA_LD_AGG_FLAG_MIN_SRC | TENZZA_LD_AGG_FLAG_MAX_SRC | TENZZA_LD_AGG_FLAG_FILTER_NEQ_EMPTY;
    if ((spec->agg_flags & ~kAllAggFlags) != 0u) return TENZZA_STRING_ERR_UNSUPPORTED_OP;
    if ((spec->agg_flags & TENZZA_LD_AGG_FLAG_SUM_LEN_UTF8) != 0u &&
        (spec->agg_flags & TENZZA_LD_AGG_FLAG_SUM_LEN_BYTES) != 0u) {
        return TENZZA_STRING_ERR_INVALID_ARG;
    }

    SliceParamsDev sp_desc{};
    const int32_t s_rc = BuildSliceParams(spec->xform_op_kind, nullptr, spec->slice_or_null,
                                          spec->capture_or_null, sp_desc);
    if (s_rc != TENZZA_STRING_OK) return s_rc;

    const bool has_pred = (spec->pred_op_kind >= 0);
    if (!has_pred && spec->pred_op_kind != -1) return TENZZA_STRING_ERR_INVALID_ARG;
    HostPreparedPattern hp;
    if (has_pred) {
        if (!IsPredOp(spec->pred_op_kind)) return TENZZA_STRING_ERR_UNSUPPORTED_OP;
        const int32_t p_rc = PreparePatternHost(spec->pred_op_kind, spec->pred_pattern_or_null, hp);
        if (p_rc != TENZZA_STRING_OK) return p_rc;
    }

    if (str_col->storage_kind != TENZZA_STORAGE_VARCHAR_NATIVE_REF) {
        return TENZZA_STRING_ERR_UNSUPPORTED_OP;
    }
    const int32_t drc = ValidateDevice(device_id);
    if (drc != TENZZA_STRING_OK) return drc;
    if (device_id != 0) return TENZZA_STRING_ERR_UNSUPPORTED_OP;

    TenzzaColKey key{str_col->store_table_hash,
               (str_col->store_table_rows != 0u) ? str_col->store_table_rows : str_col->row_count,
               str_col->store_col_idx, 0u};
    auto entry = tenzza::storage::internal::Store().Find(key);
    if (!entry || entry->layout != TENZZA_COL_VARCHAR_NATIVE_COMP || !entry->vnative) {
        return TENZZA_STRING_ERR_UNSUPPORTED_OP;
    }
    const GpuVarcharNativeCompCol &col = *entry->vnative;
    if (str_col->row_count != 0u && str_col->row_count != col.total_rows) {
        return TENZZA_STRING_ERR_UNSUPPORTED_OP;
    }
    const LocalDictEligibility elig = CheckAllLocalDictEligibility(col);
    if (!elig.eligible) return TENZZA_STRING_ERR_UNSUPPORTED_OP;

    return EvalLocalDictSliceGroupAgg(col, elig, spec, sp_desc, has_pred, hp, h_out_num_groups,
                                      out_key_col, d_out_counts_u64, d_out_sum_len_u64_or_null,
                                      out_min_col_or_null, out_max_col_or_null, device_id);
}

} // extern "C"
