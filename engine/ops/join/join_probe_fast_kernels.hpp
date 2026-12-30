// SPDX-License-Identifier: Apache-2.0
// Specialized single fixed-width equi-join probe kernels (super-tiled pair output
// and zero-materialization Probe->Agg fast path).
// Included inside `namespace tenzza::join::core { namespace { ... } }` in join_probe_core.hip.
#pragma once

// Low-register persistent super-tiled probe kernel for single fixed-width equi-join pair output
// (INNER/LEFT, no residual/tail): 8x fewer global atomics, opt-in inline-key SMEM/L2 lookup,
// 128-bit uint4 coalesced flat non-null i32/i64 probe loads, and 2-barrier warp-shuffle scan.
template <bool kDirBkt>
__device__ __forceinline__ uint32_t FastPairsLookup(const JoinHashSlot16 *ht,
                                                    uint64_t mask, uint8_t inline_mode,
                                                    uint64_t pk0, uint64_t ph, uint32_t &snext) {
    if constexpr (kDirBkt) {
        const JoinHashSlot16 sl = ht[ph & mask];
        snext = sl.next_dup;
        return (sl.build_row_id != kEmptyRowId && snext == kNoNextDup && sl.hash64 != pk0)
                   ? kEmptyRowId
                   : sl.build_row_id;
    }
    return LookupInlineOpenAddr(ht, mask, inline_mode, pk0, ph, snext);
}

template <bool kSmem, bool kDirBkt>
__global__ void CoreProbeFastPairsKernel(CoreProbeParams pm, JoinFixedKeyView bkey0,
                                         JoinFixedKeyView pkey0) {
    (void)bkey0;
    extern __shared__ uint4 s_dyn_raw[];
    __shared__ JoinBlockScanSmem s_scan;
    __shared__ uint64_t s_pruned[kBlockThreads];
    __shared__ uint32_t s_aborted;
    constexpr uint32_t kSuper = 8u;
    const uint32_t tid = threadIdx.x;
    const uint8_t inl_mode = pm.inline_key_mode;
    JoinHashSlot16 *s_slots = kSmem ? reinterpret_cast<JoinHashSlot16 *>(s_dyn_raw) : nullptr;
    if constexpr (kSmem) {
        const uint32_t load_slots = static_cast<uint32_t>(pm.cap_mask + 1ULL) +
                                    ((!kDirBkt && inl_mode == 2u) ? 1u : 0u);
        for (uint32_t i = tid; i < load_slots; i += kBlockThreads) s_slots[i] = pm.slots[i];
        __syncthreads();
    }

    const JoinHashSlot16 *ht = kSmem ? s_slots : pm.slots;
    const bool is_left = (pm.join_kind == TENZZA_JOIN_LEFT);
    const bool bloom_zm_signed =
        pm.bloom.enabled && pm.bloom.has_zonemap &&
        (pkey0.dtype == TENZZA_DTYPE_I8 || pkey0.dtype == TENZZA_DTYPE_I16 ||
         pkey0.dtype == TENZZA_DTYPE_I32 || pkey0.dtype == TENZZA_DTYPE_I64);
    const bool vec_i32_ok =
        (pkey0.has_nulls == 0u) && (pkey0.kind == 2u || pkey0.kind == 6u) &&
        ((reinterpret_cast<uintptr_t>(pkey0.data) & 15u) == 0u);
    const bool vec_i64_ok =
        (pkey0.has_nulls == 0u) && (pkey0.kind == 3u || pkey0.kind == 7u) &&
        ((reinterpret_cast<uintptr_t>(pkey0.data) & 15u) == 0u);
    const bool vec_signed = (pkey0.kind == 2u);
    const uint64_t raw_rpb = (pm.probe_rows + gridDim.x - 1ULL) / gridDim.x;
    const uint64_t rows_per_blk = (raw_rpb + 3ULL) & ~3ULL;
    const uint64_t r_beg_raw = static_cast<uint64_t>(blockIdx.x) * rows_per_blk;
    const uint64_t r_beg = (r_beg_raw < pm.probe_rows) ? r_beg_raw : pm.probe_rows;
    const uint64_t r_end = (r_beg + rows_per_blk < pm.probe_rows) ? (r_beg + rows_per_blk) : pm.probe_rows;
    uint64_t my_pruned = 0ULL;
    uint32_t cancel_iter = 0u;

    auto probe_one = [&](uint64_t pk0, bool p_null, int32_t &first_b_out) -> uint32_t {
        first_b_out = -1;
        uint32_t mcnt = 0u;
        bool skip = p_null || (pm.build_rows == 0ULL);
        uint64_t ph = 0ULL;
        if (!skip) ph = HashSingleFixedKey(pk0);
        if (!skip && pm.bloom.enabled) {
            const bool fail = (pm.bloom.has_zonemap && pm.bloom.build_row_count == 0ULL) ||
                              (bloom_zm_signed && (static_cast<int64_t>(pk0) < pm.bloom.min_i64 ||
                                                   static_cast<int64_t>(pk0) > pm.bloom.max_i64)) ||
                              (pm.bloom.d_words && pm.bloom.num_blocks > 0ULL &&
                               !BloomBlockTest(pm.bloom.d_words, pm.bloom.num_blocks, ph));
            if (fail) { skip = true; ++my_pruned; }
        }
        if (!skip) {
            uint32_t snext = kNoNextDup;
            const uint32_t head = FastPairsLookup<kDirBkt>(ht, pm.cap_mask, inl_mode, pk0, ph, snext);
            if (head != kEmptyRowId) {
                if constexpr (kDirBkt) {
                    if (snext == kNoNextDup) {
                        first_b_out = static_cast<int32_t>(head);
                        mcnt = 1u;
                    } else {
                        for (uint32_t cur = head; cur != kEmptyRowId;
                             cur = (cur == head) ? snext : pm.dup_next[cur]) {
                            if (pm.dir_hashes[cur] == pk0) {
                                if (mcnt == 0u) first_b_out = static_cast<int32_t>(cur);
                                ++mcnt;
                            }
                        }
                    }
                } else {
                    first_b_out = static_cast<int32_t>(head);
                    for (uint32_t cur = head; cur != kEmptyRowId;
                         cur = (cur == head) ? snext : pm.dup_next[cur]) {
                        ++mcnt;
                    }
                }
            }
        }
        return is_left ? (mcnt ? mcnt : 1u) : mcnt;
    };

    for (uint64_t sb = r_beg; sb < r_end;
         sb += static_cast<uint64_t>(kSuper) * kBlockThreads, ++cancel_iter) {
        if (pm.d_abort_flag != nullptr && cancel_iter > 0u && (cancel_iter & 127u) == 0u) {
            if (tid == 0u) {
                s_aborted = tenzza::runtime::DeviceCancelFlagTripped(pm.d_abort_flag) ? 1u : 0u;
            }
            __syncthreads();
            if (s_aborted != 0u) return;
        }
        const uint64_t st_rows =
            (sb + static_cast<uint64_t>(kSuper) * kBlockThreads <= r_end)
                ? (static_cast<uint64_t>(kSuper) * kBlockThreads)
                : (r_end - sb);
        const bool full_tile = (pm.probe_fmask == nullptr) && (st_rows == static_cast<uint64_t>(kSuper) * kBlockThreads);
        const bool use_vec_i32 = full_tile && vec_i32_ok;
        const bool use_vec_i64 = full_tile && vec_i64_ok;

        int32_t r_b[kSuper];
        uint32_t mask_one = 0u, mask_multi = 0u, my_sum = 0u;

        if (use_vec_i32) {
            const uint32_t *base_u32 = static_cast<const uint32_t *>(pkey0.data) + sb;
            const uint4 v0 = reinterpret_cast<const uint4 *>(base_u32)[tid];
            const uint4 v1 = reinterpret_cast<const uint4 *>(base_u32 + 1024u)[tid];
            const uint32_t raw8[kSuper] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
            #pragma unroll
            for (uint32_t u = 0u; u < kSuper; ++u) {
                const uint64_t pk0 =
                    vec_signed ? static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(raw8[u])))
                               : static_cast<uint64_t>(raw8[u]);
                const uint32_t em = probe_one(pk0, false, r_b[u]);
                if (em == 1u) mask_one |= (1u << u);
                else if (em > 1u) mask_multi |= (1u << u);
                my_sum += em;
            }
        } else if (use_vec_i64) {
            const uint64_t *base_u64 = static_cast<const uint64_t *>(pkey0.data) + sb;
            #pragma unroll
            for (uint32_t c = 0u; c < 4u; ++c) {
                const uint4 vc = reinterpret_cast<const uint4 *>(base_u64 + static_cast<uint64_t>(c) * 512ULL)[tid];
                const uint64_t k_lo = static_cast<uint64_t>(vc.x) | (static_cast<uint64_t>(vc.y) << 32u);
                const uint64_t k_hi = static_cast<uint64_t>(vc.z) | (static_cast<uint64_t>(vc.w) << 32u);
                const uint32_t u0 = c * 2u;
                const uint32_t em0 = probe_one(k_lo, false, r_b[u0]);
                if (em0 == 1u) mask_one |= (1u << u0);
                else if (em0 > 1u) mask_multi |= (1u << u0);
                my_sum += em0;
                const uint32_t u1 = u0 + 1u;
                const uint32_t em1 = probe_one(k_hi, false, r_b[u1]);
                if (em1 == 1u) mask_one |= (1u << u1);
                else if (em1 > 1u) mask_multi |= (1u << u1);
                my_sum += em1;
            }
        } else {
            #pragma unroll
            for (uint32_t u = 0u; u < kSuper; ++u) {
                r_b[u] = -1;
                const uint64_t prow = sb + static_cast<uint64_t>(u) * kBlockThreads + tid;
                if (prow >= r_end || (pm.probe_fmask != nullptr && !RowIsValid(pm.probe_fmask, prow))) continue;
                bool nr = false;
                const uint64_t pk0 = (pm.build_rows == 0ULL) ? 0ULL : ReadCanonicalFixedKey64Fast(pkey0, prow, nr);
                const uint32_t em = probe_one(pk0, nr, r_b[u]);
                if (em == 1u) mask_one |= (1u << u);
                else if (em > 1u) mask_multi |= (1u << u);
                my_sum += em;
            }
        }

        uint32_t bt = 0u, has_multi = 0u;
        uint64_t base_out = 0ULL;
        const uint32_t mo = BlockExclScan256Reserve(
            my_sum, mask_multi != 0u ? 1u : 0u, cancel_iter & 1u, s_scan, pm.write_pos, bt,
            has_multi, base_out);
        if (bt != 0u) {
            auto row_for_u = [&](uint32_t u) -> uint64_t {
                if (use_vec_i32) {
                    return sb + (static_cast<uint64_t>(u >> 2u) * 1024ULL) +
                           (static_cast<uint64_t>(tid) << 2u) + static_cast<uint64_t>(u & 3u);
                }
                if (use_vec_i64) {
                    return sb + (static_cast<uint64_t>(u >> 1u) * 512ULL) +
                           (static_cast<uint64_t>(tid) << 1u) + static_cast<uint64_t>(u & 1u);
                }
                return sb + static_cast<uint64_t>(u) * kBlockThreads + tid;
            };
            if (has_multi == 0u && static_cast<uint64_t>(bt) == st_rows) {
                if (use_vec_i32 && (base_out & 3ULL) == 0ULL &&
                    base_out + st_rows <= pm.max_out_cap &&
                    ((reinterpret_cast<uintptr_t>(pm.p_out) & 15u) == 0u) &&
                    (!pm.b_out || ((reinterpret_cast<uintptr_t>(pm.b_out) & 15u) == 0u))) {
                    const uint64_t off0 = static_cast<uint64_t>(tid) << 2u;
                    const int32_t p0 = static_cast<int32_t>(sb + off0);
                    *reinterpret_cast<int4 *>(pm.p_out + base_out + off0) =
                        make_int4(p0, p0 + 1, p0 + 2, p0 + 3);
                    const int32_t p1 = p0 + 1024;
                    *reinterpret_cast<int4 *>(pm.p_out + base_out + 1024ULL + off0) =
                        make_int4(p1, p1 + 1, p1 + 2, p1 + 3);
                    if (pm.b_out) {
                        *reinterpret_cast<int4 *>(pm.b_out + base_out + off0) =
                            make_int4(r_b[0], r_b[1], r_b[2], r_b[3]);
                        *reinterpret_cast<int4 *>(pm.b_out + base_out + 1024ULL + off0) =
                            make_int4(r_b[4], r_b[5], r_b[6], r_b[7]);
                    }
                } else {
                    #pragma unroll
                    for (uint32_t u = 0u; u < kSuper; ++u) {
                        const uint64_t prow = row_for_u(u);
                        const uint64_t off = prow - sb;
                        if (off < st_rows && base_out + off < pm.max_out_cap) {
                            pm.p_out[base_out + off] = static_cast<int32_t>(prow);
                            if (pm.b_out) pm.b_out[base_out + off] = r_b[u];
                        }
                    }
                }
            } else {
                uint64_t d = base_out + mo;
                for (uint32_t u = 0u; u < kSuper; ++u) {
                    const uint64_t prow = row_for_u(u);
                    if ((mask_one >> u) & 1u) {
                        if (d < pm.max_out_cap) {
                            pm.p_out[d] = static_cast<int32_t>(prow);
                            if (pm.b_out) pm.b_out[d] = r_b[u];
                        }
                        ++d;
                    } else if ((mask_multi >> u) & 1u) {
                        bool nr = false;
                        const uint64_t pk0 = ReadCanonicalFixedKey64Fast(pkey0, prow, nr);
                        const uint64_t ph = HashSingleFixedKey(pk0);
                        uint32_t snext = kNoNextDup;
                        const uint32_t head = FastPairsLookup<kDirBkt>(
                            ht, pm.cap_mask, inl_mode, pk0, ph, snext);
                        for (uint32_t cur = head; cur != kEmptyRowId;
                             cur = (cur == head) ? snext : pm.dup_next[cur]) {
                            if constexpr (kDirBkt) {
                                if (pm.dir_hashes[cur] != pk0) continue;
                            }
                            if (d < pm.max_out_cap) {
                                pm.p_out[d] = static_cast<int32_t>(prow);
                                if (pm.b_out) pm.b_out[d] = static_cast<int32_t>(cur);
                            }
                            ++d;
                        }
                    }
                }
            }
        }
    }
    if (pm.bloom.enabled && pm.bloom_pruned) {
        const uint64_t bp = BlockReduceSum256U64(my_pruned, s_pruned);
        if (tid == 0u && bp > 0ULL) atomicAdd(pm.bloom_pruned, static_cast<U64>(bp));
    }
}


// Low-register specialized probe + zero-mat agg kernel for single fixed-width equi-join keys
// (INNER/SEMI/ANTI/LEFT, ungrouped or single fixed group key, 1..4 fixed/fast-expr aggs).
// Uses dynamic SMEM sized to actual HT capacity + wait-free SMEM key-indexed group table +
// true register accumulators + contiguous per-block tiles (wave32/wave64 safe).
template <bool kSmem, bool kDirBkt, bool kDedup, bool kGrouped, uint32_t kMaxAggs>
__global__ void CoreProbeFastZeroMatKernel(CoreProbeParams pm, JoinFixedKeyView bkey0,
                                           JoinFixedKeyView pkey0, JoinFixedKeyView gkey0,
                                           uint8_t gkey0_tbl, uint8_t gkey0_same_as_probe,
                                           uint32_t zm_smem_slots, uint32_t zm_smem_off) {
    (void)bkey0;
    extern __shared__ uint4 s_dyn_raw[];
    constexpr uint64_t kSmemEmptyKey = 0xFFFFFFFFFFFFFFFFULL;
    const uint32_t tid = threadIdx.x;
    const uint32_t na = pm.agg.num_aggs;
    const uint8_t inl_mode = pm.inline_key_mode;

    JoinHashSlot16 *s_ht = kSmem ? reinterpret_cast<JoinHashSlot16 *>(s_dyn_raw) : nullptr;
    if constexpr (kSmem) {
        const uint32_t load_slots = static_cast<uint32_t>(pm.cap_mask + 1ULL) +
                                    ((!kDirBkt && inl_mode == 2u) ? 1u : 0u);
        for (uint32_t i = tid; i < load_slots; i += kBlockThreads) s_ht[i] = pm.slots[i];
    }

    ZeroMatAggSpecDev agg_spec[kMaxAggs];
    MultiTableColDev agg_col[kMaxAggs];
    ZeroMatAggSlot reg_acc[kMaxAggs];
    #pragma unroll
    for (uint32_t a = 0u; a < kMaxAggs; ++a) {
        if (a < na) {
            agg_spec[a] = pm.agg.aggs[a];
            if (agg_spec[a].agg_op != TENZZA_AGG_OP_COUNT_STAR &&
                agg_spec[a].fast_expr_kind != kZmFastExprConst) {
                agg_col[a] = pm.agg.cols[agg_spec[a].col_idx];
            } else {
                agg_col[a] = MultiTableColDev{};
            }
            reg_acc[a] = {
                (agg_spec[a].agg_op == TENZZA_AGG_OP_MIN) ? 0xFFFFFFFFFFFFFFFFULL : 0ULL, 0LL, 0ULL};
        } else {
            agg_spec[a] = ZeroMatAggSpecDev{};
            agg_col[a] = MultiTableColDev{};
            reg_acc[a] = {0ULL, 0LL, 0ULL};
        }
    }

    uint64_t *s_keys = nullptr;
    int32_t *s_rep0 = nullptr;
    int32_t *s_rep1 = nullptr;
    uint32_t *s_spec_claim = nullptr;
    ZeroMatAggSlot *s_agg = nullptr;
    if constexpr (kGrouped) {
        if (zm_smem_slots > 0u) {
            const uint32_t total = zm_smem_slots + 2u;
            uint8_t *p = reinterpret_cast<uint8_t *>(s_dyn_raw) + zm_smem_off;
            s_keys = reinterpret_cast<uint64_t *>(p);
            p += Align16U32(zm_smem_slots * static_cast<uint32_t>(sizeof(uint64_t)));
            s_rep0 = reinterpret_cast<int32_t *>(p);
            p += Align16U32(total * static_cast<uint32_t>(sizeof(int32_t)));
            s_rep1 = reinterpret_cast<int32_t *>(p);
            p += Align16U32(total * static_cast<uint32_t>(sizeof(int32_t)));
            s_spec_claim = reinterpret_cast<uint32_t *>(p);
            p += 16u;
            s_agg = reinterpret_cast<ZeroMatAggSlot *>(p);
            for (uint32_t i = tid; i < zm_smem_slots; i += kBlockThreads) s_keys[i] = kSmemEmptyKey;
            if (tid < 2u) s_spec_claim[tid] = 0u;
            const uint32_t tot_a = total * na;
            for (uint32_t i = tid; i < tot_a; i += kBlockThreads) {
                const uint32_t a = i % na;
                s_agg[i] = {
                    (pm.agg.aggs[a].agg_op == TENZZA_AGG_OP_MIN) ? 0xFFFFFFFFFFFFFFFFULL : 0ULL,
                    0LL, 0ULL};
            }
        }
    }
    __syncthreads();

    const JoinHashSlot16 *ht = kSmem ? s_ht : pm.slots;
    const uint64_t *eff_fmask = pm.agg.global_fmask;
    const bool bloom_zm_signed =
        pm.bloom.enabled && pm.bloom.has_zonemap &&
        (pkey0.dtype == TENZZA_DTYPE_I8 || pkey0.dtype == TENZZA_DTYPE_I16 ||
         pkey0.dtype == TENZZA_DTYPE_I32 || pkey0.dtype == TENZZA_DTYPE_I64);

    uint8_t has_last = 0u;
    uint8_t last_null = 0u;
    uint8_t last_is_smem = 0u;
    uint32_t last_slot = 0u;
    uint64_t last_key = 0ULL;

    auto flush_reg_group = [&]() {
        if constexpr (kGrouped) {
            if (has_last == 0u) return;
            has_last = 0u;
            ZeroMatAggSlot *dst =
                (last_is_smem != 0u)
                    ? (s_agg + static_cast<size_t>(last_slot) * na)
                    : (pm.agg.states + static_cast<size_t>(last_slot) * na);
            #pragma unroll
            for (uint32_t a = 0u; a < kMaxAggs; ++a) {
                if (a < na) {
                    MergeOneZeroMatSlotToGlobal(agg_spec[a], reg_acc[a], dst[a]);
                    reg_acc[a] = {
                        (agg_spec[a].agg_op == TENZZA_AGG_OP_MIN) ? 0xFFFFFFFFFFFFFFFFULL : 0ULL,
                        0LL, 0ULL};
                }
            }
        }
    };

    auto emit_row = [&](int32_t bo, int32_t po, uint64_t probe_k0, bool probe_is_null) {
        const int32_t rids[2] = {bo, po};
        if constexpr (!kGrouped) {
            #pragma unroll
            for (uint32_t a = 0u; a < kMaxAggs; ++a) {
                if (a < na) AccumZeroMatFastOne(agg_spec[a], agg_col[a], rids, reg_acc[a]);
            }
            return;
        } else {
            bool k0_is_null = false;
            uint64_t k0_raw = 0ULL;
            if (gkey0_same_as_probe != 0u) {
                k0_is_null = probe_is_null;
                k0_raw = probe_k0;
            } else {
                const int32_t r0 = (gkey0_tbl == 0u) ? bo : po;
                if (r0 < 0) k0_is_null = true;
                else k0_raw = ReadCanonicalFixedKey64Fast(gkey0, static_cast<uint64_t>(r0), k0_is_null);
            }
            const uint8_t knull = k0_is_null ? 1u : 0u;
            if (has_last != 0u && last_null == knull && (k0_is_null || last_key == k0_raw)) {
                #pragma unroll
                for (uint32_t a = 0u; a < kMaxAggs; ++a) {
                    if (a < na) AccumZeroMatFastOne(agg_spec[a], agg_col[a], rids, reg_acc[a]);
                }
                return;
            }
            flush_reg_group();

            uint32_t smem_slot = 0xFFFFFFFFu;
            if (zm_smem_slots > 0u) {
                if (k0_is_null) {
                    smem_slot = zm_smem_slots + 1u;
                    if (AtomicLoadRelWgU32(&s_spec_claim[1]) == 0u &&
                        atomicCAS(&s_spec_claim[1], 0u, 1u) == 0u) {
                        s_rep0[smem_slot] = bo;
                        s_rep1[smem_slot] = po;
                    }
                } else if (k0_raw == kSmemEmptyKey) {
                    smem_slot = zm_smem_slots;
                    if (AtomicLoadRelWgU32(&s_spec_claim[0]) == 0u &&
                        atomicCAS(&s_spec_claim[0], 0u, 1u) == 0u) {
                        s_rep0[smem_slot] = bo;
                        s_rep1[smem_slot] = po;
                    }
                } else {
                    const uint32_t smask = zm_smem_slots - 1u;
                    uint32_t pos = static_cast<uint32_t>(SplitMix64(k0_raw)) & smask;
                    #pragma unroll
                    for (uint32_t step = 0u; step < 4u; ++step) {
                        const uint64_t cur = AtomicLoadRelWgU64(&s_keys[pos]);
                        if (cur == k0_raw) {
                            smem_slot = pos;
                            break;
                        }
                        if (cur == kSmemEmptyKey) {
                            const U64 prev = atomicCAS(reinterpret_cast<U64 *>(&s_keys[pos]),
                                                       static_cast<U64>(kSmemEmptyKey),
                                                       static_cast<U64>(k0_raw));
                            if (prev == static_cast<U64>(kSmemEmptyKey)) {
                                s_rep0[pos] = bo;
                                s_rep1[pos] = po;
                                smem_slot = pos;
                                break;
                            }
                            if (prev == static_cast<U64>(k0_raw)) {
                                smem_slot = pos;
                                break;
                            }
                        }
                        pos = (pos + 1u) & smask;
                    }
                }
            }

            if (smem_slot != 0xFFFFFFFFu) {
                last_is_smem = 1u;
                last_slot = smem_slot;
            } else {
                uint32_t gid = 0u;
                if (!LookupOrInsertZeroMatInlineKey0(pm.agg, k0_raw, k0_is_null, rids, gid)) {
                    return;
                }
                last_is_smem = 0u;
                last_slot = gid;
            }
            has_last = 1u;
            last_null = knull;
            last_key = k0_raw;
            #pragma unroll
            for (uint32_t a = 0u; a < kMaxAggs; ++a) {
                if (a < na) AccumZeroMatFastOne(agg_spec[a], agg_col[a], rids, reg_acc[a]);
            }
        }
    };

    const uint64_t total_tiles = (pm.probe_rows + kBlockThreads - 1ULL) / kBlockThreads;
    const uint64_t tiles_per_blk = (total_tiles + gridDim.x - 1ULL) / gridDim.x;
    const uint64_t t_beg = static_cast<uint64_t>(blockIdx.x) * tiles_per_blk;
    const uint64_t t_end =
        (t_beg + tiles_per_blk < total_tiles) ? (t_beg + tiles_per_blk) : total_tiles;

    uint64_t my_out_cnt = 0ULL;
    uint64_t my_pruned_cnt = 0ULL;

    for (uint64_t ti = t_beg; ti < t_end; ++ti) {
        if (ti > t_beg && ((ti - t_beg) & 1023u) == 0u &&
            tenzza::runtime::DeviceCancelFlagTripped(pm.d_abort_flag)) {
            break;
        }
        const uint64_t idx = ti * kBlockThreads + tid;
        if (idx >= pm.probe_rows) break;
        const uint64_t prow = pm.prow_map ? static_cast<uint64_t>(pm.prow_map[idx]) : idx;
        if (eff_fmask != nullptr && !RowIsValid(eff_fmask, prow)) continue;

        bool p_null = false;
        const uint64_t probe_k0 = ReadCanonicalFixedKey64Fast(pkey0, prow, p_null);
        uint32_t mcnt = 0u;
        bool skip = p_null;
        uint64_t ph = 0ULL;
        if (!skip) {
            ph = HashSingleFixedKey(probe_k0);
            if (pm.bloom.enabled) {
                if ((pm.bloom.has_zonemap && pm.bloom.build_row_count == 0ULL) ||
                    (bloom_zm_signed && (static_cast<int64_t>(probe_k0) < pm.bloom.min_i64 ||
                                         static_cast<int64_t>(probe_k0) > pm.bloom.max_i64)) ||
                    (pm.bloom.d_words && pm.bloom.num_blocks > 0ULL &&
                     !BloomBlockTest(pm.bloom.d_words, pm.bloom.num_blocks, ph))) {
                    skip = true;
                    ++my_pruned_cnt;
                }
            }
        }
        if (!skip) {
            if constexpr (kDedup) {
                uint32_t snext_unused = kNoNextDup;
                const uint32_t hd = LookupInlineOpenAddr(ht, pm.cap_mask, inl_mode,
                                                         probe_k0, ph, snext_unused);
                if (hd != kEmptyRowId) {
                    mcnt = 1u;
                    if (pm.join_kind != TENZZA_JOIN_ANTI) {
                        emit_row(static_cast<int32_t>(hd), static_cast<int32_t>(prow),
                                 probe_k0, false);
                        ++my_out_cnt;
                    }
                }
            } else {
                uint32_t head = kEmptyRowId, snext = kNoNextDup;
                if constexpr (kDirBkt) {
                    const JoinHashSlot16 sl = ht[ph & pm.cap_mask];
                    head = sl.build_row_id;
                    snext = sl.next_dup;
                    if (head != kEmptyRowId && snext == kNoNextDup && sl.hash64 != probe_k0) {
                        head = kEmptyRowId;
                    }
                } else {
                    head = LookupInlineOpenAddr(ht, pm.cap_mask, inl_mode, probe_k0, ph, snext);
                }
                for (uint32_t cur = head; cur != kEmptyRowId;
                     cur = (cur == head) ? snext : pm.dup_next[cur]) {
                    if constexpr (kDirBkt) {
                        if (snext != kNoNextDup && pm.dir_hashes[cur] != probe_k0) continue;
                    }
                    const uint64_t bo = pm.brow_map ? static_cast<uint64_t>(pm.brow_map[cur])
                                                    : static_cast<uint64_t>(cur);
                    ++mcnt;
                    if (pm.join_kind != TENZZA_JOIN_ANTI) {
                        emit_row(static_cast<int32_t>(bo), static_cast<int32_t>(prow),
                                 probe_k0, false);
                        ++my_out_cnt;
                    }
                    if (pm.join_kind == TENZZA_JOIN_SEMI || pm.join_kind == TENZZA_JOIN_ANTI) break;
                }
            }
        }
        if (mcnt == 0u && (pm.join_kind == TENZZA_JOIN_LEFT || pm.join_kind == TENZZA_JOIN_ANTI)) {
            emit_row(-1, static_cast<int32_t>(prow), probe_k0, p_null);
            ++my_out_cnt;
        }
    }

    if constexpr (!kGrouped) {
        (void)gkey0; (void)gkey0_tbl; (void)gkey0_same_as_probe;
        (void)zm_smem_slots; (void)zm_smem_off;
        (void)s_keys; (void)s_rep0; (void)s_rep1; (void)s_spec_claim; (void)s_agg;
        (void)has_last; (void)last_null; (void)last_is_smem; (void)last_slot; (void)last_key;
        (void)flush_reg_group;
        __syncthreads();
        auto *s_red_lo = reinterpret_cast<uint64_t *>(s_dyn_raw);
        auto *s_red_hi = reinterpret_cast<int64_t *>(s_red_lo + kBlockThreads);
        #pragma unroll
        for (uint32_t a = 0u; a < kMaxAggs; ++a) {
            if (a >= na) break;
            const auto &as = agg_spec[a];
            s_red_lo[tid] = reg_acc[a].count;
            __syncthreads();
            for (uint32_t st = kBlockThreads >> 1u; st > 0u; st >>= 1u) {
                if (tid < st) s_red_lo[tid] += s_red_lo[tid + st];
                __syncthreads();
            }
            const uint64_t tot_cnt = s_red_lo[0];
            __syncthreads();
            if (tot_cnt == 0ULL) continue;
            if (as.agg_op == TENZZA_AGG_OP_COUNT_STAR || as.agg_op == TENZZA_AGG_OP_COUNT) {
                if (tid == 0u) {
                    atomicAdd(reinterpret_cast<U64 *>(&pm.agg.states[a].count),
                              static_cast<U64>(tot_cnt));
                }
                continue;
            }
            if (as.agg_op == TENZZA_AGG_OP_SUM_I128) {
                s_red_lo[tid] = reg_acc[a].val_lo;
                s_red_hi[tid] = reg_acc[a].val_hi;
                __syncthreads();
                for (uint32_t st = kBlockThreads >> 1u; st > 0u; st >>= 1u) {
                    if (tid < st) {
                        const uint64_t nlo = s_red_lo[tid] + s_red_lo[tid + st];
                        s_red_hi[tid] += s_red_hi[tid + st] + ((nlo < s_red_lo[tid]) ? 1LL : 0LL);
                        s_red_lo[tid] = nlo;
                    }
                    __syncthreads();
                }
                if (tid == 0u) {
                    ZeroMatAggSlot merged{s_red_lo[0], s_red_hi[0], tot_cnt};
                    MergeOneZeroMatSlotToGlobal(as, merged, pm.agg.states[a]);
                }
                __syncthreads();
            } else if (as.agg_op == TENZZA_AGG_OP_SUM_F64 || as.agg_op == TENZZA_AGG_OP_AVG) {
                s_red_lo[tid] = reg_acc[a].val_lo;
                s_red_hi[tid] = (reg_acc[a].count > 0ULL) ? 1LL : 0LL;
                __syncthreads();
                for (uint32_t st = kBlockThreads >> 1u; st > 0u; st >>= 1u) {
                    if (tid < st && s_red_hi[tid + st] != 0LL) {
                        if (s_red_hi[tid] == 0LL) {
                            s_red_lo[tid] = s_red_lo[tid + st];
                            s_red_hi[tid] = 1LL;
                        } else {
                            const double d = tenzza::runtime::semantics::CanonicalizeF64(
                                tenzza::runtime::semantics::BitsToDouble(s_red_lo[tid]) +
                                tenzza::runtime::semantics::BitsToDouble(s_red_lo[tid + st]));
                            s_red_lo[tid] = tenzza::runtime::semantics::DoubleToBits(d);
                        }
                    }
                    __syncthreads();
                }
                if (tid == 0u && s_red_hi[0] != 0LL) {
                    ZeroMatAggSlot merged{s_red_lo[0], 0LL, tot_cnt};
                    MergeOneZeroMatSlotToGlobal(as, merged, pm.agg.states[a]);
                }
                __syncthreads();
            } else {
                const bool is_min = (as.agg_op == TENZZA_AGG_OP_MIN);
                s_red_lo[tid] = reg_acc[a].val_lo;
                s_red_hi[tid] = (reg_acc[a].count > 0ULL)
                                    ? ((reg_acc[a].val_hi != 0LL) ? reg_acc[a].val_hi : 1LL)
                                    : 0LL;
                __syncthreads();
                for (uint32_t st = kBlockThreads >> 1u; st > 0u; st >>= 1u) {
                    if (tid < st && s_red_hi[tid + st] != 0LL) {
                        const uint64_t oth_raw = static_cast<uint64_t>(s_red_hi[tid + st]);
                        const uint64_t oth_tag = (oth_raw >= 2ULL) ? oth_raw : 0ULL;
                        if (s_red_hi[tid] == 0LL) {
                            s_red_lo[tid] = s_red_lo[tid + st];
                            s_red_hi[tid] = s_red_hi[tid + st];
                        } else {
                            const uint64_t cur_raw = static_cast<uint64_t>(s_red_hi[tid]);
                            uint64_t cur_tag = (cur_raw >= 2ULL) ? cur_raw : 0ULL;
                            ZmCombineMinMaxLocal(is_min, as.in_dt, s_red_lo[tid], cur_tag,
                                                 s_red_lo[tid + st], oth_tag);
                            s_red_hi[tid] = static_cast<int64_t>((cur_tag >= 2ULL) ? cur_tag : 1ULL);
                        }
                    }
                    __syncthreads();
                }
                if (tid == 0u && s_red_hi[0] != 0LL) {
                    const uint64_t fraw = static_cast<uint64_t>(s_red_hi[0]);
                    ZeroMatAggSlot merged{s_red_lo[0],
                                          (fraw >= 2ULL) ? static_cast<int64_t>(fraw) : 0LL,
                                          tot_cnt};
                    MergeOneZeroMatSlotToGlobal(as, merged, pm.agg.states[a]);
                }
                __syncthreads();
            }
        }
    } else {
        flush_reg_group();
        __syncthreads();
        if (zm_smem_slots > 0u) {
            const uint32_t total = zm_smem_slots + 2u;
            for (uint32_t slot = tid; slot < total; slot += kBlockThreads) {
                bool occ = false;
                bool is_null = false;
                uint64_t k0 = 0ULL;
                if (slot < zm_smem_slots) {
                    k0 = s_keys[slot];
                    occ = (k0 != kSmemEmptyKey);
                } else if (slot == zm_smem_slots) {
                    occ = (s_spec_claim[0] != 0u);
                    k0 = kSmemEmptyKey;
                } else {
                    occ = (s_spec_claim[1] != 0u);
                    is_null = true;
                }
                if (!occ) continue;
                const int32_t rids[2] = {s_rep0[slot], s_rep1[slot]};
                uint32_t gid = 0u;
                if (!LookupOrInsertZeroMatInlineKey0(pm.agg, k0, is_null, rids, gid)) continue;
                ZeroMatAggSlot *dst = pm.agg.states + static_cast<size_t>(gid) * na;
                const ZeroMatAggSlot *src = s_agg + static_cast<size_t>(slot) * na;
                #pragma unroll
                for (uint32_t a = 0u; a < kMaxAggs; ++a) {
                    if (a < na) MergeOneZeroMatSlotToGlobal(agg_spec[a], src[a], dst[a]);
                }
            }
        }
        __syncthreads();
    }

    auto *s_red = reinterpret_cast<uint64_t *>(s_dyn_raw);
    const uint64_t bm = BlockReduceSum256U64(my_out_cnt, s_red);
    if (tid == 0u && bm > 0ULL) atomicAdd(pm.write_pos, static_cast<U64>(bm));
    if (pm.bloom.enabled && pm.bloom_pruned) {
        const uint64_t bp = BlockReduceSum256U64(my_pruned_cnt, s_red);
        if (tid == 0u && bp > 0ULL) atomicAdd(pm.bloom_pruned, static_cast<U64>(bp));
    }
}

template <bool kSmem, bool kDirBkt, bool kDedup, bool kGrouped>
inline void LaunchCoreProbeFastZeroMatByAggs(
    uint32_t pg, size_t dyn_smem, hipStream_t st, const CoreProbeParams &pm,
    const JoinFixedKeyView &bkey0, const JoinFixedKeyView &pkey0,
    const JoinFixedKeyView &gkey0, uint8_t gkey0_tbl, uint8_t gkey0_same_as_probe,
    uint32_t zm_smem_slots, uint32_t zm_smem_off) {
    if (pm.agg.num_aggs <= 1u) {
        CoreProbeFastZeroMatKernel<kSmem, kDirBkt, kDedup, kGrouped, 1u>
            <<<pg, kBlockThreads, dyn_smem, st>>>(pm, bkey0, pkey0, gkey0, gkey0_tbl,
                                                  gkey0_same_as_probe, zm_smem_slots, zm_smem_off);
    } else if (pm.agg.num_aggs <= 2u) {
        CoreProbeFastZeroMatKernel<kSmem, kDirBkt, kDedup, kGrouped, 2u>
            <<<pg, kBlockThreads, dyn_smem, st>>>(pm, bkey0, pkey0, gkey0, gkey0_tbl,
                                                  gkey0_same_as_probe, zm_smem_slots, zm_smem_off);
    } else {
        CoreProbeFastZeroMatKernel<kSmem, kDirBkt, kDedup, kGrouped, 4u>
            <<<pg, kBlockThreads, dyn_smem, st>>>(pm, bkey0, pkey0, gkey0, gkey0_tbl,
                                                  gkey0_same_as_probe, zm_smem_slots, zm_smem_off);
    }
}
