// SPDX-License-Identifier: Apache-2.0
// Included in the core join translation unit after the zero-materialization sink.
#pragma once

// In an inner equijoin, equal keys match the same multiset of opposite rows.
// Reduce the side independent of the grouping keys, then apply those values to
// EACH row on the grouping side. Either side may contain repeated keys.
struct ProbeReduction {
    uint32_t stripes = 0u;
    uint32_t reduced_mask = 0u;
    uint32_t num_states = 0u;
    bool reduce_build = false;
};

struct JoinMergeRow {
    uint32_t head, count, group_slot;
};

inline bool AddReductionRegions(size_t &bytes, size_t build_rows, size_t merge_rows,
                                uint32_t stripes, uint32_t num_states, bool grouped) {
    size_t slots = 0u, states = 0u;
    return !MulOvf(build_rows, stripes, &slots) && !MulOvf(slots, num_states, &states) &&
           AddAligned(bytes, slots, sizeof(uint32_t)) &&
           (!states || AddAligned(bytes, states, sizeof(ZeroMatAggSlot))) &&
           (!grouped || AddAligned(bytes, merge_rows, sizeof(JoinMergeRow)));
}

inline ProbeReduction PlanProbeReduction(int32_t variant, const TenzzaJoinPlanDesc &plan,
                                        const TenzzaJoinResultDesc &res, const PreparedZeroMatHost &z,
                                        const std::vector<MultiTableColDev> &cols,
                                        const std::vector<JoinKeyColumnDevice> &keys,
                                        uint64_t brows, uint64_t prows, uint64_t ht_cap,
                                        const JoinDeviceLimits &device, int32_t dev,
                                        size_t slot_cap, size_t &need) {
    if ((variant != TENZZA_JOIN_VARIANT_J2_CHAINED_PROBE && variant != TENZZA_JOIN_VARIANT_J1_SMEM_BROADCAST) ||
        !z.enabled || z.num_tables != 2u || !brows || !prows ||
        plan.join_kind != TENZZA_JOIN_INNER || plan.residual_expr_or_null || plan.bloom_pushdown_or_null ||
        res.chained_agg_result_or_null->d_rep_row_ids_out)
        return {};
    uint32_t group_inputs = 0u;
    for (uint32_t k = 0; k < z.nk; ++k) {
        if (!z.keys[k].is_expr) group_inputs |= 1u << z.rktbl[k];
    }
    for (const auto &bundle : z.kexprs) {
        for (uint16_t pc = 0; pc < bundle.prog.num_instructions; ++pc) {
            const auto &ins = bundle.prog.instructions[pc];
            if (ins.opcode != TENZZA_EOP_COLUMN) continue;
            if (ins.src0_reg >= cols.size()) return {};
            group_inputs |= 1u << cols[ins.src0_reg].table_idx;
        }
    }
    if (group_inputs == 3u || z.ht_cap > UINT32_MAX) return {};

    static_assert(TENZZA_AGG_MAX_AGGS <= 32u, "Aggregate dependencies must fit reduced_mask");
    ProbeReduction r;
    r.reduce_build = group_inputs == 2u;
    const uint64_t merge_rows = r.reduce_build ? prows : brows;
    const uint64_t reduce_rows = r.reduce_build ? brows : prows;
    if (std::max(brows, prows) < kBlockThreads) return {};
    uint64_t row_bytes = 0u;
    for (const auto &key : keys) {
        row_bytes += key.dtype == TENZZA_DTYPE_VARCHAR ? sizeof(uint32_t) : FixedWidth(key.dtype);
    }
    for (uint32_t a = 0; a < z.na; ++a) {
        const auto &as = z.aggs[a];
        if (as.has_expr || as.has_fmask) return {};
        if (as.agg_op == TENZZA_AGG_OP_COUNT_STAR) continue;
        if (as.agg_op != TENZZA_AGG_OP_COUNT &&
            ((as.agg_op != TENZZA_AGG_OP_SUM_I128 && as.agg_op != TENZZA_AGG_OP_MIN &&
              as.agg_op != TENZZA_AGG_OP_MAX) ||
             (!tenzza::expr::IsIntegerDType(as.in_dt) && as.in_dt != TENZZA_DTYPE_BOOL))) return {};
        if (cols[as.col_idx].table_idx == (r.reduce_build ? 0u : 1u)) {
            r.reduced_mask |= 1u << a;
            ++r.num_states;
            row_bytes += as.agg_op == TENZZA_AGG_OP_COUNT ? 1u : FixedWidth(as.in_dt);
        }
    }

    // A lease is already held. Competing GPU operations share cache and
    // compute units independently of the number of CPU scan threads.
    TenzzaArenaPoolStats stats{};
    tenzza::runtime::arena_pool::ArenaPool().GetStats(&stats);
    const uint32_t active = std::max(1u, stats.active_fast_slots + stats.active_heavy_slots);
    const uint32_t units = std::max(1u, device.processors / active);
    const uint64_t small_merge = static_cast<uint64_t>(units) * std::max(kBlockThreads, device.block_threads);
    const uint64_t scan_bytes = row_bytes > UINT64_MAX / reduce_rows ? UINT64_MAX : row_bytes * reduce_rows;
    const uint64_t merge_bytes = merge_rows * (sizeof(uint32_t) + r.num_states * sizeof(ZeroMatAggSlot));
    const uint64_t table_bytes = ht_cap * sizeof(JoinHashSlot16) + brows * sizeof(uint32_t) +
        ((variant == TENZZA_JOIN_VARIANT_J1_SMEM_BROADCAST && brows > kJ1OpenAddrMaxRows) ? brows * sizeof(uint64_t) : 0u);
    const uint64_t cache_share = device.l2_bytes / active;
    const uint64_t cache_room = cache_share > table_bytes ? cache_share - table_bytes : 0u;
    const uint32_t max_stripes = std::min(GridFor(reduce_rows), units);
    uint32_t stripes = 1u;
    while (stripes <= max_stripes / 2u) stripes *= 2u;

    // Evaluate the complete aligned allocation for every candidate. Fewer
    // stripes are better than abandoning reduction on an alignment boundary.
    for (; stripes; stripes >>= 1u) {
        if ((stripes > 1u || merge_rows > small_merge) && merge_bytes > scan_bytes / stripes) continue;
        size_t total = need;
        if (!AddReductionRegions(total, brows, merge_rows, stripes, r.num_states, z.nk != 0u)) continue;
        const auto agg_budget = plan.chained_agg_plan_or_null->vram_budget_bytes;
        if ((plan.vram_budget_bytes && total > plan.vram_budget_bytes) ||
            (agg_budget && total > agg_budget)) continue;
        if (total - need > cache_room && (stripes > 1u ||
            (device.l2_bytes && (merge_rows > small_merge || total - need > cache_share)))) continue;
        if (total > slot_cap) {
            // Consider one unstriped allocation even when the current slot is
            // small. Do not make pressure worse by growing a budgeted cache.
            if (stripes > 1u || !device.l2_bytes || std::getenv("TENZZA_GPU_STORE_BUDGET_BYTES")) continue;
            size_t free_bytes = 0u, total_bytes = 0u;
            if (HipFail(hipMemGetInfo(&free_bytes, &total_bytes))) continue;
            TenzzaMemoryArbitratorStats mst{};
            const bool have_arb = (tenzza_mem_arbitrator_stats(dev, &mst) == TENZZA_PRIM_OK);
            const uint64_t idle_pool =
                have_arb ? mst.query_pool_cached_bytes : tenzza_pool_idle_bytes(dev);
            uint64_t eff_free = static_cast<uint64_t>(free_bytes) + idle_pool;
            uint64_t arb_rem = UINT64_MAX;
            if (have_arb && mst.effective_budget_bytes > 0ULL) {
                const uint64_t used_b =
                    mst.store_live_bytes + mst.query_live_bytes + mst.scratch_live_bytes;
                arb_rem = (mst.effective_budget_bytes > used_b)
                              ? (mst.effective_budget_bytes - used_b)
                              : 0ULL;
                eff_free = std::min<uint64_t>(eff_free, arb_rem);
            }
            if (eff_free == 0ULL || total > eff_free / (active + 1u) ||
                (arb_rem < (4ULL << 30) && total > eff_free / 4ULL)) continue;
        }
        r.stripes = stripes;
        need = total;
        return r;
    }
    return {};
}

// Both kernels look up the first exactly equal build row in the same immutable
// chains. A hash collision must never merge two unequal keys.
__device__ inline uint32_t FirstMatchingBuildRow(const CoreProbeParams &pm,
                                                const JoinHashSlot16 *slots,
                                                const JoinKeyColumnDevice *keys, uint64_t row) {
    bool reject = false;
    const uint64_t hash = HashMultiKeyRow(keys, pm.nk, pm.ndf_mask, row, reject);
    if (reject) return kEmptyRowId;
    uint32_t head, next;
    if (pm.dir_hashes) {
        const auto &slot = slots[hash & pm.cap_mask];
        head = slot.build_row_id;
        next = slot.next_dup;
    } else {
        head = LookupOpenAddr(slots, pm.cap_mask, hash, next);
    }
    for (uint32_t cur = head; cur != kEmptyRowId; cur = (cur == head) ? next : pm.dup_next[cur]) {
        if (pm.dir_hashes && pm.dir_hashes[cur] != hash) continue;
        if (VerifyJoinRowPairExact(pm.bkeys, cur, keys, row, pm.nk, pm.ndf_mask)) return cur;
    }
    return kEmptyRowId;
}

__device__ inline bool LoadReductionInput(const ZeroMatAggSpecDev &as, const MultiTableColDev *cols,
                                          uint64_t row, uint64_t &value) {
    const auto &col = cols[as.col_idx].col;
    if (as.agg_op == TENZZA_AGG_OP_COUNT) return tenzza::expr::ColRowValid(col, row);
    bool valid;
    tenzza::expr::LoadScalar64FromCol(col, row, value, valid);
    return valid;
}

__device__ inline bool NegativeJoinValue(uint8_t dt, uint64_t v) {
    return tenzza::expr::IsSignedIntDType(dt) && (v >> 63u);
}

template <bool kSmem>
__device__ inline const JoinHashSlot16 *ReductionSlots(const CoreProbeParams &pm) {
    __shared__ JoinHashSlot16 shared_slots[kSmem ? kJ1SmemSlots : 1u];
    if constexpr (kSmem) {
        for (uint32_t i = threadIdx.x; i <= pm.cap_mask; i += kBlockThreads) shared_slots[i] = pm.slots[i];
        __syncthreads();
    }
    return kSmem ? shared_slots : pm.slots;
}

template <bool kSmem>
__global__ void ReduceJoinKeysKernel(CoreProbeParams pm, ProbeReduction r,
                                     uint32_t *hits, ZeroMatAggSlot *states) {
    const auto *slots = ReductionSlots<kSmem>(pm);
    const auto *keys = r.reduce_build ? pm.bkeys : pm.pkeys;
    const auto *mask = r.reduce_build ? nullptr : pm.agg.global_fmask;
    const uint64_t base = (blockIdx.x & (r.stripes - 1u)) * pm.build_rows;
    TENZZA_HJ_GSTRIDE(row, r.reduce_build ? pm.build_rows : pm.probe_rows) {
        if (mask && !RowIsValid(mask, row)) continue;
        const uint32_t head = FirstMatchingBuildRow(pm, slots, keys, row);
        if (head == kEmptyRowId) continue;
        const uint64_t slot = base + head;
        atomicAdd(&hits[slot], 1u);
        uint64_t off = slot * r.num_states;
        for (uint32_t a = 0; a < pm.agg.num_aggs; ++a) {
            if (!(r.reduced_mask & (1u << a))) continue;
            auto &s = states[off++];
            const auto &as = pm.agg.aggs[a];
            uint64_t value = 0ULL;
            if (!LoadReductionInput(as, pm.cols, row, value)) continue;
            atomicAdd(reinterpret_cast<U64 *>(&s.count), 1ULL);
            if (as.agg_op == TENZZA_AGG_OP_SUM_I128) {
                // At most INT32_MAX input rows, so every <=32-bit input sums
                // exactly in one signed 64-bit lane, including unsigned inputs.
                if (as.in_dt == TENZZA_DTYPE_I64 || as.in_dt == TENZZA_DTYPE_U64)
                    AtomicAddSignedI128(&s.val_lo, &s.val_hi, value,
                                        NegativeJoinValue(as.in_dt, value) ? -1LL : 0LL);
                else atomicAdd(reinterpret_cast<U64 *>(&s.val_lo), static_cast<U64>(value));
            } else if (as.agg_op == TENZZA_AGG_OP_MIN || as.agg_op == TENZZA_AGG_OP_MAX) {
                const uint64_t key = ScalarToMinMaxOrderKey(as.in_dt, value);
                // Complementing MIN lets both extrema start at zero.
                atomicMax(reinterpret_cast<U64 *>(&s.val_lo),
                          static_cast<U64>(as.agg_op == TENZZA_AGG_OP_MIN ? ~key : key));
            }
        }
    }
}

// Multiply an integer of at most 64 bits by an exact match multiplicity.
// Both row counts are <= INT32_MAX, so all partial and final sums fit I128.
__device__ inline void AddRepeatedValue(ZeroMatAggSlot &dst, uint8_t dt, uint64_t v, uint32_t n) {
    const uint64_t low = static_cast<uint64_t>(static_cast<uint32_t>(v)) * n;
    const uint64_t high = (v >> 32u) * n;
    const uint64_t lo = low + (high << 32u);
    const int64_t hi = static_cast<int64_t>(high >> 32u) + (lo < low ? 1LL : 0LL) -
                       (NegativeJoinValue(dt, v) ? static_cast<int64_t>(n) : 0LL);
    AtomicAddSignedI128(&dst.val_lo, &dst.val_hi, lo, hi);
}

__device__ inline void MergeReducedValues(ZeroMatAggSlot &dst, const ZeroMatAggSpecDev &as,
                                          const ZeroMatAggSlot *states, uint64_t stride, uint32_t stripes) {
    uint64_t count = 0ULL, lo = 0ULL;
    int64_t hi = 0LL;
    for (uint32_t i = 0; i < stripes; ++i) {
        const auto &s = states[i * stride];
        count += s.count;
        if (as.agg_op == TENZZA_AGG_OP_SUM_I128) {
            lo += s.val_lo;
            hi += s.val_hi + (lo < s.val_lo ? 1LL : 0LL);
        } else if (s.val_lo > lo) lo = s.val_lo;
    }
    if (count == 0ULL) return;
    atomicAdd(reinterpret_cast<U64 *>(&dst.count), static_cast<U64>(count));
    if (as.agg_op == TENZZA_AGG_OP_SUM_I128) {
        if (as.in_dt != TENZZA_DTYPE_I64 && as.in_dt != TENZZA_DTYPE_U64)
            hi = NegativeJoinValue(as.in_dt, lo) ? -1LL : 0LL;
        AtomicAddSignedI128(&dst.val_lo, &dst.val_hi, lo, hi);
    } else if (as.agg_op == TENZZA_AGG_OP_MIN) atomicMin(reinterpret_cast<U64 *>(&dst.val_lo), static_cast<U64>(~lo));
    else if (as.agg_op == TENZZA_AGG_OP_MAX) atomicMax(reinterpret_cast<U64 *>(&dst.val_lo), static_cast<U64>(lo));
}

__device__ inline JoinMergeRow MatchReducedRows(const CoreProbeParams &pm, const ProbeReduction &r,
                                                const JoinHashSlot16 *slots, const uint32_t *hits, uint64_t row) {
    JoinMergeRow match{kEmptyRowId, 0u, kEmptyRowId};
    if (r.reduce_build && pm.agg.global_fmask && !RowIsValid(pm.agg.global_fmask, row)) return match;
    match.head = FirstMatchingBuildRow(pm, slots, r.reduce_build ? pm.pkeys : pm.bkeys, row);
    if (match.head != kEmptyRowId) {
        for (uint32_t i = 0; i < r.stripes; ++i) match.count += hits[i * pm.build_rows + match.head];
    }
    return match;
}

// Publish a hash prefix and the immutable representative input row in one CAS.
// Readers compare the actual keys without waiting for the winner to store a
// dense group id. Only the next kernel on the same stream consumes that id.
__device__ inline uint32_t ClaimReductionGroup(const ZeroMatAggCtxDev &c, uint32_t side, uint32_t row) {
    int32_t rows[2] = {-1, -1};
    rows[side] = static_cast<int32_t>(row);
    const uint64_t h = HashZeroMatRow(c, rows);
    const U64 claim = ((static_cast<U64>(h) >> 32u) << 32u) | (row + 1u);
    for (uint64_t i = 0; i <= c.ht_mask; ++i) {
        const auto pos = static_cast<uint32_t>((h + i) & c.ht_mask);
        auto &slot = c.gslots[pos];
        const U64 old = atomicCAS(reinterpret_cast<U64 *>(&slot.hash64), 0ULL, claim);
        if (!old) {
            const uint32_t group = atomicAdd(c.num_groups, 1u);
            slot.group_id = group;
            if (group < c.group_cap) {
                auto *dst = c.greps + static_cast<size_t>(group) * kMaxTablesInChain;
                dst[0] = rows[0];
                dst[1] = rows[1];
            } else atomicOr(c.cap_err, 1u);
            return pos;
        }
        if ((old >> 32u) != (claim >> 32u)) continue;
        int32_t rep[2] = {-1, -1};
        rep[side] = static_cast<int32_t>(static_cast<uint32_t>(old) - 1u);
        if (ZeroMatRowsEq(c, rows, rep)) return pos;
    }
    atomicOr(c.cap_err, 1u);
    return kEmptyRowId;
}

template <bool kSmem>
__global__ void AssignJoinGroupsKernel(CoreProbeParams pm, ProbeReduction r,
                                       const uint32_t *hits, JoinMergeRow *matches) {
    const auto *slots = ReductionSlots<kSmem>(pm);
    TENZZA_HJ_GSTRIDE(row, r.reduce_build ? pm.probe_rows : pm.build_rows) {
        auto match = MatchReducedRows(pm, r, slots, hits, row);
        if (match.count) match.group_slot = ClaimReductionGroup(pm.agg, r.reduce_build ? 1u : 0u,
                                                               static_cast<uint32_t>(row));
        matches[row] = match;
    }
}

__global__ void MergeJoinRowsKernel(CoreProbeParams pm, ProbeReduction r, const uint32_t *hits,
                                    const ZeroMatAggSlot *states, const JoinMergeRow *matches) {
    TENZZA_HJ_GSTRIDE(row, r.reduce_build ? pm.probe_rows : pm.build_rows) {
        const auto match = matches ? matches[row] : MatchReducedRows(pm, r, pm.slots, hits, row);
        const uint32_t count = match.count;
        if (count == 0u) continue;
        atomicAdd(pm.write_pos, static_cast<U64>(count));
        auto *dst = pm.agg.states;
        if (matches) {
            if (match.group_slot == kEmptyRowId) continue;
            const uint32_t group = pm.agg.gslots[match.group_slot].group_id;
            if (group >= pm.agg.group_cap) continue;
            dst += static_cast<size_t>(group) * pm.agg.num_aggs;
        }
        uint64_t off = static_cast<uint64_t>(match.head) * r.num_states;
        for (uint32_t a = 0; a < pm.agg.num_aggs; ++a) {
            const auto &as = pm.agg.aggs[a];
            if (r.reduced_mask & (1u << a)) {
                MergeReducedValues(dst[a], as, states + off++, pm.build_rows * r.num_states, r.stripes);
                continue;
            }
            uint64_t v = 0ULL;
            if (as.agg_op != TENZZA_AGG_OP_COUNT_STAR && !LoadReductionInput(as, pm.cols, row, v)) continue;
            atomicAdd(reinterpret_cast<U64 *>(&dst[a].count), static_cast<U64>(count));
            if (as.agg_op == TENZZA_AGG_OP_SUM_I128) AddRepeatedValue(dst[a], as.in_dt, v, count);
            else if (as.agg_op == TENZZA_AGG_OP_MIN)
                atomicMin(reinterpret_cast<U64 *>(&dst[a].val_lo), static_cast<U64>(ScalarToMinMaxOrderKey(as.in_dt, v)));
            else if (as.agg_op == TENZZA_AGG_OP_MAX)
                atomicMax(reinterpret_cast<U64 *>(&dst[a].val_lo), static_cast<U64>(ScalarToMinMaxOrderKey(as.in_dt, v)));
        }
    }
}

inline int32_t RunProbeReduction(const CoreProbeParams &pm, ProbeReduction r, bool use_smem, BumpAlloc &ba,
                                 hipStream_t st) {
    const size_t slots = static_cast<size_t>(pm.build_rows) * r.stripes;
    const size_t merge_rows = static_cast<size_t>(r.reduce_build ? pm.probe_rows : pm.build_rows);
    auto *hits = ba.Alloc<uint32_t>(slots);
    auto *states = r.num_states ? ba.Alloc<ZeroMatAggSlot>(slots * r.num_states) : nullptr;
    auto *matches = pm.agg.num_keys ? ba.Alloc<JoinMergeRow>(merge_rows) : nullptr;
    TENZZA_HJ_CHK(!hits || (r.num_states && !states) || (pm.agg.num_keys && !matches), TENZZA_JOIN_ERR_DEVICE_ALLOC);
    TENZZA_HJ_CHK(!ZeroAsync(hits, slots, st) || !ZeroAsync(states, slots * r.num_states, st),
                TENZZA_JOIN_ERR_KERNEL_LAUNCH);
    const auto grid = GridFor(r.reduce_build ? pm.build_rows : pm.probe_rows);
    const auto merge_grid = GridFor(merge_rows);
    if (use_smem && !r.reduce_build) ReduceJoinKeysKernel<true><<<grid, kBlockThreads, 0, st>>>(pm, r, hits, states);
    else ReduceJoinKeysKernel<false><<<grid, kBlockThreads, 0, st>>>(pm, r, hits, states);
    TENZZA_HJ_CHK(HipFail(hipGetLastError()), TENZZA_JOIN_ERR_KERNEL_LAUNCH);
    if (matches) {
        if (use_smem && r.reduce_build)
            AssignJoinGroupsKernel<true><<<merge_grid, kBlockThreads, 0, st>>>(pm, r, hits, matches);
        else AssignJoinGroupsKernel<false><<<merge_grid, kBlockThreads, 0, st>>>(pm, r, hits, matches);
        TENZZA_HJ_CHK(HipFail(hipGetLastError()), TENZZA_JOIN_ERR_KERNEL_LAUNCH);
    }
    MergeJoinRowsKernel<<<merge_grid, kBlockThreads, 0, st>>>(pm, r, hits, states, matches);
    TENZZA_HJ_CHK(HipFail(hipGetLastError()), TENZZA_JOIN_ERR_KERNEL_LAUNCH);
    return TENZZA_JOIN_OK;
}
