// SPDX-License-Identifier: Apache-2.0
// 3-tier exact COUNT(DISTINCT) host orchestrator, inline-key direct-fixed64 fast path,
// and cross-TU launch helpers. Guarded strictly by exact runtime bounds and live
// MemoryArbitrator headroom.

#include "ops/agg/agg_distinct_kernels.hpp"
#include "ops/agg/agg_distinct_dict_helpers.hpp"

namespace tenzza::agg {
namespace {

inline unsigned int DistinctBitsForCount(uint64_t count) {
    if (count <= 1ULL) return 1u;
    uint64_t v = count - 1ULL;
    unsigned int bits = 0u;
    while (v > 0ULL) {
        v >>= 1u;
        ++bits;
    }
    return std::max<unsigned int>(1u, bits);
}

inline int32_t QueryDistinctCurrentDevice() {
    int cur_dev = 0;
    if (HipFail(hipGetDevice(&cur_dev)) || cur_dev < 0) cur_dev = 0;
    return static_cast<int32_t>(cur_dev);
}

// Soft scratch cap preserving device safety reserve (for optional fast-path hash tables).
inline uint64_t QueryDistinctSoftScratchCapBytes(int32_t device_id,
                                                 const tenzza::runtime::hw::GpuDeviceProfile &prof,
                                                 const ScratchBudgetTracker &tracker) {
    uint64_t eff_free = 0ULL;
    uint64_t cap = ComputeAggEffectiveFreeVram(device_id, prof, eff_free);
    if (eff_free == 0ULL) cap = 0ULL;
    if (tracker.budget_bytes > 0ULL) {
        const uint64_t rem = (tracker.budget_bytes > tracker.current_bytes)
                                 ? (tracker.budget_bytes - tracker.current_bytes)
                                 : 0ULL;
        cap = std::min<uint64_t>(cap, rem);
    }
    return cap;
}

// Hard live MemoryArbitrator headroom before eviction (used to guard bitsets and Tier 2 HT).
inline uint64_t QueryDistinctHardHeadroomBytes(int32_t device_id,
                                               const ScratchBudgetTracker &tracker) {
    bool have_free = false;
    const uint64_t eff_free =
        tenzza::runtime::QueryEffectiveFreeVramBytes(device_id, nullptr, nullptr, &have_free);
    uint64_t cap = std::numeric_limits<uint64_t>::max();
    if (have_free) {
        const uint64_t margin =
            (eff_free > (256ULL << 20)) ? (64ULL << 20) : (eff_free / 4ULL);
        cap = (eff_free > margin) ? (eff_free - margin) : 0ULL;
    }
    if (tracker.budget_bytes > 0ULL) {
        const uint64_t rem = (tracker.budget_bytes > tracker.current_bytes)
                                 ? (tracker.budget_bytes - tracker.current_bytes)
                                 : 0ULL;
        cap = std::min<uint64_t>(cap, rem);
    }
    return cap;
}

} // namespace

int32_t TryComputeDistinctDirectFixed64InlineKey(
    hipStream_t stream, uint8_t *h_meta, const GaggAggDesc &agg, const uint64_t *d_global_filter,
    const uint32_t *d_row_ids_or_null, const InlineKeyGidLookup &inline_lk, uint64_t num_rows,
    uint64_t num_groups, uint64_t *d_distinct_counts_out, ScratchBudgetTracker &tracker) {
    if (agg.distinct_tier_hint == TENZZA_AGG_DISTINCT_SORT_DEDUP || num_groups <= 1ULL ||
        num_groups > 65536ULL || num_rows < 65536ULL || num_rows >= 0xFFFFFFFFULL ||
        agg.val_col.dtype == TENZZA_DTYPE_I128 || agg.val_transform != TENZZA_AGG_VAL_IDENTITY ||
        agg.val_col.is_flex_varchar != 0u || agg.val_col.data == nullptr ||
        !IsFixed64EncodableDType(agg.val_col.dtype) || CanPackDistinctValAsU32(agg.val_col)) {
        return TENZZA_AGG_ERR_UNSUPPORTED;
    }

    const int32_t cur_dev = QueryDistinctCurrentDevice();
    const auto &prof = tenzza::runtime::hw::GetGpuDeviceProfile(cur_dev);
    const uint64_t total_b = prof.total_vram_bytes;
    const uint64_t max_ht_bytes = (QueryDistinctSoftScratchCapBytes(cur_dev, prof, tracker) * 3ULL) / 4ULL;
    const uint64_t pool_safe_bytes =
        std::min<uint64_t>(1024ULL << 20, std::max<uint64_t>(256ULL << 20, total_b / 24ULL));
    const uint64_t capped_ht_bytes = std::min<uint64_t>(max_ht_bytes, pool_safe_bytes);
    constexpr size_t kSlotBytes = sizeof(DistinctSlot128);
    constexpr uint64_t kMaxDirectDistinctCap = 134217728ULL;
    const uint64_t rows_2x = (num_rows <= (kMaxDirectDistinctCap / 2ULL)) ? (num_rows * 2ULL) : kMaxDirectDistinctCap;
    const uint64_t max_needed_cap =
        std::min<uint64_t>(kMaxDirectDistinctCap, NextPow2(std::max<uint64_t>(4096ULL, rows_2x)));
    const uint64_t init_target =
        std::max<uint64_t>(std::max<uint64_t>(4096ULL, num_rows / 4ULL), num_groups * 2ULL);
    uint64_t ht_cap = NextPow2(std::min<uint64_t>(init_target, 33554432ULL));
    while (ht_cap > 4096ULL &&
           (ht_cap > capped_ht_bytes / kSlotBytes ||
            !tracker.CanReserve(ht_cap * kSlotBytes + 4096ULL))) {
        ht_cap >>= 1u;
    }

    DeviceBuf d_ctrl(stream);
    if (ht_cap > capped_ht_bytes / kSlotBytes ||
        !tracker.CanReserve(ht_cap * kSlotBytes + 4096ULL) ||
        !d_ctrl.Alloc(sizeof(uint32_t) * 2u, &tracker)) {
        return TENZZA_AGG_ERR_UNSUPPORTED;
    }

    DeviceBuf d_entries(stream);
    const uint32_t dgrid = std::min<uint32_t>(
        kInsertMaxBlocks, std::max<uint32_t>(1u, GridBlocksFor(num_rows)));
    const bool direct_u64 =
        (agg.val_col.has_nulls == 0u) &&
        (agg.val_col.dtype == TENZZA_DTYPE_I64 || agg.val_col.dtype == TENZZA_DTYPE_U64) &&
        (agg.val_col.fixed_width == 0u || agg.val_col.fixed_width == 8u);
    while (ht_cap <= max_needed_cap && ht_cap * kSlotBytes <= capped_ht_bytes &&
           tracker.CanReserve(ht_cap * kSlotBytes)) {
        if (!d_entries.Alloc(static_cast<size_t>(ht_cap) * kSlotBytes, &tracker)) {
            break;
        }
        if (HipFail(hipMemsetAsync(d_entries.ptr, 0xFF, static_cast<size_t>(ht_cap) * kSlotBytes,
                                   stream)) ||
            HipFail(hipMemsetAsync(d_ctrl.ptr, 0, sizeof(uint32_t) * 2u, stream)) ||
            HipFail(hipMemsetAsync(d_distinct_counts_out, 0,
                                   static_cast<size_t>(num_groups) * sizeof(uint64_t), stream))) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        const bool is_last_try = (ht_cap >= max_needed_cap) ||
                                 ((ht_cap << 1u) > max_needed_cap) ||
                                 ((ht_cap << 1u) * kSlotBytes > capped_ht_bytes);
        const uint64_t max_probe =
            is_last_try ? std::min<uint64_t>(ht_cap, 512ULL) : std::min<uint64_t>(ht_cap, 256ULL);
        if (direct_u64) {
            DistinctDirectFixed64HashKernel<true, false, true>
                <<<dgrid, kBlockThreads, 0, stream>>>(
                    agg, d_global_filter, d_row_ids_or_null, nullptr, num_rows,
                    static_cast<uint32_t>(num_groups), d_entries.As<DistinctSlot128>(),
                    ht_cap - 1ULL, max_probe, d_distinct_counts_out, d_ctrl.As<uint32_t>(), 0u, 0u,
                    inline_lk);
        } else {
            DistinctDirectFixed64HashKernel<false, false, true>
                <<<dgrid, kBlockThreads, 0, stream>>>(
                    agg, d_global_filter, d_row_ids_or_null, nullptr, num_rows,
                    static_cast<uint32_t>(num_groups), d_entries.As<DistinctSlot128>(),
                    ht_cap - 1ULL, max_probe, d_distinct_counts_out, d_ctrl.As<uint32_t>(), 0u, 0u,
                    inline_lk);
        }
        uint32_t grow = 0u;
        if (HipFail(hipGetLastError()) ||
            HipFail(hipMemcpyAsync(h_meta, d_ctrl.ptr, sizeof(uint32_t), hipMemcpyDeviceToHost,
                                   stream)) ||
            !SyncStream(stream)) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        std::memcpy(&grow, h_meta, sizeof(uint32_t));
        if (grow == 0u) return TENZZA_AGG_OK;
        if (is_last_try) {
            for (uint32_t num_parts : {2u, 4u}) {
                if (HipFail(hipMemsetAsync(d_distinct_counts_out, 0,
                                           static_cast<size_t>(num_groups) * sizeof(uint64_t),
                                           stream))) {
                    return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                }
                bool parts_ok = true;
                for (uint32_t pid = 0u; pid < num_parts; ++pid) {
                    if (HipFail(hipMemsetAsync(d_entries.ptr, 0xFF,
                                               static_cast<size_t>(ht_cap) * kSlotBytes, stream)) ||
                        HipFail(hipMemsetAsync(d_ctrl.ptr, 0, sizeof(uint32_t) * 2u, stream))) {
                        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                    }
                    if (direct_u64) {
                        DistinctDirectFixed64HashKernel<true, true, true>
                            <<<dgrid, kBlockThreads, 0, stream>>>(
                                agg, d_global_filter, d_row_ids_or_null, nullptr, num_rows,
                                static_cast<uint32_t>(num_groups), d_entries.As<DistinctSlot128>(),
                                ht_cap - 1ULL, std::min<uint64_t>(ht_cap, 512ULL),
                                d_distinct_counts_out, d_ctrl.As<uint32_t>(), num_parts - 1u, pid,
                                inline_lk);
                    } else {
                        DistinctDirectFixed64HashKernel<false, true, true>
                            <<<dgrid, kBlockThreads, 0, stream>>>(
                                agg, d_global_filter, d_row_ids_or_null, nullptr, num_rows,
                                static_cast<uint32_t>(num_groups), d_entries.As<DistinctSlot128>(),
                                ht_cap - 1ULL, std::min<uint64_t>(ht_cap, 512ULL),
                                d_distinct_counts_out, d_ctrl.As<uint32_t>(), num_parts - 1u, pid,
                                inline_lk);
                    }
                    uint32_t pgrow = 0u;
                    if (HipFail(hipGetLastError()) ||
                        HipFail(hipMemcpyAsync(h_meta, d_ctrl.ptr, sizeof(uint32_t),
                                               hipMemcpyDeviceToHost, stream)) ||
                        !SyncStream(stream)) {
                        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                    }
                    std::memcpy(&pgrow, h_meta, sizeof(uint32_t));
                    if (pgrow != 0u) {
                        parts_ok = false;
                        break;
                    }
                }
                if (parts_ok) return TENZZA_AGG_OK;
            }
            break;
        }
        d_entries.Reset();
        const uint64_t next_cap = ht_cap << 1u;
        if (next_cap <= ht_cap) break;
        ht_cap = next_cap;
    }
    return TENZZA_AGG_ERR_UNSUPPORTED;
}

// Helper: Runs exact hash aggregation on a row subset (or full table) for A7.

// ---------------------------------------------------------------------------
// 3-Tier COUNT(DISTINCT) Orchestrator
// ---------------------------------------------------------------------------

namespace {

// Converts verified column [mn, mx] integer bounds into exact EncodeTotalOrderKey64Fixed
// order-key bounds [min_ord_out, max_ord_out] with zero signed/unsigned wraparound or overflow.
bool TryEncodeExactIntDomainOrd(int32_t dtype, int64_t mn, int64_t mx, uint64_t &min_ord_out,
                                uint64_t &max_ord_out) {
    if (mn > mx) return false;
    switch (dtype) {
    case TENZZA_DTYPE_BOOL:
        min_ord_out = 0ULL;
        max_ord_out = 1ULL;
        return true;
    case TENZZA_DTYPE_I8:
        if (mn < -128LL || mx > 127LL) return false;
        min_ord_out = tenzza::expr::inlined::SignedOrderBits<uint8_t>(mn);
        max_ord_out = tenzza::expr::inlined::SignedOrderBits<uint8_t>(mx);
        return min_ord_out <= max_ord_out;
    case TENZZA_DTYPE_I16:
        if (mn < -32768LL || mx > 32767LL) return false;
        min_ord_out = tenzza::expr::inlined::SignedOrderBits<uint16_t>(mn);
        max_ord_out = tenzza::expr::inlined::SignedOrderBits<uint16_t>(mx);
        return min_ord_out <= max_ord_out;
    case TENZZA_DTYPE_I32:
        if (mn < static_cast<int64_t>(INT32_MIN) || mx > static_cast<int64_t>(INT32_MAX)) {
            return false;
        }
        min_ord_out = tenzza::expr::inlined::SignedOrderBits<uint32_t>(mn);
        max_ord_out = tenzza::expr::inlined::SignedOrderBits<uint32_t>(mx);
        return min_ord_out <= max_ord_out;
    case TENZZA_DTYPE_I64:
        min_ord_out = tenzza::expr::inlined::SignedOrderBits<uint64_t>(mn);
        max_ord_out = tenzza::expr::inlined::SignedOrderBits<uint64_t>(mx);
        return min_ord_out <= max_ord_out;
    case TENZZA_DTYPE_U8:
        if (mn < 0LL || mx > 255LL) return false;
        min_ord_out = static_cast<uint64_t>(mn);
        max_ord_out = static_cast<uint64_t>(mx);
        return true;
    case TENZZA_DTYPE_U16:
        if (mn < 0LL || mx > 65535LL) return false;
        min_ord_out = static_cast<uint64_t>(mn);
        max_ord_out = static_cast<uint64_t>(mx);
        return true;
    case TENZZA_DTYPE_U32:
        if (mn < 0LL || mx > 0xFFFFFFFFLL) return false;
        min_ord_out = static_cast<uint64_t>(mn);
        max_ord_out = static_cast<uint64_t>(mx);
        return true;
    case TENZZA_DTYPE_U64:
        if (mn < 0LL) return false;
        min_ord_out = static_cast<uint64_t>(mn);
        max_ord_out = static_cast<uint64_t>(mx);
        return true;
    default:
        return false;
    }
}

// Resolves exact column-wide order-key domain [min_ord, max_ord] from resident GpuFixedCompCol /
// GpuFixedCol metadata (or BOOL type domain) to short-circuit DistinctFindIntDomainKernel.
bool TryLookupResidentIntDomainOrd(const GaggAggDesc &agg, uint64_t &min_ord_out,
                                   uint64_t &max_ord_out, bool &all_null_out,
                                   uint64_t &col_rows_out) {
    min_ord_out = 0ULL;
    max_ord_out = 0ULL;
    all_null_out = false;
    col_rows_out = 0ULL;
    if (agg.val_transform != TENZZA_AGG_VAL_IDENTITY ||
        agg.val_col.val_transform != TENZZA_AGG_VAL_IDENTITY ||
        agg.val_col.is_flex_varchar != 0u) {
        return false;
    }
    if (agg.val_col.dtype == TENZZA_DTYPE_BOOL) {
        min_ord_out = 0ULL;
        max_ord_out = 1ULL;
        col_rows_out = agg.val_col.row_count;
        return true;
    }
    if (agg.val_col.fixed_width == 0u || agg.val_col.data == nullptr ||
        !IsIntegerDType(agg.val_col.dtype)) {
        return false;
    }
    auto &store = tenzza::storage::internal::Store();
    tenzza::runtime::lock_order::ScopedLockLevel lock_guard(
        tenzza::runtime::lock_order::kStoreMu);
    std::shared_lock<std::shared_mutex> lk(store.mu);
    for (const auto &kv : store.cols) {
        const auto &entry = kv.second;
        if (!entry) continue;
        if (entry->layout == TENZZA_COL_FIXED_COMP && entry->fixed_comp &&
            entry->fixed_comp->total_rows >= agg.val_col.row_count &&
            (entry->fixed_comp->d_payload == agg.val_col.data ||
             (entry->fixed_comp->lazy_flat &&
              entry->fixed_comp->lazy_flat->d_data == agg.val_col.data))) {
            const auto &fc = *entry->fixed_comp;
            if (fc.num_segs > 0u && fc.h_segs.size() == fc.num_segs) {
                bool all_null = true;
                for (const auto &seg : fc.h_segs) {
                    if (seg.encoding != TENZZA_FIXED_SEG_CONST_ALL_NULL &&
                        seg.valid_kind != TENZZA_VALID_ALL_NULL) {
                        all_null = false;
                        break;
                    }
                }
                if (all_null) {
                    all_null_out = true;
                    col_rows_out = fc.total_rows;
                    return true;
                }
            }
            if (fc.has_minmax &&
                TryEncodeExactIntDomainOrd(agg.val_col.dtype, fc.min_val, fc.max_val, min_ord_out,
                                           max_ord_out)) {
                col_rows_out = fc.total_rows;
                return true;
            }
            return false;
        }
        if (entry->layout == TENZZA_COL_FIXED && entry->fixed &&
            entry->fixed->d_data == agg.val_col.data &&
            entry->fixed->rows >= agg.val_col.row_count) {
            const auto &fg = *entry->fixed;
            if (TryEncodeExactIntDomainOrd(agg.val_col.dtype, fg.min_val, fg.max_val, min_ord_out,
                                           max_ord_out)) {
                col_rows_out = fg.rows;
                return true;
            }
            return false;
        }
    }
    return false;
}


} // namespace

int32_t ComputeCountDistinctForGroups(hipStream_t stream, uint8_t *h_meta, const GaggAggDesc &agg,
                                      const uint64_t *d_global_filter,
                                      const uint32_t *d_row_ids_or_null,
                                      const uint32_t *d_row_gids, uint64_t num_rows,
                                      uint64_t num_groups, uint64_t *d_distinct_counts_out,
                                      ScratchBudgetTracker &tracker,
                                      const uint32_t *d_slot_gid_or_null) {
    if (num_groups == 0ULL) return TENZZA_AGG_OK;
    if (HipFail(hipMemsetAsync(d_distinct_counts_out, 0,
                               static_cast<size_t>(num_groups) * sizeof(uint64_t), stream))) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    if (num_rows == 0ULL) return TENZZA_AGG_OK;

    const int32_t hint = agg.distinct_tier_hint;
    const bool is_int_or_bool =
        IsIntegerDType(agg.val_col.dtype) || agg.val_col.dtype == TENZZA_DTYPE_BOOL ||
        agg.val_col.val_transform != TENZZA_AGG_VAL_IDENTITY;

    // Tier 0: Single-group LocalDict-only COUNT(DISTINCT) over weighted dictionary entries of an
    // all-LocalDict TENZZA_COL_VARCHAR_NATIVE_COMP column (avoids scanning 100M rows when ~1-2M entries!).
    if (num_groups == 1ULL && d_global_filter == nullptr && d_row_ids_or_null == nullptr &&
        d_row_gids == nullptr && agg.has_filter == 0u &&
        agg.val_transform == TENZZA_AGG_VAL_IDENTITY && hint != TENZZA_AGG_DISTINCT_SORT_DEDUP &&
        agg.val_col.is_flex_varchar == 1u && agg.host_vnative != nullptr &&
        agg.host_vnative->d_local_weights != nullptr && agg.host_vnative->num_segs > 0u &&
        agg.host_vnative->h_segs.size() == agg.host_vnative->num_segs &&
        agg.host_vnative->total_rows == num_rows) {
        const auto *vn = agg.host_vnative;
        if (tenzza::storage::IsSingleSegDictFsst(*vn)) {
            const auto &seg0 = vn->h_segs[0];
            if (seg0.valid_kind != TENZZA_VALID_ALL_NULL && seg0.num_entries > 1u) {
                const uint32_t g = std::min<uint32_t>(
                    kInsertMaxBlocks, std::max<uint32_t>(1u, GridBlocksFor(seg0.num_entries - 1u)));
                DistinctCountPositiveWeightsKernel<<<g, kBlockThreads, 0, stream>>>(
                    vn->d_local_weights + seg0.weights_off, seg0.num_entries, d_distinct_counts_out);
                if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
            return TENZZA_AGG_OK;
        }
        bool all_ld = true;
        uint64_t total_entries = 0ULL;
        std::vector<uint32_t> h_ld_prefix;
        h_ld_prefix.reserve(static_cast<size_t>(vn->num_segs) + 1u);
        h_ld_prefix.push_back(0u);
        for (uint32_t s = 0u; s < vn->num_segs; ++s) {
            const auto &seg = vn->h_segs[s];
            const bool is_dict_seg =
                tenzza::storage::IsDecodableDictSeg(seg, vn->d_fsst_syms, vn->d_fsst_slens);
            if (!is_dict_seg) {
                all_ld = false;
                break;
            }
            if (total_entries > 0x7FFFFFFFULL - static_cast<uint64_t>(seg.num_entries)) {
                all_ld = false;
                break;
            }
            total_entries += static_cast<uint64_t>(seg.num_entries);
            h_ld_prefix.push_back(static_cast<uint32_t>(total_entries));
        }
        if (all_ld && total_entries <= 67108864ULL) {
            if (total_entries == 0ULL) {
                return TENZZA_AGG_OK;
            }
            const int32_t cur_dev = QueryDistinctCurrentDevice();
            const auto &prof = tenzza::runtime::hw::GetGpuDeviceProfile(cur_dev);
            const uint64_t max_ld_bytes =
                (QueryDistinctSoftScratchCapBytes(cur_dev, prof, tracker) * 3ULL) / 4ULL;
            const uint64_t max_ld_cap =
                std::min<uint64_t>(134217728ULL, NextPow2(std::max<uint64_t>(256ULL, total_entries * 4ULL)));
            uint64_t ht_cap = NextPow2(std::max<uint64_t>(256ULL, total_entries * 2ULL));
            while (ht_cap > 256ULL &&
                   (ht_cap * sizeof(uint64_t) > max_ld_bytes ||
                    !tracker.CanReserve(ht_cap * sizeof(uint64_t) + 8192ULL))) {
                ht_cap >>= 1u;
            }
            DeviceBuf d_ld_prefix;
            DeviceBuf d_ctrl;
            const size_t pfx_bytes = h_ld_prefix.size() * sizeof(uint32_t);
            if (ht_cap * sizeof(uint64_t) <= max_ld_bytes &&
                tracker.CanReserve(ht_cap * sizeof(uint64_t) + AlignUp(pfx_bytes) + 4096ULL) &&
                d_ld_prefix.Alloc(pfx_bytes, &tracker) &&
                d_ctrl.Alloc(sizeof(uint32_t) * 2u, &tracker) &&
                StageH2DAsync(d_ld_prefix.ptr, h_ld_prefix.data(), pfx_bytes, stream)) {
                DeviceBuf d_entries;
                const auto vn_view = tenzza::storage::internal::MakeVNativeColView(*vn);
                const uint32_t ldgrid = std::min<uint32_t>(
                    kInsertMaxBlocks, std::max<uint32_t>(1u, GridBlocksFor(total_entries)));
                while (ht_cap <= max_ld_cap && ht_cap * sizeof(uint64_t) <= max_ld_bytes &&
                       tracker.CanReserve(ht_cap * sizeof(uint64_t))) {
                    if (!d_entries.Alloc(static_cast<size_t>(ht_cap) * sizeof(uint64_t), &tracker)) {
                        break;
                    }
                    if (HipFail(hipMemsetAsync(d_entries.ptr, 0xFF,
                                               static_cast<size_t>(ht_cap) * sizeof(uint64_t),
                                               stream)) ||
                        HipFail(hipMemsetAsync(d_ctrl.ptr, 0, sizeof(uint32_t) * 2u, stream)) ||
                        HipFail(hipMemsetAsync(d_distinct_counts_out, 0, sizeof(uint64_t), stream))) {
                        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                    }
                    const bool is_last = (ht_cap >= max_ld_cap) || ((ht_cap << 1u) > max_ld_cap) ||
                                         ((ht_cap << 1u) * sizeof(uint64_t) > max_ld_bytes);
                    const uint64_t max_probe =
                        is_last ? std::min<uint64_t>(ht_cap, 512ULL)
                                : std::min<uint64_t>(ht_cap, 128ULL);
                    DistinctLocalDictEntriesKernel<<<ldgrid, kBlockThreads, 0, stream>>>(
                        vn_view, vn->d_local_weights, d_ld_prefix.As<uint32_t>(), vn->num_segs,
                        static_cast<uint32_t>(total_entries), d_entries.As<uint64_t>(),
                        ht_cap - 1ULL, max_probe, d_distinct_counts_out, d_ctrl.As<uint32_t>());
                    uint32_t grow = 0u;
                    if (HipFail(hipGetLastError()) ||
                        HipFail(hipMemcpyAsync(h_meta, d_ctrl.ptr, sizeof(uint32_t),
                                               hipMemcpyDeviceToHost, stream)) ||
                        !SyncStream(stream)) {
                        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                    }
                    std::memcpy(&grow, h_meta, sizeof(uint32_t));
                    if (grow == 0u) return TENZZA_AGG_OK;
                    d_entries.Reset();
                    if (is_last) break;
                    ht_cap <<= 1u;
                }
                d_entries.Reset();
                if (HipFail(hipMemsetAsync(d_distinct_counts_out, 0, sizeof(uint64_t), stream))) {
                    return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                }
            }
        }
    }

    // Tier 0b: Filtered (G == 1), Small-G (2 <= G <= 64), and Single-Seg DICT_FSST Multi-G dedup.
    if ((num_groups <= 64ULL ||
         (agg.host_vnative != nullptr && tenzza::storage::IsSingleSegDictFsst(*agg.host_vnative))) &&
        agg.val_col.is_flex_varchar == 1u && agg.host_vnative != nullptr &&
        agg.val_transform == TENZZA_AGG_VAL_IDENTITY && hint != TENZZA_AGG_DISTINCT_SORT_DEDUP) {
        DeviceBuf d_ld_gids_tmp(stream);
        const uint32_t *d_ld_gids_ptr = d_row_gids;
        bool ld_gids_ok = true;
        if (d_slot_gid_or_null != nullptr && d_row_gids != nullptr && num_groups > 1ULL) {
            const size_t gbytes = static_cast<size_t>(num_rows) * sizeof(uint32_t);
            if (tracker.CanReserve(gbytes) && d_ld_gids_tmp.Alloc(gbytes, &tracker)) {
                const uint32_t rgrid = std::max<uint32_t>(1u, GridBlocksFor(num_rows));
                if (!LaunchMapSlotsToGids(stream, rgrid, d_row_gids, d_slot_gid_or_null, num_rows,
                                          d_ld_gids_tmp.As<uint32_t>())) {
                    return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                }
                d_ld_gids_ptr = d_ld_gids_tmp.As<uint32_t>();
            } else {
                ld_gids_ok = false;
            }
        }
        if (ld_gids_ok) {
            alignas(64) uint8_t ld_h_meta[1024];
            bool ld_done = false;
            const int32_t ld_rc = TryRunLocalDictBitsetDistinct(
                stream, ld_h_meta, agg, d_global_filter, d_row_ids_or_null, d_ld_gids_ptr,
                num_rows, num_groups, d_distinct_counts_out, tracker, ld_done);
            if (d_ld_gids_tmp.ptr != nullptr && !SyncAndReset(stream, d_ld_gids_tmp)) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
            if (ld_rc != TENZZA_AGG_OK) {
                (void)hipStreamSynchronize(stream);
                return ld_rc;
            }
            if (ld_done) return TENZZA_AGG_OK;
        }
    }

    // Tier 1: Universal Small-Domain Bitmask (64-bit / 256-bit) & General Dense Bitset.
    // Short-circuit the full-column DistinctFindIntDomainKernel scan whenever resident
    // GpuFixedCompCol / GpuFixedCol metadata (or BOOL type) already provides exact [min_ord, max_ord].
    if (is_int_or_bool &&
        (hint == TENZZA_AGG_DISTINCT_BITSET || hint == TENZZA_AGG_DISTINCT_AUTO)) {
        const uint64_t max_dom = (hint == TENZZA_AGG_DISTINCT_BITSET) ? 262144ULL : 16384ULL;
        struct DomOut {
            uint64_t min_ord;
            uint64_t max_ord;
            uint32_t has_any;
        };
        DomOut h_dom{};
        bool have_dom = false;
        bool skip_tier1 = false;

        uint64_t meta_min = 0ULL;
        uint64_t meta_max = 0ULL;
        uint64_t meta_col_rows = 0ULL;
        bool meta_all_null = false;
        if (TryLookupResidentIntDomainOrd(agg, meta_min, meta_max, meta_all_null, meta_col_rows)) {
            if (meta_all_null) return TENZZA_AGG_OK;
            const uint64_t meta_diff = meta_max - meta_min;
            if (meta_diff < max_dom) {
                h_dom.min_ord = meta_min;
                h_dom.max_ord = meta_max;
                h_dom.has_any = 1u;
                have_dom = true;
            } else if (d_global_filter == nullptr && agg.has_filter == 0u &&
                       d_row_ids_or_null == nullptr && d_row_gids == nullptr &&
                       meta_col_rows == num_rows) {
                skip_tier1 = true;
            }
        }
        if (!have_dom && !skip_tier1) {
            // Skip wasted domain scan in AUTO mode only on compressed 8-byte integer columns
            // (fixed_width == 8 is already proven wider than 32-bit by the column store).
            const bool skip_auto_bitset_domain =
                (hint == TENZZA_AGG_DISTINCT_AUTO) && (num_rows >= 65536ULL) &&
                (agg.val_col.fixed_width == 8u);
            if (skip_auto_bitset_domain) {
                skip_tier1 = true;
            }
        }
        if (!have_dom && !skip_tier1) {
            DeviceBuf d_dom;
            if (!d_dom.Alloc(sizeof(uint64_t) * 2u + sizeof(uint32_t), &tracker)) {
                return TENZZA_AGG_ERR_DEVICE_ALLOC;
            }
            auto *d_min = d_dom.As<uint64_t>();
            auto *d_max = d_min + 1u;
            auto *d_any = reinterpret_cast<uint32_t *>(d_min + 2u);
            if (HipFail(hipMemsetAsync(d_min, 0xFF, sizeof(uint64_t), stream)) ||
                HipFail(hipMemsetAsync(d_max, 0x00, sizeof(uint64_t) + sizeof(uint32_t), stream))) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
            const uint32_t grid =
                std::min<uint32_t>(1024u, std::max<uint32_t>(1u, GridBlocksFor(num_rows)));
            DistinctFindIntDomainKernel<<<grid, kBlockThreads, 0, stream>>>(
                agg, d_global_filter, d_row_ids_or_null, d_row_gids, num_rows, d_min, d_max, d_any,
                d_slot_gid_or_null);
            if (HipFail(hipGetLastError()) ||
                HipFail(hipMemcpyAsync(h_meta, d_min, sizeof(uint64_t) * 2u + sizeof(uint32_t),
                                       hipMemcpyDeviceToHost, stream)) ||
                !SyncStream(stream)) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
            std::memcpy(&h_dom.min_ord, h_meta, sizeof(uint64_t));
            std::memcpy(&h_dom.max_ord, h_meta + sizeof(uint64_t), sizeof(uint64_t));
            std::memcpy(&h_dom.has_any, h_meta + sizeof(uint64_t) * 2u, sizeof(uint32_t));
            if (h_dom.has_any == 0u) return TENZZA_AGG_OK;
            d_dom.Reset();
            have_dom = true;
        }

        const uint64_t diff = have_dom ? (h_dom.max_ord - h_dom.min_ord) : UINT64_MAX;
        // Universal 64-bit (span <= 63) & 256-bit (span <= 255) coalesced atomicOr bitmask paths:
        // handles arbitrary group counts (including tens of millions of groups) in 1 coalesced scan
        // + 1 __popcll finalize without radix partitioning or hash tables.
        if (have_dom && diff <= 255ULL && num_groups <= static_cast<uint64_t>(kInvalidGroupId)) {
            const int32_t cur_dev = QueryDistinctCurrentDevice();
            const auto &prof = tenzza::runtime::hw::GetGpuDeviceProfile(cur_dev);
            const uint64_t scratch_cap = QueryDistinctSoftScratchCapBytes(cur_dev, prof, tracker);
            const uint64_t bitmask_budget = std::min<uint64_t>(scratch_cap / 2ULL, 512ULL << 20);
            const bool fixed_direct =
                (agg.val_transform == TENZZA_AGG_VAL_IDENTITY &&
                 agg.val_col.val_transform == TENZZA_AGG_VAL_IDENTITY &&
                 agg.val_col.is_flex_varchar == 0u);
            const uint32_t ng32 = static_cast<uint32_t>(num_groups);
            const uint32_t sgrid = std::min<uint32_t>(
                kInsertMaxBlocks, std::max<uint32_t>(1u, GridBlocksFor(num_rows)));
            const uint32_t pgrid = std::max<uint32_t>(1u, GridBlocksFor(num_groups));
            if (diff <= 63ULL) {
                size_t mask_bytes = 0u;
                if (CheckedMul(static_cast<size_t>(num_groups), sizeof(uint64_t), mask_bytes) &&
                    mask_bytes <= bitmask_budget && tracker.CanReserve(mask_bytes)) {
                    DeviceBuf d_mask;
                    StreamSyncGuard dmask_guard;
                    if (d_mask.Alloc(mask_bytes, &tracker)) {
                        dmask_guard.Arm(stream);
                        if (HipFail(hipMemsetAsync(d_mask.ptr, 0, mask_bytes, stream))) {
                            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                        }
                        if (fixed_direct) {
                            DistinctBitmask64SetKernel<true><<<sgrid, kBlockThreads, 0, stream>>>(
                                agg, d_global_filter, d_row_ids_or_null, d_row_gids, num_rows, ng32,
                                h_dom.min_ord, d_mask.As<uint64_t>(), d_slot_gid_or_null);
                        } else {
                            DistinctBitmask64SetKernel<false><<<sgrid, kBlockThreads, 0, stream>>>(
                                agg, d_global_filter, d_row_ids_or_null, d_row_gids, num_rows, ng32,
                                h_dom.min_ord, d_mask.As<uint64_t>(), d_slot_gid_or_null);
                        }
                        DistinctBitmask64PopcountKernel<<<pgrid, kBlockThreads, 0, stream>>>(
                            d_mask.As<uint64_t>(), num_groups, d_distinct_counts_out);
                        if (HipFail(hipGetLastError()) || !SyncStream(stream)) {
                            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                        }
                        dmask_guard.Disarm();
                        return TENZZA_AGG_OK;
                    }
                }
            } else {
                size_t mask_bytes = 0u;
                if (CheckedMul(static_cast<size_t>(num_groups), 4u * sizeof(uint64_t), mask_bytes) &&
                    mask_bytes <= bitmask_budget && tracker.CanReserve(mask_bytes)) {
                    DeviceBuf d_mask;
                    StreamSyncGuard dmask_guard;
                    if (d_mask.Alloc(mask_bytes, &tracker)) {
                        dmask_guard.Arm(stream);
                        if (HipFail(hipMemsetAsync(d_mask.ptr, 0, mask_bytes, stream))) {
                            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                        }
                        if (fixed_direct) {
                            DistinctBitmask256SetKernel<true><<<sgrid, kBlockThreads, 0, stream>>>(
                                agg, d_global_filter, d_row_ids_or_null, d_row_gids, num_rows, ng32,
                                h_dom.min_ord, d_mask.As<uint64_t>(), d_slot_gid_or_null);
                        } else {
                            DistinctBitmask256SetKernel<false><<<sgrid, kBlockThreads, 0, stream>>>(
                                agg, d_global_filter, d_row_ids_or_null, d_row_gids, num_rows, ng32,
                                h_dom.min_ord, d_mask.As<uint64_t>(), d_slot_gid_or_null);
                        }
                        DistinctBitmask256PopcountKernel<<<pgrid, kBlockThreads, 0, stream>>>(
                            d_mask.As<uint64_t>(), num_groups, d_distinct_counts_out);
                        if (HipFail(hipGetLastError()) || !SyncStream(stream)) {
                            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                        }
                        dmask_guard.Disarm();
                        return TENZZA_AGG_OK;
                    }
                }
            }
        }

        const uint64_t live_bs_cap =
            QueryDistinctHardHeadroomBytes(QueryDistinctCurrentDevice(), tracker);
        const uint64_t max_bytes = std::min<uint64_t>(
            (hint == TENZZA_AGG_DISTINCT_BITSET) ? (64ULL << 20) : (8ULL << 20),
            live_bs_cap / 2ULL);
        if (have_dom && diff < max_dom) {
            const uint64_t domain = diff + 1ULL;
            const uint64_t wpg = (domain + 31ULL) >> 5u;
            size_t bit_bytes = 0u;
            if (CheckedMul(static_cast<size_t>(num_groups), static_cast<size_t>(wpg * 4ULL),
                           bit_bytes) &&
                bit_bytes <= max_bytes && tracker.CanReserve(bit_bytes)) {
                DeviceBuf d_bitset(stream);
                if (d_bitset.Alloc(bit_bytes, &tracker)) {
                    if (HipFail(hipMemsetAsync(d_bitset.ptr, 0, bit_bytes, stream))) {
                        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                    }
                    DistinctBitsetSetKernel<<<std::max<uint32_t>(1u, GridBlocksFor(num_rows)),
                                              kBlockThreads, 0, stream>>>(
                        agg, d_global_filter, d_row_ids_or_null, d_row_gids, num_rows,
                        h_dom.min_ord, wpg, d_bitset.As<uint32_t>(), d_slot_gid_or_null);
                    DistinctBitsetPopcountKernel<<<std::max<uint32_t>(1u, GridBlocksFor(num_groups)),
                                                   kBlockThreads, 0, stream>>>(
                        d_bitset.As<uint32_t>(), num_groups, wpg, d_distinct_counts_out);
                    if (HipFail(hipGetLastError()) || !SyncStream(stream)) {
                        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                    }
                    return TENZZA_AGG_OK;
                }
            }
        }
    }

    // Tier 1b: Global-Dictionary Bitset for TENZZA_COL_VARCHAR_DICT (O(1) code bitset, zero string reads!)
    if (agg.val_col.is_flex_varchar == 2u && agg.val_transform == TENZZA_AGG_VAL_IDENTITY &&
        hint != TENZZA_AGG_DISTINCT_SORT_DEDUP) {
        const uint64_t live_dict_bs_cap = std::min<uint64_t>(
            64ULL << 20, QueryDistinctHardHeadroomBytes(QueryDistinctCurrentDevice(), tracker) / 2ULL);
        const uint64_t domain = agg.val_col.byte_count + 1ULL;
        const uint64_t wpg = (domain + 31ULL) >> 5u;
        size_t bit_bytes = 0u;
        if (CheckedMul(static_cast<size_t>(num_groups), static_cast<size_t>(wpg * 4ULL), bit_bytes) &&
            bit_bytes <= live_dict_bs_cap && tracker.CanReserve(bit_bytes)) {
            DeviceBuf d_bitset(stream);
            if (d_bitset.Alloc(bit_bytes, &tracker)) {
                if (HipFail(hipMemsetAsync(d_bitset.ptr, 0, bit_bytes, stream))) {
                    return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                }
                DistinctDictBitsetSetKernel<<<std::max<uint32_t>(1u, GridBlocksFor(num_rows)),
                                              kBlockThreads, 0, stream>>>(
                    agg, d_global_filter, d_row_ids_or_null, d_row_gids, num_rows, wpg,
                    d_bitset.As<uint32_t>(), d_slot_gid_or_null);
                DistinctBitsetPopcountKernel<<<std::max<uint32_t>(1u, GridBlocksFor(num_groups)),
                                               kBlockThreads, 0, stream>>>(
                    d_bitset.As<uint32_t>(), num_groups, wpg, d_distinct_counts_out);
                if (HipFail(hipGetLastError()) || !SyncStream(stream)) {
                    return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                }
                return TENZZA_AGG_OK;
            }
        }
    }

    // Fast 1-pass L2/DRAM open-addressing hash-set distinct counter for small/medium group counts
    // (num_groups <= 65536). Overflow or G > 65536 / VARCHAR / I128 routes directly to our single-
    // scatter P-way L2-resident partitioned hash-distinct engine (zero aborted multi-scan loops).
    const bool many_groups = (num_groups > 65536ULL);
    if (hint != TENZZA_AGG_DISTINCT_SORT_DEDUP && !many_groups &&
        num_rows >= 65536ULL && num_rows < 0xFFFFFFFFULL &&
        agg.val_col.dtype != TENZZA_DTYPE_I128 &&
        agg.val_transform == TENZZA_AGG_VAL_IDENTITY) {
        const bool is_fixed64_val =
            (agg.val_col.is_flex_varchar == 0u) && (agg.val_col.data != nullptr) &&
            IsFixed64EncodableDType(agg.val_col.dtype);
        const bool use_inline_single = (num_groups == 1ULL) && is_fixed64_val;
        const bool use_inline_pair32 =
            (num_groups > 1ULL) && CanPackDistinctValAsU32(agg.val_col);
        const bool use_direct_fixed64 =
            !use_inline_single && !use_inline_pair32 && is_fixed64_val;

        const int32_t cur_dev = QueryDistinctCurrentDevice();
        const auto &prof = tenzza::runtime::hw::GetGpuDeviceProfile(cur_dev);
        const uint64_t total_b = prof.total_vram_bytes;
        const uint64_t max_ht_bytes =
            (QueryDistinctSoftScratchCapBytes(cur_dev, prof, tracker) * 3ULL) / 4ULL;
        const uint64_t pool_safe_bytes =
            std::min<uint64_t>(1024ULL << 20, std::max<uint64_t>(256ULL << 20, total_b / 24ULL));
        // For general VARCHAR (non-fixed64), limit 1-pass direct probe to an L2-resident table so
        // low-NDV strings finish in 1 pass while high-NDV strings fail fast into Mode-3 partitioned!
        const uint64_t capped_ht_bytes =
            is_fixed64_val ? std::min<uint64_t>(max_ht_bytes, pool_safe_bytes)
                           : std::min<uint64_t>(max_ht_bytes, prof.L2PartitionTargetBytes());
        const size_t slot_bytes = use_direct_fixed64 ? sizeof(DistinctSlot128) : sizeof(uint64_t);
        const uint64_t kMaxDirectDistinctCap =
            use_direct_fixed64 ? 134217728ULL : 268435456ULL;
        const uint64_t max_needed_cap =
            std::min<uint64_t>(kMaxDirectDistinctCap,
                               NextPow2(std::max<uint64_t>(4096ULL, num_rows * 2ULL)));
        // Skip doomed tiny 1-pass direct hash scan on large VARCHAR columns that already
        // declined Tier 0/0b (high-NDV / large dict / FSST) and route directly to Mode-3
        // partitioned. Keep low-cardinality global-dict and pure LocalDict columns on fast paths.
        bool vnative_has_fsst = false;
        if (agg.val_col.is_flex_varchar == 1u && agg.host_vnative != nullptr &&
            agg.host_vnative->h_segs.size() == agg.host_vnative->num_segs) {
            uint64_t df_total_entries = 0ULL;
            bool has_raw_fsst = false;
            bool has_any_df = false;
            for (uint32_t s = 0u; s < agg.host_vnative->num_segs; ++s) {
                const auto &seg = agg.host_vnative->h_segs[s];
                if (tenzza::storage::IsFsstFlatSeg(seg)) {
                    has_raw_fsst = true;
                    break;
                }
                if (tenzza::storage::IsDictFsstSeg(seg)) {
                    has_any_df = true;
                    df_total_entries += static_cast<uint64_t>(seg.num_entries);
                }
            }
            const bool compact_df_ok =
                has_any_df && !has_raw_fsst &&
                (agg.host_vnative->num_segs == 1u ||
                 df_total_entries <= 262144ULL ||
                 agg.val_col.d_flex != nullptr);
            vnative_has_fsst = has_raw_fsst || (has_any_df && !compact_df_ok);
        }
        const bool skip_direct_varchar_scan =
            !is_fixed64_val && (num_rows >= 1000000ULL) &&
            ((agg.val_col.is_flex_varchar == 1u && agg.host_vnative != nullptr &&
              (num_groups <= 64ULL || (vnative_has_fsst && num_rows >= 4000000ULL))) ||
             (capped_ht_bytes < (1ULL << 20)));
        bool skip_direct_fixed64_scan = false;
        uint64_t sampled_fixed64_ndv = 0ULL;
        bool have_fixed64_sample = false;
        if (is_fixed64_val && num_rows >= 2000000ULL) {
            Fixed64NdvSampleResult ndv_sample{};
            if (SampleFixed64DistinctNdv(stream, h_meta, agg, d_global_filter, d_row_ids_or_null,
                                         d_row_gids, num_rows, num_groups, tracker, ndv_sample,
                                         d_slot_gid_or_null)) {
                const uint64_t l2_direct_slots =
                    std::max<uint64_t>(262144ULL, prof.L2PartitionTargetBytes() / slot_bytes);
                if (ndv_sample.saturated != 0u ||
                    (ndv_sample.valid_count >= 256u &&
                     ndv_sample.unique_count * 5u >= ndv_sample.valid_count) ||
                    ndv_sample.est_ndv * 2ULL > l2_direct_slots) {
                    skip_direct_fixed64_scan = true;
                } else if (ndv_sample.valid_count >= 256u && ndv_sample.est_ndv > 0ULL) {
                    have_fixed64_sample = true;
                    sampled_fixed64_ndv = ndv_sample.est_ndv;
                }
            }
        }
        const uint64_t vc_cap_floor =
            (num_rows >= 1000000ULL) ? std::min<uint64_t>(num_rows / 8ULL, 2097152ULL) : 4096ULL;
        const uint64_t fixed64_init_target =
            have_fixed64_sample
                ? std::max<uint64_t>(
                      std::max<uint64_t>(4096ULL, num_groups * 2ULL),
                      std::min<uint64_t>(num_rows / 4ULL, sampled_fixed64_ndv * 4ULL))
                : std::max<uint64_t>(std::max<uint64_t>(4096ULL, num_rows / 4ULL), num_groups * 2ULL);
        const uint64_t init_target =
            is_fixed64_val
                ? fixed64_init_target
                : std::min<uint64_t>(capped_ht_bytes / slot_bytes,
                                     std::max<uint64_t>(vc_cap_floor, num_groups * 64ULL));
        uint64_t ht_cap = NextPow2(std::min<uint64_t>(init_target, 33554432ULL));
        while (ht_cap > 4096ULL &&
               (ht_cap * slot_bytes > capped_ht_bytes ||
                !tracker.CanReserve(ht_cap * slot_bytes + 4096ULL))) {
            ht_cap >>= 1u;
        }

        DeviceBuf d_ctrl;
        if (!skip_direct_varchar_scan && !skip_direct_fixed64_scan &&
            capped_ht_bytes >= ht_cap * slot_bytes &&
            tracker.CanReserve(ht_cap * slot_bytes + 4096ULL) &&
            d_ctrl.Alloc(sizeof(uint32_t) * 2u, &tracker)) {
            DeviceBuf d_entries;
            const uint32_t dgrid = std::min<uint32_t>(
                kInsertMaxBlocks, std::max<uint32_t>(1u, GridBlocksFor(num_rows)));
            const bool direct_u64 =
                (agg.val_col.has_nulls == 0u) &&
                (agg.val_col.dtype == TENZZA_DTYPE_I64 || agg.val_col.dtype == TENZZA_DTYPE_U64) &&
                (agg.val_col.fixed_width == 0u || agg.val_col.fixed_width == 8u);
            while (ht_cap <= max_needed_cap && ht_cap * slot_bytes <= capped_ht_bytes &&
                   tracker.CanReserve(ht_cap * slot_bytes)) {
                if (!d_entries.Alloc(static_cast<size_t>(ht_cap) * slot_bytes, &tracker)) {
                    break;
                }
                if (HipFail(hipMemsetAsync(d_entries.ptr, 0xFF,
                                           static_cast<size_t>(ht_cap) * slot_bytes,
                                           stream)) ||
                    HipFail(hipMemsetAsync(d_ctrl.ptr, 0, sizeof(uint32_t) * 2u, stream)) ||
                    HipFail(hipMemsetAsync(d_distinct_counts_out, 0,
                                           static_cast<size_t>(num_groups) * sizeof(uint64_t),
                                           stream))) {
                    return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                }
                const bool is_last_try =
                    !is_fixed64_val || (ht_cap >= max_needed_cap) ||
                    ((ht_cap << 1u) > max_needed_cap) ||
                    ((ht_cap << 1u) * slot_bytes > capped_ht_bytes);
                const uint64_t max_probe =
                    (use_direct_fixed64 || use_inline_single)
                        ? (is_last_try ? std::min<uint64_t>(ht_cap, 512ULL)
                                       : std::min<uint64_t>(ht_cap, 256ULL))
                        : std::min<uint64_t>(ht_cap, 128ULL);
                if (use_inline_single) {
                    if (direct_u64) {
                        DistinctInline64SingleGroupKernel<true><<<dgrid, kBlockThreads, 0, stream>>>(
                            agg, d_global_filter, d_row_ids_or_null, d_row_gids, num_rows,
                            d_entries.As<uint64_t>(), ht_cap - 1ULL, max_probe,
                            d_distinct_counts_out, d_ctrl.As<uint32_t>(), d_slot_gid_or_null);
                    } else {
                        DistinctInline64SingleGroupKernel<false><<<dgrid, kBlockThreads, 0, stream>>>(
                            agg, d_global_filter, d_row_ids_or_null, d_row_gids, num_rows,
                            d_entries.As<uint64_t>(), ht_cap - 1ULL, max_probe,
                            d_distinct_counts_out, d_ctrl.As<uint32_t>(), d_slot_gid_or_null);
                    }
                } else if (use_inline_pair32) {
                    DistinctInline64GroupVal32Kernel<<<dgrid, kBlockThreads, 0, stream>>>(
                        agg, d_global_filter, d_row_ids_or_null, d_row_gids, num_rows,
                        static_cast<uint32_t>(num_groups), d_entries.As<uint64_t>(), ht_cap - 1ULL,
                        max_probe, d_distinct_counts_out, d_ctrl.As<uint32_t>(),
                        d_slot_gid_or_null);
                } else if (use_direct_fixed64) {
                    if (direct_u64) {
                        DistinctDirectFixed64HashKernel<true, false>
                            <<<dgrid, kBlockThreads, 0, stream>>>(
                                agg, d_global_filter, d_row_ids_or_null, d_row_gids, num_rows,
                                static_cast<uint32_t>(num_groups), d_entries.As<DistinctSlot128>(),
                                ht_cap - 1ULL, max_probe, d_distinct_counts_out,
                                d_ctrl.As<uint32_t>(), 0u, 0u, InlineKeyGidLookup{},
                                d_slot_gid_or_null);
                    } else {
                        DistinctDirectFixed64HashKernel<false, false>
                            <<<dgrid, kBlockThreads, 0, stream>>>(
                                agg, d_global_filter, d_row_ids_or_null, d_row_gids, num_rows,
                                static_cast<uint32_t>(num_groups), d_entries.As<DistinctSlot128>(),
                                ht_cap - 1ULL, max_probe, d_distinct_counts_out,
                                d_ctrl.As<uint32_t>(), 0u, 0u, InlineKeyGidLookup{},
                                d_slot_gid_or_null);
                    }
                } else {
                    DistinctDirectLowGHashKernel<<<dgrid, kBlockThreads, 0, stream>>>(
                        agg, d_global_filter, d_row_ids_or_null, d_row_gids, num_rows,
                        static_cast<uint32_t>(num_groups), d_entries.As<uint64_t>(), ht_cap - 1ULL,
                        max_probe, d_distinct_counts_out, d_ctrl.As<uint32_t>(),
                        d_slot_gid_or_null);
                }
                uint32_t grow = 0u;
                if (HipFail(hipGetLastError()) ||
                    HipFail(hipMemcpyAsync(h_meta, d_ctrl.ptr, sizeof(uint32_t),
                                           hipMemcpyDeviceToHost, stream)) ||
                    !SyncStream(stream)) {
                    return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                }
                std::memcpy(&grow, h_meta, sizeof(uint32_t));
                if (grow == 0u) return TENZZA_AGG_OK;
                if (is_last_try) {
                    // For direct fixed64, reuse the pooled buffer across 2 (or 4) independent
                    // hash-bit partitions instead of spilling or allocating > pool cap.
                    if (use_direct_fixed64 && d_entries.ptr != nullptr) {
                        for (uint32_t num_parts : {2u, 4u}) {
                            if (HipFail(hipMemsetAsync(
                                    d_distinct_counts_out, 0,
                                    static_cast<size_t>(num_groups) * sizeof(uint64_t), stream))) {
                                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                            }
                            bool parts_ok = true;
                            for (uint32_t pid = 0u; pid < num_parts; ++pid) {
                                if (HipFail(hipMemsetAsync(d_entries.ptr, 0xFF,
                                                           static_cast<size_t>(ht_cap) * slot_bytes,
                                                           stream)) ||
                                    HipFail(hipMemsetAsync(d_ctrl.ptr, 0, sizeof(uint32_t) * 2u,
                                                           stream))) {
                                    return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                                }
                                if (direct_u64) {
                                    DistinctDirectFixed64HashKernel<true, true>
                                        <<<dgrid, kBlockThreads, 0, stream>>>(
                                            agg, d_global_filter, d_row_ids_or_null, d_row_gids,
                                            num_rows, static_cast<uint32_t>(num_groups),
                                            d_entries.As<DistinctSlot128>(), ht_cap - 1ULL,
                                            std::min<uint64_t>(ht_cap, 512ULL),
                                            d_distinct_counts_out, d_ctrl.As<uint32_t>(),
                                            num_parts - 1u, pid, InlineKeyGidLookup{},
                                            d_slot_gid_or_null);
                                } else {
                                    DistinctDirectFixed64HashKernel<false, true>
                                        <<<dgrid, kBlockThreads, 0, stream>>>(
                                            agg, d_global_filter, d_row_ids_or_null, d_row_gids,
                                            num_rows, static_cast<uint32_t>(num_groups),
                                            d_entries.As<DistinctSlot128>(), ht_cap - 1ULL,
                                            std::min<uint64_t>(ht_cap, 512ULL),
                                            d_distinct_counts_out, d_ctrl.As<uint32_t>(),
                                            num_parts - 1u, pid, InlineKeyGidLookup{},
                                            d_slot_gid_or_null);
                                }
                                uint32_t pgrow = 0u;
                                if (HipFail(hipGetLastError()) ||
                                    HipFail(hipMemcpyAsync(h_meta, d_ctrl.ptr, sizeof(uint32_t),
                                                           hipMemcpyDeviceToHost, stream)) ||
                                    !SyncStream(stream)) {
                                    return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                                }
                                std::memcpy(&pgrow, h_meta, sizeof(uint32_t));
                                if (pgrow != 0u) {
                                    parts_ok = false;
                                    break;
                                }
                            }
                            if (parts_ok) return TENZZA_AGG_OK;
                        }
                    }
                    d_entries.Reset();
                    break;
                }
                d_entries.Reset();
                const uint64_t next_cap = ht_cap << 1u;
                if (next_cap <= ht_cap) break;
                ht_cap = next_cap;
            }
            d_entries.Reset();
            if (HipFail(hipMemsetAsync(d_distinct_counts_out, 0,
                                       static_cast<size_t>(num_groups) * sizeof(uint64_t),
                                       stream))) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
        }
    }

    if (hint != TENZZA_AGG_DISTINCT_SORT_DEDUP && num_rows >= 16384ULL) {
        bool done = false;
        const int32_t rc = TryRunFastPartitionedDistinct(
            stream, h_meta, agg, d_global_filter, d_row_ids_or_null, d_row_gids, num_rows,
            num_groups, d_distinct_counts_out, tracker, done, d_slot_gid_or_null);
        if (rc != TENZZA_AGG_OK || done) return rc;
    }
    DeviceBuf d_val_rows;
    DeviceBuf d_val_gids;
    DeviceBuf d_val_cnt;
    if (!d_val_rows.Alloc(static_cast<size_t>(num_rows) * sizeof(uint32_t), &tracker) ||
        !d_val_gids.Alloc(static_cast<size_t>(num_rows) * sizeof(uint32_t), &tracker) ||
        !d_val_cnt.Alloc(sizeof(uint32_t), &tracker)) {
        return TENZZA_AGG_ERR_DEVICE_ALLOC;
    }
    if (HipFail(hipMemsetAsync(d_val_cnt.ptr, 0, sizeof(uint32_t), stream))) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    DistinctCompactValidKernel<<<std::max<uint32_t>(1u, GridBlocksFor(num_rows)), kBlockThreads, 0,
                                 stream>>>(
        agg, d_global_filter, d_row_ids_or_null, d_row_gids, num_rows, d_val_rows.As<uint32_t>(),
        d_val_gids.As<uint32_t>(), d_val_cnt.As<uint32_t>(), d_slot_gid_or_null);
    uint32_t vcnt = 0u;
    if (HipFail(hipGetLastError()) ||
        HipFail(hipMemcpyAsync(h_meta, d_val_cnt.ptr, sizeof(uint32_t), hipMemcpyDeviceToHost,
                               stream)) ||
        !SyncStream(stream)) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    std::memcpy(&vcnt, h_meta, sizeof(uint32_t));
    if (vcnt == 0u) return TENZZA_AGG_OK;

    const bool use_sort =
        (hint == TENZZA_AGG_DISTINCT_SORT_DEDUP) ||
        (hint == TENZZA_AGG_DISTINCT_AUTO && static_cast<uint64_t>(vcnt) > 2000000ULL);

    // Tier 2: Per-Group Lock-Free Composite Hash (GROUP_HASH)
    if (!use_sort) {
        const uint64_t live_t2_cap =
            QueryDistinctHardHeadroomBytes(QueryDistinctCurrentDevice(), tracker);
        uint64_t ht_cap = NextPow2(std::max<uint64_t>(64ULL, static_cast<uint64_t>(vcnt) * 2ULL));
        DeviceBuf d_entries(stream);
        DeviceBuf d_grow(stream);
        if (d_grow.Alloc(sizeof(uint32_t), &tracker)) {
            for (;;) {
                size_t ent_bytes = 0u;
                if (!CheckedMul(static_cast<size_t>(ht_cap), sizeof(uint64_t), ent_bytes) ||
                    static_cast<uint64_t>(ent_bytes) > live_t2_cap ||
                    !d_entries.Alloc(ent_bytes, &tracker)) {
                    // Gracefully fall through to Tier 3 SORT_DEDUP without triggering eviction.
                    break;
                }
                if (HipFail(hipMemsetAsync(d_entries.ptr, 0xFF, ent_bytes, stream)) ||
                    HipFail(hipMemsetAsync(d_grow.ptr, 0, sizeof(uint32_t), stream)) ||
                    HipFail(hipMemsetAsync(d_distinct_counts_out, 0,
                                           static_cast<size_t>(num_groups) * sizeof(uint64_t),
                                           stream))) {
                    return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                }
                const uint64_t max_probe = std::min<uint64_t>(ht_cap, 256ULL);
                DistinctGroupHashKernel<<<std::max<uint32_t>(1u, GridBlocksFor(vcnt)), kBlockThreads,
                                          0, stream>>>(
                    agg.val_col, d_val_rows.As<uint32_t>(), d_val_gids.As<uint32_t>(), vcnt,
                    d_entries.As<uint64_t>(), ht_cap - 1ULL, max_probe, d_distinct_counts_out,
                    d_grow.As<uint32_t>());
                uint32_t grow = 0u;
                if (HipFail(hipGetLastError()) ||
                    HipFail(hipMemcpyAsync(h_meta, d_grow.ptr, sizeof(uint32_t),
                                           hipMemcpyDeviceToHost, stream)) ||
                    !SyncStream(stream)) {
                    return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                }
                std::memcpy(&grow, h_meta, sizeof(uint32_t));
                if (grow == 0u) return TENZZA_AGG_OK;
                d_entries.Reset();
                const uint64_t next_cap = ht_cap << 1u;
                if (next_cap <= ht_cap) break;
                ht_cap = next_cap;
            }
            d_entries.Reset();
            if (HipFail(hipMemsetAsync(d_distinct_counts_out, 0,
                                       static_cast<size_t>(num_groups) * sizeof(uint64_t),
                                       stream))) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
        }
    }

    // Tier 3: Composite (group_id, canonical_value) Sort-Dedup (SORT_DEDUP, DoubleBuffer)
    const size_t vn = static_cast<size_t>(vcnt);
    DeviceBuf d_sorted_idx(stream);
    DeviceBuf d_idx_mid(stream);
    if (!d_sorted_idx.Alloc(vn * sizeof(uint32_t), &tracker)) return TENZZA_AGG_ERR_DEVICE_ALLOC;
    const uint32_t vgrid = std::max<uint32_t>(1u, GridBlocksFor(vn));
    const uint32_t *d_final_sorted_idx = d_sorted_idx.As<uint32_t>();

    if (!IsRowIdMinMaxCol(agg.val_col)) {
        // Same stream: skip pass-2 RadixSortPairs on gids completely when num_groups == 1.
        const unsigned int gid_end_bit = DistinctBitsForCount(num_groups);
        DeviceBuf d_ord_in(stream), d_ord_out(stream);
        size_t t1 = 0u, t2 = 0u;
        int ksel1 = 0, vsel1 = 0, ksel2 = 0, vsel2 = 0;
        if (HipFail(tenzza::runtime::prim::RadixSortPairsBitsDoubleBuffer<uint64_t, uint32_t>(
                nullptr, t1, static_cast<uint64_t *>(nullptr), static_cast<uint64_t *>(nullptr),
                static_cast<uint32_t *>(nullptr), static_cast<uint32_t *>(nullptr), ksel1, vsel1,
                vn, false, 0u, 64u, nullptr)) ||
            (num_groups > 1ULL &&
             HipFail(tenzza::runtime::prim::RadixSortPairsBitsDoubleBuffer<uint32_t, uint32_t>(
                 nullptr, t2, static_cast<uint32_t *>(nullptr), static_cast<uint32_t *>(nullptr),
                 static_cast<uint32_t *>(nullptr), static_cast<uint32_t *>(nullptr), ksel2, vsel2,
                 vn, false, 0u, gid_end_bit, nullptr)))) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        DeviceBuf d_tmp(stream);
        if (!d_ord_in.Alloc(vn * sizeof(uint64_t), &tracker) ||
            !d_ord_out.Alloc(vn * sizeof(uint64_t), &tracker) ||
            !d_idx_mid.Alloc(vn * sizeof(uint32_t), &tracker) ||
            !d_tmp.Alloc(std::max<size_t>(kScratchAlign, std::max(t1, t2)), &tracker)) {
            return TENZZA_AGG_ERR_DEVICE_ALLOC;
        }
        if (num_groups == 1ULL) {
            DistinctExtractOrdKeysKernel<<<vgrid, kBlockThreads, 0, stream>>>(
                agg.val_col, d_val_rows.As<uint32_t>(), vn, d_ord_in.As<uint64_t>(),
                d_idx_mid.As<uint32_t>());
            size_t st1 = d_tmp.bytes;
            ksel1 = 0;
            vsel1 = 0;
            if (HipFail(tenzza::runtime::prim::RadixSortPairsBitsDoubleBuffer<uint64_t, uint32_t>(
                    d_tmp.ptr, st1, d_ord_in.As<uint64_t>(), d_ord_out.As<uint64_t>(),
                    d_idx_mid.As<uint32_t>(), d_sorted_idx.As<uint32_t>(), ksel1, vsel1, vn, false,
                    0u, 64u, stream))) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
            d_final_sorted_idx =
                (vsel1 == 0) ? d_idx_mid.As<uint32_t>() : d_sorted_idx.As<uint32_t>();
        } else {
            DistinctExtractOrdKeysKernel<<<vgrid, kBlockThreads, 0, stream>>>(
                agg.val_col, d_val_rows.As<uint32_t>(), vn, d_ord_in.As<uint64_t>(),
                d_sorted_idx.As<uint32_t>());
            size_t st1 = d_tmp.bytes;
            ksel1 = 0;
            vsel1 = 0;
            if (HipFail(tenzza::runtime::prim::RadixSortPairsBitsDoubleBuffer<uint64_t, uint32_t>(
                    d_tmp.ptr, st1, d_ord_in.As<uint64_t>(), d_ord_out.As<uint64_t>(),
                    d_sorted_idx.As<uint32_t>(), d_idx_mid.As<uint32_t>(), ksel1, vsel1, vn, false,
                    0u, 64u, stream))) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
            const uint32_t *d_idx_p1 =
                (vsel1 == 0) ? d_sorted_idx.As<uint32_t>() : d_idx_mid.As<uint32_t>();
            GatherU32Kernel<<<vgrid, kBlockThreads, 0, stream>>>(
                d_val_gids.As<uint32_t>(), d_idx_p1, vn, d_ord_in.As<uint32_t>());
            size_t st2 = d_tmp.bytes;
            ksel2 = 0;
            vsel2 = vsel1;
            if (HipFail(tenzza::runtime::prim::RadixSortPairsBitsDoubleBuffer<uint32_t, uint32_t>(
                    d_tmp.ptr, st2, d_ord_in.As<uint32_t>(), d_ord_out.As<uint32_t>(),
                    d_sorted_idx.As<uint32_t>(), d_idx_mid.As<uint32_t>(), ksel2, vsel2, vn, false,
                    0u, gid_end_bit, stream))) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
            d_final_sorted_idx =
                (vsel2 == 0) ? d_sorted_idx.As<uint32_t>() : d_idx_mid.As<uint32_t>();
        }
    } else {
        // I128 / VARCHAR composite merge sort.
        FillArangeU32Kernel<<<vgrid, kBlockThreads, 0, stream>>>(d_sorted_idx.As<uint32_t>(), vn);
        DeviceBuf d_dummy(stream);
        if (!d_dummy.Alloc(vn * sizeof(uint8_t), &tracker)) return TENZZA_AGG_ERR_DEVICE_ALLOC;
        DistinctCompositeLess cmp{agg.val_col, d_val_rows.As<uint32_t>(), d_val_gids.As<uint32_t>()};
        size_t tmp_b = 0u;
        if (HipFail(tenzza::runtime::prim::MergeSortPairs(nullptr, tmp_b, d_sorted_idx.As<uint32_t>(),
                                                  d_dummy.As<uint8_t>(), vn, cmp, nullptr))) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        DeviceBuf d_tmp(stream);
        if (!d_tmp.Alloc(std::max<size_t>(kScratchAlign, tmp_b), &tracker)) {
            return TENZZA_AGG_ERR_DEVICE_ALLOC;
        }
        size_t exec_b = d_tmp.bytes;
        if (HipFail(tenzza::runtime::prim::MergeSortPairs(d_tmp.ptr, exec_b, d_sorted_idx.As<uint32_t>(),
                                                  d_dummy.As<uint8_t>(), vn, cmp, stream))) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
    }

    const uint32_t cgrid = std::min<uint32_t>(kInsertMaxBlocks, vgrid);
    DistinctCountSortedKernel<<<cgrid, kBlockThreads, 0, stream>>>(
        agg.val_col, d_val_rows.As<uint32_t>(), d_val_gids.As<uint32_t>(), d_final_sorted_idx, vn,
        num_groups, d_distinct_counts_out);
    if (HipFail(hipGetLastError()) || !SyncStream(stream)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    return TENZZA_AGG_OK;
}


bool LaunchMaterializeInlineKeyGids(hipStream_t stream, uint32_t grid,
                                    const InlineKeyGidLookup &lk, const uint64_t *global_filter,
                                    const uint32_t *d_row_ids_or_null, uint64_t num_rows,
                                    uint32_t *d_row_gids_out) {
    MaterializeInlineKeyGidsKernel<<<grid, kBlockThreads, 0, stream>>>(
        lk, global_filter, d_row_ids_or_null, num_rows, d_row_gids_out);
    return !HipFail(hipGetLastError());
}

bool LaunchFillArangeU32(hipStream_t stream, uint32_t grid, uint32_t *dst, uint64_t n) {
    FillArangeU32Kernel<<<grid, kBlockThreads, 0, stream>>>(dst, n);
    return !HipFail(hipGetLastError());
}

bool LaunchGatherU32(hipStream_t stream, uint32_t grid, const uint32_t *src, const uint32_t *idx,
                     uint64_t n, uint32_t *dst) {
    GatherU32Kernel<<<grid, kBlockThreads, 0, stream>>>(src, idx, n, dst);
    return !HipFail(hipGetLastError());
}

} // namespace tenzza::agg
