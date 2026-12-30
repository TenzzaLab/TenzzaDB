// SPDX-License-Identifier: Apache-2.0
// Host SoA buffer sizing, A7 order comparator, and cross-TU entry point declarations.
#pragma once

#include "ops/agg/agg_local_combiner.hpp"
#include "common/semantics/exact_avg.hpp"
#include "runtime/memory_arbitrator.hpp"

namespace tenzza::agg {

// ---------------------------------------------------------------------------
// Host SoA Buffer Sizing & Initialization Helpers
// ---------------------------------------------------------------------------

inline size_t EstimateAggSoaBytes(const GaggAggSet &aggs, uint64_t num_groups,
                                  bool alloc_welford = false, bool skip_distinct = false) {
    if (num_groups == 0ULL) return kScratchAlign;
    size_t total = 0u;
    const size_t g = static_cast<size_t>(num_groups);
    for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
        const GaggAggDesc &ad = aggs.aggs[a];
        if (skip_distinct && ad.agg_op == TENZZA_AGG_OP_COUNT_DISTINCT) continue;
        switch (ad.agg_op) {
        case TENZZA_AGG_OP_COUNT_STAR:
        case TENZZA_AGG_OP_COUNT:
        case TENZZA_AGG_OP_COUNT_DISTINCT:
            total += AlignUp(g * sizeof(uint64_t));
            break;
        case TENZZA_AGG_OP_SUM_I128:
            total += 4u * AlignUp(g * sizeof(uint64_t));
            break;
        case TENZZA_AGG_OP_SUM_F64:
            total += AlignUp(g * sizeof(double)) + AlignUp(g * sizeof(uint64_t));
            break;
        case TENZZA_AGG_OP_AVG:
            if (ad.is_int_avg != 0u) total += 4u * AlignUp(g * sizeof(uint64_t));
            else total += AlignUp(g * sizeof(double)) + AlignUp(g * sizeof(uint64_t));
            break;
        case TENZZA_AGG_OP_MIN:
        case TENZZA_AGG_OP_MAX:
            if (IsVarcharMinMaxAgg(ad)) {
                total += AlignUp(g * sizeof(uint32_t)) + 4u * AlignUp(g * sizeof(uint64_t));
            } else if (IsRowIdMinMaxCol(ad.val_col)) {
                total += AlignUp(g * sizeof(uint32_t));
            } else {
                total += 2u * AlignUp(g * sizeof(uint64_t));
            }
            break;
        case TENZZA_AGG_OP_VAR_SAMP:
        case TENZZA_AGG_OP_VAR_POP:
        case TENZZA_AGG_OP_STDDEV_SAMP:
        case TENZZA_AGG_OP_STDDEV_POP:
            if (alloc_welford) {
                total += AlignUp(g * sizeof(WelfordState));
            } else {
                total += AlignUp(g * sizeof(uint64_t)) + 3u * AlignUp(g * sizeof(double));
            }
            break;
        default:
            break;
        }
    }
    return total + kScratchAlign;
}

inline bool AllocAndInitAggSoa(const GaggAggSet &aggs, uint64_t num_groups, BumpAlloc &ba,
                               hipStream_t stream, AggSoaSet &soa_out, bool alloc_welford = false,
                               bool skip_distinct = false) {
    soa_out = AggSoaSet{};
    const size_t g = static_cast<size_t>(num_groups);
    if (g == 0u) return true;

    // Pass 1: bump-allocate all 0x00-initialized SoA slices contiguously -> single hipMemsetAsync.
    const size_t z_start = ba.off;
    for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
        const GaggAggDesc &ad = aggs.aggs[a];
        if (skip_distinct && ad.agg_op == TENZZA_AGG_OP_COUNT_DISTINCT) continue;
        AggSoaPtrs &p = soa_out.ptrs[a];
        switch (ad.agg_op) {
        case TENZZA_AGG_OP_COUNT_STAR:
        case TENZZA_AGG_OP_COUNT:
        case TENZZA_AGG_OP_COUNT_DISTINCT:
            p.u64_a = ba.Alloc<uint64_t>(g);
            if (!p.u64_a) return false;
            break;
        case TENZZA_AGG_OP_SUM_I128:
            p.u64_a = ba.Alloc<uint64_t>(g);
            p.u64_b = ba.Alloc<uint64_t>(g);
            p.u64_c = ba.Alloc<uint64_t>(g);
            p.u64_d = ba.Alloc<uint64_t>(g);
            if (!p.u64_a || !p.u64_b || !p.u64_c || !p.u64_d) return false;
            break;
        case TENZZA_AGG_OP_SUM_F64:
            p.f64_a = ba.Alloc<double>(g);
            p.u64_b = ba.Alloc<uint64_t>(g);
            if (!p.f64_a || !p.u64_b) return false;
            break;
        case TENZZA_AGG_OP_AVG:
            if (ad.is_int_avg != 0u) {
                p.u64_a = ba.Alloc<uint64_t>(g);
                p.u64_b = ba.Alloc<uint64_t>(g);
                p.u64_c = ba.Alloc<uint64_t>(g);
                p.u64_d = ba.Alloc<uint64_t>(g);
                if (!p.u64_a || !p.u64_b || !p.u64_c || !p.u64_d) return false;
            } else {
                p.f64_a = ba.Alloc<double>(g);
                p.u64_b = ba.Alloc<uint64_t>(g);
                if (!p.f64_a || !p.u64_b) return false;
            }
            break;
        case TENZZA_AGG_OP_MIN:
        case TENZZA_AGG_OP_MAX:
            if (IsVarcharMinMaxAgg(ad)) {
                if (ad.agg_op == TENZZA_AGG_OP_MAX) {
                    p.u64_a = ba.Alloc<uint64_t>(g);
                    p.u64_b = ba.Alloc<uint64_t>(g);
                    p.u64_c = ba.Alloc<uint64_t>(g);
                    if (!p.u64_a || !p.u64_b || !p.u64_c) return false;
                }
                p.u64_d = ba.Alloc<uint64_t>(g);
                if (!p.u64_d) return false;
            } else if (!IsRowIdMinMaxCol(ad.val_col)) {
                if (ad.agg_op == TENZZA_AGG_OP_MAX) {
                    p.u64_a = ba.Alloc<uint64_t>(g);
                    if (!p.u64_a) return false;
                }
                p.u64_b = ba.Alloc<uint64_t>(g);
                if (!p.u64_b) return false;
            }
            break;
        case TENZZA_AGG_OP_VAR_SAMP:
        case TENZZA_AGG_OP_VAR_POP:
        case TENZZA_AGG_OP_STDDEV_SAMP:
        case TENZZA_AGG_OP_STDDEV_POP:
            if (alloc_welford) {
                p.wf = ba.Alloc<WelfordState>(g);
                if (!p.wf) return false;
            } else {
                p.u64_b = ba.Alloc<uint64_t>(g);
                p.f64_a = ba.Alloc<double>(g);
                p.f64_b = ba.Alloc<double>(g);
                p.f64_c = ba.Alloc<double>(g);
                if (!p.u64_b || !p.f64_a || !p.f64_b || !p.f64_c) return false;
            }
            break;
        default:
            return false;
        }
    }
    const size_t z_end = ba.off;
    if (z_end > z_start && HipFail(hipMemsetAsync(ba.base + z_start, 0x00, z_end - z_start, stream))) {
        return false;
    }

    // Pass 2: bump-allocate all 0xFF-initialized SoA slices contiguously -> single hipMemsetAsync.
    const size_t ff_start = ba.off;
    for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
        const GaggAggDesc &ad = aggs.aggs[a];
        if (skip_distinct && ad.agg_op == TENZZA_AGG_OP_COUNT_DISTINCT) continue;
        AggSoaPtrs &p = soa_out.ptrs[a];
        if (ad.agg_op == TENZZA_AGG_OP_MIN || ad.agg_op == TENZZA_AGG_OP_MAX) {
            if (IsVarcharMinMaxAgg(ad)) {
                p.row_id = ba.Alloc<uint32_t>(g);
                if (!p.row_id) return false;
                if (ad.agg_op == TENZZA_AGG_OP_MIN) {
                    p.u64_a = ba.Alloc<uint64_t>(g);
                    p.u64_b = ba.Alloc<uint64_t>(g);
                    p.u64_c = ba.Alloc<uint64_t>(g);
                    if (!p.u64_a || !p.u64_b || !p.u64_c) return false;
                }
            } else if (IsRowIdMinMaxCol(ad.val_col)) {
                p.row_id = ba.Alloc<uint32_t>(g);
                if (!p.row_id) return false;
            } else if (ad.agg_op == TENZZA_AGG_OP_MIN) {
                p.u64_a = ba.Alloc<uint64_t>(g);
                if (!p.u64_a) return false;
            }
        }
    }
    const size_t ff_end = ba.off;
    if (ff_end > ff_start &&
        HipFail(hipMemsetAsync(ba.base + ff_start, 0xFF, ff_end - ff_start, stream))) {
        return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// Cross-TU Entry Points (grouped_agg_fast_smem / hash_partition / sort_bloom_special)
// ---------------------------------------------------------------------------

// Provided by grouped_agg_fast_smem.hip:
int32_t MaterializeFinalOutputs(hipStream_t stream, uint8_t *h_meta,
                                const GaggResolvedContext &ctx, uint64_t out_groups,
                                const uint32_t *d_rep_rows, const AggSoaSet &soa,
                                const uint32_t *d_selected_gids_or_null, bool use_welford_soa,
                                TenzzaAggResultDesc *result, ScratchBudgetTracker &tracker,
                                const uint32_t *d_extra_overflow_or_null = nullptr,
                                const InlineKeyMaterializeView *inline_keys_or_null = nullptr,
                                int32_t skip_key_idx = -1);

int32_t GatherSingleColumnByRowIds(hipStream_t stream, uint8_t *h_meta, const GaggDeviceCol &src,
                                   const uint32_t *d_row_ids, uint64_t out_count,
                                   TenzzaColumnView *dst_out, ScratchBudgetTracker &tracker);

int32_t FinalizeEmptyResult(hipStream_t stream, const GaggResolvedContext &ctx,
                            int32_t executed_variant, TenzzaAggResultDesc *result);

struct EphemLocalDictCmsParams {
    const uint32_t *d_local_weights = nullptr;
    uint32_t *d_cms = nullptr;
    uint64_t *d_hh_slots = nullptr;
    uint64_t *d_hh_hash = nullptr;
    uint32_t *d_hh_lb = nullptr;
    uint32_t *d_hh_occupied = nullptr;
    uint64_t *d_special = nullptr;
    uint32_t cms_mask = 0u;
    uint32_t hh_thresh = 0u;
    uint32_t hh_mask = 0u;
};

bool MaterializeDeferredLocalDictHashes(hipStream_t stream, const GaggResolvedContext &ctx,
                                        uint32_t key_idx);

bool MaterializeDeferredLocalDictHashesAndCms(hipStream_t stream, const GaggResolvedContext &ctx,
                                              uint32_t key_idx,
                                              const EphemLocalDictCmsParams &cms);

// Provided by grouped_agg_hash_partition.hip:
int32_t RunA4GlobalHash(const GaggResolvedContext &ctx, const TenzzaAggPlanDesc *plan,
                        TenzzaAggResultDesc *result, int32_t device_id,
                        ScratchBudgetTracker &tracker);

int32_t RunA4GlobalHashFused(const GaggResolvedContext &ctx, const TenzzaAggPlanDesc *plan,
                             TenzzaAggResultDesc *result, int32_t device_id,
                             ScratchBudgetTracker &tracker);

int32_t RunA4FromSpill(const GaggResolvedContext &ctx, const TenzzaAggPlanDesc *plan,
                       TenzzaAggResultDesc *result, int32_t device_id,
                       ScratchBudgetTracker &tracker, const SpillHandoff &handoff,
                       hipStream_t existing_stream, uint8_t *existing_h_meta);

int32_t RunA5RadixPartitioned(const GaggResolvedContext &ctx, const TenzzaAggPlanDesc *plan,
                              TenzzaAggResultDesc *result, int32_t device_id,
                              ScratchBudgetTracker &tracker);

int32_t LaunchInline64VarPass2(hipStream_t stream, const GaggKeySet &keys, const GaggAggSet &aggs,
                               const uint64_t *global_filter_or_null,
                               const uint32_t *d_row_ids_or_null, uint64_t num_rows,
                               const uint64_t *d_inline_keys, uint64_t ht_cap,
                               const AggSoaSet &slot_soa);

int32_t LaunchInline128VarPass2(hipStream_t stream, const GaggKeySet &keys, const GaggAggSet &aggs,
                                const uint64_t *global_filter_or_null,
                                const uint32_t *d_row_ids_or_null, uint64_t num_rows,
                                const uint64_t *d_entries, const uint64_t *d_k0,
                                const uint64_t *d_k1, uint64_t ht_cap,
                                const AggSoaSet &slot_soa);

// Query effective free VRAM for grouped-agg scratch sizing via the centralized
// MemoryArbitrator headroom helper.
inline uint64_t ComputeAggEffectiveFreeVram(int32_t device_id,
                                            const tenzza::runtime::hw::GpuDeviceProfile &prof,
                                            uint64_t &eff_free_out) {
    bool have_free = false;
    const uint64_t eff_free =
        tenzza::runtime::QueryEffectiveFreeVramBytes(device_id, nullptr, nullptr, &have_free);
    eff_free_out = eff_free;
    if (!have_free) {
        return (prof.total_vram_bytes > 0ULL) ? (prof.total_vram_bytes / 2ULL) : (2ULL << 30);
    }
    return (eff_free == 0ULL) ? 0ULL : prof.ScratchSoftCapBytes(eff_free);
}

// Estimate total HT + SoA working-set bytes for a single-table hash aggregation of `ht_cap` slots.
inline uint64_t EstimateSingleTableGroupByBytes(const GaggResolvedContext &ctx, uint64_t ht_cap) {
    const InlineKeyPackPlan kp = BuildInlineKeyPackPlan(ctx.keys);
    const uint64_t ht_slot_bytes =
        (kp.mode == 1u) ? (sizeof(uint64_t) + sizeof(uint32_t))
                        : ((kp.mode == 2u) ? (3u * sizeof(uint64_t)) : sizeof(uint64_t));
    const uint64_t soa_bytes =
        static_cast<uint64_t>(EstimateAggSoaBytes(ctx.aggs, ht_cap, /*alloc_welford=*/false,
                                                  /*skip_distinct=*/true));
    return ht_cap * ht_slot_bytes + soa_bytes;
}

// Provided by grouped_agg_sort_bloom_special.hip:
int32_t RunA6SortRadix257(const GaggResolvedContext &ctx, const TenzzaAggPlanDesc *plan,
                          TenzzaAggResultDesc *result, int32_t device_id,
                          ScratchBudgetTracker &tracker);

int32_t RunA7BloomTopK(const GaggResolvedContext &ctx, const TenzzaAggPlanDesc *plan,
                       TenzzaAggResultDesc *result, int32_t device_id,
                       ScratchBudgetTracker &tracker);

int32_t RunA8UnorderedLimit(const GaggResolvedContext &ctx, const TenzzaAggPlanDesc *plan,
                            TenzzaAggResultDesc *result, int32_t device_id,
                            ScratchBudgetTracker &tracker);

int32_t ComputeCountDistinctForGroups(hipStream_t stream, uint8_t *h_meta, const GaggAggDesc &agg,
                                      const uint64_t *d_global_filter,
                                      const uint32_t *d_row_ids_or_null,
                                      const uint32_t *d_row_gids, uint64_t num_rows,
                                      uint64_t num_groups, uint64_t *d_distinct_counts_out,
                                      ScratchBudgetTracker &tracker,
                                      const uint32_t *d_slot_gid_or_null = nullptr);


// Canonicalize sign-preserving F32/F64 MIN/MAX order keys (-0.0 == +0.0) for ORDER BY tie-breaking.
__host__ __device__ __forceinline__ uint64_t CanonicalizeMinMaxOrderKey64(int32_t dt, uint64_t k) {
    if (dt == TENZZA_DTYPE_F32 && k == 0x7FFFFFFFULL) return 0x80000000ULL;
    if (dt == TENZZA_DTYPE_F64 && k == 0x7FFFFFFFFFFFFFFFULL) return 0x8000000000000000ULL;
    return k;
}

// DuckDB 1.3.0 ORDER BY comparator for A7 Top-K: NULLS LAST for BOTH ASC and DESC, NaN > +Inf!
struct A7GroupOrderLess {
    GaggAggDesc ad;
    AggSoaPtrs p;
    uint8_t order_desc;

    __host__ __device__ inline bool EvalGroupF64(uint32_t g, double &val_out) const {
        switch (ad.agg_op) {
        case TENZZA_AGG_OP_SUM_F64:
            if (p.u64_b[g] == 0ULL) return false;
            val_out = p.f64_a[g];
            return true;
        case TENZZA_AGG_OP_AVG:
            if (ad.is_int_avg != 0u) {
                if (p.u64_d[g] == 0ULL) return false;
                const tenzza::runtime::semantics::SignedI128 sv{p.u64_a[g], static_cast<int64_t>(p.u64_b[g])};
                val_out = DivI128ByU64ToDoubleExact(sv, p.u64_d[g]);
                return true;
            }
            if (p.u64_b[g] == 0ULL) return false;
            val_out = p.f64_a[g] / static_cast<double>(p.u64_b[g]);
            return true;
        case TENZZA_AGG_OP_VAR_SAMP:
        case TENZZA_AGG_OP_VAR_POP:
        case TENZZA_AGG_OP_STDDEV_SAMP:
        case TENZZA_AGG_OP_STDDEV_POP: {
            const auto st = FinishTwoPassVariance(p.u64_b[g], p.f64_a[g], p.f64_b[g], p.f64_c[g]);
            return FinalizeVarianceOp(ad.agg_op, st.count, st.m2, val_out);
        }
        default:
            return false;
        }
    }

    __host__ __device__ __noinline__ bool Compare(uint32_t ga, uint32_t gb) const {
        int cmp = 0;
        bool va = true;
        bool vb = true;

        switch (ad.agg_op) {
        case TENZZA_AGG_OP_COUNT_STAR:
        case TENZZA_AGG_OP_COUNT:
        case TENZZA_AGG_OP_COUNT_DISTINCT: {
            const uint64_t a = p.u64_a[ga];
            const uint64_t b = p.u64_a[gb];
            cmp = (a < b) ? -1 : ((a > b) ? 1 : 0);
            break;
        }
        case TENZZA_AGG_OP_SUM_I128: {
            va = (p.u64_d[ga] > 0ULL);
            vb = (p.u64_d[gb] > 0ULL);
            if (va && vb) {
                cmp = tenzza::runtime::semantics::CmpI128(
                    tenzza::runtime::semantics::SignedI128{p.u64_a[ga], static_cast<int64_t>(p.u64_b[ga])},
                    tenzza::runtime::semantics::SignedI128{p.u64_a[gb], static_cast<int64_t>(p.u64_b[gb])});
            }
            break;
        }
        case TENZZA_AGG_OP_MIN:
        case TENZZA_AGG_OP_MAX: {
            if (IsRowIdMinMaxCol(ad.val_col)) {
                const uint32_t ra = p.row_id[ga];
                const uint32_t rb = p.row_id[gb];
                va = (ra != kEmptyRowId);
                vb = (rb != kEmptyRowId);
                if (va && vb) cmp = CompareSingleValuesNonNull(ad.val_col, ra, rb);
            } else {
                va = (p.u64_b[ga] > 0ULL);
                vb = (p.u64_b[gb] > 0ULL);
                if (va && vb) {
                    const uint64_t ka = CanonicalizeMinMaxOrderKey64(ad.val_col.dtype, p.u64_a[ga]);
                    const uint64_t kb = CanonicalizeMinMaxOrderKey64(ad.val_col.dtype, p.u64_a[gb]);
                    cmp = (ka < kb) ? -1 : ((ka > kb) ? 1 : 0);
                }
            }
            break;
        }
        default: {
            double da = 0.0;
            double db = 0.0;
            va = EvalGroupF64(ga, da);
            vb = EvalGroupF64(gb, db);
            if (va && vb) {
                const uint64_t ka = tenzza::runtime::semantics::DoubleTotalOrderKey(da);
                const uint64_t kb = tenzza::runtime::semantics::DoubleTotalOrderKey(db);
                cmp = (ka < kb) ? -1 : ((ka > kb) ? 1 : 0);
            }
            break;
        }
        }

        // NULLS LAST for BOTH ASC and DESC!
        if (va != vb) return va;
        if (!va && !vb) return ga < gb;
        if (cmp != 0) return (order_desc != 0u) ? (cmp > 0) : (cmp < 0);
        return ga < gb;
    }

    __host__ __device__ inline bool operator()(uint32_t ga, uint32_t gb) const {
        return Compare(ga, gb);
    }
};

// Propagate external overflow bit into caller-owned device flag (if provided).
inline void PropagateExternalOverflow(hipStream_t stream, const GaggResolvedContext &ctx) {
    if (ctx.d_external_overflow_flag != nullptr) {
        const uint32_t one = 1u;
        (void)StageH2DAsync(ctx.d_external_overflow_flag, &one, sizeof(uint32_t), stream);
    }
}

// Provided by agg_ungrouped_a0.hip:
int32_t RunA0Ungrouped(const GaggResolvedContext &ctx, TenzzaAggResultDesc *result,
                       int32_t device_id, ScratchBudgetTracker &tracker);

bool LaunchA0BlockReduce(hipStream_t stream, uint32_t nblocks, const GaggAggDesc &ad,
                         const uint64_t *global_filter, const uint32_t *d_active_rows_or_null,
                         uint64_t num_rows, GaggPartialAggState *block_out, uint32_t *d_overflow);

bool LaunchA0FinalReduceToSoa(hipStream_t stream, const GaggAggDesc &ad,
                              const GaggPartialAggState *block_in, uint32_t num_blocks,
                              const AggSoaPtrs &dst, uint32_t *d_overflow);

bool LaunchCountBitmaskPopcnt(hipStream_t stream, uint32_t grid, const uint64_t *bitmask,
                              uint64_t num_words, uint64_t row_count, uint64_t *d_total);

bool LaunchCompactBitmaskRows(hipStream_t stream, uint32_t grid, const uint64_t *bitmask,
                              uint64_t num_words, uint64_t row_count, uint32_t *d_active_rows,
                              uint32_t *d_cursor);

// Provided by agg_smem_direct_a1_a2.hip:
int32_t ResolveInputColumn(
    const TenzzaColumnView &cv, uint64_t table_rows, int32_t device_id, GaggResolvedContext &ctx,
    std::vector<GaggFlexVarcharRef> &h_flex,
    std::vector<const tenzza::storage::internal::GpuVarcharNativeCompCol *> &h_vnative_ptrs,
    std::vector<uint8_t> &h_need_ephemeral_hash, bool need_ephemeral_hash, int32_t &flex_idx_out,
    GaggDeviceCol &col_out, bool *is_known_const_out = nullptr);

int32_t ValidateAndResolvePlan(const TenzzaTableDesc *table, const TenzzaAggPlanDesc *plan,
                               const TenzzaAggResultDesc *result, int32_t device_id,
                               GaggResolvedContext &ctx, ScratchBudgetTracker &tracker);

int32_t RunDenseDirectSlotPath(const GaggResolvedContext &ctx, const TenzzaAggPlanDesc *plan,
                               TenzzaAggResultDesc *result, int32_t device_id,
                               ScratchBudgetTracker &tracker, uint32_t max_domain,
                               int32_t variant_tag, bool use_smem_replicated);

int32_t RunA2SmemSpill(const GaggResolvedContext &ctx, const TenzzaAggPlanDesc *plan,
                       TenzzaAggResultDesc *result, int32_t device_id,
                       ScratchBudgetTracker &tracker);

int32_t DispatchResolvedVariant(const GaggResolvedContext &ctx, const TenzzaAggPlanDesc *plan,
                                TenzzaAggResultDesc *result_inout, int32_t device_id,
                                ScratchBudgetTracker &tracker);

// Provided by agg_rle_local_dict_a3.hip:
int32_t RunA3CompressedPreAgg(const GaggResolvedContext &ctx, const TenzzaAggPlanDesc *plan,
                              TenzzaAggResultDesc *result, int32_t device_id,
                              ScratchBudgetTracker &tracker);

int32_t TryRunLocalDictPureCountStar(const GaggResolvedContext &ctx,
                                     const TenzzaAggPlanDesc *plan,
                                     TenzzaAggResultDesc *result, int32_t device_id,
                                     ScratchBudgetTracker &tracker, int32_t variant_tag,
                                     bool &handled_out);

bool LaunchComputeEphemeralLocalDictHashes(hipStream_t stream,
                                           const tenzza::storage::internal::VNativeColView &vn,
                                           const uint32_t *d_ld_seg_ids,
                                           const uint32_t *d_ld_prefix, uint32_t local_dict_segs,
                                           uint32_t total_entries, uint64_t *d_dict_h64);

bool LaunchComputeEphemeralLocalDictLens(hipStream_t stream,
                                         const tenzza::storage::internal::VNativeColView &vn,
                                         const uint32_t *d_ld_seg_ids,
                                         const uint32_t *d_ld_prefix, uint32_t local_dict_segs,
                                         uint32_t total_entries, bool is_char_len,
                                         uint32_t *d_dict_len);

// Provided by agg_dispatch_tiny_alu.hip:
int32_t EvalExprToTempView(const TenzzaExprProgramDesc *prog, const TenzzaTableDesc *table,
                           int32_t device_id, GaggResolvedContext &ctx, ScratchBudgetTracker &tracker,
                           TenzzaColumnView &view_out);

bool LaunchGatherInlineKeyExprByRowIds(hipStream_t stream, uint32_t grid,
                                       const tenzza::expr::inlined::ExprInlineProgramRef &kref,
                                       const uint32_t *row_ids, uint64_t out_count, void *dst_data,
                                       uint64_t *dst_valid, uint32_t *d_any_null,
                                       uint32_t *d_overflow);

// Provided by agg_global_hash_a4.hip (shared by agg_fused_spill_a2_a4.hip & agg_radix_partition_a5.hip):
int32_t RunL2RadixGroupBy(const GaggResolvedContext &ctx, const TenzzaAggPlanDesc *plan,
                          TenzzaAggResultDesc *result, int32_t device_id,
                          ScratchBudgetTracker &tracker, uint64_t est_ndv, bool &handled_out);

bool LaunchA4InsertInline64(hipStream_t stream, uint32_t grid, const GaggKeySet &keys,
                            const GaggAggSet &aggs, const uint64_t *global_filter_or_null,
                            const uint32_t *d_row_ids_or_null, uint64_t num_rows,
                            uint64_t *d_inline_keys, uint32_t *d_inline_rep,
                            uint64_t *d_slot_cnt_or_null, const AggSoaSet *slot_soa_or_null,
                            uint64_t ht_cap, uint64_t max_probe, uint32_t *d_row_slots_or_null,
                            uint32_t *d_need_grow, bool inline_pair32, bool use_fused_cstar,
                            bool use_fused_multi_agg, bool fused_ma_has_vmm);

bool LaunchA4InsertInline128(hipStream_t stream, uint32_t grid, const GaggKeySet &keys,
                             const GaggAggSet &aggs, const uint64_t *global_filter_or_null,
                             const uint32_t *d_row_ids_or_null, uint64_t num_rows,
                             uint64_t *d_entries, uint64_t *d_k0, uint64_t *d_k1,
                             uint64_t *d_slot_cnt_or_null, const AggSoaSet *slot_soa_or_null,
                             uint64_t cap_mask, uint64_t max_probe, uint32_t *d_row_slots_or_null,
                             uint32_t *d_need_grow, bool use_fused_cstar,
                             bool use_fused_multi_agg);

struct A5BatchPartDesc {
    uint32_t row_begin, row_end;
    uint64_t ht_off, ht_cap, slot_off, max_probe;
};

bool LaunchA4InsertRows(hipStream_t stream, uint32_t grid, const GaggKeySet &keys,
                        const uint64_t *global_filter_or_null, const uint32_t *d_row_ids_or_null,
                        uint64_t num_rows, uint64_t *d_entries, uint64_t *d_slot_cnt_or_null,
                        uint64_t cap_mask, uint64_t max_probe, uint32_t *d_row_slots_or_null,
                        uint32_t *d_need_grow, bool fused_count);

bool LaunchA4InsertRowsMultiAgg(hipStream_t stream, uint32_t grid, const GaggKeySet &keys,
                                const GaggAggSet &aggs, const uint32_t *d_row_ids_or_null,
                                uint64_t num_rows, uint64_t *d_entries, const AggSoaSet &slot_soa,
                                uint64_t cap_mask, uint64_t max_probe,
                                uint32_t *d_row_slots_or_null, uint32_t *d_need_grow,
                                bool fused_ma_has_vmm,
                                const volatile uint32_t *d_cancel_flag = nullptr);

bool LaunchA4InsertShortStr128(hipStream_t stream, uint32_t grid, const GaggKeySet &keys,
                               const ShortStrCompositePlan &sp, const GaggAggSet &aggs,
                               const uint64_t *global_filter_or_null,
                               const uint32_t *d_row_ids_or_null, uint64_t num_rows,
                               uint64_t *d_entries, uint64_t *d_k0, uint64_t *d_k1,
                               uint64_t *d_slot_cnt_or_null, const AggSoaSet *slot_soa_or_null,
                               uint64_t cap_mask, uint64_t max_probe, uint32_t *d_row_slots_or_null,
                               uint32_t *d_need_grow, uint32_t *d_str_overflow,
                               bool use_fused_cstar, bool use_fused_multi_agg,
                               const volatile uint32_t *d_cancel_flag = nullptr);

int32_t LaunchGenericVarPass2(hipStream_t stream, const GaggKeySet &keys, const GaggAggSet &aggs,
                              const uint64_t *global_filter_or_null,
                              const uint32_t *d_row_ids_or_null, uint64_t num_rows,
                              const uint64_t *d_entries, uint64_t ht_cap,
                              const AggSoaSet &slot_soa);

int32_t LaunchShortStr128VarPass2(hipStream_t stream, const GaggKeySet &keys,
                                  const ShortStrCompositePlan &sp, const GaggAggSet &aggs,
                                  const uint64_t *global_filter_or_null,
                                  const uint32_t *d_row_ids_or_null, uint64_t num_rows,
                                  const uint64_t *d_entries, const uint64_t *d_k0,
                                  const uint64_t *d_k1, uint64_t ht_cap,
                                  const AggSoaSet &slot_soa);

bool LaunchA5BatchInsertMultiAgg(hipStream_t stream, dim3 grid, int key_mode,
                                 const GaggKeySet &keys, const InlineKeyPackPlan &kp,
                                 const ShortStrCompositePlan &sp, const GaggAggSet &aggs,
                                 const uint32_t *d_batch_rows, const A5BatchPartDesc *d_parts,
                                 uint64_t *d_main, uint32_t *d_inline_rep, uint64_t *d_k0,
                                 uint64_t *d_k1, const AggSoaSet &slot_soa,
                                 uint32_t *d_row_slots_or_null, uint32_t *d_part_ovf,
                                 uint32_t *d_str_ovf_or_null, bool has_vmm, uint64_t batch_rows,
                                 const volatile uint32_t *d_cancel_flag = nullptr);

bool LaunchA5BatchCompactMultiAgg(hipStream_t stream, dim3 grid, int key_mode,
                                  const GaggAggSet &aggs, const A5BatchPartDesc *d_parts,
                                  const uint64_t *d_main, const uint32_t *d_inline_rep,
                                  const AggSoaSet &slot_soa, const uint32_t *d_part_ovf,
                                  uint32_t *d_slot_gid_or_null, uint32_t *d_rep_rows,
                                  const AggSoaSet &dst_soa, uint32_t *d_cursor);

bool LaunchA4CountOccupiedSlots(hipStream_t stream, uint32_t grid, const uint64_t *d_entries,
                                uint64_t cap, uint32_t *d_num_groups);

bool LaunchA4CountOccupiedInline64(hipStream_t stream, uint32_t grid, const uint64_t *d_inline_keys,
                                   const uint32_t *d_inline_rep, uint64_t cap,
                                   uint32_t *d_num_groups);

bool LaunchA4CountOccupiedInline64Extra(hipStream_t stream, uint32_t grid,
                                        const uint64_t *d_inline_keys, const uint32_t *d_inline_rep,
                                        uint64_t cap, uint32_t extra_slots, uint32_t *d_num_groups);

bool LaunchA4CompactSlots(hipStream_t stream, uint32_t grid, const uint64_t *d_entries,
                          uint64_t cap, uint32_t *d_slot_gid, uint32_t *d_rep_rows,
                          uint32_t *d_cursor, const uint64_t *d_k0_in = nullptr,
                          const uint64_t *d_k1_in = nullptr, uint64_t *d_out_k0 = nullptr,
                          uint64_t *d_out_k1 = nullptr);

bool LaunchA4CompactSlotsWithCount(hipStream_t stream, uint32_t grid, const uint64_t *d_entries,
                                   const uint64_t *d_slot_cnt, uint64_t cap, uint32_t *d_rep_rows,
                                   uint64_t *d_counts_out, uint32_t *d_cursor,
                                   const uint64_t *d_k0_in = nullptr,
                                   const uint64_t *d_k1_in = nullptr, uint64_t *d_out_k0 = nullptr,
                                   uint64_t *d_out_k1 = nullptr);

bool LaunchA4CompactSlotsMultiAgg(hipStream_t stream, uint32_t grid, const GaggAggSet &aggs,
                                  const uint64_t *d_entries, const AggSoaSet &slot_soa,
                                  uint64_t cap, uint32_t *d_slot_gid_or_null, uint32_t *d_rep_rows,
                                  const AggSoaSet &dst_soa, uint32_t *d_cursor,
                                  const uint64_t *d_k0_in = nullptr,
                                  const uint64_t *d_k1_in = nullptr, uint64_t *d_out_k0 = nullptr,
                                  uint64_t *d_out_k1 = nullptr);

bool LaunchA4CompactInline64Slots(hipStream_t stream, uint32_t grid, const uint64_t *d_inline_keys,
                                  const uint32_t *d_inline_rep, uint64_t cap, uint32_t *d_slot_gid,
                                  uint32_t *d_rep_rows, uint32_t *d_cursor,
                                  uint64_t *d_out_k0 = nullptr, uint32_t extra_slots = 1u);

bool LaunchA4CompactInline64WithCount(hipStream_t stream, uint32_t grid,
                                      const uint64_t *d_inline_keys, const uint32_t *d_inline_rep,
                                      const uint64_t *d_inline_cnt, uint64_t cap,
                                      uint32_t *d_rep_rows, uint64_t *d_counts_out,
                                      uint32_t *d_cursor, uint64_t *d_out_k0 = nullptr,
                                      uint32_t extra_slots = 1u);

bool LaunchA4CompactInline64MultiAgg(hipStream_t stream, uint32_t grid, const GaggAggSet &aggs,
                                     const uint64_t *d_inline_keys, const uint32_t *d_inline_rep,
                                     const AggSoaSet &slot_soa, uint64_t cap,
                                     uint32_t *d_slot_gid_or_null, uint32_t *d_rep_rows,
                                     const AggSoaSet &dst_soa, uint32_t *d_cursor,
                                     uint64_t *d_out_k0 = nullptr);

bool LaunchA4CompactInline64MultiAggExtra(hipStream_t stream, uint32_t grid, const GaggAggSet &aggs,
                                          const uint64_t *d_inline_keys,
                                          const uint32_t *d_inline_rep, const AggSoaSet &slot_soa,
                                          uint64_t cap, uint32_t extra_slots,
                                          uint32_t *d_slot_gid_or_null, uint32_t *d_rep_rows,
                                          const AggSoaSet &dst_soa, uint32_t *d_cursor);

bool LaunchA4AggregateRows(hipStream_t stream, uint32_t grid, const GaggAggSet &aggs,
                           const uint32_t *d_row_ids_or_null, const uint32_t *d_row_slots,
                           const uint32_t *d_slot_gid, uint64_t num_rows, uint64_t num_groups,
                           const AggSoaSet &soa);

bool LaunchA4VariancePass2(hipStream_t stream, uint32_t grid, const GaggAggSet &aggs,
                           const uint32_t *d_row_ids_or_null, const uint32_t *d_row_slots,
                           const uint32_t *d_slot_gid, uint64_t num_rows, const AggSoaSet &soa);

bool LaunchMapSlotsToGids(hipStream_t stream, uint32_t grid, const uint32_t *d_row_slots,
                          const uint32_t *d_slot_gid, uint64_t num_rows, uint32_t *d_row_gids);

// Provided by agg_distinct_tiers.hip:
int32_t TryComputeDistinctDirectFixed64InlineKey(
    hipStream_t stream, uint8_t *h_meta, const GaggAggDesc &agg, const uint64_t *d_global_filter,
    const uint32_t *d_row_ids_or_null, const InlineKeyGidLookup &inline_lk, uint64_t num_rows,
    uint64_t num_groups, uint64_t *d_distinct_counts_out, ScratchBudgetTracker &tracker);

bool LaunchMaterializeInlineKeyGids(hipStream_t stream, uint32_t grid,
                                    const InlineKeyGidLookup &lk, const uint64_t *global_filter,
                                    const uint32_t *d_row_ids_or_null, uint64_t num_rows,
                                    uint32_t *d_row_gids_out);

bool LaunchFillArangeU32(hipStream_t stream, uint32_t grid, uint32_t *dst, uint64_t n);

bool LaunchGatherU32(hipStream_t stream, uint32_t grid, const uint32_t *src, const uint32_t *idx,
                     uint64_t n, uint32_t *dst);

// Provided by agg_local_hash_agg.hip:
int32_t AggregateRowsIntoSoa(hipStream_t stream, uint8_t *h_meta, const GaggResolvedContext &ctx,
                             const uint32_t *d_row_ids_or_null, uint64_t num_rows,
                             const uint64_t *global_filter_or_null, uint64_t expected_ndv,
                             uint64_t &out_groups, DeviceBuf &d_rep_rows_out,
                             DeviceBuf &d_soa_buf_out, AggSoaSet &soa_out,
                             ScratchBudgetTracker &tracker, DeviceBuf *d_row_gids_out = nullptr,
                             std::vector<DeviceBuf> *deferred_free_or_null = nullptr,
                             bool skip_distinct = false);

bool LaunchLocalCountOccupied(hipStream_t stream, uint32_t grid, const uint64_t *d_entries,
                              uint64_t cap, uint32_t *d_cnt);

bool LaunchLocalCompactSlots(hipStream_t stream, uint32_t grid, const uint64_t *d_entries,
                             uint64_t cap, uint32_t *d_slot_gid, uint32_t *d_rep_rows,
                             uint32_t *d_cursor);

bool LaunchLocalCompactSlotsWithCount(hipStream_t stream, uint32_t grid, const uint64_t *d_entries,
                                      const uint64_t *d_slot_cnt, uint64_t cap,
                                      uint32_t *d_rep_rows, uint64_t *d_counts_out,
                                      uint32_t *d_cursor);

bool LaunchLocalVariancePass2(hipStream_t stream, uint32_t grid, const GaggAggSet &aggs,
                              const uint32_t *d_row_ids_or_null, const uint32_t *d_row_gids,
                              uint64_t num_rows, const AggSoaSet &soa);

// Provided by agg_bloom_topk_distinct.hip:
int32_t ComputeDeferredTopKInline64Distinct(
    hipStream_t stream, uint8_t *h_meta, uint8_t *d_sc_stage, size_t d_sc_stage_cap,
    const GaggResolvedContext &ctx, bool key_pair32, const uint64_t *d_global_filter,
    const uint32_t *d_row_ids_or_null, uint64_t num_rows, const uint32_t *d_sel_gids,
    const uint32_t *d_win_reps, uint64_t sel_groups, bool scatter_into_old_soa, AggSoaSet &dst_soa,
    ScratchBudgetTracker &tracker);

int32_t ComputeDeferredDistinctForSelectedGroups(
    hipStream_t stream, uint8_t *h_meta, uint8_t *d_sc_stage, size_t d_sc_stage_cap,
    const GaggResolvedContext &ctx, const uint64_t *d_global_filter,
    const uint32_t *d_row_ids_or_null, uint32_t *d_row_gids, uint64_t num_rows,
    uint64_t old_total_groups, const uint32_t *d_sel_gids, uint64_t sel_groups,
    bool scatter_into_old_soa, AggSoaSet &dst_soa, ScratchBudgetTracker &tracker);

// Shared A7 Top-K stage context and cross-TU stage entrypoints:
struct A7StageContext {
    const GaggResolvedContext &ctx;
    const TenzzaAggPlanDesc *plan;
    TenzzaAggResultDesc *result;
    int32_t device_id;
    ScratchBudgetTracker &tracker;
    hipStream_t stream;
    uint8_t *h_meta;
    uint8_t *d_sc_base;
    uint8_t *d_sc_stage;
    size_t d_sc_stage_cap;
    const GaggKeySet *d_keys_ptr;
    uint32_t order_idx;
    int32_t order_op;
    uint64_t active_rows;
    const uint32_t *d_act_rows;
    bool limit_sum_safe;
    uint64_t needed_window;
    bool singleton_exact_eligible;
    bool defer_non_order_distinct;
    bool key_pair32;
    int key_hash_mode;
    bool defer_inline64_zero_slots;
    DeviceBuf *pass1_row_gids_out;
    uint64_t &total_groups;
    DeviceBuf &d_rep_rows;
    DeviceBuf &d_soa_buf;
    std::vector<DeviceBuf> &deferred_agg_bufs;
    StreamSyncGuard &deferred_sync_guard;
    AggSoaSet &soa;
    bool &bloom_verified;
    bool &skip_bloom;
    bool &bloom_uniform_keys;
    uint64_t &low_ndv_hint;
    bool &has_deferred_distinct;
    DeviceBuf &d_deferred_row_gids;
    DeviceBuf &d_deferred_row_ids_owner;
    const uint32_t *&d_deferred_row_ids;
    const uint64_t *&d_deferred_global_filter;
    uint64_t &deferred_num_rows;
    bool &deferred_ld_hashes_computed;

    inline bool EnsureDeviceKeys() {
        if (d_keys_ptr != nullptr) return true;
        static_assert(sizeof(GaggKeySet) <= 4096u, "GaggKeySet exceeds 4 KiB reserved scratch");
        if (!StageH2DAsync(d_sc_base, &ctx.keys, sizeof(GaggKeySet), stream)) {
            return false;
        }
        d_keys_ptr = reinterpret_cast<const GaggKeySet *>(d_sc_base);
        return true;
    }

    inline void FlushDeferredAfterSync() {
        deferred_sync_guard.Disarm();
        deferred_agg_bufs.clear();
    }

    inline void SyncAndFlushDeferred() {
        if (!deferred_agg_bufs.empty()) {
            (void)SyncStream(stream);
            FlushDeferredAfterSync();
        }
    }
};

// Provided by agg_bloom_topk_localdict.hip:
int32_t TryRunA7LocalDictTopK(A7StageContext &st, bool &handled_out);

// Provided by agg_bloom_cms.hip:
void TryRunA7CmsStage0(A7StageContext &st);

// Provided by agg_bloom_filter.hip:
void TryRunA7BloomStage1(A7StageContext &st);

// Provided by agg_bloom_topk.hip:
bool LaunchA7CountGeThreshGroups(hipStream_t stream, uint32_t grid, const uint64_t *d_counts,
                                 uint64_t num_groups, uint64_t thresh, uint32_t *d_ge_cnt);

} // namespace tenzza::agg
