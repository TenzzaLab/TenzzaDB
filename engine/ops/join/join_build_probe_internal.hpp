// SPDX-License-Identifier: Apache-2.0
// Internal cross-TU contract and shared device/host helpers for GPU hash join
// build (join_build_core.hip) and probe (join_probe_core.hip) units.
// Portable across NVIDIA CUDA and AMD ROCm HIP (wave32/wave64 safe).
#pragma once

#include "ops/join/join_core_common.hpp"

namespace tenzza::join::core {

// ---------------------------------------------------------------------------
// Multi-Table Inline Expression & Bloom/ZoneMap Device Helpers
// ---------------------------------------------------------------------------

struct InlineExprBundle { TenzzaExprProgramDesc prog; tenzza::expr::ExprProgramMeta meta; };

__device__ inline void EvalExprBundle(const InlineExprBundle &eb, const MultiTableColDev *cols,
                                      const int32_t *rids, uint64_t &v, tenzza::expr::ExprStrSlice &s,
                                      bool &ok, uint32_t *d_ovf) {
    bool ovf = false;
    EvalJoinExpr(eb.prog, eb.meta, cols, rids, v, s, ok, ovf);
    if (ovf) RecordDevOverflow(d_ovf);
}
__device__ inline int EvalResidual3Valued(const InlineExprBundle *re, const MultiTableColDev *cols,
                                          const int32_t *rids, uint32_t *d_ovf) {
    if (!re) return 1;
    uint64_t v = 0ULL; tenzza::expr::ExprStrSlice s{}; bool ok = false;
    EvalExprBundle(*re, cols, rids, v, s, ok, d_ovf);
    return !ok ? -1 : (v != 0ULL ? 1 : 0);
}

struct JoinBloomDev {
    const uint32_t *d_words;
    uint64_t num_blocks, build_row_count;
    int64_t min_i64, max_i64;
    uint8_t enabled, has_zonemap, _pad[6];
};
inline JoinBloomDev MakeBloomDev(const TenzzaJoinBloomFilterHandle *bh) {
    JoinBloomDev b{};
    if (!bh) return b;
    b.d_words = static_cast<const uint32_t *>(bh->d_bloom_words);
    b.num_blocks = bh->num_blocks; b.build_row_count = bh->build_row_count;
    b.min_i64 = bh->min_i64; b.max_i64 = bh->max_i64;
    b.has_zonemap = bh->has_i64_zonemap ? 1u : 0u;
    b.enabled = ((b.d_words && b.num_blocks > 0ULL) || b.has_zonemap) ? 1u : 0u;
    return b;
}
__device__ inline bool BloomPass(const JoinBloomDev &bl, const JoinKeyColumnDevice *pkeys,
                                 uint32_t nk, uint64_t prow, uint64_t h) {
    if (!bl.enabled) return true;
    if (bl.has_zonemap && nk == 1u) {
        if (bl.build_row_count == 0ULL) return false;
        const auto &k0 = pkeys[0];
        if (KeyRowIsValid(k0, prow)) {
            const bool si = (k0.dtype == TENZZA_DTYPE_I8 || k0.dtype == TENZZA_DTYPE_I16 ||
                             k0.dtype == TENZZA_DTYPE_I32 || k0.dtype == TENZZA_DTYPE_I64);
            if (si) {
                const int64_t iv = LoadSignedI64(k0, prow);
                if (iv < bl.min_i64 || iv > bl.max_i64) return false;
            }
        }
    }
    return (!bl.d_words || bl.num_blocks == 0ULL) || BloomBlockTest(bl.d_words, bl.num_blocks, h);
}

// ---------------------------------------------------------------------------
// Shared Host Planning & Column-Use Helpers
// ---------------------------------------------------------------------------

// These arrays are allocated separately and independently aligned. Avoid
// doubling a caller-supplied uint32 count before checking its byte extent.
inline bool AddCoreKeyRegions(size_t &need, size_t count) {
    return AddAligned(need, count, sizeof(JoinKeyColumnDevice)) &&
           AddAligned(need, count, sizeof(JoinKeyColumnDevice));
}

enum CombinedColumnUse : uint8_t { kNeedsFlat = 1u, kAggPayload = 2u, kRawGroupKey = 4u };

inline void MarkExprReferencedCols(const TenzzaExprProgramDesc *prog, std::vector<uint8_t> &used,
                                   uint8_t role = kNeedsFlat) {
    if (!prog) return;
    const uint16_t nins = std::min<uint16_t>(prog->num_instructions, TENZZA_EXPR_MAX_INSTRUCTIONS);
    for (uint16_t pc = 0u; pc < nins; ++pc) {
        const TenzzaExprInstr &ins = prog->instructions[pc];
        if (ins.opcode == TENZZA_EOP_COLUMN && ins.src0_reg < used.size()) {
            used[ins.src0_reg] |= role;
        }
    }
}

inline void MarkAggReferencedCols(const TenzzaAggPlanDesc *ap, std::vector<uint8_t> &used) {
    if (!ap) return;
    if (ap->keys != nullptr) {
        const uint32_t nk = std::min<uint32_t>(ap->num_keys, TENZZA_AGG_MAX_KEYS);
        for (uint32_t k = 0u; k < nk; ++k) {
            if (ap->keys[k].is_expr != 0u) {
                MarkExprReferencedCols(ap->keys[k].expr_program_or_null, used);
            } else if (ap->keys[k].col_idx < used.size()) {
                used[ap->keys[k].col_idx] |= kRawGroupKey;
            }
        }
    }
    if (ap->aggs != nullptr) {
        const uint32_t na = std::min<uint32_t>(ap->num_aggs, TENZZA_AGG_MAX_AGGS);
        for (uint32_t a = 0u; a < na; ++a) {
            if (ap->aggs[a].agg_op == TENZZA_AGG_OP_COUNT_STAR) continue;
            if (ap->aggs[a].has_expr_input != 0u) {
                MarkExprReferencedCols(ap->aggs[a].expr_input_or_null, used, kAggPayload);
            } else if (ap->aggs[a].value_col_idx < used.size()) {
                used[ap->aggs[a].value_col_idx] |= kAggPayload;
            }
        }
    }
}

inline int32_t SelectCoreVariant(const TenzzaJoinPlanDesc *p, uint64_t brows, bool dedup_build,
                                 int32_t dev) {
    const auto &limits = JoinLimitsForDevice(dev);
    const auto &prof = tenzza::runtime::hw::GetGpuDeviceProfile(dev);
    if (limits.block_threads && limits.block_threads < kBlockThreads) return TENZZA_JOIN_ERR_UNSUPPORTED;
    const uint64_t j1_cap =
        (brows > kJ1OpenAddrMaxRows) ? static_cast<uint64_t>(kJ1SmemSlots) : NextPow2(brows * 2ULL);
    const size_t shared = AlignUp(
        static_cast<size_t>(j1_cap) * sizeof(JoinHashSlot16) +
        kBlockScanSmemLen * sizeof(uint32_t) + kBlockThreads * sizeof(uint64_t) + 64u + 16u,
        alignof(JoinHashSlot16));
    const bool broadcast = brows <= kJ1MaxBuildRows && shared <= limits.shared_per_block;
    switch (p->variant_hint) {
    case TENZZA_JOIN_VARIANT_J1_SMEM_BROADCAST:
        return broadcast ? TENZZA_JOIN_VARIANT_J1_SMEM_BROADCAST : TENZZA_JOIN_VARIANT_J2_CHAINED_PROBE;
    case TENZZA_JOIN_VARIANT_J2_CHAINED_PROBE:
        return TENZZA_JOIN_VARIANT_J2_CHAINED_PROBE;
    case TENZZA_JOIN_VARIANT_J3_RADIX_PARTITIONED:
        return TENZZA_JOIN_VARIANT_J3_RADIX_PARTITIONED;
    case TENZZA_JOIN_VARIANT_AUTO: {
        if (broadcast) return TENZZA_JOIN_VARIANT_J1_SMEM_BROADCAST;
        const uint64_t est = NextPow2(brows * 2ULL) * sizeof(JoinHashSlot16) +
                             (dedup_build ? 0ULL : brows * 4ULL);
        const uint64_t l2_j2_cap = std::max<uint64_t>(prof.l2_cache_bytes * 2ULL, 4ULL << 20);
        const bool exceeds_budget = (p->vram_budget_bytes > 0ULL && est * 2ULL > p->vram_budget_bytes);
        const bool exceeds_l2 = (est > l2_j2_cap && brows >= 2000000ULL);
        return (exceeds_budget || exceeds_l2) ? TENZZA_JOIN_VARIANT_J3_RADIX_PARTITIONED
                                              : TENZZA_JOIN_VARIANT_J2_CHAINED_PROBE;
    }
    default: return TENZZA_JOIN_ERR_UNSUPPORTED;
    }
}

// ---------------------------------------------------------------------------
// Cross-TU Build/Preparation Functions (defined in join_build_core.hip)
// ---------------------------------------------------------------------------

int32_t MaterializeColToFlat(const TenzzaColumnView &src, uint64_t rows, OwnedTempPool &pool,
                             TenzzaColumnView &out);

int32_t BuildJoinKeyColumnDev(const TenzzaColumnView &col, uint64_t rows, uint8_t is_ndf,
                              OwnedTempPool &pool, JoinKeyColumnDevice &out);

int32_t EvalComputedKeyExpr(const TenzzaTableDesc &tbl, const TenzzaExprProgramDesc *prog,
                            int32_t dev, OwnedTempPool &pool, TenzzaColumnView &out);

int32_t ValidateMultiTableExpr(const TenzzaExprProgramDesc *prog,
                               const std::vector<TenzzaColumnView> &cols, int32_t exp_dt,
                               tenzza::expr::ExprProgramMeta &meta);

int32_t PrepareStageKeysHost(const TenzzaTableDesc *btbls, uint32_t sidx, uint32_t nbuilds,
                             const std::vector<uint32_t> &bbase, const TenzzaTableDesc &ptbl,
                             const TenzzaJoinPlanDesc &plan, int32_t dev, OwnedTempPool &pool,
                             std::vector<JoinKeyColumnDevice> &bkeys,
                             std::vector<JoinKeyColumnDevice> &pkeys, std::vector<uint8_t> &ptids,
                             std::vector<uint8_t> *tail_ops = nullptr);

int32_t BuildCombinedCols(const TenzzaTableDesc *btbls, uint32_t nbuilds,
                          const TenzzaTableDesc &ptbl,
                          const std::vector<uint8_t> *mat_mask_or_null, OwnedTempPool &pool,
                          std::vector<TenzzaColumnView> &fviews, std::vector<uint8_t> &tidxs,
                          std::vector<MultiTableColDev> &dcols);

int32_t LaunchBuildHashTableAsync(const JoinKeyColumnDevice *d_bk, uint32_t nk, uint32_t ndf_mask,
                                  uint64_t brows, uint64_t ht_cap, bool dedup_build, bool dir_bkt,
                                  JoinHashSlot16 *d_sl, uint32_t *d_dn, uint64_t *d_dh,
                                  uint32_t *d_build_null_or_null, uint32_t *d_max_chain,
                                  hipStream_t st);

int32_t LaunchBuildHashTableDictVarcharAsync(const JoinKeyColumnDevice *d_bk, uint8_t b_dict_mode,
                                             uint32_t b_dict_len, uint64_t brows, uint64_t ht_cap,
                                             bool dedup_build, bool dir_bkt, uint64_t *d_bdict_h64,
                                             JoinHashSlot16 *d_sl, uint32_t *d_dn, uint64_t *d_dh,
                                             uint32_t *d_build_null_or_null, uint32_t *d_max_chain,
                                             hipStream_t st);

void LaunchPackValidNotEqU8Async(const uint8_t *src, uint64_t rows, uint64_t *vb,
                                 hipStream_t st);

} // namespace tenzza::join::core
