// SPDX-License-Identifier: Apache-2.0
// Dedicated Wave-Sliced Persistent Worker TU for `tenzza_gpu_scheduler_exec_sip_probe`.
// Two-stage GPU-driven Sideways Information Passing (SIP) Bloom Join Probe:
//   Stage A: OP_READ_RG for Probe key/filter columns -> probe predicates & E3 filters ->
//            resident Build Bloom Filter & Build HashTable probe -> 16-way Sub-Page bitmask.
//   Stage B: OP_READ_SUBPAGE ONLY for surviving Probe payload sub-pages (exact subpages_skipped
//            & bloom_pruned_subpages) -> INNER/SEMI/ANTI/LEFT with NULL join-key semantics &
//            multi-match build chains -> DuckDB 1.3.0 exact grouped/ungrouped agg or pair emit.
// Portable across NVIDIA CUDA and AMD ROCm HIP (wave32/wave64 safe, zero stream-0 sync).

#include "common/semantics/duckdb_semantics.hpp"
#include "expr/expr_vm_device_eval.hpp"
#include "pipeline/gpu_scheduler/host_io_proxy.hpp"
#include "pipeline/gpu_scheduler/ring_protocol.hpp"
#include "pipeline/gpu_scheduler/subpage_decode.hpp"
#include "pipeline/gpu_scheduler/wave_control_plane.cuh"
#include "runtime/cancellation.hpp"
#include "runtime/device_context.hpp"
#include "runtime/gpu_compat.hpp"
#include "runtime/memory_arbitrator.hpp"
#include "runtime/primitives_internal.hpp"
#include "runtime/stream_scoped_buf.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <thread>
#include <vector>

namespace tenzza::pipeline::gpu_sched {

namespace {

constexpr uint32_t kSipBlockThreads = 256u;
constexpr uint32_t kSipGridBlocks = 32u;

struct SipChunkColMeta {
    int32_t  fd;
    uint32_t compressed_bytes;
    uint64_t file_offset, row_start;
    uint32_t row_count, valid_offset, valid_bytes, header_bytes, slot_byte_off, _pad0;
    int64_t  min_i64, max_i64;
    double   min_f64, max_f64;
    uint64_t null_count;
    uint8_t  inner_codec, outer_codec, validity_mode, elem_bytes;
    uint8_t  is_signed, is_floating, has_zone_map, layout_kind, num_subpages, has_bloom64;
    uint16_t rows_per_sp;
    uint32_t sp_offsets[17];
    uint64_t bloom64;
    uint8_t  skip_pruned, _pad1[7];
};

struct SipPredSpec {
    uint32_t col_slot, op;
    int64_t  lo_i64, hi_i64;
    double   lo_f64, hi_f64;
    uint32_t in_set_offset, in_set_count, flags, e3_idx;
};

struct SipProbeKernelState {
    const uint64_t *d_bloom_bits;
    uint64_t bloom_bit_mask, bloom_hash_seed;
    uint32_t bloom_enabled, join_kind;
    const int64_t *d_ht_keys;
    const uint8_t *d_ht_occupied;
    const int64_t *d_ht_payloads;
    uint64_t ht_slot_count, ht_slot_mask;

    uint32_t num_rgs, total_subpages, num_key_cols, num_payload_cols, num_preds;
    uint32_t num_group_keys, num_aggs, max_groups, ht_cap, ht_mask, words_per_sp;
    uint32_t max_inflight_key, max_inflight_payload, num_e3_progs, pair_mode, fd_stripped_mask;
    uint64_t key_slot_stride, payload_slot_stride;
    uint32_t group_key_payload_slots[kMaxGroupKeys];

    DeviceRgSlot *rg_slots;
    DeviceSubPageSlot *sp_slots;
    SipChunkColMeta *key_metas, *payload_metas;
    TzdbSubPageStatsEntry *key_sp_stats;
    TzdbSubPageResetEntry *key_sp_resets, *payload_sp_resets;
    uint16_t *rg_sp_surv_mask;
    SipPredSpec *preds;
    int64_t *in_set_pool;
    WaveAggSpec *aggs;
    TenzzaExprProgramDesc *e3_progs;
    tenzza::expr::ExprProgramMeta *e3_metas;
    uint64_t *sp_bitmasks;
    uint8_t *key_pool, *payload_pool;
    DeviceRingQueue free_key_q, free_payload_q, ready_key_q, ready_payload_q, deferred_sp_q;

    GroupHashSlot *ht_slots;
    uint64_t *agg_lo;
    int64_t  *agg_hi;
    uint32_t *agg_non_null;
    int64_t  *pair_row_ids;
    uint64_t *pair_build_payloads;
    uint8_t  *pair_build_valid;

    uint32_t dev_sq_tail, next_rg_to_issue, rgs_finished, sps_scheduled, sps_finished, cq_head;
    uint32_t sq_inflight_key, sq_inflight_payload, num_groups_inserted, pair_count;
    uint32_t group_overflow, expr_overflow, device_abort_seen, wave_stop_flag, wave_ctas_exited;
    unsigned long long stat_waves_executed, stat_subpages_read, stat_subpages_skipped;
    unsigned long long stat_bloom_pruned_subpages, stat_matched_rows;
};

__device__ __forceinline__ bool SipBloomMayContain(const SipProbeKernelState *st, int64_t key) {
    if (st->bloom_enabled == 0u) return true;
    const uint64_t h1 = WaveMix64(static_cast<uint64_t>(key) ^ st->bloom_hash_seed);
    const uint64_t h2 = WaveMix64(h1 ^ 0x9E3779B97F4A7C15ULL);
    const uint64_t m = st->bloom_bit_mask;
    const uint64_t b0 = h1 & m, b1 = h2 & m, b2 = (h1 + h2) & m;
    return (((st->d_bloom_bits[b0 >> 6u] >> (b0 & 63u)) & 1ULL) != 0ULL) &&
           (((st->d_bloom_bits[b1 >> 6u] >> (b1 & 63u)) & 1ULL) != 0ULL) &&
           (((st->d_bloom_bits[b2 >> 6u] >> (b2 & 63u)) & 1ULL) != 0ULL);
}

__device__ __forceinline__ bool SipBuildHtHasMatch(const SipProbeKernelState *st, int64_t key) {
    if (st->ht_slot_count == 0ULL) return false;
    const uint64_t start = WaveMix64(static_cast<uint64_t>(key) ^ st->bloom_hash_seed) & st->ht_slot_mask;
    for (uint64_t p = 0ULL; p < st->ht_slot_count; ++p) {
        const uint64_t slot = (start + p) & st->ht_slot_mask;
        if (st->d_ht_occupied[slot] == 0u) return false;
        if (st->d_ht_keys[slot] == key) return true;
    }
    return false;
}

__device__ __forceinline__ CodecDecodeMeta MakeSipDecodeMeta(const SipChunkColMeta &m) {
    return CodecDecodeMeta{m.row_count, m.inner_codec, m.validity_mode, m.elem_bytes,
                           m.is_signed, m.is_floating, m.layout_kind, 0u};
}

static __device__ __noinline__ bool EvalSipE3PredRow(
    const TenzzaExprProgramDesc *prog, const tenzza::expr::ExprProgramMeta *meta,
    const SipChunkColMeta *key_metas, const TzdbSubPageResetEntry *key_sp_resets,
    uint32_t num_rgs, uint32_t rg, uint32_t sp_local,
    const uint8_t *kslot_base, uint32_t row_in_rg, uint32_t *d_expr_overflow) {
    auto loader = [&](uint8_t col_idx, uint64_t &val_out, bool &valid_out) {
        const uint32_t slot = static_cast<uint32_t>(col_idx) * num_rgs + rg;
        const SipChunkColMeta &fm = key_metas[slot];
        const TzdbSubPageResetEntry *sr =
            key_sp_resets ? &key_sp_resets[slot * TZDB_SUBPAGES_PER_RG + sp_local] : nullptr;
        int64_t iv = 0LL; double fv = 0.0; uint64_t raw_bits = 0ULL;
        valid_out = DecodeSlotValue(kslot_base + fm.slot_byte_off, MakeSipDecodeMeta(fm),
                                    row_in_rg, row_in_rg, iv, fv, &raw_bits, nullptr, sr);
        val_out = valid_out ? raw_bits : 0ULL;
    };
    const auto r = tenzza::expr::inlined::EvalFixedExprWithLoader(*prog, *meta, loader);
    if (r.overflow != 0u) { tenzza_dev_atomic_store_u32(d_expr_overflow, 1u); return false; }
    return (r.valid != 0u) && (r.val != 0ULL);
}

template <typename T>
__device__ __forceinline__ bool EvalOrdOp(uint32_t op, T v, T lo, T hi) {
    switch (op) {
        case TENZZA_GPUSCHED_PRED_EQ: return v == lo;
        case TENZZA_GPUSCHED_PRED_NE: return v != lo;
        case TENZZA_GPUSCHED_PRED_LT: return v < lo;
        case TENZZA_GPUSCHED_PRED_LE: return v <= lo;
        case TENZZA_GPUSCHED_PRED_GT: return v > lo;
        case TENZZA_GPUSCHED_PRED_GE: return v >= lo;
        case TENZZA_GPUSCHED_PRED_BETWEEN: return v >= lo && v <= hi;
        default: return false;
    }
}

__device__ __forceinline__ bool EvalSipPredRow(const SipPredSpec &pred, bool valid, int64_t iv,
                                               double fv, uint64_t v_prefix8, bool is_varchar,
                                               const int64_t *in_set_pool) {
    if (pred.op == TENZZA_GPUSCHED_PRED_IS_NULL) return !valid;
    if (pred.op == TENZZA_GPUSCHED_PRED_IS_NOT_NULL) return valid;
    if (!valid) return false;
    if ((pred.flags & kPredFlagIsFloat) != 0u && !is_varchar) {
        return EvalOrdOp(pred.op, tenzza::common::semantics::DoubleTotalOrderKey(fv),
                         tenzza::common::semantics::DoubleTotalOrderKey(pred.lo_f64),
                         tenzza::common::semantics::DoubleTotalOrderKey(pred.hi_f64));
    }
    if (pred.op == TENZZA_GPUSCHED_PRED_IN_SET) {
        const uint64_t cmp = (is_varchar && (pred.flags & kPredFlagVarcharPrefix8))
                                 ? v_prefix8 : static_cast<uint64_t>(iv);
        for (uint32_t i = 0u; i < pred.in_set_count; ++i) {
            if (cmp == static_cast<uint64_t>(in_set_pool[pred.in_set_offset + i])) return true;
        }
        return false;
    }
    if ((pred.flags & kPredFlagIsUnsigned) != 0u || is_varchar) {
        const uint64_t uv = (is_varchar && (pred.flags & kPredFlagVarcharPrefix8))
                                ? v_prefix8 : static_cast<uint64_t>(iv);
        return EvalOrdOp(pred.op, uv, static_cast<uint64_t>(pred.lo_i64), static_cast<uint64_t>(pred.hi_i64));
    }
    return EvalOrdOp(pred.op, iv, pred.lo_i64, pred.hi_i64);
}

__device__ __forceinline__ bool SipRgZoneMapMayMatch(const SipProbeKernelState *st, uint32_t rg) {
    for (uint32_t p = 0u; p < st->num_preds; ++p) {
        const SipPredSpec &pred = st->preds[p];
        if (pred.e3_idx != kNoE3Idx) continue;
        const SipChunkColMeta &m = st->key_metas[pred.col_slot * st->num_rgs + rg];
        if (!EvalRgPredZoneMapBloomSkipMayMatch(
                pred.op, pred.flags, pred.lo_i64, pred.hi_i64, pred.lo_f64, pred.hi_f64,
                pred.in_set_offset, pred.in_set_count, st->in_set_pool, m.row_count, m.inner_codec,
                m.validity_mode, m.has_zone_map, m.min_i64, m.max_i64, m.min_f64, m.max_f64,
                m.null_count, m.bloom64, m.has_bloom64, m.skip_pruned)) {
            return false;
        }
    }
    return true;
}

__device__ __forceinline__ bool SipSubPageStatsMayMatch(const SipProbeKernelState *st, uint32_t rg,
                                                        uint32_t sp_local, uint32_t sp_rows) {
    if (st->key_sp_stats == nullptr) return true;
    for (uint32_t p = 0u; p < st->num_preds; ++p) {
        const SipPredSpec &pred = st->preds[p];
        if (pred.e3_idx != kNoE3Idx) continue;
        const TzdbSubPageStatsEntry &se =
            st->key_sp_stats[(pred.col_slot * st->num_rgs + rg) * TZDB_SUBPAGES_PER_RG + sp_local];
        if (!EvalSubPageStatsPredMayMatch(
                se, sp_rows, pred.op, pred.flags, pred.lo_i64, pred.hi_i64, pred.lo_f64,
                pred.hi_f64, pred.in_set_offset, pred.in_set_count, st->in_set_pool)) {
            return false;
        }
    }
    return true;
}

__device__ __forceinline__ void EmitOrAggSipRow(SipProbeKernelState *st, uint32_t rg,
                                                uint32_t sp_local, uint32_t row_in_rg,
                                                uint32_t row_in_sp, const uint8_t *pslot_base,
                                                bool build_valid, int64_t build_payload) {
    atomicAdd(&st->stat_matched_rows, 1ULL);
    if (st->pair_mode != 0u) {
        const uint32_t pos = atomicAdd(&st->pair_count, 1u);
        if (pos < st->max_groups) {
            st->pair_row_ids[pos] = static_cast<int64_t>(st->key_metas[rg].row_start + row_in_rg);
            st->pair_build_payloads[pos] = build_valid ? static_cast<uint64_t>(build_payload) : 0ULL;
            st->pair_build_valid[pos] = build_valid ? 1u : 0u;
        } else {
            tenzza_dev_atomic_store_u32(&st->group_overflow, 1u);
        }
        return;
    }

    int64_t gkeys[kMaxGroupKeys] = {0LL, 0LL, 0LL, 0LL};
    uint32_t gvalid_mask = 0u;
    for (uint32_t k = 0u; k < st->num_group_keys; ++k) {
        const uint32_t pc = st->group_key_payload_slots[k];
        if (pc == TENZZA_NO_COL) {
            if (build_valid) { gkeys[k] = build_payload; gvalid_mask |= (1u << k); }
        } else {
            const uint32_t pslot_m = pc * st->num_rgs + rg;
            const SipChunkColMeta &m = st->payload_metas[pslot_m];
            const TzdbSubPageResetEntry *sr =
                st->payload_sp_resets ? &st->payload_sp_resets[pslot_m * TZDB_SUBPAGES_PER_RG + sp_local] : nullptr;
            int64_t kv = 0LL; double kfv = 0.0;
            if (DecodeSlotValue(pslot_base + m.slot_byte_off, MakeSipDecodeMeta(m), row_in_rg, row_in_sp,
                                kv, kfv, nullptr, nullptr, sr)) {
                gkeys[k] = kv; gvalid_mask |= (1u << k);
            }
        }
    }
    const uint32_t gslot = WaveFindOrInsertGroup(
        st->ht_slots, st->ht_cap, st->ht_mask, st->num_group_keys, st->max_groups,
        gkeys, gvalid_mask, st->fd_stripped_mask, &st->num_groups_inserted, &st->group_overflow);
    if (gslot == kQueueEmptySentinel) return;

    for (uint32_t a = 0u; a < st->num_aggs; ++a) {
        const WaveAggSpec &agg = st->aggs[a];
        const uint32_t idx = a * st->ht_cap + gslot;
        if (agg.agg_op == TENZZA_GPUSCHED_AGG_COUNT_STAR) {
            atomicAdd(reinterpret_cast<unsigned long long *>(&st->agg_lo[idx]), 1ULL);
            continue;
        }
        int64_t iv = 0LL; double fv = 0.0; bool valid = false, is_signed = true;
        if (agg.payload_col_slot == TENZZA_NO_COL) {
            valid = build_valid; iv = build_payload; fv = static_cast<double>(build_payload);
        } else {
            const uint32_t pslot_m = agg.payload_col_slot * st->num_rgs + rg;
            const SipChunkColMeta &m = st->payload_metas[pslot_m];
            const TzdbSubPageResetEntry *sr =
                st->payload_sp_resets ? &st->payload_sp_resets[pslot_m * TZDB_SUBPAGES_PER_RG + sp_local] : nullptr;
            valid = DecodeSlotValue(pslot_base + m.slot_byte_off, MakeSipDecodeMeta(m), row_in_rg, row_in_sp,
                                    iv, fv, nullptr, nullptr, sr);
            is_signed = (m.is_signed != 0u);
        }
        if (!valid) continue;
        WaveAccumulateAggSlot(st->agg_lo, st->agg_hi, st->agg_non_null, idx, agg, is_signed, iv, fv);
    }
}

__device__ __forceinline__ void ProbeHtAndEmitRow(SipProbeKernelState *st, uint32_t rg,
                                                  uint32_t sp_local, uint32_t row_in_rg,
                                                  uint32_t row_in_sp, const uint8_t *kslot_base,
                                                  const uint8_t *pslot_base) {
    if (st->join_kind == TENZZA_GPUSCHED_JOIN_ANTI) {
        EmitOrAggSipRow(st, rg, sp_local, row_in_rg, row_in_sp, pslot_base, false, 0LL);
        return;
    }
    const SipChunkColMeta &km0 = st->key_metas[rg];
    const TzdbSubPageResetEntry *ksr0 =
        st->key_sp_resets ? &st->key_sp_resets[rg * TZDB_SUBPAGES_PER_RG + sp_local] : nullptr;
    int64_t jk = 0LL; double kfv = 0.0;
    const bool kv = DecodeSlotValue(kslot_base + km0.slot_byte_off, MakeSipDecodeMeta(km0),
                                    row_in_rg, row_in_rg, jk, kfv, nullptr, nullptr, ksr0);
    if (!kv || st->ht_slot_count == 0ULL || (st->bloom_enabled != 0u && !SipBloomMayContain(st, jk))) {
        if (st->join_kind == TENZZA_GPUSCHED_JOIN_LEFT) {
            EmitOrAggSipRow(st, rg, sp_local, row_in_rg, row_in_sp, pslot_base, false, 0LL);
        }
        return;
    }
    const uint64_t start = WaveMix64(static_cast<uint64_t>(jk) ^ st->bloom_hash_seed) & st->ht_slot_mask;
    uint32_t hits = 0u;
    for (uint64_t p = 0ULL; p < st->ht_slot_count; ++p) {
        if (tenzza_dev_atomic_load_u32(&st->group_overflow) != 0u ||
            tenzza_dev_atomic_load_u32(&st->expr_overflow) != 0u) return;
        const uint64_t slot = (start + p) & st->ht_slot_mask;
        if (st->d_ht_occupied[slot] == 0u) break;
        if (st->d_ht_keys[slot] == jk) {
            EmitOrAggSipRow(st, rg, sp_local, row_in_rg, row_in_sp, pslot_base, true,
                            st->d_ht_payloads ? st->d_ht_payloads[slot] : 0LL);
            ++hits;
            if (st->join_kind == TENZZA_GPUSCHED_JOIN_SEMI) break;
        }
    }
    if (hits == 0u && st->join_kind == TENZZA_GPUSCHED_JOIN_LEFT) {
        EmitOrAggSipRow(st, rg, sp_local, row_in_rg, row_in_sp, pslot_base, false, 0LL);
    }
}

__device__ __forceinline__ bool IssueSipPayloadSqesBlock0(SipProbeKernelState *st, MappedRingHeader *hdr,
                                                          GpuIoSqEntry *sq, uint32_t sp_id, uint32_t pslot,
                                                          const volatile uint32_t *d_cancel_flag) {
    const uint32_t rg = st->sp_slots[sp_id].rg_idx, sp_local = st->sp_slots[sp_id].sp_local;
    const uint32_t P = st->num_payload_cols;
    st->sp_slots[sp_id].payload_slot = pslot;
    st->sp_slots[sp_id].pin_refcnt = 1u;
    st->sp_slots[sp_id].cols_pending = P;
    st->sp_slots[sp_id].state = SP_STATE_IN_FLIGHT;
    atomicAdd(&st->sq_inflight_payload, P);
    atomicAdd(&st->stat_subpages_read, 1ULL);
    const uint64_t slot_base = reinterpret_cast<uint64_t>(
        st->payload_pool + static_cast<uint64_t>(pslot) * st->payload_slot_stride);
    for (uint32_t pc = 0u; pc < P; ++pc) {
        const SipChunkColMeta &m = st->payload_metas[pc * st->num_rgs + rg];
        uint64_t foff = m.file_offset, flen = m.compressed_bytes;
        uint32_t flags = kSqFlagAssembleExtended;
        if (m.layout_kind == TZDB_SP_LAYOUT_CONTIGUOUS_INNER ||
            (m.layout_kind == TZDB_SP_LAYOUT_VARCHAR_RAW_SPLIT && m.outer_codec == TENZZA_CODEC_NONE)) {
            foff = m.file_offset + m.sp_offsets[sp_local];
            flen = static_cast<uint64_t>(m.sp_offsets[sp_local + 1u] - m.sp_offsets[sp_local]);
            flags |= kSqFlagCoalescable;
        } else if (m.layout_kind == TZDB_SP_LAYOUT_ALIGNED_OUTER_BLOCKS) {
            foff = m.file_offset + m.sp_offsets[sp_local];
            flen = static_cast<uint64_t>(m.sp_offsets[sp_local + 1u] - m.sp_offsets[sp_local]);
            flags |= kSqFlagCoalescable | kSqFlagCoalesceOuterBlock;
        } else if (m.layout_kind == TZDB_SP_LAYOUT_PLANAR_INNER ||
                   m.layout_kind == TZDB_SP_LAYOUT_ALIGNED_OUTER_PLANAR) {
            flags |= kSqFlagCoalescable;
        }
        if (!WaveEmitSqEntryBlock0(&st->dev_sq_tail, hdr, sq, OP_READ_SUBPAGE, sp_id, pslot, m.fd,
                                   pc, foff, flen, slot_base + m.slot_byte_off, 0ULL, 0u, flags,
                                   d_cancel_flag, &st->device_abort_seen, &st->wave_stop_flag,
                                   &st->group_overflow, &st->expr_overflow)) {
            return false;
        }
    }
    return true;
}

__device__ __forceinline__ void RecordSkippedSp(SipProbeKernelState *st, uint32_t sp_id,
                                                uint32_t pred_cnt, uint32_t bloom_cnt) {
    st->sp_slots[sp_id].surv_popcnt = 0u;
    st->sp_slots[sp_id].state = SP_STATE_DONE;
    atomicAdd(&st->stat_subpages_skipped, 1ULL);
    if (st->bloom_enabled != 0u &&
        (st->join_kind == TENZZA_GPUSCHED_JOIN_INNER || st->join_kind == TENZZA_GPUSCHED_JOIN_SEMI) &&
        pred_cnt > 0u && bloom_cnt == 0u) {
        atomicAdd(&st->stat_bloom_pruned_subpages, 1ULL);
    }
}

__device__ __forceinline__ void SipControlPlaneStepBlock0(SipProbeKernelState *st,
                                                          MappedRingHeader *hdr,
                                                          GpuIoSqEntry *sq,
                                                          GpuIoCqEntry *cq,
                                                          const volatile uint32_t *d_cancel_flag) {
    // Step A: Drain completed CQEs from Host Proxy into VRAM queues.
    WaveDrainCqesBlock0(&st->cq_head, hdr, cq, d_cancel_flag, &st->device_abort_seen,
                        &st->wave_stop_flag, &st->group_overflow, &st->expr_overflow, 64u,
                        [&](uint32_t op, uint32_t item, uint32_t, uint32_t, uint64_t) {
                            if (op == OP_READ_RG) {
                                atomicSub(&st->sq_inflight_key, 1u);
                                if (tenzza_dev_atomic_sub_u32(&st->rg_slots[item].cols_pending, 1u) == 1u) {
                                    st->rg_slots[item].state = RG_STATE_READY;
                                    (void)DevRingQueuePush(&st->ready_key_q, item,
                                                           &st->device_abort_seen,
                                                           &st->group_overflow, &st->expr_overflow);
                                }
                            } else if (op == OP_READ_SUBPAGE) {
                                atomicSub(&st->sq_inflight_payload, 1u);
                                if (tenzza_dev_atomic_sub_u32(&st->sp_slots[item].cols_pending, 1u) == 1u) {
                                    st->sp_slots[item].state = SP_STATE_READY;
                                    (void)DevRingQueuePush(&st->ready_payload_q, item,
                                                           &st->device_abort_seen,
                                                           &st->group_overflow, &st->expr_overflow);
                                }
                            }
                        });

    // Step B: Promote deferred payload sub-pages.
    if (!WavePollExternalAbortBlock0(hdr, d_cancel_flag, &st->device_abort_seen,
                                     &st->wave_stop_flag, &st->group_overflow, &st->expr_overflow) &&
        st->num_payload_cols > 0u) {
        for (int p = 0; p < 32; ++p) {
            if (tenzza_dev_atomic_load_u32(&st->sq_inflight_payload) + st->num_payload_cols >
                st->max_inflight_payload) break;
            if ((tenzza_dev_atomic_load_u32(&st->dev_sq_tail) -
                 tenzza_sys_atomic_load_u32(&hdr->sq_head)) +
                    st->num_payload_cols + 16u >= hdr->ring_capacity) break;
            uint32_t sp_id = 0u, pslot = 0u;
            if (!DevRingQueueTryPop(&st->deferred_sp_q, sp_id, &st->device_abort_seen,
                                    &st->group_overflow, &st->expr_overflow)) break;
            if (DevRingQueueTryPop(&st->free_payload_q, pslot, &st->device_abort_seen,
                                   &st->group_overflow, &st->expr_overflow)) {
                if (!IssueSipPayloadSqesBlock0(st, hdr, sq, sp_id, pslot, d_cancel_flag)) break;
            } else {
                (void)DevRingQueuePush(&st->deferred_sp_q, sp_id, &st->device_abort_seen,
                                       &st->group_overflow, &st->expr_overflow);
                break;
            }
        }
    }

    // Step C: Prefetch Probe key/filter RGs.
    if (!WavePollExternalAbortBlock0(hdr, d_cancel_flag, &st->device_abort_seen,
                                     &st->wave_stop_flag, &st->group_overflow, &st->expr_overflow)) {
        const uint32_t K = st->num_key_cols;
        for (int r = 0; r < 16; ++r) {
            if (tenzza_dev_atomic_load_u32(&st->sq_inflight_key) + K > st->max_inflight_key) break;
            if ((tenzza_dev_atomic_load_u32(&st->dev_sq_tail) -
                 tenzza_sys_atomic_load_u32(&hdr->sq_head)) + K + 16u >= hdr->ring_capacity) break;
            if (tenzza_dev_atomic_load_u32(&st->next_rg_to_issue) >= st->num_rgs) break;
            uint32_t kslot = 0u;
            if (!DevRingQueueTryPop(&st->free_key_q, kslot, &st->device_abort_seen,
                                    &st->group_overflow, &st->expr_overflow)) break;
            const uint32_t rg = atomicAdd(&st->next_rg_to_issue, 1u);
            if (rg >= st->num_rgs) {
                (void)DevRingQueuePush(&st->free_key_q, kslot, &st->device_abort_seen,
                                       &st->group_overflow, &st->expr_overflow);
                break;
            }
            if (!SipRgZoneMapMayMatch(st, rg)) {
                const uint32_t nsp = st->rg_slots[rg].num_subpages, sp0 = st->rg_slots[rg].sp_base_id;
                for (uint32_t s = 0u; s < nsp; ++s) st->sp_slots[sp0 + s].state = SP_STATE_DONE;
                st->rg_slots[rg].state = RG_STATE_DONE;
                atomicAdd(&st->stat_subpages_skipped, static_cast<unsigned long long>(nsp));
                __threadfence();
                atomicAdd(&st->rgs_finished, 1u);
                (void)DevRingQueuePush(&st->free_key_q, kslot, &st->device_abort_seen,
                                       &st->group_overflow, &st->expr_overflow);
                continue;
            }
            if (st->key_sp_stats != nullptr && st->rg_slots[rg].num_subpages >= 2u) {
                const uint32_t nsp = st->rg_slots[rg].num_subpages, sp0 = st->rg_slots[rg].sp_base_id;
                uint16_t surv_mask = 0u; uint32_t surv_cnt = 0u;
                for (uint32_t s = 0u; s < nsp; ++s) {
                    if (SipSubPageStatsMayMatch(st, rg, s, st->sp_slots[sp0 + s].sp_rows)) {
                        surv_mask |= static_cast<uint16_t>(1u << s); ++surv_cnt;
                    }
                }
                if (surv_cnt == 0u) {
                    for (uint32_t s = 0u; s < nsp; ++s) st->sp_slots[sp0 + s].state = SP_STATE_DONE;
                    st->rg_slots[rg].state = RG_STATE_DONE;
                    atomicAdd(&st->stat_subpages_skipped, static_cast<unsigned long long>(nsp));
                    __threadfence();
                    atomicAdd(&st->rgs_finished, 1u);
                    (void)DevRingQueuePush(&st->free_key_q, kslot, &st->device_abort_seen,
                                           &st->group_overflow, &st->expr_overflow);
                    continue;
                }
                if (st->rg_sp_surv_mask != nullptr) st->rg_sp_surv_mask[rg] = surv_mask;
            } else if (st->rg_sp_surv_mask != nullptr) {
                st->rg_sp_surv_mask[rg] = 0xFFFFu;
            }
            st->rg_slots[rg].filter_slot = kslot; st->rg_slots[rg].pin_refcnt = 1u;
            st->rg_slots[rg].cols_pending = K; st->rg_slots[rg].state = RG_STATE_IN_FLIGHT;
            atomicAdd(&st->sq_inflight_key, K);
            const uint64_t sbase = reinterpret_cast<uint64_t>(
                st->key_pool + static_cast<uint64_t>(kslot) * st->key_slot_stride);
            bool ok_emit = true;
            for (uint32_t kc = 0u; kc < K; ++kc) {
                const SipChunkColMeta &m = st->key_metas[kc * st->num_rgs + rg];
                if (!WaveEmitSqEntryBlock0(&st->dev_sq_tail, hdr, sq, OP_READ_RG, rg, kslot, m.fd,
                                           kc, m.file_offset, m.compressed_bytes,
                                           sbase + m.slot_byte_off, 0ULL, 0u,
                                           kSqFlagAssembleExtended, d_cancel_flag,
                                           &st->device_abort_seen, &st->wave_stop_flag,
                                           &st->group_overflow, &st->expr_overflow)) {
                    ok_emit = false;
                    break;
                }
            }
            if (!ok_emit) break;
        }
    }
}

__device__ __forceinline__ bool SipAllDoneDevice(const SipProbeKernelState *st,
                                                 uint32_t &sq_in_out,
                                                 uint32_t &ready_depth_out,
                                                 uint32_t &rgs_done_out,
                                                 uint32_t &sps_sched_out,
                                                 uint32_t &sps_done_out) {
    rgs_done_out = tenzza_dev_atomic_load_u32(&st->rgs_finished);
    sps_sched_out = tenzza_dev_atomic_load_u32(&st->sps_scheduled);
    sps_done_out = tenzza_dev_atomic_load_u32(&st->sps_finished);
    sq_in_out = tenzza_dev_atomic_load_u32(&st->sq_inflight_key) +
                tenzza_dev_atomic_load_u32(&st->sq_inflight_payload);
    const uint32_t rk_d = tenzza_dev_atomic_load_u32(&st->ready_key_q.tail) -
                          tenzza_dev_atomic_load_u32(&st->ready_key_q.head);
    const uint32_t rp_d = tenzza_dev_atomic_load_u32(&st->ready_payload_q.tail) -
                          tenzza_dev_atomic_load_u32(&st->ready_payload_q.head);
    const uint32_t ds_d = tenzza_dev_atomic_load_u32(&st->deferred_sp_q.tail) -
                          tenzza_dev_atomic_load_u32(&st->deferred_sp_q.head);
    ready_depth_out = rk_d + rp_d;
    return (rgs_done_out >= st->num_rgs) && (sps_done_out >= sps_sched_out) &&
           (sq_in_out == 0u) && (ready_depth_out == 0u) && (ds_d == 0u);
}

__global__ void SipProbeWaveWorkerKernel(SipProbeKernelState *st, MappedRingHeader *hdr,
                                         GpuIoSqEntry *sq, GpuIoCqEntry *cq,
                                         MappedProgressTail *progress_tail,
                                         const volatile uint32_t *d_cancel_flag,
                                         uint64_t wave_max_cycles) {
    const uint32_t tid = threadIdx.x;
    const uint64_t wave_t0 = clock64();
    const bool dedicated_ctrl_cta = (gridDim.x > 1u && blockIdx.x == 0u);
    __shared__ uint32_t s_task_kind, s_item_id;
    __shared__ uint32_t s_sp_pred_cnt[TZDB_SUBPAGES_PER_RG];
    __shared__ uint32_t s_sp_bloom_cnt[TZDB_SUBPAGES_PER_RG];
    __shared__ uint32_t s_sp_surv_cnt[TZDB_SUBPAGES_PER_RG];

    if (blockIdx.x == 0u && tid == 0u) atomicAdd(&st->stat_waves_executed, 1ULL);

    if (dedicated_ctrl_cta) {
        if (tid == 0u) {
            uint32_t poll_iter = 0u;
            while (true) {
                if (WavePollExternalAbortBlock0(hdr, d_cancel_flag, &st->device_abort_seen,
                                                &st->wave_stop_flag, &st->group_overflow,
                                                &st->expr_overflow)) break;
                SipControlPlaneStepBlock0(st, hdr, sq, cq, d_cancel_flag);
                uint32_t sq_in = 0u, r_d = 0u, rg_d = 0u, sp_s = 0u, sp_d = 0u;
                const bool done = SipAllDoneDevice(st, sq_in, r_d, rg_d, sp_s, sp_d);
                const bool time_up = (clock64() - wave_t0) >= wave_max_cycles;
                const bool aborted = WavePollExternalAbortBlock0(
                    hdr, d_cancel_flag, &st->device_abort_seen, &st->wave_stop_flag,
                    &st->group_overflow, &st->expr_overflow);
                if (done || time_up || aborted) {
                    tenzza_dev_atomic_store_u32(&st->wave_stop_flag, 1u);
                    break;
                }
                if ((++poll_iter & 31u) == 0u) {
                    PublishMappedProgressTail(
                        progress_tail, tenzza_dev_atomic_load_u32(&st->cq_head), rg_d + sp_d,
                        st->num_rgs + sp_s, 0u, 0u, sq_in, r_d,
                        static_cast<uint64_t>(st->stat_waves_executed),
                        static_cast<uint64_t>(st->stat_matched_rows),
                        static_cast<uint64_t>(st->stat_subpages_read),
                        static_cast<uint64_t>(st->stat_subpages_skipped));
                }
                WavePollBackoff(1000u);
            }
        }
    } else {
        while (true) {
            if (tid == 0u) {
                s_task_kind = 0u; s_item_id = 0u;
                if (gridDim.x == 1u) {
                    if (!WavePollExternalAbortBlock0(hdr, d_cancel_flag, &st->device_abort_seen,
                                                     &st->wave_stop_flag, &st->group_overflow,
                                                     &st->expr_overflow)) {
                        SipControlPlaneStepBlock0(st, hdr, sq, cq, d_cancel_flag);
                    }
                }
                const bool stop_now =
                    (gridDim.x > 1u && tenzza_dev_atomic_load_u32(&st->wave_stop_flag) != 0u) ||
                    (gridDim.x == 1u && (clock64() - wave_t0) >= wave_max_cycles) ||
                    WaveVramAbortTripped(&st->device_abort_seen, &st->group_overflow,
                                         &st->expr_overflow);
                if (!stop_now) {
                    uint32_t item = 0u;
                    if (DevRingQueueTryPop(&st->ready_payload_q, item, &st->device_abort_seen,
                                           &st->group_overflow, &st->expr_overflow)) {
                        s_task_kind = 1u; s_item_id = item;
                    } else if (DevRingQueueTryPop(&st->ready_key_q, item, &st->device_abort_seen,
                                                  &st->group_overflow, &st->expr_overflow)) {
                        s_task_kind = 2u; s_item_id = item;
                    } else {
                        uint32_t sq_in = 0u, r_d = 0u, rg_d = 0u, sp_s = 0u, sp_d = 0u;
                        if (!SipAllDoneDevice(st, sq_in, r_d, rg_d, sp_s, sp_d)) {
                            s_task_kind = 3u;
                            WavePollBackoff((gridDim.x == 1u) ? 1000u : 2000u);
                        }
                    }
                }
            }
            __syncthreads();
            const uint32_t task_kind = s_task_kind;
            const uint32_t item_id = s_item_id;
            __syncthreads();
            if (task_kind == 0u) break;
            if (task_kind == 3u) continue;

            if (task_kind == 1u) {
                const uint32_t sp_id = item_id;
                const DeviceSubPageSlot sp_info = st->sp_slots[sp_id];
                const uint32_t rg = sp_info.rg_idx, pslot = sp_info.payload_slot, kslot = st->rg_slots[rg].filter_slot;
                const uint8_t *kbase = st->key_pool + static_cast<uint64_t>(kslot) * st->key_slot_stride;
                const uint8_t *pbase = st->payload_pool + static_cast<uint64_t>(pslot) * st->payload_slot_stride;
                const uint64_t *mask = st->sp_bitmasks + static_cast<uint64_t>(sp_id) * st->words_per_sp;
                for (uint32_t r = tid; r < sp_info.sp_rows; r += blockDim.x) {
                    if (tenzza_dev_atomic_load_u32(&st->group_overflow) != 0u ||
                        tenzza_dev_atomic_load_u32(&st->expr_overflow) != 0u) break;
                    if (((mask[r >> 6u] >> (r & 63u)) & 1ULL) == 0ULL) continue;
                    ProbeHtAndEmitRow(st, rg, sp_info.sp_local, sp_info.sp_row_start + r, r, kbase, pbase);
                }
                __syncthreads();
                if (tid == 0u) {
                    st->sp_slots[sp_id].pin_refcnt = 0u; st->sp_slots[sp_id].state = SP_STATE_DONE;
                    (void)DevRingQueuePush(&st->free_payload_q, pslot, &st->device_abort_seen,
                                           &st->group_overflow, &st->expr_overflow);
                    __threadfence();
                    atomicAdd(&st->sps_finished, 1u);
                    if (tenzza_dev_atomic_sub_u32(&st->rg_slots[rg].pin_refcnt, 1u) == 1u) {
                        st->rg_slots[rg].state = RG_STATE_DONE;
                        (void)DevRingQueuePush(&st->free_key_q, kslot, &st->device_abort_seen,
                                               &st->group_overflow, &st->expr_overflow);
                        __threadfence();
                        atomicAdd(&st->rgs_finished, 1u);
                    }
                }
                __syncthreads();
            } else if (task_kind == 2u) {
                const uint32_t rg = item_id;
                const DeviceRgSlot rg_info = st->rg_slots[rg];
                const uint32_t kslot = rg_info.filter_slot;
                const uint8_t *kbase = st->key_pool + static_cast<uint64_t>(kslot) * st->key_slot_stride;
                const SipChunkColMeta &km0 = st->key_metas[rg];
                const CodecDecodeMeta kdm0 = MakeSipDecodeMeta(km0);
                if (tid < TZDB_SUBPAGES_PER_RG) { s_sp_pred_cnt[tid] = 0u; s_sp_bloom_cnt[tid] = 0u; s_sp_surv_cnt[tid] = 0u; }
                __syncthreads();

                const uint32_t nsp = rg_info.num_subpages, wps = st->words_per_sp, total_words = nsp * wps;
                const uint16_t sp_surv_mask = st->rg_sp_surv_mask ? st->rg_sp_surv_mask[rg] : 0xFFFFu;
                for (uint32_t widx = tid; widx < total_words; widx += blockDim.x) {
                    const uint32_t sp_local = widx / wps, w_local = widx - sp_local * wps;
                    const uint32_t sp_id = rg_info.sp_base_id + sp_local;
                    const uint32_t sp_rows = st->sp_slots[sp_id].sp_rows, sp_row0 = st->sp_slots[sp_id].sp_row_start;
                    const uint32_t lrow0 = w_local * 64u;
                    uint64_t mask_word = 0ULL;
                    uint32_t pred_hits = 0u, bloom_hits = 0u;
                    if (lrow0 < sp_rows && ((sp_surv_mask >> sp_local) & 1u) != 0u) {
                        const uint32_t limit = (sp_rows - lrow0 < 64u) ? (sp_rows - lrow0) : 64u;
                        for (uint32_t b = 0u; b < limit; ++b) {
                            const uint32_t r_rg = sp_row0 + lrow0 + b;
                            bool pred_ok = true;
                            for (uint32_t p = 0u; p < st->num_preds; ++p) {
                                const SipPredSpec &pred = st->preds[p];
                                if (pred.e3_idx != kNoE3Idx) {
                                    if (!EvalSipE3PredRow(&st->e3_progs[pred.e3_idx], &st->e3_metas[pred.e3_idx],
                                                          st->key_metas, st->key_sp_resets, st->num_rgs, rg,
                                                          sp_local, kbase, r_rg, &st->expr_overflow)) {
                                        pred_ok = false; break;
                                    }
                                    continue;
                                }
                                const uint32_t kslot_m = pred.col_slot * st->num_rgs + rg;
                                const SipChunkColMeta &fm = st->key_metas[kslot_m];
                                const TzdbSubPageResetEntry *sr =
                                    st->key_sp_resets ? &st->key_sp_resets[kslot_m * TZDB_SUBPAGES_PER_RG + sp_local] : nullptr;
                                int64_t iv = 0LL; double fv = 0.0; uint64_t vpfx8 = 0ULL;
                                const bool v = DecodeSlotValue(kbase + fm.slot_byte_off, MakeSipDecodeMeta(fm),
                                                               r_rg, r_rg, iv, fv, nullptr, &vpfx8, sr);
                                if (!EvalSipPredRow(pred, v, iv, fv, vpfx8, IsVarcharInnerCodec(fm.inner_codec), st->in_set_pool)) {
                                    pred_ok = false; break;
                                }
                            }
                            if (!pred_ok) continue;
                            ++pred_hits;
                            if (st->join_kind == TENZZA_GPUSCHED_JOIN_LEFT) { mask_word |= (1ULL << b); continue; }
                            const TzdbSubPageResetEntry *ksr0 =
                                st->key_sp_resets ? &st->key_sp_resets[rg * TZDB_SUBPAGES_PER_RG + sp_local] : nullptr;
                            int64_t jk = 0LL; double kfv = 0.0;
                            const bool kv = DecodeSlotValue(kbase + km0.slot_byte_off, kdm0, r_rg, r_rg, jk, kfv,
                                                            nullptr, nullptr, ksr0);
                            if (st->join_kind == TENZZA_GPUSCHED_JOIN_ANTI) {
                                if (!kv || st->ht_slot_count == 0ULL ||
                                    (st->bloom_enabled != 0u && !SipBloomMayContain(st, jk)) ||
                                    !SipBuildHtHasMatch(st, jk)) mask_word |= (1ULL << b);
                            } else if (kv) {
                                if (st->bloom_enabled == 0u || SipBloomMayContain(st, jk)) {
                                    ++bloom_hits;
                                    if (st->ht_slot_count > 0ULL && SipBuildHtHasMatch(st, jk)) mask_word |= (1ULL << b);
                                }
                            }
                        }
                    }
                    st->sp_bitmasks[static_cast<uint64_t>(sp_id) * wps + w_local] = mask_word;
                    if (pred_hits > 0u) atomicAdd(&s_sp_pred_cnt[sp_local], pred_hits);
                    if (bloom_hits > 0u) atomicAdd(&s_sp_bloom_cnt[sp_local], bloom_hits);
                    if (mask_word != 0ULL) atomicAdd(&s_sp_surv_cnt[sp_local], static_cast<uint32_t>(__popcll(mask_word)));
                }
                __threadfence();
                __syncthreads();

                if (st->num_payload_cols == 0u) {
                    for (uint32_t sp_local = 0u; sp_local < nsp; ++sp_local) {
                        if (s_sp_surv_cnt[sp_local] == 0u) continue;
                        const uint32_t sp_id = rg_info.sp_base_id + sp_local;
                        const DeviceSubPageSlot sp_info = st->sp_slots[sp_id];
                        const uint64_t *mask = st->sp_bitmasks + static_cast<uint64_t>(sp_id) * wps;
                        for (uint32_t r = tid; r < sp_info.sp_rows; r += blockDim.x) {
                            if (tenzza_dev_atomic_load_u32(&st->group_overflow) != 0u ||
                                tenzza_dev_atomic_load_u32(&st->expr_overflow) != 0u) break;
                            if (((mask[r >> 6u] >> (r & 63u)) & 1ULL) == 0ULL) continue;
                            ProbeHtAndEmitRow(st, rg, sp_local, sp_info.sp_row_start + r, r, kbase, nullptr);
                        }
                    }
                    __syncthreads();
                    if (tid == 0u) {
                        for (uint32_t s = 0u; s < nsp; ++s) {
                            const uint32_t sp_id = rg_info.sp_base_id + s;
                            if (s_sp_surv_cnt[s] == 0u) RecordSkippedSp(st, sp_id, s_sp_pred_cnt[s], s_sp_bloom_cnt[s]);
                            else { st->sp_slots[sp_id].surv_popcnt = s_sp_surv_cnt[s]; st->sp_slots[sp_id].state = SP_STATE_DONE; }
                        }
                        st->rg_slots[rg].pin_refcnt = 0u; st->rg_slots[rg].state = RG_STATE_DONE;
                        (void)DevRingQueuePush(&st->free_key_q, kslot, &st->device_abort_seen,
                                               &st->group_overflow, &st->expr_overflow);
                        __threadfence();
                        atomicAdd(&st->rgs_finished, 1u);
                    }
                } else if (tid == 0u) {
                    uint32_t live_sps = 0u;
                    for (uint32_t s = 0u; s < nsp; ++s) if (s_sp_surv_cnt[s] > 0u) ++live_sps;
                    if (live_sps == 0u) {
                        for (uint32_t s = 0u; s < nsp; ++s) {
                            RecordSkippedSp(st, rg_info.sp_base_id + s, s_sp_pred_cnt[s], s_sp_bloom_cnt[s]);
                        }
                        st->rg_slots[rg].pin_refcnt = 0u; st->rg_slots[rg].state = RG_STATE_DONE;
                        (void)DevRingQueuePush(&st->free_key_q, kslot, &st->device_abort_seen,
                                               &st->group_overflow, &st->expr_overflow);
                        __threadfence();
                        atomicAdd(&st->rgs_finished, 1u);
                    } else {
                        st->rg_slots[rg].pin_refcnt = live_sps;
                        __threadfence();
                        for (uint32_t s = 0u; s < nsp; ++s) {
                            const uint32_t sp_id = rg_info.sp_base_id + s;
                            if (s_sp_surv_cnt[s] == 0u) {
                                RecordSkippedSp(st, sp_id, s_sp_pred_cnt[s], s_sp_bloom_cnt[s]);
                                continue;
                            }
                            st->sp_slots[sp_id].surv_popcnt = s_sp_surv_cnt[s];
                            atomicAdd(&st->sps_scheduled, 1u);
                            st->sp_slots[sp_id].state = SP_STATE_DEFERRED;
                            (void)DevRingQueuePush(&st->deferred_sp_q, sp_id, &st->device_abort_seen,
                                                   &st->group_overflow, &st->expr_overflow);
                        }
                    }
                }
                __syncthreads();
            }
        }
    }

    // Wave-exit exact summary flush into zero-copy MappedProgressTail (final exiting CTA).
    __syncthreads();
    if (tid == 0u) {
        __threadfence();
        if (atomicAdd(&st->wave_ctas_exited, 1u) + 1u == gridDim.x) {
            st->wave_ctas_exited = 0u;
            st->wave_stop_flag = 0u;
            uint32_t sq_in = 0u, r_d = 0u, rg_d = 0u, sp_s = 0u, sp_d = 0u;
            const bool done = SipAllDoneDevice(st, sq_in, r_d, rg_d, sp_s, sp_d);
            uint32_t errs = 0u;
            if (tenzza_dev_atomic_load_u32(&st->group_overflow) != 0u) errs |= kProgressErrGroupOverflow;
            if (tenzza_dev_atomic_load_u32(&st->expr_overflow) != 0u) errs |= kProgressErrExprOverflow;
            if (tenzza_dev_atomic_load_u32(&st->device_abort_seen) != 0u) errs |= kProgressErrDeviceAbort;
            PublishMappedProgressTail(
                progress_tail, tenzza_dev_atomic_load_u32(&st->cq_head), rg_d + sp_d,
                st->num_rgs + sp_s, done ? 1u : 0u, errs, sq_in, r_d,
                static_cast<uint64_t>(atomicAdd(&st->stat_waves_executed, 0ULL)),
                static_cast<uint64_t>(atomicAdd(&st->stat_matched_rows, 0ULL)),
                static_cast<uint64_t>(atomicAdd(&st->stat_subpages_read, 0ULL)),
                static_cast<uint64_t>(atomicAdd(&st->stat_subpages_skipped, 0ULL)));
        }
    }
}

// ---------------- Host Helpers ----------------

inline int32_t SipMapChunkDType(const TenzzaGpuSchedColChunkMeta &m) noexcept {
    if (IsVarcharInnerCodec(m.inner_codec)) return TENZZA_DTYPE_VARCHAR;
    if (m.is_floating != 0u) return (m.elem_bytes == 4u) ? TENZZA_DTYPE_F32 : TENZZA_DTYPE_F64;
    if (m.is_signed != 0u) {
        return (m.elem_bytes == 1u) ? TENZZA_DTYPE_I8 : (m.elem_bytes == 2u) ? TENZZA_DTYPE_I16
             : (m.elem_bytes == 4u) ? TENZZA_DTYPE_I32 : TENZZA_DTYPE_I64;
    }
    return (m.elem_bytes == 1u) ? TENZZA_DTYPE_U8 : (m.elem_bytes == 2u) ? TENZZA_DTYPE_U16
         : (m.elem_bytes == 4u) ? TENZZA_DTYPE_U32 : TENZZA_DTYPE_U64;
}

inline void FillSipMetaPair(const TenzzaGpuSchedColChunkMeta &src, uint8_t eff_layout,
                            uint32_t rg_nsp, uint32_t rg_rps,
                            SipChunkColMeta &dst, ProxyChunkAssemblyMeta &pm) noexcept {
    dst.fd = src.fd; dst.compressed_bytes = src.compressed_bytes; dst.file_offset = src.file_offset;
    dst.row_start = src.row_start; dst.row_count = src.row_count;
    dst.valid_offset = src.subpage_entry.valid_offset; dst.valid_bytes = src.subpage_entry.valid_bytes;
    dst.header_bytes = src.subpage_entry.header_bytes;
    dst.min_i64 = src.min_i64; dst.max_i64 = src.max_i64; dst.min_f64 = src.min_f64; dst.max_f64 = src.max_f64;
    dst.null_count = src.null_count; dst.inner_codec = src.inner_codec; dst.outer_codec = src.outer_codec;
    dst.validity_mode = src.validity_mode; dst.elem_bytes = src.elem_bytes; dst.is_signed = src.is_signed;
    dst.is_floating = src.is_floating; dst.has_zone_map = src.has_zone_map; dst.layout_kind = eff_layout;
    dst.num_subpages = static_cast<uint8_t>(rg_nsp); dst.rows_per_sp = static_cast<uint16_t>(rg_rps);
    std::memcpy(dst.sp_offsets, src.subpage_entry.sp_offsets, sizeof(dst.sp_offsets));

    pm.fd = src.fd; pm.file_offset = src.file_offset; pm.compressed_bytes = src.compressed_bytes;
    pm.uncompressed_bytes = src.uncompressed_bytes; pm.row_count = src.row_count;
    pm.inner_codec = src.inner_codec; pm.outer_codec = src.outer_codec; pm.validity_mode = src.validity_mode;
    pm.elem_bytes = src.elem_bytes; pm.eff_layout_kind = eff_layout; pm.subpage_entry = src.subpage_entry;
}

} // namespace

int32_t RunSipProbeWaveSessionEx(int32_t device_id, const TenzzaGpuSchedulerConfig &cfg,
                                 HostIoProxy &proxy, hipStream_t s_comp, hipEvent_t wave_ev,
                                 const TenzzaGpuSchedSipProbeDesc *desc,
                                 const SipProbeStageExtOpts *ext_opts,
                                 TenzzaGpuSchedSipProbeResult *result_out) {
    using namespace tenzza::runtime;
    const SipProbeStageExtOpts opts = (ext_opts != nullptr) ? *ext_opts : SipProbeStageExtOpts{};
    const uint32_t transport_kind = proxy.TransportKind();
    result_out->stats.transport_kind = transport_kind;
    auto fail = [&](int32_t code) -> int32_t { result_out->status = code; return code; };

    // 1. Validate arguments & Bloom/HashTable contracts.
    const bool pair_mode = (desc->num_aggs == 0u && desc->num_group_keys == 0u);
    const bool bloom_enabled = (desc->d_bloom_bits != nullptr && desc->bloom_num_bits > 0ULL);
    if (desc->join_kind > TENZZA_GPUSCHED_JOIN_LEFT || desc->max_groups == 0u || desc->max_groups > (1u << 26) ||
        desc->num_probe_key_cols > kMaxFilterCols || desc->num_probe_payload_cols > kMaxPayloadCols ||
        desc->num_probe_preds > kMaxPreds || desc->num_group_keys > kMaxGroupKeys || desc->num_aggs > kMaxAggs ||
        (desc->num_aggs == 0u && desc->num_group_keys > 0u) ||
        (opts.limit_k > 0ULL && !pair_mode && opts.order_agg_slot >= desc->num_aggs) ||
        (desc->num_rgs > 0u && (desc->num_probe_key_cols == 0u || desc->probe_key_chunks == nullptr)) ||
        (desc->num_rgs > 0u && desc->num_probe_payload_cols > 0u && desc->probe_payload_chunks == nullptr) ||
        (desc->num_probe_preds > 0u && desc->probe_preds == nullptr) ||
        (desc->d_bloom_bits == nullptr && desc->bloom_num_bits > 0ULL) ||
        (bloom_enabled && (desc->bloom_num_bits < 64ULL || (desc->bloom_num_bits & (desc->bloom_num_bits - 1ULL)) != 0ULL)) ||
        (desc->ht_slot_count > 0ULL && ((desc->ht_slot_count & (desc->ht_slot_count - 1ULL)) != 0ULL ||
                                        desc->d_ht_keys == nullptr || desc->d_ht_occupied == nullptr))) {
        return fail(TENZZA_PRIM_ERR_INVALID_ARG);
    }
    uint32_t order_agg_idx = 0u;
    const bool apply_topn = opts.apply_topn_sort || (opts.limit_k > 0ULL);
    if (!pair_mode) {
        if ((desc->num_group_keys > 0u && (desc->group_key_payload_slots == nullptr || desc->out_group_keys == nullptr)) ||
            desc->aggs == nullptr || desc->out_agg_lo == nullptr ||
            (apply_topn && opts.order_agg_slot >= desc->num_aggs)) return fail(TENZZA_PRIM_ERR_INVALID_ARG);
        for (uint32_t k = 0u; k < desc->num_group_keys; ++k) {
            const uint32_t s = desc->group_key_payload_slots[k];
            if ((s >= desc->num_probe_payload_cols && !(s == TENZZA_NO_COL && desc->d_ht_payloads != nullptr)) ||
                desc->out_group_keys[k] == nullptr) return fail(TENZZA_PRIM_ERR_INVALID_ARG);
        }
        uint32_t dst_mask = 0u;
        for (uint32_t a = 0u; a < desc->num_aggs; ++a) {
            const uint32_t ds = desc->aggs[a].dst_slot;
            if (desc->aggs[a].agg_op > TENZZA_GPUSCHED_AGG_MAX_F64 ||
                ds >= desc->num_aggs || ((dst_mask >> ds) & 1u) != 0u || desc->out_agg_lo[ds] == nullptr) {
                return fail(TENZZA_PRIM_ERR_INVALID_ARG);
            }
            dst_mask |= (1u << ds);
            if (ds == opts.order_agg_slot) order_agg_idx = a;
            if (desc->aggs[a].agg_op != TENZZA_GPUSCHED_AGG_COUNT_STAR) {
                const uint32_t ps = desc->aggs[a].payload_col_slot;
                if (ps >= desc->num_probe_payload_cols && !(ps == TENZZA_NO_COL && desc->d_ht_payloads != nullptr)) {
                    return fail(TENZZA_PRIM_ERR_INVALID_ARG);
                }
            }
        }
    }

    const uint64_t eff_cancel =
        (desc->cancel_token_handle != 0ULL) ? desc->cancel_token_handle : GetActiveThreadCancelTokenHandle();
    if (eff_cancel != 0ULL && IsCancelTokenTriggered(eff_cancel)) return fail(TENZZA_PRIM_ERR_CANCELLED);

    if (desc->num_rgs == 0u) {
        if (!pair_mode && desc->num_group_keys == 0u) {
            uint64_t out_n = 0ULL;
            const int32_t erc = FinalizeEmptyUngroupedOnGpu(
                device_id, s_comp, desc->num_aggs, desc->aggs, desc->dst_is_device != 0u,
                opts.limit_k, opts.offset_m, opts.having_expr, desc->out_agg_lo, desc->out_agg_hi,
                desc->out_agg_valid, out_n);
            if (erc != TENZZA_PRIM_OK) return fail(erc);
            result_out->out_row_or_group_count = out_n;
        }
        return fail(TENZZA_PRIM_OK);
    }

    const uint32_t num_rgs = desc->num_rgs, K = desc->num_probe_key_cols, P = desc->num_probe_payload_cols;

    // Validate probe predicates & optional E3 bytecode programs.
    std::vector<SipPredSpec> h_preds(desc->num_probe_preds);
    std::vector<int64_t> h_in_set_pool;
    std::vector<TenzzaExprProgramDesc> h_e3_progs;
    std::vector<tenzza::expr::ExprProgramMeta> h_e3_metas;
    std::vector<TenzzaColumnView> synth_views(K);
    for (uint32_t kc = 0u; kc < K; ++kc) {
        synth_views[kc].dtype = SipMapChunkDType(desc->probe_key_chunks[kc * num_rgs]);
        synth_views[kc].storage_kind = TENZZA_STORAGE_FLAT;
    }
    for (uint32_t p = 0u; p < desc->num_probe_preds; ++p) {
        const auto &ps = desc->probe_preds[p];
        h_preds[p] = {ps.col_slot, ps.op, ps.lo_i64, ps.hi_i64, ps.lo_f64, ps.hi_f64,
                      static_cast<uint32_t>(h_in_set_pool.size()), ps.in_set_count, ps.flags, kNoE3Idx};
        if (ps.e3_prog_or_null != nullptr) {
            const auto &prog = *ps.e3_prog_or_null;
            if (prog.output_dtype != TENZZA_DTYPE_BOOL || prog.num_inputs > K) return fail(TENZZA_PRIM_ERR_UNSUPPORTED);
            std::vector<TenzzaColumnView> p_views = synth_views;
            for (uint16_t pc = 0u; pc < prog.num_instructions; ++pc) {
                const TenzzaExprInstr &ins = prog.instructions[pc];
                if (ins.opcode == TENZZA_EOP_COLUMN && ins.src0_reg < K && ins.result_type == TENZZA_DTYPE_BOOL) {
                    const auto &fm0 = desc->probe_key_chunks[static_cast<size_t>(ins.src0_reg) * num_rgs];
                    if (fm0.elem_bytes == 1u && fm0.is_floating == 0u && !IsVarcharInnerCodec(fm0.inner_codec)) {
                        p_views[ins.src0_reg].dtype = TENZZA_DTYPE_BOOL;
                    }
                }
            }
            tenzza::expr::ExprProgramMeta e3_meta{};
            const uint32_t eff_in = (prog.num_inputs > 0u && prog.num_inputs <= K) ? prog.num_inputs : K;
            if (!tenzza::expr::inlined::CanInlineEvalFixedProgram(&prog, p_views.data(), eff_in, 0ULL, e3_meta)) {
                return fail(TENZZA_PRIM_ERR_UNSUPPORTED);
            }
            h_preds[p].e3_idx = static_cast<uint32_t>(h_e3_progs.size());
            h_e3_progs.push_back(prog); h_e3_metas.push_back(e3_meta);
            continue;
        }
        if (ps.op > TENZZA_GPUSCHED_PRED_IN_SET || ps.col_slot >= K ||
            (ps.op == TENZZA_GPUSCHED_PRED_IN_SET && ps.in_set_count > 0u && !ps.in_set_vals)) {
            return fail(TENZZA_PRIM_ERR_INVALID_ARG);
        }
        if (ps.op == TENZZA_GPUSCHED_PRED_IN_SET && ps.in_set_count > 0u) {
            h_in_set_pool.insert(h_in_set_pool.end(), ps.in_set_vals, ps.in_set_vals + ps.in_set_count);
        }
    }

    // 2. Build RG & Sub-Page directory tables and compute slot byte bounds.
    std::vector<DeviceRgSlot> h_rg_slots(num_rgs);
    std::vector<uint32_t> rg_max_sp_rows(num_rgs, 64u);
    std::vector<DeviceSubPageSlot> h_sp_slots;
    std::vector<uint32_t> sp_to_rg, sp_to_local, sp_to_rows, sp_to_row_start;
    uint32_t max_rows_per_sp = 64u;
    for (uint32_t rg = 0u; rg < num_rgs; ++rg) {
        const auto &ref_m = desc->probe_key_chunks[rg];
        const TenzzaGpuSchedColChunkMeta *sp_ref = &ref_m;
        uint32_t best_nsp = (ref_m.subpage_entry.num_subpages <= TZDB_SUBPAGES_PER_RG) ? ref_m.subpage_entry.num_subpages : 0u;
        for (uint32_t pc = 0u; pc < P; ++pc) {
            const auto &cand = desc->probe_payload_chunks[pc * num_rgs + rg];
            if (cand.subpage_entry.num_subpages > best_nsp && cand.subpage_entry.num_subpages <= TZDB_SUBPAGES_PER_RG) {
                best_nsp = cand.subpage_entry.num_subpages; sp_ref = &cand;
            }
        }
        const uint32_t rg_rows = ref_m.row_count;
        const uint32_t rps = sp_ref->subpage_entry.rows_per_sp ? sp_ref->subpage_entry.rows_per_sp : TZDB_SUBPAGE_ROWS;
        const uint32_t nsp = (sp_ref->subpage_entry.num_subpages > 0u && sp_ref->subpage_entry.num_subpages <= TZDB_SUBPAGES_PER_RG)
                                 ? sp_ref->subpage_entry.num_subpages
                                 : (rg_rows == 0u ? 1u : std::min<uint32_t>(TZDB_SUBPAGES_PER_RG, (rg_rows + rps - 1u) / rps));
        max_rows_per_sp = std::max(max_rows_per_sp, rps);
        h_rg_slots[rg] = {rg_rows, static_cast<uint32_t>(h_sp_slots.size()), nsp, rps, 0u, 0u, 0u, RG_STATE_COLD};
        for (uint32_t s = 0u; s < nsp; ++s) {
            const uint32_t r0 = s * rps, rem = (r0 < rg_rows) ? (rg_rows - r0) : 0u;
            const uint32_t sp_rows = (s + 1u == nsp) ? rem : std::min(rps, rem);
            rg_max_sp_rows[rg] = std::max(rg_max_sp_rows[rg], sp_rows);
            max_rows_per_sp = std::max(max_rows_per_sp, sp_rows);
            h_sp_slots.push_back({rg, s, r0, sp_rows, 0u, 0u, 0u, 0u, SP_STATE_COLD, 0u});
            sp_to_rg.push_back(rg); sp_to_local.push_back(s); sp_to_rows.push_back(sp_rows); sp_to_row_start.push_back(r0);
        }
    }
    const uint32_t total_subpages = static_cast<uint32_t>(h_sp_slots.size());
    const uint32_t words_per_sp = (max_rows_per_sp + 63u) / 64u;

    TzdbHydratedSessionMeta hydrated{};
    HydrateTzdbSchedulerMeta(desc->probe_key_chunks, K, desc->probe_payload_chunks, P, num_rgs,
                             desc->probe_preds, desc->num_probe_preds, hydrated);
    bool any_key_resets = false;
    for (uint8_t fl : hydrated.filter_has_resets) if (fl != 0u) { any_key_resets = true; break; }
    bool any_payload_resets = false;
    for (uint8_t fl : hydrated.payload_has_resets) if (fl != 0u) { any_payload_resets = true; break; }
    const bool want_key_sp_stats = (K > 0u && hydrated.has_filter_sp_stats);

    std::vector<SipChunkColMeta> h_key_metas(static_cast<size_t>(K) * num_rgs);
    std::vector<SipChunkColMeta> h_payload_metas(static_cast<size_t>(P) * num_rgs);
    std::vector<uint64_t> key_col_max(K, 0ULL), payload_col_max(P, 0ULL);
    std::vector<uint64_t> payload_chunk_offs(static_cast<size_t>(P) * num_rgs, 0ULL);
    uint64_t max_single_io_bytes = 0ULL;
    ProxyExtendedMeta ext_meta{};
    ext_meta.num_rgs = num_rgs; ext_meta.num_filter_cols = K; ext_meta.num_payload_cols = P;
    ext_meta.filter_chunks.resize(static_cast<size_t>(K) * num_rgs);
    ext_meta.payload_chunks.resize(static_cast<size_t>(P) * num_rgs);

    for (uint32_t kc = 0u; kc < K; ++kc) {
        for (uint32_t rg = 0u; rg < num_rgs; ++rg) {
            const size_t slot = static_cast<size_t>(kc) * num_rgs + rg;
            const auto &src = desc->probe_key_chunks[slot];
            if (src.row_count != h_rg_slots[rg].row_count) return fail(TENZZA_PRIM_ERR_INVALID_ARG);
            if (!IsSupportedScanAggChunk(src)) return fail(TENZZA_PRIM_ERR_UNSUPPORTED);
            FillSipMetaPair(src, TZDB_SP_LAYOUT_WHOLE_RG, h_rg_slots[rg].num_subpages, h_rg_slots[rg].rows_per_sp,
                            h_key_metas[slot], ext_meta.filter_chunks[slot]);
            auto &dst = h_key_metas[slot];
            if (hydrated.filter_vc_has_minmax[slot] != 0u && dst.has_zone_map == 0u) {
                dst.min_i64 = static_cast<int64_t>(hydrated.filter_vc_min_str8[slot]);
                dst.max_i64 = static_cast<int64_t>(hydrated.filter_vc_max_str8[slot]);
                dst.has_zone_map = 1u;
            }
            dst.bloom64 = hydrated.filter_bloom64[slot];
            dst.has_bloom64 = hydrated.filter_has_bloom64[slot];
            dst.skip_pruned = hydrated.filter_skip_pruned[slot];
            const uint64_t need = ComputeWholeRgSlotUpperBound(src);
            key_col_max[kc] = std::max(key_col_max[kc], need);
            max_single_io_bytes = std::max({max_single_io_bytes, need, static_cast<uint64_t>(src.compressed_bytes)});
        }
    }
    for (uint32_t pc = 0u; pc < P; ++pc) {
        for (uint32_t rg = 0u; rg < num_rgs; ++rg) {
            const size_t slot = static_cast<size_t>(pc) * num_rgs + rg;
            const auto &src = desc->probe_payload_chunks[slot];
            if (src.row_count != h_rg_slots[rg].row_count) return fail(TENZZA_PRIM_ERR_INVALID_ARG);
            if (!IsSupportedScanAggChunk(src)) return fail(TENZZA_PRIM_ERR_UNSUPPORTED);
            payload_chunk_offs[slot] = src.file_offset;
            const uint8_t eff = opts.force_whole_rg
                ? static_cast<uint8_t>(TZDB_SP_LAYOUT_WHOLE_RG)
                : ResolveEffectivePayloadLayout(src, h_rg_slots[rg].num_subpages, h_rg_slots[rg].rows_per_sp,
                                                hydrated.payload_has_resets[slot] != 0u);
            FillSipMetaPair(src, eff, h_rg_slots[rg].num_subpages, h_rg_slots[rg].rows_per_sp,
                            h_payload_metas[slot], ext_meta.payload_chunks[slot]);
            const uint64_t sp_need = ComputeSubPageSlotUpperBound(src, eff, h_rg_slots[rg].num_subpages, rg_max_sp_rows[rg]);
            payload_col_max[pc] = std::max(payload_col_max[pc], sp_need);
            max_single_io_bytes = std::max(max_single_io_bytes, sp_need);
            if (eff == TZDB_SP_LAYOUT_WHOLE_RG) {
                max_single_io_bytes = std::max<uint64_t>(max_single_io_bytes, src.compressed_bytes);
            }
        }
    }

    uint64_t key_slot_stride = 0ULL, payload_slot_stride = 0ULL;
    for (uint32_t kc = 0u; kc < K; ++kc) {
        for (uint32_t rg = 0u; rg < num_rgs; ++rg) h_key_metas[kc * num_rgs + rg].slot_byte_off = static_cast<uint32_t>(key_slot_stride);
        key_slot_stride = AlignUpBytes(key_slot_stride + key_col_max[kc], 16ULL);
    }
    for (uint32_t pc = 0u; pc < P; ++pc) {
        for (uint32_t rg = 0u; rg < num_rgs; ++rg) h_payload_metas[pc * num_rgs + rg].slot_byte_off = static_cast<uint32_t>(payload_slot_stride);
        payload_slot_stride = AlignUpBytes(payload_slot_stride + payload_col_max[pc], 16ULL);
    }

    std::vector<WaveAggSpec> h_aggs(desc->num_aggs);
    for (uint32_t a = 0u; a < desc->num_aggs; ++a) {
        h_aggs[a] = {desc->aggs[a].agg_op, desc->aggs[a].payload_col_slot, desc->aggs[a].dst_slot, 0u};
        if (desc->aggs[a].agg_op != TENZZA_GPUSCHED_AGG_COUNT_STAR &&
            desc->aggs[a].payload_col_slot != TENZZA_NO_COL && P > 0u) {
            const auto &pm0 = desc->probe_payload_chunks[desc->aggs[a].payload_col_slot * num_rgs];
            if (!IsVarcharInnerCodec(pm0.inner_codec) && pm0.is_floating == 0u && pm0.is_signed == 0u && pm0.elem_bytes == 8u) {
                h_aggs[a].flags |= kWaveAggFlagInputU64;
            }
        }
    }

    // 3. Oversized Chunk Pre-Check & Bounded Transient VRAM Arena Sizing.
    const uint32_t ht_cap = (pair_mode || desc->num_group_keys == 0u)
                                ? 1u
                                : NextPow2U32(static_cast<uint32_t>(std::max<uint64_t>(16ULL, static_cast<uint64_t>(desc->max_groups) * 2ULL)));
    const uint32_t rk_cap = NextPow2U32(std::max<uint32_t>(16u, num_rgs + 2u));
    const uint32_t rp_cap = NextPow2U32(std::max<uint32_t>(32u, total_subpages + 2u));
    const uint32_t ds_cap = rp_cap;
    const uint64_t eff_free = QueryEffectiveFreeVramBytes(device_id);
    const uint64_t pool_budget = (cfg.vram_pool_budget_bytes > 0ULL)
                                     ? std::min<uint64_t>(cfg.vram_pool_budget_bytes, eff_free)
                                     : std::min<uint64_t>(eff_free / 2ULL, 256ULL << 20);

    auto add_align = [](uint64_t acc, uint64_t bytes) { return acc + AlignUpBytes(bytes, 256ULL); };
    uint64_t fixed_meta_bytes = 4096ULL + 2304ULL; // includes upper bound for free_key_q & free_payload_q
    fixed_meta_bytes = add_align(fixed_meta_bytes, sizeof(SipProbeKernelState));
    fixed_meta_bytes = add_align(fixed_meta_bytes, static_cast<uint64_t>(num_rgs) * sizeof(DeviceRgSlot));
    fixed_meta_bytes = add_align(fixed_meta_bytes, static_cast<uint64_t>(total_subpages) * sizeof(DeviceSubPageSlot));
    fixed_meta_bytes = add_align(fixed_meta_bytes, std::max<size_t>(1u, h_key_metas.size()) * sizeof(SipChunkColMeta));
    fixed_meta_bytes = add_align(fixed_meta_bytes, std::max<size_t>(1u, h_payload_metas.size()) * sizeof(SipChunkColMeta));
    fixed_meta_bytes = add_align(fixed_meta_bytes, std::max<size_t>(1u, h_preds.size()) * sizeof(SipPredSpec));
    fixed_meta_bytes = add_align(fixed_meta_bytes, std::max<size_t>(1u, h_in_set_pool.size()) * sizeof(int64_t));
    fixed_meta_bytes = add_align(fixed_meta_bytes, std::max<size_t>(1u, h_aggs.size()) * sizeof(WaveAggSpec));
    fixed_meta_bytes = add_align(fixed_meta_bytes, std::max<size_t>(1u, h_e3_progs.size()) * sizeof(TenzzaExprProgramDesc));
    fixed_meta_bytes = add_align(fixed_meta_bytes, std::max<size_t>(1u, h_e3_metas.size()) * sizeof(tenzza::expr::ExprProgramMeta));
    fixed_meta_bytes = add_align(fixed_meta_bytes, static_cast<uint64_t>(total_subpages) * words_per_sp * sizeof(uint64_t));
    fixed_meta_bytes = add_align(fixed_meta_bytes, (static_cast<uint64_t>(rk_cap) + rp_cap + ds_cap) * sizeof(uint32_t) + 768ULL);
    if (want_key_sp_stats) {
        fixed_meta_bytes = add_align(fixed_meta_bytes, hydrated.filter_sp_stats.size() * sizeof(TzdbSubPageStatsEntry));
        fixed_meta_bytes = add_align(fixed_meta_bytes, static_cast<uint64_t>(num_rgs) * sizeof(uint16_t));
    }
    if (any_key_resets) {
        fixed_meta_bytes = add_align(fixed_meta_bytes, hydrated.filter_sp_resets.size() * sizeof(TzdbSubPageResetEntry));
    }
    if (any_payload_resets) {
        fixed_meta_bytes = add_align(fixed_meta_bytes, hydrated.payload_sp_resets.size() * sizeof(TzdbSubPageResetEntry));
    }
    if (pair_mode) {
        fixed_meta_bytes = add_align(fixed_meta_bytes, static_cast<uint64_t>(desc->max_groups) * 8ULL);
        fixed_meta_bytes = add_align(fixed_meta_bytes, static_cast<uint64_t>(desc->max_groups) * 8ULL);
        fixed_meta_bytes = add_align(fixed_meta_bytes, static_cast<uint64_t>(desc->max_groups));
    } else {
        fixed_meta_bytes = add_align(fixed_meta_bytes, static_cast<uint64_t>(ht_cap) * sizeof(GroupHashSlot));
        fixed_meta_bytes = add_align(fixed_meta_bytes, static_cast<uint64_t>(desc->num_aggs) * ht_cap * 8ULL);
        fixed_meta_bytes = add_align(fixed_meta_bytes, static_cast<uint64_t>(desc->num_aggs) * ht_cap * 8ULL);
        fixed_meta_bytes = add_align(fixed_meta_bytes, static_cast<uint64_t>(desc->num_aggs) * ht_cap * 4ULL);
    }

    const uint64_t min_slots_bytes = key_slot_stride + (P > 0u ? payload_slot_stride : 0ULL);
    if (max_single_io_bytes > (60ULL << 20) || fixed_meta_bytes + min_slots_bytes > pool_budget) return fail(TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS);

    const uint64_t slab_budget = pool_budget - fixed_meta_bytes;
    const uint32_t ring_cap = proxy.RingCapacity();
    const uint32_t safe_ring = (ring_cap > 32u) ? (ring_cap - 32u) : ring_cap;
    const uint32_t key_ring_cap = std::min<uint32_t>(ring_cap / 4u, std::max<uint32_t>(K, 32u * K));
    const uint32_t payload_ring_cap =
        (P > 0u && safe_ring > key_ring_cap) ? (safe_ring - key_ring_cap) : 0u;
    const uint32_t max_k_by_ring = std::max<uint32_t>(1u, key_ring_cap / K);
    const uint32_t max_p_by_ring = (P > 0u) ? std::max<uint32_t>(1u, payload_ring_cap / P) : 0u;
    uint32_t num_key_slots = 1u, num_payload_slots = 0u;
    if (P > 0u) {
        const uint64_t k_extra = (slab_budget - min_slots_bytes) / 3ULL;
        num_key_slots = static_cast<uint32_t>(std::min<uint64_t>(std::min<uint64_t>(num_rgs, std::min<uint32_t>(32u, max_k_by_ring)),
                                                                 1ULL + (key_slot_stride ? k_extra / key_slot_stride : 0ULL)));
        const uint64_t used_k = static_cast<uint64_t>(num_key_slots) * key_slot_stride;
        const uint64_t rem_p = (slab_budget > used_k) ? (slab_budget - used_k) : payload_slot_stride;
        num_payload_slots = static_cast<uint32_t>(std::min<uint64_t>(std::min<uint64_t>(total_subpages, std::min<uint32_t>(256u, max_p_by_ring)),
                                                                     std::max<uint64_t>(1ULL, payload_slot_stride ? rem_p / payload_slot_stride : 1ULL)));
    } else {
        num_key_slots = static_cast<uint32_t>(std::min<uint64_t>(std::min<uint64_t>(num_rgs, std::min<uint32_t>(32u, max_k_by_ring)),
                                                                 std::max<uint64_t>(1ULL, slab_budget / std::max<uint64_t>(1ULL, key_slot_stride))));
    }

    const uint32_t fk_cap = NextPow2U32(std::max<uint32_t>(16u, num_key_slots + 2u)), fp_cap = NextPow2U32(std::max<uint32_t>(16u, num_payload_slots + 2u));
    const uint64_t total_arena_bytes = (fixed_meta_bytes - 2304ULL) +
        AlignUpBytes(static_cast<uint64_t>(fk_cap) * 4ULL, 256ULL) + AlignUpBytes(static_cast<uint64_t>(fp_cap) * 4ULL, 256ULL) +
        AlignUpBytes(static_cast<uint64_t>(num_key_slots) * key_slot_stride, 256ULL) +
        AlignUpBytes(static_cast<uint64_t>(num_payload_slots) * payload_slot_stride, 256ULL);

    // 4. Allocate ONE transient VRAM arena attributed to desc->query_id (100% freed before return).
    ScopedFenceDeviceGuard dev_guard(device_id);
    if (!dev_guard.ok) return fail(TENZZA_PRIM_ERR_INVALID_ARG);
    HostMappedProgressBuf progress_buf;
    if (!progress_buf.Init(device_id)) return fail(TENZZA_PRIM_ERR_DEVICE_ALLOC);
    const uint64_t eff_query_id = desc->query_id;
    void *arena_raw = nullptr;
    if (GetDeviceContext(device_id).Arbitrator().Alloc(eff_query_id, total_arena_bytes, TENZZA_MEM_POOL_QUERY, &arena_raw) != TENZZA_PRIM_OK || !arena_raw) {
        return fail(TENZZA_PRIM_ERR_DEVICE_ALLOC);
    }
    std::shared_ptr<void> arena_owner(arena_raw, [device_id, eff_query_id](void *p) {
        if (p) (void)GetDeviceContext(device_id).Arbitrator().Free(eff_query_id, p);
    });
    StreamSyncGuard comp_sync(s_comp, device_id); comp_sync.MarkDirty();

    tenzza::runtime::prim_core::BumpAlloc bump(static_cast<uint8_t *>(arena_raw), static_cast<size_t>(total_arena_bytes));
    SipProbeKernelState *d_state = bump.Alloc<SipProbeKernelState>(1u);
    SipProbeKernelState h_state{};
    h_state.d_bloom_bits = desc->d_bloom_bits; h_state.bloom_bit_mask = bloom_enabled ? (desc->bloom_num_bits - 1ULL) : 0ULL;
    h_state.bloom_hash_seed = desc->bloom_hash_seed; h_state.bloom_enabled = bloom_enabled ? 1u : 0u;
    h_state.join_kind = desc->join_kind; h_state.d_ht_keys = desc->d_ht_keys;
    h_state.d_ht_occupied = desc->d_ht_occupied; h_state.d_ht_payloads = desc->d_ht_payloads;
    h_state.ht_slot_count = desc->ht_slot_count; h_state.ht_slot_mask = desc->ht_slot_count ? (desc->ht_slot_count - 1ULL) : 0ULL;
    h_state.num_rgs = num_rgs; h_state.total_subpages = total_subpages; h_state.num_key_cols = K;
    h_state.num_payload_cols = P; h_state.num_preds = desc->num_probe_preds; h_state.num_group_keys = desc->num_group_keys;
    h_state.num_aggs = desc->num_aggs; h_state.max_groups = desc->max_groups; h_state.ht_cap = ht_cap;
    h_state.ht_mask = ht_cap - 1u; h_state.words_per_sp = words_per_sp; h_state.num_e3_progs = static_cast<uint32_t>(h_e3_progs.size());
    h_state.pair_mode = pair_mode ? 1u : 0u; h_state.fd_stripped_mask = opts.fd_stripped_mask;
    h_state.key_slot_stride = key_slot_stride; h_state.payload_slot_stride = payload_slot_stride;
    h_state.max_inflight_key = std::min<uint32_t>(key_ring_cap, std::max<uint32_t>(K, num_key_slots * K));
    h_state.max_inflight_payload =
        (P > 0u) ? std::min<uint32_t>(payload_ring_cap, std::max<uint32_t>(P, num_payload_slots * P)) : 0u;
    for (uint32_t k = 0u; k < desc->num_group_keys; ++k) h_state.group_key_payload_slots[k] = desc->group_key_payload_slots[k];

    h_state.rg_slots = bump.Alloc<DeviceRgSlot>(num_rgs);
    h_state.sp_slots = bump.Alloc<DeviceSubPageSlot>(total_subpages);
    h_state.key_metas = bump.Alloc<SipChunkColMeta>(std::max<size_t>(1u, h_key_metas.size()));
    h_state.payload_metas = bump.Alloc<SipChunkColMeta>(std::max<size_t>(1u, h_payload_metas.size()));
    h_state.key_sp_stats = want_key_sp_stats ? bump.Alloc<TzdbSubPageStatsEntry>(hydrated.filter_sp_stats.size()) : nullptr;
    h_state.key_sp_resets = any_key_resets ? bump.Alloc<TzdbSubPageResetEntry>(hydrated.filter_sp_resets.size()) : nullptr;
    h_state.payload_sp_resets = any_payload_resets ? bump.Alloc<TzdbSubPageResetEntry>(hydrated.payload_sp_resets.size()) : nullptr;
    h_state.rg_sp_surv_mask = want_key_sp_stats ? bump.Alloc<uint16_t>(num_rgs) : nullptr;
    h_state.preds = bump.Alloc<SipPredSpec>(std::max<size_t>(1u, h_preds.size()));
    h_state.in_set_pool = bump.Alloc<int64_t>(std::max<size_t>(1u, h_in_set_pool.size()));
    h_state.aggs = bump.Alloc<WaveAggSpec>(std::max<size_t>(1u, h_aggs.size()));
    h_state.e3_progs = bump.Alloc<TenzzaExprProgramDesc>(std::max<size_t>(1u, h_e3_progs.size()));
    h_state.e3_metas = bump.Alloc<tenzza::expr::ExprProgramMeta>(std::max<size_t>(1u, h_e3_metas.size()));
    h_state.sp_bitmasks = bump.Alloc<uint64_t>(static_cast<size_t>(total_subpages) * words_per_sp);
    h_state.free_key_q = {bump.Alloc<uint32_t>(fk_cap), 0u, num_key_slots, fk_cap - 1u, 0u};
    h_state.free_payload_q = {bump.Alloc<uint32_t>(fp_cap), 0u, num_payload_slots, fp_cap - 1u, 0u};
    h_state.ready_key_q = {bump.Alloc<uint32_t>(rk_cap), 0u, 0u, rk_cap - 1u, 0u};
    h_state.ready_payload_q = {bump.Alloc<uint32_t>(rp_cap), 0u, 0u, rp_cap - 1u, 0u};
    h_state.deferred_sp_q = {bump.Alloc<uint32_t>(ds_cap), 0u, 0u, ds_cap - 1u, 0u};
    if (pair_mode) {
        h_state.pair_row_ids = bump.Alloc<int64_t>(desc->max_groups);
        h_state.pair_build_payloads = bump.Alloc<uint64_t>(desc->max_groups);
        h_state.pair_build_valid = bump.Alloc<uint8_t>(desc->max_groups);
    } else {
        h_state.ht_slots = bump.Alloc<GroupHashSlot>(ht_cap);
        h_state.agg_lo = bump.Alloc<uint64_t>(static_cast<size_t>(desc->num_aggs) * ht_cap);
        h_state.agg_hi = bump.Alloc<int64_t>(static_cast<size_t>(desc->num_aggs) * ht_cap);
        h_state.agg_non_null = bump.Alloc<uint32_t>(static_cast<size_t>(desc->num_aggs) * ht_cap);
    }
    h_state.key_pool = (num_key_slots && key_slot_stride)
        ? static_cast<uint8_t *>(bump.AllocBytes(static_cast<size_t>(num_key_slots) * key_slot_stride)) : nullptr;
    h_state.payload_pool = (num_payload_slots && payload_slot_stride)
        ? static_cast<uint8_t *>(bump.AllocBytes(static_cast<size_t>(num_payload_slots) * payload_slot_stride)) : nullptr;
    if (!d_state || (pair_mode ? !h_state.pair_build_valid : !h_state.agg_non_null) ||
        (num_key_slots && !h_state.key_pool) || (num_payload_slots && !h_state.payload_pool)) {
        comp_sync.Disarm(); return fail(TENZZA_PRIM_ERR_DEVICE_ALLOC);
    }

    std::vector<uint32_t> init_fk(fk_cap, kQueueEmptySentinel), init_fp(fp_cap, kQueueEmptySentinel);
    for (uint32_t i = 0u; i < num_key_slots; ++i) init_fk[i] = i;
    for (uint32_t i = 0u; i < num_payload_slots; ++i) init_fp[i] = i;
    std::vector<uint32_t> init_rk(rk_cap, kQueueEmptySentinel), init_rp(rp_cap, kQueueEmptySentinel);
    std::vector<uint16_t> init_surv(want_key_sp_stats ? num_rgs : 0u, 0xFFFFu);
    std::vector<uint64_t> init_agg_lo;
    if (!pair_mode) {
        init_agg_lo.assign(static_cast<size_t>(desc->num_aggs) * ht_cap, 0ULL);
        for (uint32_t a = 0u; a < desc->num_aggs; ++a) {
            const bool is_u64 = (h_aggs[a].flags & kWaveAggFlagInputU64) != 0u;
            uint64_t fill = 0ULL;
            if (desc->aggs[a].agg_op == TENZZA_GPUSCHED_AGG_MIN_I64)
                fill = is_u64 ? std::numeric_limits<uint64_t>::max() : static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
            else if (desc->aggs[a].agg_op == TENZZA_GPUSCHED_AGG_MAX_I64)
                fill = is_u64 ? 0ULL : static_cast<uint64_t>(std::numeric_limits<int64_t>::min());
            else if (desc->aggs[a].agg_op == TENZZA_GPUSCHED_AGG_MIN_F64 || desc->aggs[a].agg_op == TENZZA_GPUSCHED_AGG_MAX_F64)
                fill = kUnusedF64Sentinel;
            if (fill != 0ULL) std::fill_n(init_agg_lo.data() + static_cast<size_t>(a) * ht_cap, ht_cap, fill);
        }
    }

    auto h2d = [&](void *dst, const void *src, size_t n) {
        if (n == 0u) return true;
        if (hipMemcpyAsync(dst, src, n, hipMemcpyHostToDevice, s_comp) != hipSuccess) { (void)hipGetLastError(); return false; }
        return true;
    };
    bool upload_ok =
        h2d(h_state.rg_slots, h_rg_slots.data(), h_rg_slots.size() * sizeof(DeviceRgSlot)) &&
        h2d(h_state.sp_slots, h_sp_slots.data(), h_sp_slots.size() * sizeof(DeviceSubPageSlot)) &&
        h2d(h_state.key_metas, h_key_metas.data(), h_key_metas.size() * sizeof(SipChunkColMeta)) &&
        h2d(h_state.payload_metas, h_payload_metas.data(), h_payload_metas.size() * sizeof(SipChunkColMeta)) &&
        h2d(h_state.preds, h_preds.data(), h_preds.size() * sizeof(SipPredSpec)) &&
        h2d(h_state.in_set_pool, h_in_set_pool.data(), h_in_set_pool.size() * sizeof(int64_t)) &&
        h2d(h_state.aggs, h_aggs.data(), h_aggs.size() * sizeof(WaveAggSpec)) &&
        h2d(h_state.e3_progs, h_e3_progs.data(), h_e3_progs.size() * sizeof(TenzzaExprProgramDesc)) &&
        h2d(h_state.e3_metas, h_e3_metas.data(), h_e3_metas.size() * sizeof(tenzza::expr::ExprProgramMeta)) &&
        h2d(h_state.free_key_q.items, init_fk.data(), fk_cap * sizeof(uint32_t)) &&
        h2d(h_state.free_payload_q.items, init_fp.data(), fp_cap * sizeof(uint32_t)) &&
        h2d(h_state.ready_key_q.items, init_rk.data(), rk_cap * sizeof(uint32_t)) &&
        h2d(h_state.ready_payload_q.items, init_rp.data(), rp_cap * sizeof(uint32_t)) &&
        h2d(h_state.deferred_sp_q.items, init_rp.data(), ds_cap * sizeof(uint32_t)) &&
        (!want_key_sp_stats ||
         (h2d(h_state.key_sp_stats, hydrated.filter_sp_stats.data(),
              hydrated.filter_sp_stats.size() * sizeof(TzdbSubPageStatsEntry)) &&
          h2d(h_state.rg_sp_surv_mask, init_surv.data(), init_surv.size() * sizeof(uint16_t)))) &&
        (!any_key_resets ||
         h2d(h_state.key_sp_resets, hydrated.filter_sp_resets.data(),
             hydrated.filter_sp_resets.size() * sizeof(TzdbSubPageResetEntry))) &&
        (!any_payload_resets ||
         h2d(h_state.payload_sp_resets, hydrated.payload_sp_resets.data(),
             hydrated.payload_sp_resets.size() * sizeof(TzdbSubPageResetEntry))) &&
        (hipMemsetAsync(h_state.sp_bitmasks, 0, static_cast<size_t>(total_subpages) * words_per_sp * sizeof(uint64_t), s_comp) == hipSuccess);
    if (upload_ok && !pair_mode) {
        upload_ok = h2d(h_state.agg_lo, init_agg_lo.data(), init_agg_lo.size() * sizeof(uint64_t)) &&
                    (hipMemsetAsync(h_state.ht_slots, 0, static_cast<size_t>(ht_cap) * sizeof(GroupHashSlot), s_comp) == hipSuccess) &&
                    (hipMemsetAsync(h_state.agg_hi, 0, static_cast<size_t>(desc->num_aggs) * ht_cap * sizeof(int64_t), s_comp) == hipSuccess) &&
                    (hipMemsetAsync(h_state.agg_non_null, 0, static_cast<size_t>(desc->num_aggs) * ht_cap * sizeof(uint32_t), s_comp) == hipSuccess);
    }
    if (!upload_ok || !h2d(d_state, &h_state, sizeof(SipProbeKernelState))) {
        (void)hipGetLastError(); comp_sync.SyncNow(); return fail(TENZZA_PRIM_ERR_KERNEL_LAUNCH);
    }
    SyncStreamOnDevice(device_id, s_comp);

    // 5. Register extended assembly metadata & start Host Proxy session.
    ext_meta.filter_col_slot_caps = std::move(key_col_max);
    ext_meta.payload_col_slot_caps = std::move(payload_col_max);
    ext_meta.sp_to_rg = sp_to_rg; ext_meta.sp_to_local = std::move(sp_to_local);
    ext_meta.sp_to_rows = std::move(sp_to_rows); ext_meta.sp_to_row_start = std::move(sp_to_row_start);
    SetProxyExtendedMeta(&proxy, std::move(ext_meta));

    ProxySessionMeta pmeta{eff_cancel, num_rgs, P, max_single_io_bytes, std::move(payload_chunk_offs), std::move(sp_to_rg)};
    const int32_t start_rc = proxy.BeginQuerySession(pmeta);
    if (start_rc != TENZZA_PRIM_OK) { ClearProxyExtendedMeta(&proxy); comp_sync.Disarm(); return fail(start_rc); }

    const volatile uint32_t *d_cancel_flag = nullptr;
    if (eff_cancel != 0ULL) (void)tenzza_cancel_token_device_flag(eff_cancel, &d_cancel_flag);
    const uint32_t grid_blocks = ResolveWaveGridBlocks(device_id, kSipGridBlocks);
    const uint64_t wave_max_cycles = ComputeWaveMaxCycles(device_id, cfg.wave_budget_ms);
    uint64_t ring_wait_ns = 0ULL;
    MappedProgressTail progress{};
    int32_t run_status = TENZZA_PRIM_OK;

    while (true) {
        if (eff_cancel != 0ULL && IsCancelTokenTriggered(eff_cancel)) {
            proxy.SignalAbort(TENZZA_PRIM_ERR_CANCELLED); run_status = TENZZA_PRIM_ERR_CANCELLED; break;
        }
        SipProbeWaveWorkerKernel<<<dim3(grid_blocks), dim3(kSipBlockThreads), 0u, s_comp>>>(
            d_state, proxy.DeviceHeader(), proxy.DeviceSq(), proxy.DeviceCq(),
            progress_buf.DevicePtr(), d_cancel_flag, wave_max_cycles);
        if (hipGetLastError() != hipSuccess || hipEventRecord(wave_ev, s_comp) != hipSuccess) {
            (void)hipGetLastError(); proxy.SignalAbort(TENZZA_PRIM_ERR_KERNEL_LAUNCH);
            run_status = TENZZA_PRIM_ERR_KERNEL_LAUNCH; break;
        }
        const int32_t wrc = WaitEventCooperative(wave_ev, eff_cancel);
        if (wrc != TENZZA_PRIM_OK) { proxy.SignalAbort(wrc); SyncStreamOnDevice(device_id, s_comp); run_status = wrc; break; }

        // Zero-copy MappedProgressTail read (0 per-wave state D2H copies!).
        (void)__atomic_load_n(&progress_buf.HostPtr()->wave_seq, __ATOMIC_ACQUIRE);
        progress = *progress_buf.HostPtr();

        if ((progress.error_flags & (kProgressErrGroupOverflow | kProgressErrExprOverflow)) != 0u) {
            proxy.SignalAbort(TENZZA_PRIM_ERR_OVERFLOW); run_status = TENZZA_PRIM_ERR_OVERFLOW; break;
        }
        if (__atomic_load_n(&proxy.HostHeader()->host_abort_flag, __ATOMIC_ACQUIRE) != 0u ||
            (progress.error_flags & kProgressErrDeviceAbort) != 0u) {
            const int32_t herr = __atomic_load_n(&proxy.HostHeader()->last_host_errno, __ATOMIC_ACQUIRE);
            run_status = (herr == TENZZA_PRIM_ERR_CANCELLED || (eff_cancel != 0ULL && IsCancelTokenTriggered(eff_cancel)))
                             ? TENZZA_PRIM_ERR_CANCELLED : TENZZA_PRIM_ERR_IO;
            break;
        }
        if (progress.wave_done_flag != 0u) break;

        if (progress.ready_depth == 0u && progress.sq_inflight > 0u) {
            const auto wt0 = std::chrono::steady_clock::now();
            while (__atomic_load_n(&proxy.HostHeader()->cq_tail, __ATOMIC_ACQUIRE) == progress.cq_head &&
                   __atomic_load_n(&proxy.HostHeader()->host_abort_flag, __ATOMIC_ACQUIRE) == 0u) {
                if (eff_cancel != 0ULL && IsCancelTokenTriggered(eff_cancel)) { proxy.SignalAbort(TENZZA_PRIM_ERR_CANCELLED); break; }
                if (std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - wt0).count() >= 200) break;
                std::this_thread::yield();
            }
            ring_wait_ns += static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - wt0).count());
        }
    }

    // 6. Quiesce stream & Host Proxy cleanly BEFORE finalizing outputs or freeing VRAM.
    unsigned long long bloom_pruned = 0ULL;
    uint32_t pair_cnt = 0u;
    if (hipMemcpyAsync(&bloom_pruned, &d_state->stat_bloom_pruned_subpages, sizeof(bloom_pruned),
                       hipMemcpyDeviceToHost, s_comp) != hipSuccess ||
        (pair_mode && hipMemcpyAsync(&pair_cnt, &d_state->pair_count, sizeof(pair_cnt),
                                     hipMemcpyDeviceToHost, s_comp) != hipSuccess)) {
        (void)hipGetLastError();
        if (run_status == TENZZA_PRIM_OK) run_status = TENZZA_PRIM_ERR_KERNEL_LAUNCH;
    }
    SyncStreamOnDevice(device_id, s_comp);
    comp_sync.MarkSynced();
    const ProxySessionSummary psum = proxy.EndQuerySession();
    result_out->stats = {progress.waves_executed, progress.subpages_read,
                         progress.subpages_skipped, psum.coalesced_ios, ring_wait_ns,
                         psum.spill_bytes, psum.unspill_bytes, total_arena_bytes, transport_kind, psum.io_error_count};
    result_out->matched_rows = progress.rows_processed;
    result_out->bloom_pruned_subpages = static_cast<uint64_t>(bloom_pruned);
    if (run_status != TENZZA_PRIM_OK) { arena_owner.reset(); return fail(run_status); }

    // 7. Copy out matched pairs or GPU-compacted fused aggregates (zero full-HT D2H!).
    auto emit_buf = [&](void *dst, const void *src, size_t nbytes) -> bool {
        if (CopyWaveOutputBuffer(dst, src, nbytes, desc->dst_is_device != 0u, device_id, s_comp) == TENZZA_PRIM_OK) return true;
        arena_owner.reset(); return false;
    };
    if (pair_mode) {
        const size_t out_n = pair_cnt;
        if (out_n > desc->max_groups) { arena_owner.reset(); return fail(TENZZA_PRIM_ERR_OVERFLOW); }
        result_out->out_row_or_group_count = static_cast<uint64_t>(out_n);
        if (out_n > 0u) {
            std::vector<int64_t> h_rids(out_n); std::vector<uint64_t> h_bpay(out_n); std::vector<uint8_t> h_bval(out_n);
            const bool d2h_ok =
                (hipMemcpyAsync(h_rids.data(), h_state.pair_row_ids, out_n * 8u, hipMemcpyDeviceToHost, s_comp) == hipSuccess) &&
                (hipMemcpyAsync(h_bpay.data(), h_state.pair_build_payloads, out_n * 8u, hipMemcpyDeviceToHost, s_comp) == hipSuccess) &&
                (hipMemcpyAsync(h_bval.data(), h_state.pair_build_valid, out_n, hipMemcpyDeviceToHost, s_comp) == hipSuccess);
            SyncStreamOnDevice(device_id, s_comp);
            if (!d2h_ok) { (void)hipGetLastError(); arena_owner.reset(); return fail(TENZZA_PRIM_ERR_KERNEL_LAUNCH); }
            if (desc->out_group_keys && desc->out_group_keys[0] && !emit_buf(desc->out_group_keys[0], h_rids.data(), out_n * 8u)) return fail(TENZZA_PRIM_ERR_KERNEL_LAUNCH);
            if (desc->out_agg_lo && desc->out_agg_lo[0] && !emit_buf(desc->out_agg_lo[0], h_bpay.data(), out_n * 8u)) return fail(TENZZA_PRIM_ERR_KERNEL_LAUNCH);
            if (desc->out_agg_valid && desc->out_agg_valid[0] && !emit_buf(desc->out_agg_valid[0], h_bval.data(), out_n)) return fail(TENZZA_PRIM_ERR_KERNEL_LAUNCH);
        }
        arena_owner.reset(); return fail(TENZZA_PRIM_OK);
    }

    GpuHtFinalizeParams fp{};
    fp.device_id = device_id; fp.stream = s_comp;
    fp.d_ht_slots = h_state.ht_slots; fp.d_agg_lo = h_state.agg_lo;
    fp.d_agg_hi = h_state.agg_hi; fp.d_agg_nn = h_state.agg_non_null;
    fp.ht_cap = ht_cap; fp.num_group_keys = desc->num_group_keys;
    fp.num_aggs = desc->num_aggs; fp.max_groups = desc->max_groups;
    fp.h_aggs = h_aggs.data(); fp.dst_is_device = (desc->dst_is_device != 0u);
    fp.limit_k = opts.limit_k; fp.offset_m = opts.offset_m; fp.apply_topn_sort = apply_topn;
    fp.order_agg_idx = order_agg_idx; fp.order_desc = opts.order_desc;
    fp.having_expr = opts.having_expr;
    fp.out_group_keys = desc->out_group_keys; fp.out_group_key_valid = desc->out_group_key_valid;
    fp.out_agg_lo = desc->out_agg_lo; fp.out_agg_hi = desc->out_agg_hi; fp.out_agg_valid = desc->out_agg_valid;

    const uint32_t ord_op = desc->aggs[order_agg_idx].agg_op;
    const bool ord_is_cnt = (ord_op == TENZZA_GPUSCHED_AGG_COUNT_STAR || ord_op == TENZZA_GPUSCHED_AGG_COUNT_COL);
    if (!ord_is_cnt) {
        const uint32_t ps = desc->aggs[order_agg_idx].payload_col_slot;
        if (ps != TENZZA_NO_COL && P > 0u) {
            const auto &om0 = desc->probe_payload_chunks[ps * num_rgs];
            fp.ord_col_signed = (om0.is_signed != 0u);
            fp.ord_col_u64 = (h_aggs[order_agg_idx].flags & kWaveAggFlagInputU64) != 0u;
        }
    }
    for (uint32_t k = 0u; k < desc->num_group_keys; ++k) {
        const uint32_t ks = desc->group_key_payload_slots[k];
        if (ks == TENZZA_NO_COL) {
            fp.key_types[k] = TopNKeyTypeInfo{1u, 0u, 8u};
        } else {
            const auto &km0 = desc->probe_payload_chunks[ks * num_rgs];
            fp.key_types[k] = IsVarcharInnerCodec(km0.inner_codec)
                                  ? TopNKeyTypeInfo{0u, 0u, 8u}
                                  : TopNKeyTypeInfo{km0.is_signed, km0.is_floating, km0.elem_bytes};
        }
    }

    uint64_t out_n = 0ULL;
    const int32_t fin_rc = FinalizeGroupHtOnGpu(fp, out_n);
    arena_owner.reset();
    if (fin_rc != TENZZA_PRIM_OK) return fail(fin_rc);
    result_out->out_row_or_group_count = out_n;
    return fail(TENZZA_PRIM_OK);
}

int32_t RunSipProbeWaveSession(int32_t device_id, const TenzzaGpuSchedulerConfig &cfg,
                               HostIoProxy &proxy, hipStream_t s_comp, hipEvent_t wave_ev,
                               const TenzzaGpuSchedSipProbeDesc *desc,
                               TenzzaGpuSchedSipProbeResult *result_out) {
    return RunSipProbeWaveSessionEx(device_id, cfg, proxy, s_comp, wave_ev, desc, nullptr, result_out);
}

} // namespace tenzza::pipeline::gpu_sched
