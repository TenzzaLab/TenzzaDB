// SPDX-License-Identifier: Apache-2.0
// Persistent Multi-Block Wave-Sliced Out-of-Core Radix-Partitioned Spill/Unspill
// Grouped Aggregation TU for `tenzza_gpu_scheduler_exec_spill_agg`.
//   Phase A: Multi-block persistent wave kernel (Block 0 = sole PCIe SQ/CQ control plane,
//            Blocks 1..N-1 = L2-buffered dynamic tile radix scatterers with optional WHERE
//            predicates & inline E3 bytecode). Zero per-tile host sync; async compressed
//            OP_SPILL_SLAB overlaps GPU scatter + D2H + LZ4 + io_uring writes.
//   Phase B: GPU-side partition HT reset + multi-block persistent unspill/merge wave kernel
//            (up to 16 in-flight OP_UNSPILL_SLAB slabs) + GPU-side HT compaction, HAVING,
//            and LIMIT/OFFSET/TopN via `wave_control_plane.cuh`.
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

constexpr uint32_t kSpillBlockThreads = 256u;
constexpr uint32_t kSpillMaxPhaseABlocks = 32u;
constexpr uint32_t kSpillMaxPhaseBBlocks = 17u; // Block 0 control + up to 16 unspill workers
constexpr uint32_t kMaxPhaseATileRows = 2048u;
constexpr uint32_t kMinRadixPartitions = 4u;
constexpr uint32_t kMaxRadixPartitions = 256u;
constexpr uint32_t kDefaultRadixPartitions = 32u;
constexpr uint64_t kMinSpillSlabBytes = 8192ULL;
constexpr uint64_t kMaxSpillSlabBytes = 524288ULL;
constexpr uint32_t kSpillSlabHeaderBytes = 16u;

// Bit 0 MUST match kWaveAggFlagInputU64 from wave_control_plane.cuh.
constexpr uint32_t kSpillAggFlagInputSigned = 1u << 1u;
constexpr uint32_t kSpillAggFlagInputFloat = 1u << 2u;

constexpr uint32_t kSlotStateFree = 0u;
constexpr uint32_t kSlotStateActive = 1u;
constexpr uint32_t kSlotStateSealed = 2u;
constexpr uint32_t kSlotStateSpilling = 3u;

struct SpillSlabHeader {
    uint32_t row_count, slab_cap_rows, part_id, rec_stride;
};
static_assert(sizeof(SpillSlabHeader) == kSpillSlabHeaderBytes, "SpillSlabHeader must be 16B");

struct SpillChunkColMeta {
    int32_t  fd;
    uint32_t compressed_bytes;
    uint64_t file_offset;
    uint32_t row_count, slot_byte_off;
    uint8_t  inner_codec, outer_codec, validity_mode, elem_bytes, is_signed, is_floating, _pad[2];
};

struct SpillResidentCol {
    const void *d_data;
    const uint32_t *d_offs;
    const uint64_t *d_valid_bits;
    uint64_t row_count;
    int32_t  dtype;
    uint32_t _pad;
};

struct SpillPredSpec {
    uint32_t col_slot;
    uint32_t op;
    int64_t  lo_i64;
    int64_t  hi_i64;
    double   lo_f64;
    double   hi_f64;
    uint32_t in_set_offset;
    uint32_t in_set_count;
    uint32_t flags;
    uint32_t e3_idx;
};

struct SpillAggKernelState {
    uint32_t is_resident, num_rgs, num_input_cols, num_group_keys, num_val_cols, num_aggs;
    uint32_t num_preds, num_e3_progs, fd_stripped_mask;
    uint32_t num_partitions, part_mask, rec_stride, slab_bytes, slab_cap_rows, num_slab_slots;
    uint32_t num_rg_slots, max_inflight_rg, max_inflight_spill;
    uint32_t tile_rows, total_tiles, phase_a_workers;
    uint32_t part_ht_cap, part_ht_mask, part_max_groups, num_unspill_slots;
    uint64_t resident_total_rows, rg_slot_stride, cta_buf_stride;
    uint32_t group_key_col_slots[kMaxGroupKeys], val_col_slots[kMaxAggs];
    uint64_t agg_init_lo[kMaxAggs];

    SpillChunkColMeta *chunk_metas;
    SpillResidentCol *res_cols;
    WaveAggSpec *aggs;
    SpillPredSpec *preds;
    int64_t *in_set_pool;
    TenzzaExprProgramDesc *e3_progs;
    tenzza::expr::ExprProgramMeta *e3_metas;
    DeviceRgSlot *rg_slots;

    // Phase A workspace (aliases with Phase B workspace inside ONE bounded VRAM arena).
    uint8_t *rg_pool, *slab_pool, *cta_buf_pool;
    uint64_t *part_packed;         // [P] high32=active_slot (or kQueueEmptySentinel), low32=rows
    uint32_t *part_spilled_slabs;  // [P] monotonic slab sequence counter
    uint32_t *slot_state;          // [num_slab_slots] kSlotState*
    uint32_t *slot_part_id;        // [num_slab_slots]
    uint32_t *slot_final_rows;     // [num_slab_slots]
    uint32_t *slot_writers_done;   // [num_slab_slots]
    uint32_t *rslot_rg_id;         // [num_rg_slots] kQueueEmptySentinel or active rg
    uint32_t *rg_num_tiles;        // [num_rgs]
    uint32_t *rg_next_tile;        // [num_rgs]
    uint32_t *rg_tiles_done;       // [num_rgs]
    DeviceRingQueue free_rg_q, free_slab_q;

    // Phase B workspace.
    uint8_t *unspill_pool;
    GroupHashSlot *ht_slots;
    uint64_t *agg_lo;
    int64_t  *agg_hi;
    uint32_t *agg_non_null;
    DeviceRingQueue free_unspill_q, ready_unspill_q;

    // Progress & wave control-plane state.
    uint32_t res_next_tile, tiles_completed, rgs_completed, final_flush_sealed, phase_a_done;
    uint32_t active_part_id, active_part_total_slabs, active_part_next_seq, slabs_merged;
    uint32_t num_groups_inserted;
    uint32_t dev_sq_tail, cq_head, next_rg_to_issue;
    uint32_t sq_inflight_rg, sq_inflight_spill, sq_inflight_unspill;
    uint32_t group_overflow, expr_overflow, device_abort_seen;
    uint32_t wave_stop_flag, wave_ctas_exited;
    unsigned long long stat_waves_executed, stat_subpages_read, stat_rows_processed;
};

__device__ __forceinline__ uint64_t MakeSpillSlabKey(uint32_t part_id, uint32_t slab_seq) {
    return (static_cast<uint64_t>(part_id + 1u) << 32u) | static_cast<uint64_t>(slab_seq);
}

__device__ __forceinline__ uint32_t SpillSelectPartition(const SpillAggKernelState *st,
                                                         const int64_t keys[kMaxGroupKeys],
                                                         uint32_t valid_mask) {
    if (st->num_group_keys == 0u) return 0u;
    const uint64_t h =
        WaveHashGroupKey(keys, valid_mask, st->num_group_keys, st->fd_stripped_mask);
    return static_cast<uint32_t>(h >> 32u) & st->part_mask;
}

__device__ __forceinline__ bool DecodeResidentColFull(const SpillResidentCol &rc, uint64_t row,
                                                      int64_t &iv_out, double &fv_out,
                                                      uint64_t &val_bits_out, uint64_t &raw_bits_out,
                                                      uint64_t &v_pfx8_out, bool &is_vc_out) {
    is_vc_out = (rc.dtype == TENZZA_DTYPE_VARCHAR);
    v_pfx8_out = 0ULL;
    if (rc.d_valid_bits != nullptr &&
        (((rc.d_valid_bits[row >> 6u] >> (row & 63u)) & 1ULL) == 0ULL)) {
        return false;
    }
    switch (rc.dtype) {
        case TENZZA_DTYPE_I8:
            iv_out = static_cast<int64_t>(static_cast<const int8_t *>(rc.d_data)[row]);
            fv_out = static_cast<double>(iv_out);
            val_bits_out = raw_bits_out = static_cast<uint64_t>(iv_out);
            return true;
        case TENZZA_DTYPE_I16:
            iv_out = static_cast<int64_t>(static_cast<const int16_t *>(rc.d_data)[row]);
            fv_out = static_cast<double>(iv_out);
            val_bits_out = raw_bits_out = static_cast<uint64_t>(iv_out);
            return true;
        case TENZZA_DTYPE_I32:
            iv_out = static_cast<int64_t>(static_cast<const int32_t *>(rc.d_data)[row]);
            fv_out = static_cast<double>(iv_out);
            val_bits_out = raw_bits_out = static_cast<uint64_t>(iv_out);
            return true;
        case TENZZA_DTYPE_I64:
            iv_out = static_cast<const int64_t *>(rc.d_data)[row];
            fv_out = static_cast<double>(iv_out);
            val_bits_out = raw_bits_out = static_cast<uint64_t>(iv_out);
            return true;
        case TENZZA_DTYPE_U8:
            iv_out = static_cast<int64_t>(static_cast<const uint8_t *>(rc.d_data)[row]);
            fv_out = static_cast<double>(iv_out);
            val_bits_out = raw_bits_out = static_cast<uint64_t>(iv_out);
            return true;
        case TENZZA_DTYPE_BOOL:
            iv_out = (static_cast<const uint8_t *>(rc.d_data)[row] != 0u) ? 1LL : 0LL;
            fv_out = static_cast<double>(iv_out);
            val_bits_out = raw_bits_out = static_cast<uint64_t>(iv_out);
            return true;
        case TENZZA_DTYPE_U16:
            iv_out = static_cast<int64_t>(static_cast<const uint16_t *>(rc.d_data)[row]);
            fv_out = static_cast<double>(iv_out);
            val_bits_out = raw_bits_out = static_cast<uint64_t>(iv_out);
            return true;
        case TENZZA_DTYPE_U32:
            iv_out = static_cast<int64_t>(static_cast<const uint32_t *>(rc.d_data)[row]);
            fv_out = static_cast<double>(iv_out);
            val_bits_out = raw_bits_out = static_cast<uint64_t>(iv_out);
            return true;
        case TENZZA_DTYPE_U64:
            val_bits_out = raw_bits_out = static_cast<const uint64_t *>(rc.d_data)[row];
            iv_out = static_cast<int64_t>(val_bits_out);
            fv_out = static_cast<double>(val_bits_out);
            return true;
        case TENZZA_DTYPE_F32: {
            const float f = static_cast<const float *>(rc.d_data)[row];
            const uint32_t fbits = tenzza::common::semantics::FloatToBits(
                tenzza::common::semantics::CanonicalizeF32(f));
            iv_out = static_cast<int64_t>(static_cast<uint64_t>(fbits));
            fv_out = static_cast<double>(f);
            val_bits_out = tenzza::common::semantics::DoubleToBits(fv_out);
            raw_bits_out = static_cast<uint64_t>(tenzza::common::semantics::FloatToBits(f));
            return true;
        }
        case TENZZA_DTYPE_F64: {
            const double d = static_cast<const double *>(rc.d_data)[row];
            iv_out = static_cast<int64_t>(tenzza::common::semantics::DoubleToBits(
                tenzza::common::semantics::CanonicalizeF64(d)));
            fv_out = d;
            val_bits_out = raw_bits_out = tenzza::common::semantics::DoubleToBits(d);
            return true;
        }
        case TENZZA_DTYPE_VARCHAR: {
            const uint32_t o0 = rc.d_offs[row], o1 = rc.d_offs[row + 1u];
            const uint8_t *p = static_cast<const uint8_t *>(rc.d_data) + o0;
            const uint32_t len = o1 - o0;
            const uint64_t h = SpHashTwoPieceBytes64(p, len, nullptr, 0u);
            v_pfx8_out = SpPrefix8TwoPieceBe(p, len, nullptr, 0u);
            iv_out = static_cast<int64_t>(h);
            fv_out = 0.0;
            val_bits_out = raw_bits_out = h;
            return true;
        }
        default:
            return false;
    }
}

__device__ __forceinline__ bool DecodeSpillInputColFull(const SpillAggKernelState *st,
                                                        uint32_t col_slot, uint32_t rg,
                                                        uint64_t row_idx,
                                                        const uint8_t *rg_slot_base,
                                                        int64_t &iv_out, double &fv_out,
                                                        uint64_t &val_bits_out,
                                                        uint64_t &raw_bits_out,
                                                        uint64_t &v_pfx8_out, bool &is_vc_out) {
    if (st->is_resident != 0u) {
        return DecodeResidentColFull(st->res_cols[col_slot], row_idx, iv_out, fv_out,
                                     val_bits_out, raw_bits_out, v_pfx8_out, is_vc_out);
    }
    const SpillChunkColMeta &cm = st->chunk_metas[col_slot * st->num_rgs + rg];
    is_vc_out = IsVarcharInnerCodec(cm.inner_codec);
    const CodecDecodeMeta dm{cm.row_count, cm.inner_codec, cm.validity_mode, cm.elem_bytes,
                             cm.is_signed, cm.is_floating, TZDB_SP_LAYOUT_WHOLE_RG, 0u};
    const uint32_t r32 = static_cast<uint32_t>(row_idx);
    iv_out = 0LL; fv_out = 0.0; raw_bits_out = 0ULL; v_pfx8_out = 0ULL;
    if (!DecodeSlotValue(rg_slot_base + cm.slot_byte_off, dm, r32, r32, iv_out, fv_out,
                         &raw_bits_out, &v_pfx8_out)) {
        return false;
    }
    val_bits_out = (cm.is_floating != 0u && !is_vc_out)
                       ? tenzza::common::semantics::DoubleToBits(fv_out)
                       : static_cast<uint64_t>(iv_out);
    return true;
}

__device__ __forceinline__ bool DecodeSpillInputCol(const SpillAggKernelState *st, uint32_t col_slot,
                                                    uint32_t rg, uint64_t row_idx,
                                                    const uint8_t *rg_slot_base,
                                                    int64_t &key_out, uint64_t &val_bits_out) {
    double fv = 0.0;
    uint64_t raw = 0ULL, pfx8 = 0ULL;
    bool is_vc = false;
    return DecodeSpillInputColFull(st, col_slot, rg, row_idx, rg_slot_base, key_out, fv,
                                   val_bits_out, raw, pfx8, is_vc);
}

static __device__ __noinline__ bool EvalSpillE3PredRow(SpillAggKernelState *st,
                                                       uint32_t e3_idx, uint32_t rg,
                                                       uint64_t row_idx,
                                                       const uint8_t *rg_slot_base) {
    auto loader = [&](uint8_t col_idx, uint64_t &val_out, bool &valid_out) {
        int64_t iv = 0LL; double fv = 0.0;
        uint64_t vb = 0ULL, raw = 0ULL, pfx8 = 0ULL;
        bool is_vc = false;
        valid_out = DecodeSpillInputColFull(st, static_cast<uint32_t>(col_idx), rg, row_idx,
                                            rg_slot_base, iv, fv, vb, raw, pfx8, is_vc);
        val_out = valid_out ? raw : 0ULL;
    };
    const auto r = tenzza::expr::inlined::EvalFixedExprWithLoader(
        st->e3_progs[e3_idx], st->e3_metas[e3_idx], loader);
    if (r.overflow != 0u) {
        tenzza_dev_atomic_store_u32(&st->expr_overflow, 1u);
        return false;
    }
    return (r.valid != 0u) && (r.val != 0ULL);
}

__device__ __forceinline__ bool EvalSpillPredRow(SpillAggKernelState *st,
                                                 const SpillPredSpec &pred, uint32_t rg,
                                                 uint64_t row_idx, const uint8_t *rg_slot_base) {
    if (pred.e3_idx != kNoE3Idx) {
        return EvalSpillE3PredRow(st, pred.e3_idx, rg, row_idx, rg_slot_base);
    }
    int64_t iv = 0LL; double fv = 0.0;
    uint64_t vb = 0ULL, raw = 0ULL, pfx8 = 0ULL;
    bool is_vc = false;
    const bool valid = DecodeSpillInputColFull(st, pred.col_slot, rg, row_idx, rg_slot_base,
                                               iv, fv, vb, raw, pfx8, is_vc);
    if (pred.op == TENZZA_GPUSCHED_PRED_IS_NULL) return !valid;
    if (pred.op == TENZZA_GPUSCHED_PRED_IS_NOT_NULL) return valid;
    if (!valid) return false;

    const bool is_float = (pred.flags & kPredFlagIsFloat) != 0u;
    const bool is_uns = (pred.flags & kPredFlagIsUnsigned) != 0u;
    const bool use_pfx8 = is_vc && ((pred.flags & kPredFlagVarcharPrefix8) != 0u);
    if (is_float && !is_vc) {
        const uint64_t vk = tenzza::common::semantics::DoubleTotalOrderKey(fv);
        const uint64_t lok = tenzza::common::semantics::DoubleTotalOrderKey(pred.lo_f64);
        const uint64_t hik = tenzza::common::semantics::DoubleTotalOrderKey(pred.hi_f64);
        switch (pred.op) {
            case TENZZA_GPUSCHED_PRED_EQ: return vk == lok;
            case TENZZA_GPUSCHED_PRED_NE: return vk != lok;
            case TENZZA_GPUSCHED_PRED_LT: return vk < lok;
            case TENZZA_GPUSCHED_PRED_LE: return vk <= lok;
            case TENZZA_GPUSCHED_PRED_GT: return vk > lok;
            case TENZZA_GPUSCHED_PRED_GE: return vk >= lok;
            case TENZZA_GPUSCHED_PRED_BETWEEN: return vk >= lok && vk <= hik;
            default: return false;
        }
    }
    if (is_uns || is_vc) {
        const uint64_t uv = use_pfx8 ? pfx8 : static_cast<uint64_t>(iv);
        const uint64_t ulo = static_cast<uint64_t>(pred.lo_i64);
        const uint64_t uhi = static_cast<uint64_t>(pred.hi_i64);
        switch (pred.op) {
            case TENZZA_GPUSCHED_PRED_EQ: return uv == ulo;
            case TENZZA_GPUSCHED_PRED_NE: return uv != ulo;
            case TENZZA_GPUSCHED_PRED_LT: return uv < ulo;
            case TENZZA_GPUSCHED_PRED_LE: return uv <= ulo;
            case TENZZA_GPUSCHED_PRED_GT: return uv > ulo;
            case TENZZA_GPUSCHED_PRED_GE: return uv >= ulo;
            case TENZZA_GPUSCHED_PRED_BETWEEN: return uv >= ulo && uv <= uhi;
            case TENZZA_GPUSCHED_PRED_IN_SET:
                for (uint32_t i = 0u; i < pred.in_set_count; ++i) {
                    if (uv == static_cast<uint64_t>(st->in_set_pool[pred.in_set_offset + i])) return true;
                }
                return false;
            default: return false;
        }
    }
    switch (pred.op) {
        case TENZZA_GPUSCHED_PRED_EQ: return iv == pred.lo_i64;
        case TENZZA_GPUSCHED_PRED_NE: return iv != pred.lo_i64;
        case TENZZA_GPUSCHED_PRED_LT: return iv < pred.lo_i64;
        case TENZZA_GPUSCHED_PRED_LE: return iv <= pred.lo_i64;
        case TENZZA_GPUSCHED_PRED_GT: return iv > pred.lo_i64;
        case TENZZA_GPUSCHED_PRED_GE: return iv >= pred.lo_i64;
        case TENZZA_GPUSCHED_PRED_BETWEEN: return iv >= pred.lo_i64 && iv <= pred.hi_i64;
        case TENZZA_GPUSCHED_PRED_IN_SET:
            for (uint32_t i = 0u; i < pred.in_set_count; ++i) {
                if (iv == st->in_set_pool[pred.in_set_offset + i]) return true;
            }
            return false;
        default: return false;
    }
}

__device__ __forceinline__ uint32_t BuildProgressErrorFlags(const SpillAggKernelState *st) {
    uint32_t ef = 0u;
    if (tenzza_dev_atomic_load_u32(&st->group_overflow) != 0u) ef |= kProgressErrGroupOverflow;
    if (tenzza_dev_atomic_load_u32(&st->expr_overflow) != 0u) ef |= kProgressErrExprOverflow;
    if (tenzza_dev_atomic_load_u32(&st->device_abort_seen) != 0u) ef |= kProgressErrDeviceAbort;
    return ef;
}

// ============================================================================
// Phase A: Persistent Multi-Block Radix Partition & Async Spill Wave Kernel
// ============================================================================

__device__ __forceinline__ void PhaseAPumpBlock0Once(SpillAggKernelState *st,
                                                     MappedRingHeader *hdr,
                                                     GpuIoSqEntry *sq,
                                                     GpuIoCqEntry *cq,
                                                     const volatile uint32_t *d_cancel_flag,
                                                     bool allow_rg_prefetch,
                                                     uint32_t &sealed_rem_out) {
    // 1. Drain CQEs from HostIoProxy (OP_READ_RG & OP_SPILL_SLAB).
    WaveDrainCqesBlock0(&st->cq_head, hdr, cq, d_cancel_flag, &st->device_abort_seen,
                        &st->wave_stop_flag, &st->group_overflow, &st->expr_overflow, 64u,
                        [&](uint32_t op, uint32_t item, uint32_t sidx, uint32_t, uint64_t) {
                            if (op == OP_READ_RG) {
                                atomicSub(&st->sq_inflight_rg, 1u);
                                if (tenzza_dev_atomic_sub_u32(&st->rg_slots[item].cols_pending, 1u) == 1u) {
                                    const uint32_t rslot = st->rg_slots[item].filter_slot;
                                    if (st->rg_num_tiles[item] == 0u) {
                                        (void)DevRingQueuePush(&st->free_rg_q, rslot,
                                                               &st->device_abort_seen,
                                                               &st->group_overflow,
                                                               &st->expr_overflow);
                                        atomicAdd(&st->rgs_completed, 1u);
                                    } else {
                                        st->rg_slots[item].state = RG_STATE_READY;
                                        __threadfence();
                                        tenzza_dev_atomic_store_u32(&st->rslot_rg_id[rslot], item);
                                    }
                                }
                            } else if (op == OP_SPILL_SLAB) {
                                atomicSub(&st->sq_inflight_spill, 1u);
                                tenzza_dev_atomic_store_u32(&st->slot_writers_done[sidx], 0u);
                                tenzza_dev_atomic_store_u32(&st->slot_state[sidx], kSlotStateFree);
                                (void)DevRingQueuePush(&st->free_slab_q, sidx,
                                                       &st->device_abort_seen,
                                                       &st->group_overflow, &st->expr_overflow);
                            }
                        });

    // 2. Emit OP_SPILL_SLAB for any SLOT_SEALED slab whose scatter writes have completed.
    uint32_t sealed_rem = 0u;
    const uint32_t num_slots = st->num_slab_slots;
    for (uint32_t s = 0u; s < num_slots; ++s) {
        if (tenzza_dev_atomic_load_u32(&st->slot_state[s]) != kSlotStateSealed) continue;
        ++sealed_rem;
        const uint32_t fin_rows = st->slot_final_rows[s];
        if (tenzza_dev_atomic_load_u32(&st->slot_writers_done[s]) != fin_rows) continue;
        const uint32_t pending_sq =
            tenzza_dev_atomic_load_u32(&st->dev_sq_tail) - tenzza_sys_atomic_load_u32(&hdr->sq_head);
        if (st->sq_inflight_spill >= st->max_inflight_spill || pending_sq + 8u >= hdr->ring_capacity) {
            continue;
        }
        const uint32_t p = st->slot_part_id[s];
        const uint32_t seq = st->part_spilled_slabs[p];
        uint8_t *sptr = st->slab_pool + static_cast<uint64_t>(s) * st->slab_bytes;
        *reinterpret_cast<SpillSlabHeader *>(sptr) = {fin_rows, st->slab_cap_rows, p, st->rec_stride};
        tenzza_sys_threadfence();
        const uint64_t sbytes = kSpillSlabHeaderBytes + static_cast<uint64_t>(st->slab_cap_rows) * st->rec_stride;
        if (!WaveEmitSqEntryBlock0(&st->dev_sq_tail, hdr, sq, OP_SPILL_SLAB, p, s, -1, seq,
                                   MakeSpillSlabKey(p, seq), sbytes,
                                   reinterpret_cast<uint64_t>(sptr), 0ULL, 0u, 0u, d_cancel_flag,
                                   &st->device_abort_seen, &st->wave_stop_flag, &st->group_overflow,
                                   &st->expr_overflow)) {
            break;
        }
        st->sq_inflight_spill += 1u;
        st->part_spilled_slabs[p] = seq + 1u;
        tenzza_dev_atomic_store_u32(&st->slot_state[s], kSlotStateSpilling);
        --sealed_rem;
    }
    sealed_rem_out = sealed_rem;

    // 3. Prefetch cold .tzdb RGs whenever free_rg_q has slots.
    if (allow_rg_prefetch && st->is_resident == 0u) {
        const uint32_t C = st->num_input_cols;
        for (uint32_t k = 0u; k < 8u; ++k) {
            if (WavePollExternalAbortBlock0(hdr, d_cancel_flag, &st->device_abort_seen,
                                            &st->wave_stop_flag, &st->group_overflow,
                                            &st->expr_overflow)) {
                break;
            }
            if (st->next_rg_to_issue >= st->num_rgs ||
                st->sq_inflight_rg + C > st->max_inflight_rg) {
                break;
            }
            const uint32_t pending_sq = tenzza_dev_atomic_load_u32(&st->dev_sq_tail) -
                                        tenzza_sys_atomic_load_u32(&hdr->sq_head);
            if (pending_sq + C + 16u >= hdr->ring_capacity) break;
            uint32_t rslot = 0u;
            if (!DevRingQueueTryPop(&st->free_rg_q, rslot, &st->device_abort_seen,
                                    &st->group_overflow, &st->expr_overflow)) {
                break;
            }
            const uint32_t rg = st->next_rg_to_issue++;
            st->rg_slots[rg].filter_slot = rslot;
            st->rg_slots[rg].cols_pending = C;
            st->rg_slots[rg].state = RG_STATE_IN_FLIGHT;
            st->sq_inflight_rg += C;
            st->stat_subpages_read += 1ULL;
            const uint64_t sbase = reinterpret_cast<uint64_t>(
                st->rg_pool + static_cast<uint64_t>(rslot) * st->rg_slot_stride);
            for (uint32_t c = 0u; c < C; ++c) {
                const SpillChunkColMeta &m = st->chunk_metas[c * st->num_rgs + rg];
                if (!WaveEmitSqEntryBlock0(&st->dev_sq_tail, hdr, sq, OP_READ_RG, rg, rslot, m.fd,
                                           c, m.file_offset, m.compressed_bytes,
                                           sbase + m.slot_byte_off, 0ULL, 0u,
                                           kSqFlagAssembleExtended, d_cancel_flag,
                                           &st->device_abort_seen, &st->wave_stop_flag,
                                           &st->group_overflow, &st->expr_overflow)) {
                    break;
                }
            }
        }
    }
}

__global__ void SpillPhaseAWaveKernel(SpillAggKernelState *st, MappedRingHeader *hdr,
                                      GpuIoSqEntry *sq, GpuIoCqEntry *cq,
                                      const volatile uint32_t *d_cancel_flag,
                                      uint64_t wave_max_cycles, MappedProgressTail *progress) {
    const uint32_t tid = threadIdx.x;
    const uint32_t num_workers = gridDim.x - 1u;

    // ---------------- Block 0: Sole PCIe SQ/CQ & Slab-Spill Control Plane ----------------
    if (blockIdx.x == 0u) {
        if (tid != 0u) return;
        st->stat_waves_executed += 1ULL;
        const uint64_t t0 = clock64();
        bool stopping = false;

        while (true) {
            const bool aborted = WavePollExternalAbortBlock0(
                hdr, d_cancel_flag, &st->device_abort_seen, &st->wave_stop_flag,
                &st->group_overflow, &st->expr_overflow);
            uint32_t sealed_rem = 0u;
            PhaseAPumpBlock0Once(st, hdr, sq, cq, d_cancel_flag, !stopping && !aborted, sealed_rem);

            const bool all_tiles_done =
                (tenzza_dev_atomic_load_u32(&st->tiles_completed) >= st->total_tiles) &&
                (st->is_resident != 0u ||
                 (tenzza_dev_atomic_load_u32(&st->rgs_completed) >= st->num_rgs &&
                  st->sq_inflight_rg == 0u));

            if (!aborted && all_tiles_done && st->final_flush_sealed == 0u) {
                // Every tile scatter is complete -> seal all non-empty partial slabs.
                auto *p_base = reinterpret_cast<unsigned long long *>(st->part_packed);
                for (uint32_t p = 0u; p < st->num_partitions; ++p) {
                    const uint64_t cur = static_cast<uint64_t>(
                        atomicExch(&p_base[p], static_cast<unsigned long long>(kQueueEmptySentinel) << 32u));
                    const uint32_t slot = static_cast<uint32_t>(cur >> 32u);
                    const uint32_t rows = static_cast<uint32_t>(cur & 0xFFFFFFFFULL);
                    if (slot != kQueueEmptySentinel) {
                        if (rows > 0u) {
                            st->slot_part_id[slot] = p;
                            st->slot_final_rows[slot] = rows;
                            __threadfence();
                            tenzza_dev_atomic_store_u32(&st->slot_state[slot], kSlotStateSealed);
                            ++sealed_rem;
                        } else {
                            tenzza_dev_atomic_store_u32(&st->slot_state[slot], kSlotStateFree);
                            (void)DevRingQueuePush(&st->free_slab_q, slot, &st->device_abort_seen,
                                                   &st->group_overflow, &st->expr_overflow);
                        }
                    }
                }
                st->final_flush_sealed = 1u;
                PhaseAPumpBlock0Once(st, hdr, sq, cq, d_cancel_flag, false, sealed_rem);
            }

            if (!aborted && st->final_flush_sealed != 0u && sealed_rem == 0u &&
                st->sq_inflight_spill == 0u && st->sq_inflight_rg == 0u) {
                st->phase_a_done = 1u;
            }

            if (!stopping && (aborted || st->phase_a_done != 0u ||
                              (clock64() - t0) >= wave_max_cycles)) {
                tenzza_dev_atomic_store_u32(&st->wave_stop_flag, 1u);
                stopping = true;
            }

            if (stopping && tenzza_dev_atomic_load_u32(&st->wave_ctas_exited) >= num_workers) {
                // One final drain after all workers exit, then reset per-wave flags for next slice.
                if (!aborted) PhaseAPumpBlock0Once(st, hdr, sq, cq, d_cancel_flag, false, sealed_rem);
                if (!aborted && st->final_flush_sealed != 0u && sealed_rem == 0u &&
                    st->sq_inflight_spill == 0u && st->sq_inflight_rg == 0u) {
                    st->phase_a_done = 1u;
                }
                tenzza_dev_atomic_store_u32(&st->wave_stop_flag, 0u);
                tenzza_dev_atomic_store_u32(&st->wave_ctas_exited, 0u);
                __threadfence();
                const uint32_t err_flags = BuildProgressErrorFlags(st);
                PublishMappedProgressTail(progress, st->cq_head,
                                          tenzza_dev_atomic_load_u32(&st->tiles_completed),
                                          st->total_tiles,
                                          (st->phase_a_done != 0u || err_flags != 0u) ? 1u : 0u,
                                          err_flags, st->sq_inflight_rg + st->sq_inflight_spill, 0u,
                                          st->stat_waves_executed, st->stat_rows_processed,
                                          st->stat_subpages_read, 0ULL);
                return;
            }
            WavePollBackoff(200u);
        }
    }

    // ---------------- Blocks 1..N-1: Persistent Dynamic Tile Radix Workers ----------------
    __shared__ uint32_t s_cnt[kMaxRadixPartitions];
    __shared__ uint32_t s_off[kMaxRadixPartitions];
    __shared__ uint32_t s_cur[kMaxRadixPartitions];
    __shared__ uint16_t s_row_part[kMaxPhaseATileRows];
    __shared__ uint32_t s_job_kind; // 0=idle, 1=tile, 2=exit
    __shared__ uint32_t s_rg, s_rslot, s_tlen;
    __shared__ uint64_t s_row_start;
    __shared__ uint32_t s_claimed_slot, s_claimed_base;

    const uint32_t worker_id = blockIdx.x - 1u;
    const uint32_t P = st->num_partitions;
    const uint32_t K = st->num_group_keys;
    const uint32_t U = st->num_val_cols;
    const uint32_t tile_cap = st->tile_rows;
    const uint32_t slab_cap = st->slab_cap_rows;
    uint8_t *cta_buf = st->cta_buf_pool + static_cast<uint64_t>(worker_id) * st->cta_buf_stride;
    uint32_t *cta_gv = reinterpret_cast<uint32_t *>(cta_buf);
    uint32_t *cta_vv = cta_gv + tile_cap;
    int64_t *cta_k = reinterpret_cast<int64_t *>(cta_vv + tile_cap);
    uint64_t *cta_v = reinterpret_cast<uint64_t *>(cta_k + static_cast<size_t>(K) * tile_cap);
    uint32_t scan_rr = worker_id;

    while (true) {
        if (tid == 0u) {
            uint32_t jkind = 0u;
            if (tenzza_dev_atomic_load_u32(&st->wave_stop_flag) != 0u ||
                WaveVramAbortTripped(&st->device_abort_seen, &st->group_overflow, &st->expr_overflow)) {
                jkind = 2u;
            } else if (st->is_resident != 0u) {
                const uint32_t cur_t = tenzza_dev_atomic_load_u32(&st->res_next_tile);
                if (cur_t < st->total_tiles &&
                    atomicCAS(&st->res_next_tile, cur_t, cur_t + 1u) == cur_t) {
                    const uint64_t r0 = static_cast<uint64_t>(cur_t) * st->tile_rows;
                    const uint64_t rem = st->resident_total_rows - r0;
                    s_rg = 0u;
                    s_rslot = 0u;
                    s_row_start = r0;
                    s_tlen = static_cast<uint32_t>(rem < st->tile_rows ? rem : st->tile_rows);
                    jkind = 1u;
                }
            } else {
                const uint32_t nrs = st->num_rg_slots;
                for (uint32_t off = 0u; off < nrs; ++off) {
                    const uint32_t rslot = (scan_rr + off) % nrs;
                    const uint32_t rg = tenzza_dev_atomic_load_u32(&st->rslot_rg_id[rslot]);
                    if (rg == kQueueEmptySentinel) continue;
                    const uint32_t ntiles = st->rg_num_tiles[rg];
                    const uint32_t cur_t = tenzza_dev_atomic_load_u32(&st->rg_next_tile[rg]);
                    if (cur_t < ntiles &&
                        atomicCAS(&st->rg_next_tile[rg], cur_t, cur_t + 1u) == cur_t) {
                        const uint32_t rg_rows = st->rg_slots[rg].row_count;
                        const uint32_t r0 = cur_t * st->tile_rows;
                        const uint32_t rem = rg_rows - r0;
                        s_rg = rg;
                        s_rslot = rslot;
                        s_row_start = static_cast<uint64_t>(r0);
                        s_tlen = (rem < st->tile_rows) ? rem : st->tile_rows;
                        scan_rr = rslot;
                        jkind = 1u;
                        break;
                    }
                }
            }
            s_job_kind = jkind;
        }
        __syncthreads();

        const uint32_t jkind = s_job_kind;
        if (jkind == 2u) break;
        if (jkind == 0u) {
            if (tid == 0u) WavePollBackoff(150u);
            __syncthreads();
            continue;
        }

        const uint32_t rg = s_rg;
        const uint32_t rslot = s_rslot;
        const uint64_t row_start = s_row_start;
        const uint32_t tlen = s_tlen;
        const uint8_t *rg_base = (st->is_resident == 0u)
            ? (st->rg_pool + static_cast<uint64_t>(rslot) * st->rg_slot_stride) : nullptr;

        // Pass 1a: Evaluate optional WHERE predicates, partition hash, and local histogram.
        for (uint32_t p = tid; p < P; p += blockDim.x) s_cnt[p] = 0u;
        __syncthreads();

        for (uint32_t i = tid; i < tlen; i += blockDim.x) {
            const uint64_t ridx = row_start + i;
            bool keep = true;
            for (uint32_t pr = 0u; keep && pr < st->num_preds; ++pr) {
                keep = EvalSpillPredRow(st, st->preds[pr], rg, ridx, rg_base);
            }
            if (!keep) {
                s_row_part[i] = 0xFFFFu;
                continue;
            }
            int64_t gkeys[kMaxGroupKeys] = {0LL, 0LL, 0LL, 0LL};
            uint32_t gvalid = 0u;
            for (uint32_t k = 0u; k < K; ++k) {
                int64_t kv = 0LL; uint64_t vb = 0ULL;
                if (DecodeSpillInputCol(st, st->group_key_col_slots[k], rg, ridx, rg_base, kv, vb)) {
                    gkeys[k] = kv;
                    gvalid |= (1u << k);
                }
            }
            const uint32_t part = SpillSelectPartition(st, gkeys, gvalid);
            s_row_part[i] = static_cast<uint16_t>(part);
            atomicAdd(&s_cnt[part], 1u);
        }
        __syncthreads();

        // Exclusive prefix sum over P <= 256 partitions in SMEM.
        if (tid == 0u) {
            uint32_t sum = 0u;
            for (uint32_t p = 0u; p < P; ++p) {
                s_off[p] = sum;
                s_cur[p] = sum;
                sum += s_cnt[p];
            }
            if (sum > 0u) atomicAdd(&st->stat_rows_processed, static_cast<unsigned long long>(sum));
        }
        __syncthreads();

        // Pass 1b: Scatter surviving rows contiguously by partition into private L2-hot cta_buf.
        for (uint32_t i = tid; i < tlen; i += blockDim.x) {
            const uint16_t part = s_row_part[i];
            if (part == 0xFFFFu) continue;
            const uint64_t ridx = row_start + i;
            int64_t gkeys[kMaxGroupKeys] = {0LL, 0LL, 0LL, 0LL};
            uint32_t gvalid = 0u, vvalid = 0u;
            for (uint32_t k = 0u; k < K; ++k) {
                int64_t kv = 0LL; uint64_t vb = 0ULL;
                if (DecodeSpillInputCol(st, st->group_key_col_slots[k], rg, ridx, rg_base, kv, vb)) {
                    gkeys[k] = kv;
                    gvalid |= (1u << k);
                }
            }
            uint64_t vals[kMaxAggs];
            for (uint32_t u = 0u; u < U; ++u) {
                int64_t kv = 0LL; uint64_t vb = 0ULL;
                if (DecodeSpillInputCol(st, st->val_col_slots[u], rg, ridx, rg_base, kv, vb)) {
                    vals[u] = vb;
                    vvalid |= (1u << u);
                } else {
                    vals[u] = 0ULL;
                }
            }
            const uint32_t dpos = atomicAdd(&s_cur[part], 1u);
            cta_gv[dpos] = gvalid;
            cta_vv[dpos] = vvalid;
            for (uint32_t k = 0u; k < K; ++k) cta_k[static_cast<size_t>(k) * tile_cap + dpos] = gkeys[k];
            for (uint32_t u = 0u; u < U; ++u) cta_v[static_cast<size_t>(u) * tile_cap + dpos] = vals[u];
        }
        __syncthreads();

        // All 256 threads finished reading rg_pool[rslot]; release RG slot immediately if last tile!
        if (tid == 0u && st->is_resident == 0u) {
            if (atomicAdd(&st->rg_tiles_done[rg], 1u) + 1u == st->rg_num_tiles[rg]) {
                tenzza_dev_atomic_store_u32(&st->rslot_rg_id[rslot], kQueueEmptySentinel);
                __threadfence();
                (void)DevRingQueuePush(&st->free_rg_q, rslot, &st->device_abort_seen,
                                       &st->group_overflow, &st->expr_overflow);
                atomicAdd(&st->rgs_completed, 1u);
            }
        }

        // Pass 2: For each non-empty partition, seal-before-pop claim + coalesced 64-bit burst copy.
        for (uint32_t p = 0u; p < P; ++p) {
            const uint32_t cnt = s_cnt[p];
            if (cnt == 0u) continue;
            if (tid == 0u) {
                uint32_t c_slot = kQueueEmptySentinel, c_base = 0u;
                auto *p_addr = reinterpret_cast<unsigned long long *>(&st->part_packed[p]);
                while (true) {
                    if (WaveVramAbortTripped(&st->device_abort_seen, &st->group_overflow,
                                             &st->expr_overflow)) {
                        break;
                    }
                    const uint64_t cur = static_cast<uint64_t>(atomicAdd(p_addr, 0ULL));
                    const uint32_t slot = static_cast<uint32_t>(cur >> 32u);
                    const uint32_t rows = static_cast<uint32_t>(cur & 0xFFFFFFFFULL);
                    if (slot == kQueueEmptySentinel) {
                        WavePollBackoff(100u);
                        continue;
                    }
                    if (rows + cnt <= st->slab_cap_rows) {
                        const uint64_t next = (static_cast<uint64_t>(slot) << 32u) |
                                              static_cast<uint64_t>(rows + cnt);
                        if (atomicCAS(p_addr, static_cast<unsigned long long>(cur),
                                      static_cast<unsigned long long>(next)) ==
                            static_cast<unsigned long long>(cur)) {
                            c_slot = slot;
                            c_base = rows;
                            break;
                        }
                    } else {
                        const uint64_t locked = static_cast<uint64_t>(kQueueEmptySentinel) << 32u;
                        if (atomicCAS(p_addr, static_cast<unsigned long long>(cur),
                                      static_cast<unsigned long long>(locked)) ==
                            static_cast<unsigned long long>(cur)) {
                            if (rows > 0u) {
                                st->slot_part_id[slot] = p;
                                st->slot_final_rows[slot] = rows;
                                __threadfence();
                                tenzza_dev_atomic_store_u32(&st->slot_state[slot], kSlotStateSealed);
                            } else {
                                tenzza_dev_atomic_store_u32(&st->slot_state[slot], kSlotStateFree);
                                (void)DevRingQueuePush(&st->free_slab_q, slot,
                                                       &st->device_abort_seen,
                                                       &st->group_overflow, &st->expr_overflow);
                            }
                            uint32_t new_slot = kQueueEmptySentinel;
                            while (!DevRingQueueTryPop(&st->free_slab_q, new_slot,
                                                       &st->device_abort_seen,
                                                       &st->group_overflow, &st->expr_overflow)) {
                                if (WaveVramAbortTripped(&st->device_abort_seen,
                                                         &st->group_overflow, &st->expr_overflow)) {
                                    break;
                                }
                                WavePollBackoff(200u);
                            }
                            if (new_slot == kQueueEmptySentinel) break;
                            tenzza_dev_atomic_store_u32(&st->slot_writers_done[new_slot], 0u);
                            tenzza_dev_atomic_store_u32(&st->slot_state[new_slot], kSlotStateActive);
                            const uint64_t installed = (static_cast<uint64_t>(new_slot) << 32u) |
                                                       static_cast<uint64_t>(cnt);
                            __threadfence();
                            atomicExch(p_addr, static_cast<unsigned long long>(installed));
                            c_slot = new_slot;
                            c_base = 0u;
                            break;
                        }
                    }
                }
                s_claimed_slot = c_slot;
                s_claimed_base = c_base;
            }
            __syncthreads();

            const uint32_t c_slot = s_claimed_slot;
            const uint32_t c_base = s_claimed_base;
            if (c_slot == kQueueEmptySentinel) break;

            // Columnar SoA coalesced burst copy from L2-hot cta_buf -> slab_pool!
            const uint32_t src_off = s_off[p];
            uint8_t *sbase = st->slab_pool + static_cast<uint64_t>(c_slot) * st->slab_bytes +
                             kSpillSlabHeaderBytes;
            uint32_t *sl_gv = reinterpret_cast<uint32_t *>(sbase);
            uint32_t *sl_vv = sl_gv + slab_cap;
            int64_t *sl_k = reinterpret_cast<int64_t *>(sl_vv + slab_cap);
            uint64_t *sl_v = reinterpret_cast<uint64_t *>(sl_k + static_cast<size_t>(K) * slab_cap);
            for (uint32_t j = tid; j < cnt; j += blockDim.x) {
                sl_gv[c_base + j] = cta_gv[src_off + j];
                sl_vv[c_base + j] = cta_vv[src_off + j];
            }
            for (uint32_t k = 0u; k < K; ++k) {
                const int64_t *ks = cta_k + static_cast<size_t>(k) * tile_cap + src_off;
                int64_t *kd = sl_k + static_cast<size_t>(k) * slab_cap + c_base;
                for (uint32_t j = tid; j < cnt; j += blockDim.x) kd[j] = ks[j];
            }
            for (uint32_t u = 0u; u < U; ++u) {
                const uint64_t *vs = cta_v + static_cast<size_t>(u) * tile_cap + src_off;
                uint64_t *vd = sl_v + static_cast<size_t>(u) * slab_cap + c_base;
                for (uint32_t j = tid; j < cnt; j += blockDim.x) vd[j] = vs[j];
            }
            __syncthreads();
            if (tid == 0u) {
                __threadfence();
                atomicAdd(&st->slot_writers_done[c_slot], cnt);
            }
            __syncthreads();
        }

        if (tid == 0u) atomicAdd(&st->tiles_completed, 1u);
        __syncthreads();
    }

    if (tid == 0u) atomicAdd(&st->wave_ctas_exited, 1u);
}

// ============================================================================
// Phase B: GPU HT Reset & Persistent Multi-Block Unspill + Exact Merge Kernels
// ============================================================================

__global__ void SpillResetPartitionHtKernel(SpillAggKernelState *st, uint32_t part_id,
                                            uint32_t total_slabs, uint32_t active_ht_cap,
                                            uint32_t max_groups_limit) {
    const uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t s = blockIdx.x * blockDim.x + threadIdx.x; s < active_ht_cap; s += stride) {
        st->ht_slots[s].state = 0u;
        st->ht_slots[s].key_valid_mask = 0u;
        for (uint32_t a = 0u; a < st->num_aggs; ++a) {
            const uint32_t idx = a * active_ht_cap + s;
            st->agg_lo[idx] = st->agg_init_lo[a];
            st->agg_hi[idx] = 0LL;
            st->agg_non_null[idx] = 0u;
        }
    }
    if (blockIdx.x == 0u && threadIdx.x == 0u) {
        st->active_part_id = part_id;
        st->active_part_total_slabs = total_slabs;
        st->active_part_next_seq = 0u;
        st->slabs_merged = 0u;
        st->num_groups_inserted = 0u;
        st->group_overflow = 0u;
        st->part_ht_cap = active_ht_cap;
        st->part_ht_mask = active_ht_cap - 1u;
        st->part_max_groups = max_groups_limit;
        st->wave_stop_flag = 0u;
        st->wave_ctas_exited = 0u;
    }
}

__global__ void SpillPhaseBMergeWaveKernel(SpillAggKernelState *st, MappedRingHeader *hdr,
                                           GpuIoSqEntry *sq, GpuIoCqEntry *cq,
                                           const volatile uint32_t *d_cancel_flag,
                                           uint64_t wave_max_cycles,
                                           MappedProgressTail *progress) {
    const uint32_t tid = threadIdx.x;
    const uint32_t num_workers = gridDim.x - 1u;

    // ---------------- Block 0: Batched OP_UNSPILL_SLAB Control Plane ----------------
    if (blockIdx.x == 0u) {
        if (tid != 0u) return;
        st->stat_waves_executed += 1ULL;
        const uint64_t t0 = clock64();
        bool stopping = false;

        auto drain_unspills = [&]() {
            WaveDrainCqesBlock0(&st->cq_head, hdr, cq, d_cancel_flag, &st->device_abort_seen,
                                &st->wave_stop_flag, &st->group_overflow, &st->expr_overflow, 64u,
                                [&](uint32_t op, uint32_t, uint32_t sidx, uint32_t, uint64_t) {
                                    if (op == OP_UNSPILL_SLAB) {
                                        atomicSub(&st->sq_inflight_unspill, 1u);
                                        (void)DevRingQueuePush(&st->ready_unspill_q, sidx,
                                                               &st->device_abort_seen,
                                                               &st->group_overflow,
                                                               &st->expr_overflow);
                                    }
                                });
        };

        while (true) {
            const bool aborted = WavePollExternalAbortBlock0(
                hdr, d_cancel_flag, &st->device_abort_seen, &st->wave_stop_flag,
                &st->group_overflow, &st->expr_overflow);
            drain_unspills();

            if (!stopping && !aborted) {
                while (st->active_part_next_seq < st->active_part_total_slabs) {
                    const uint32_t pending_sq = tenzza_dev_atomic_load_u32(&st->dev_sq_tail) -
                                                tenzza_sys_atomic_load_u32(&hdr->sq_head);
                    if (pending_sq + 8u >= hdr->ring_capacity) break;
                    uint32_t uslot = 0u;
                    if (!DevRingQueueTryPop(&st->free_unspill_q, uslot, &st->device_abort_seen,
                                            &st->group_overflow, &st->expr_overflow)) {
                        break;
                    }
                    const uint32_t seq = st->active_part_next_seq++;
                    const uint64_t dst_ptr = reinterpret_cast<uint64_t>(
                        st->unspill_pool + static_cast<uint64_t>(uslot) * st->slab_bytes);
                    if (!WaveEmitSqEntryBlock0(&st->dev_sq_tail, hdr, sq, OP_UNSPILL_SLAB,
                                               st->active_part_id, uslot, -1, seq,
                                               MakeSpillSlabKey(st->active_part_id, seq),
                                               st->slab_bytes, dst_ptr, 0ULL, 0u, 0u, d_cancel_flag,
                                               &st->device_abort_seen, &st->wave_stop_flag,
                                               &st->group_overflow, &st->expr_overflow)) {
                        break;
                    }
                    st->sq_inflight_unspill += 1u;
                }
            }

            const bool part_done =
                (tenzza_dev_atomic_load_u32(&st->slabs_merged) >= st->active_part_total_slabs) &&
                (st->sq_inflight_unspill == 0u);
            if (!stopping && (aborted || part_done || (clock64() - t0) >= wave_max_cycles)) {
                tenzza_dev_atomic_store_u32(&st->wave_stop_flag, 1u);
                stopping = true;
            }

            if (stopping && tenzza_dev_atomic_load_u32(&st->wave_ctas_exited) >= num_workers) {
                if (!aborted) drain_unspills();
                const bool done_now =
                    (tenzza_dev_atomic_load_u32(&st->slabs_merged) >= st->active_part_total_slabs) &&
                    (st->sq_inflight_unspill == 0u);
                tenzza_dev_atomic_store_u32(&st->wave_stop_flag, 0u);
                tenzza_dev_atomic_store_u32(&st->wave_ctas_exited, 0u);
                __threadfence();
                const uint32_t err_flags = BuildProgressErrorFlags(st);
                PublishMappedProgressTail(progress, st->cq_head,
                                          tenzza_dev_atomic_load_u32(&st->slabs_merged),
                                          st->active_part_total_slabs,
                                          (done_now || err_flags != 0u) ? 1u : 0u, err_flags,
                                          st->sq_inflight_unspill, 0u, st->stat_waves_executed,
                                          st->stat_rows_processed, st->stat_subpages_read, 0ULL);
                return;
            }
            WavePollBackoff(150u);
        }
    }

    // ---------------- Blocks 1..N-1: Parallel Unspill Slab Merge Workers ----------------
    __shared__ uint32_t s_uslot;
    const uint32_t K = st->num_group_keys;
    const uint32_t A = st->num_aggs;
    const uint32_t ht_cap = st->part_ht_cap;
    const uint32_t ht_mask = st->part_ht_mask;

    while (true) {
        if (tid == 0u) {
            uint32_t u = kQueueEmptySentinel;
            if (tenzza_dev_atomic_load_u32(&st->wave_stop_flag) != 0u ||
                WaveVramAbortTripped(&st->device_abort_seen, &st->group_overflow, &st->expr_overflow)) {
                u = kMorselExitSentinel;
            } else {
                (void)DevRingQueueTryPop(&st->ready_unspill_q, u, &st->device_abort_seen,
                                         &st->group_overflow, &st->expr_overflow);
            }
            s_uslot = u;
        }
        __syncthreads();

        const uint32_t uslot = s_uslot;
        if (uslot == kMorselExitSentinel) break;
        if (uslot == kQueueEmptySentinel) {
            if (tid == 0u) WavePollBackoff(100u);
            __syncthreads();
            continue;
        }

        const uint8_t *base = st->unspill_pool + static_cast<uint64_t>(uslot) * st->slab_bytes;
        const SpillSlabHeader sh = *reinterpret_cast<const SpillSlabHeader *>(base);
        const uint32_t sc = sh.slab_cap_rows;
        const uint32_t *sl_gv = reinterpret_cast<const uint32_t *>(base + kSpillSlabHeaderBytes);
        const uint32_t *sl_vv = sl_gv + sc;
        const int64_t *sl_k = reinterpret_cast<const int64_t *>(sl_vv + sc);
        const uint64_t *sl_v = reinterpret_cast<const uint64_t *>(sl_k + static_cast<size_t>(K) * sc);
        for (uint32_t i = tid; i < sh.row_count; i += blockDim.x) {
            if (tenzza_dev_atomic_load_u32(&st->group_overflow) != 0u) break;
            const uint32_t gvalid = sl_gv[i];
            const uint32_t vvalid = sl_vv[i];

            int64_t gkeys[kMaxGroupKeys] = {0LL, 0LL, 0LL, 0LL};
            for (uint32_t k = 0u; k < K; ++k) gkeys[k] = sl_k[static_cast<size_t>(k) * sc + i];
            const uint32_t gslot = WaveFindOrInsertGroup(
                st->ht_slots, ht_cap, ht_mask, K, st->part_max_groups, gkeys, gvalid,
                st->fd_stripped_mask, &st->num_groups_inserted, &st->group_overflow);
            if (gslot == kQueueEmptySentinel) break;

            for (uint32_t a = 0u; a < A; ++a) {
                const WaveAggSpec &agg = st->aggs[a];
                const uint32_t idx = a * ht_cap + gslot;
                if (agg.agg_op == TENZZA_GPUSCHED_AGG_COUNT_STAR) {
                    atomicAdd(reinterpret_cast<unsigned long long *>(&st->agg_lo[idx]), 1ULL);
                    continue;
                }
                if (((vvalid >> agg.payload_col_slot) & 1u) == 0u) continue;
                const uint64_t vb = sl_v[static_cast<size_t>(agg.payload_col_slot) * sc + i];
                const bool is_signed = (agg.flags & kSpillAggFlagInputSigned) != 0u;
                const int64_t iv = static_cast<int64_t>(vb);
                const double fv = ((agg.flags & kSpillAggFlagInputFloat) != 0u)
                    ? tenzza::common::semantics::BitsToDouble(vb)
                    : (((agg.flags & kWaveAggFlagInputU64) != 0u)
                           ? static_cast<double>(vb) : static_cast<double>(iv));
                WaveAccumulateAggSlot(st->agg_lo, st->agg_hi, st->agg_non_null, idx, agg,
                                      is_signed, iv, fv);
            }
        }
        __syncthreads();
        if (tid == 0u) {
            (void)DevRingQueuePush(&st->free_unspill_q, uslot, &st->device_abort_seen,
                                   &st->group_overflow, &st->expr_overflow);
            atomicAdd(&st->slabs_merged, 1u);
        }
        __syncthreads();
    }

    if (tid == 0u) atomicAdd(&st->wave_ctas_exited, 1u);
}

// ============================================================================
// Host Helpers
// ============================================================================

inline bool IsSupportedResidentDType(int32_t dt) noexcept {
    return (dt >= TENZZA_DTYPE_I8 && dt <= TENZZA_DTYPE_VARCHAR);
}

inline uint32_t LargestPow2LE(uint64_t v) noexcept {
    if (v < 2ULL) return 1u;
    uint32_t p = 1u;
    while (static_cast<uint64_t>(p) * 2ULL <= v && p < (1u << 28)) p <<= 1u;
    return p;
}

inline int32_t InferChunkColDType(const TenzzaGpuSchedColChunkMeta &m) noexcept {
    if (IsVarcharInnerCodec(m.inner_codec)) return TENZZA_DTYPE_VARCHAR;
    if (m.is_floating != 0u) return (m.elem_bytes == 4u) ? TENZZA_DTYPE_F32 : TENZZA_DTYPE_F64;
    if (m.is_signed != 0u) {
        if (m.elem_bytes == 1u) return TENZZA_DTYPE_I8;
        if (m.elem_bytes == 2u) return TENZZA_DTYPE_I16;
        if (m.elem_bytes == 4u) return TENZZA_DTYPE_I32;
        return TENZZA_DTYPE_I64;
    }
    if (m.elem_bytes == 1u) return TENZZA_DTYPE_U8;
    if (m.elem_bytes == 2u) return TENZZA_DTYPE_U16;
    if (m.elem_bytes == 4u) return TENZZA_DTYPE_U32;
    return TENZZA_DTYPE_U64;
}

} // namespace

int32_t RunSpillAggWaveSessionEx(int32_t device_id, const TenzzaGpuSchedulerConfig &cfg,
                                 HostIoProxy &proxy, hipStream_t s_comp, hipEvent_t wave_ev,
                                 const TenzzaGpuSchedSpillAggDesc *desc,
                                 const SpillAggStageExtOpts *ext_opts,
                                 TenzzaGpuSchedSpillAggResult *result_out) {
    using namespace tenzza::runtime;
    const uint32_t transport_kind = proxy.TransportKind();
    result_out->stats.transport_kind = transport_kind;
    auto fail = [&](int32_t code) -> int32_t { result_out->status = code; return code; };

    const bool is_resident = (desc->resident_cols != nullptr);
    if (desc->max_groups == 0u || desc->max_groups > (1u << 26) ||
        desc->num_input_cols > kMaxPayloadCols || desc->num_group_keys > kMaxGroupKeys ||
        desc->num_aggs == 0u || desc->num_aggs > kMaxAggs ||
        (desc->input_chunks != nullptr && desc->resident_cols != nullptr) ||
        (!is_resident && desc->num_rgs > 0u && (desc->input_chunks == nullptr || desc->num_input_cols == 0u)) ||
        (is_resident && desc->num_input_cols == 0u) ||
        (desc->num_group_keys > 0u && (desc->group_key_col_slots == nullptr || desc->out_group_keys == nullptr)) ||
        desc->aggs == nullptr || desc->out_agg_lo == nullptr) {
        return fail(TENZZA_PRIM_ERR_INVALID_ARG);
    }
    for (uint32_t k = 0u; k < desc->num_group_keys; ++k) {
        if (desc->group_key_col_slots[k] >= desc->num_input_cols || desc->out_group_keys[k] == nullptr) {
            return fail(TENZZA_PRIM_ERR_INVALID_ARG);
        }
    }
    uint32_t dst_mask = 0u;
    for (uint32_t a = 0u; a < desc->num_aggs; ++a) {
        const uint32_t ds = desc->aggs[a].dst_slot;
        if (desc->aggs[a].agg_op > TENZZA_GPUSCHED_AGG_MAX_F64 ||
            ds >= desc->num_aggs || ((dst_mask >> ds) & 1u) != 0u || desc->out_agg_lo[ds] == nullptr ||
            (desc->aggs[a].agg_op != TENZZA_GPUSCHED_AGG_COUNT_STAR && desc->aggs[a].payload_col_slot >= desc->num_input_cols)) {
            return fail(TENZZA_PRIM_ERR_INVALID_ARG);
        }
        dst_mask |= (1u << ds);
    }

    const SpillAggStageExtOpts default_ext{};
    const SpillAggStageExtOpts &opts = (ext_opts != nullptr) ? *ext_opts : default_ext;
    if (opts.num_preds > kMaxPreds || (opts.num_preds > 0u && opts.preds == nullptr)) {
        return fail(TENZZA_PRIM_ERR_INVALID_ARG);
    }
    uint32_t order_agg_idx = 0u;
    if (opts.apply_topn_sort) {
        bool found_ord = false;
        for (uint32_t a = 0u; a < desc->num_aggs; ++a) {
            if (desc->aggs[a].dst_slot == opts.order_agg_slot) {
                order_agg_idx = a;
                found_ord = true;
                break;
            }
        }
        if (!found_ord) return fail(TENZZA_PRIM_ERR_INVALID_ARG);
    }

    const uint64_t eff_cancel =
        (desc->cancel_token_handle != 0ULL) ? desc->cancel_token_handle : GetActiveThreadCancelTokenHandle();
    if (eff_cancel != 0ULL && IsCancelTokenTriggered(eff_cancel)) return fail(TENZZA_PRIM_ERR_CANCELLED);

    uint64_t resident_total_rows = 0ULL;
    std::vector<SpillResidentCol> h_res_cols;
    if (is_resident) {
        h_res_cols.resize(desc->num_input_cols);
        resident_total_rows = desc->resident_cols[0].row_count;
        for (uint32_t c = 0u; c < desc->num_input_cols; ++c) {
            const auto &v = desc->resident_cols[c];
            if (v.storage_kind != TENZZA_STORAGE_FLAT || !IsSupportedResidentDType(v.dtype)) {
                return fail(TENZZA_PRIM_ERR_UNSUPPORTED);
            }
            if (v.row_count != resident_total_rows || (resident_total_rows > 0ULL && v.d_data == nullptr) ||
                (resident_total_rows > 0ULL && v.dtype == TENZZA_DTYPE_VARCHAR && v.d_offs == nullptr)) {
                return fail(TENZZA_PRIM_ERR_INVALID_ARG);
            }
            h_res_cols[c] = {v.d_data, v.d_offs, v.d_valid_bits, v.row_count, v.dtype, 0u};
        }
    }

    if (is_resident ? (resident_total_rows == 0ULL) : (desc->num_rgs == 0u)) {
        if (desc->num_group_keys == 0u) {
            uint64_t empty_cnt = 0ULL;
            const int32_t erc = FinalizeEmptyUngroupedOnGpu(
                device_id, s_comp, desc->num_aggs, desc->aggs, desc->dst_is_device != 0u,
                opts.limit_k, opts.offset_m, opts.having_expr, desc->out_agg_lo, desc->out_agg_hi,
                desc->out_agg_valid, empty_cnt);
            if (erc != TENZZA_PRIM_OK) return fail(erc);
            result_out->out_group_count = empty_cnt;
        }
        return fail(TENZZA_PRIM_OK);
    }

    const uint32_t C = desc->num_input_cols, num_rgs = is_resident ? 0u : desc->num_rgs;
    const uint32_t K = desc->num_group_keys, A = desc->num_aggs;
    std::vector<uint32_t> val_col_slots;
    std::vector<WaveAggSpec> h_aggs(A);
    TopNKeyTypeInfo key_types[kMaxGroupKeys]{};
    for (uint32_t k = 0u; k < K; ++k) {
        const uint32_t cs = desc->group_key_col_slots[k];
        if (is_resident) {
            const int32_t dt = desc->resident_cols[cs].dtype;
            key_types[k].is_floating = (dt == TENZZA_DTYPE_F32 || dt == TENZZA_DTYPE_F64) ? 1u : 0u;
            key_types[k].is_signed = (dt >= TENZZA_DTYPE_I8 && dt <= TENZZA_DTYPE_I64) ? 1u : 0u;
            key_types[k].elem_bytes = (dt == TENZZA_DTYPE_F32) ? 4u : 8u;
        } else {
            const auto &m0 = desc->input_chunks[cs * num_rgs];
            key_types[k].is_floating = (!IsVarcharInnerCodec(m0.inner_codec) && m0.is_floating) ? 1u : 0u;
            key_types[k].is_signed = (!IsVarcharInnerCodec(m0.inner_codec) && m0.is_signed) ? 1u : 0u;
            key_types[k].elem_bytes = (m0.elem_bytes == 4u) ? 4u : 8u;
        }
    }

    for (uint32_t a = 0u; a < A; ++a) {
        h_aggs[a] = {desc->aggs[a].agg_op, 0u, desc->aggs[a].dst_slot, 0u};
        if (desc->aggs[a].agg_op == TENZZA_GPUSCHED_AGG_COUNT_STAR) continue;
        const uint32_t cs = desc->aggs[a].payload_col_slot;
        uint32_t u = static_cast<uint32_t>(val_col_slots.size());
        for (uint32_t j = 0u; j < val_col_slots.size(); ++j) if (val_col_slots[j] == cs) { u = j; break; }
        if (u == val_col_slots.size()) val_col_slots.push_back(cs);
        h_aggs[a].payload_col_slot = u;
        bool is_u64 = false, is_signed = false, is_float = false;
        if (is_resident) {
            const int32_t dt = desc->resident_cols[cs].dtype;
            is_u64 = (dt == TENZZA_DTYPE_U64);
            is_signed = (dt >= TENZZA_DTYPE_I8 && dt <= TENZZA_DTYPE_I64);
            is_float = (dt == TENZZA_DTYPE_F32 || dt == TENZZA_DTYPE_F64);
        } else {
            const auto &m0 = desc->input_chunks[cs * num_rgs];
            is_u64 = (!IsVarcharInnerCodec(m0.inner_codec) && !m0.is_floating && !m0.is_signed && m0.elem_bytes == 8u);
            is_signed = (!IsVarcharInnerCodec(m0.inner_codec) && !m0.is_floating && m0.is_signed != 0u);
            is_float = (!IsVarcharInnerCodec(m0.inner_codec) && m0.is_floating != 0u);
        }
        if (is_u64) h_aggs[a].flags |= kWaveAggFlagInputU64;
        if (is_signed) h_aggs[a].flags |= kSpillAggFlagInputSigned;
        if (is_float) h_aggs[a].flags |= kSpillAggFlagInputFloat;
    }
    const uint32_t U = static_cast<uint32_t>(val_col_slots.size()), rec_stride = 8u + (K + U) * 8u;

    // Compile optional WHERE predicates & inline E3 bytecode.
    std::vector<SpillPredSpec> h_preds(opts.num_preds);
    std::vector<int64_t> h_in_set;
    std::vector<TenzzaExprProgramDesc> h_e3_progs;
    std::vector<tenzza::expr::ExprProgramMeta> h_e3_metas;
    if (opts.num_preds > 0u) {
        std::vector<TenzzaColumnView> pviews(C);
        for (uint32_t c = 0u; c < C; ++c) {
            pviews[c].dtype = is_resident ? desc->resident_cols[c].dtype
                                          : InferChunkColDType(desc->input_chunks[c * num_rgs]);
            pviews[c].storage_kind = TENZZA_STORAGE_FLAT;
        }
        for (uint32_t i = 0u; i < opts.num_preds; ++i) {
            const auto &ps = opts.preds[i];
            SpillPredSpec dp{};
            dp.col_slot = ps.col_slot; dp.op = ps.op;
            dp.lo_i64 = ps.lo_i64; dp.hi_i64 = ps.hi_i64;
            dp.lo_f64 = ps.lo_f64; dp.hi_f64 = ps.hi_f64;
            dp.flags = ps.flags; dp.e3_idx = kNoE3Idx;
            if (ps.e3_prog_or_null != nullptr) {
                tenzza::expr::ExprProgramMeta em{};
                const uint32_t n_in = (ps.e3_prog_or_null->num_inputs > 0u) ? ps.e3_prog_or_null->num_inputs : C;
                if (ps.e3_prog_or_null->output_dtype != TENZZA_DTYPE_BOOL || n_in > C ||
                    !tenzza::expr::inlined::CanInlineEvalFixedProgram(ps.e3_prog_or_null, pviews.data(), n_in, 0ULL, em)) {
                    return fail(TENZZA_PRIM_ERR_UNSUPPORTED);
                }
                dp.e3_idx = static_cast<uint32_t>(h_e3_progs.size());
                h_e3_progs.push_back(*ps.e3_prog_or_null);
                h_e3_metas.push_back(em);
            } else {
                if (ps.op > TENZZA_GPUSCHED_PRED_IN_SET || ps.col_slot >= C) {
                    return fail(TENZZA_PRIM_ERR_INVALID_ARG);
                }
                if (ps.op == TENZZA_GPUSCHED_PRED_IN_SET) {
                    if (ps.in_set_count == 0u || ps.in_set_vals == nullptr) return fail(TENZZA_PRIM_ERR_INVALID_ARG);
                    dp.in_set_offset = static_cast<uint32_t>(h_in_set.size());
                    dp.in_set_count = ps.in_set_count;
                    h_in_set.insert(h_in_set.end(), ps.in_set_vals, ps.in_set_vals + ps.in_set_count);
                }
            }
            h_preds[i] = dp;
        }
    }

    // 2. Prepare cold .tzdb RG metadata.
    std::vector<DeviceRgSlot> h_rg_slots(num_rgs);
    std::vector<SpillChunkColMeta> h_chunk_metas(static_cast<size_t>(C) * num_rgs);
    std::vector<uint64_t> col_max_bytes(C, 0ULL);
    uint64_t max_single_io_bytes = 0ULL;
    ProxyExtendedMeta ext_meta{};
    if (!is_resident) {
        ext_meta.num_rgs = num_rgs; ext_meta.num_filter_cols = C;
        ext_meta.filter_chunks.resize(static_cast<size_t>(C) * num_rgs);
        for (uint32_t rg = 0u; rg < num_rgs; ++rg) h_rg_slots[rg].row_count = desc->input_chunks[rg].row_count;
        for (uint32_t c = 0u; c < C; ++c) {
            for (uint32_t rg = 0u; rg < num_rgs; ++rg) {
                const auto &src = desc->input_chunks[c * num_rgs + rg];
                if (src.row_count != h_rg_slots[rg].row_count) return fail(TENZZA_PRIM_ERR_INVALID_ARG);
                if (!IsSupportedScanAggChunk(src)) return fail(TENZZA_PRIM_ERR_UNSUPPORTED);
                h_chunk_metas[c * num_rgs + rg] = {src.fd, src.compressed_bytes, src.file_offset, src.row_count, 0u,
                    src.inner_codec, src.outer_codec, src.validity_mode, src.elem_bytes, src.is_signed, src.is_floating, {0u, 0u}};
                ProxyChunkAssemblyMeta &pm = ext_meta.filter_chunks[c * num_rgs + rg];
                pm.fd = src.fd; pm.file_offset = src.file_offset; pm.compressed_bytes = src.compressed_bytes;
                pm.uncompressed_bytes = src.uncompressed_bytes; pm.row_count = src.row_count;
                pm.inner_codec = src.inner_codec; pm.outer_codec = src.outer_codec; pm.validity_mode = src.validity_mode;
                pm.elem_bytes = src.elem_bytes; pm.eff_layout_kind = TZDB_SP_LAYOUT_WHOLE_RG; pm.subpage_entry = src.subpage_entry;
                const uint64_t need = ComputeWholeRgSlotUpperBound(src);
                col_max_bytes[c] = std::max(col_max_bytes[c], need);
                max_single_io_bytes = std::max({max_single_io_bytes, need, static_cast<uint64_t>(src.compressed_bytes)});
            }
        }
    }
    uint64_t rg_slot_stride = 0ULL;
    for (uint32_t c = 0u; c < C; ++c) {
        for (uint32_t rg = 0u; rg < num_rgs; ++rg) h_chunk_metas[c * num_rgs + rg].slot_byte_off = static_cast<uint32_t>(rg_slot_stride);
        rg_slot_stride = AlignUpBytes(rg_slot_stride + col_max_bytes[c], 16ULL);
    }

    // 3. Size partitions, slabs, persistent workers & Phase B Merge HT strictly inside pool_budget.
    uint32_t P = (K == 0u) ? 1u : NextPow2U32(desc->num_radix_partitions == 0u ? kDefaultRadixPartitions : desc->num_radix_partitions);
    if (K > 0u) P = std::max(kMinRadixPartitions, std::min(kMaxRadixPartitions, P));

    const uint64_t eff_free = QueryEffectiveFreeVramBytes(device_id);
    uint64_t pool_budget = eff_free / 2ULL;
    if (cfg.vram_pool_budget_bytes > 0ULL) pool_budget = std::min(pool_budget, cfg.vram_pool_budget_bytes);
    if (desc->vram_budget_bytes > 0ULL) pool_budget = std::min(pool_budget, desc->vram_budget_bytes);
    if (cfg.vram_pool_budget_bytes == 0ULL && desc->vram_budget_bytes == 0ULL) pool_budget = std::min<uint64_t>(pool_budget, 256ULL << 20);

    const uint32_t ring_cap = proxy.RingCapacity();
    uint32_t spare_slabs = std::min<uint32_t>(32u, std::max<uint32_t>(8u, P / 2u));
    const uint32_t min_spare = std::min<uint32_t>(8u, std::max<uint32_t>(2u, P / 2u));
    const uint32_t rr_cap = NextPow2U32(std::max<uint32_t>(16u, num_rgs + 2u));
    const uint32_t us_cap = 32u;

    auto compute_fixed_meta = [&](uint32_t nslabs) -> uint64_t {
        const uint32_t fsc = NextPow2U32(std::max<uint32_t>(16u, nslabs + 4u));
        return 4096ULL +
            AlignUpBytes(sizeof(SpillAggKernelState), 256ULL) +
            AlignUpBytes(std::max<size_t>(1u, h_rg_slots.size()) * sizeof(DeviceRgSlot), 256ULL) +
            AlignUpBytes(std::max<size_t>(1u, h_chunk_metas.size()) * sizeof(SpillChunkColMeta), 256ULL) +
            AlignUpBytes(std::max<size_t>(1u, h_res_cols.size()) * sizeof(SpillResidentCol), 256ULL) +
            AlignUpBytes(static_cast<uint64_t>(A) * sizeof(WaveAggSpec), 256ULL) +
            AlignUpBytes(std::max<size_t>(1u, h_preds.size()) * sizeof(SpillPredSpec), 256ULL) +
            AlignUpBytes(std::max<size_t>(1u, h_in_set.size()) * sizeof(int64_t), 256ULL) +
            AlignUpBytes(std::max<size_t>(1u, h_e3_progs.size()) * sizeof(TenzzaExprProgramDesc), 256ULL) +
            AlignUpBytes(std::max<size_t>(1u, h_e3_metas.size()) * sizeof(tenzza::expr::ExprProgramMeta), 256ULL) +
            AlignUpBytes(static_cast<uint64_t>(P) * sizeof(uint64_t), 256ULL) +
            AlignUpBytes(static_cast<uint64_t>(P) * sizeof(uint32_t), 256ULL) +
            AlignUpBytes(static_cast<uint64_t>(nslabs) * sizeof(uint32_t), 256ULL) * 4ULL +
            AlignUpBytes(16ULL * sizeof(uint32_t), 256ULL) +
            AlignUpBytes(std::max<uint32_t>(1u, num_rgs) * sizeof(uint32_t), 256ULL) * 3ULL +
            AlignUpBytes(static_cast<uint64_t>(rr_cap) * sizeof(uint32_t), 256ULL) +
            AlignUpBytes(static_cast<uint64_t>(fsc) * sizeof(uint32_t), 256ULL) +
            AlignUpBytes(static_cast<uint64_t>(us_cap) * sizeof(uint32_t), 256ULL) * 2ULL;
    };

    const uint64_t min_rg_bytes = is_resident ? 0ULL : AlignUpBytes(rg_slot_stride, 256ULL);
    while (spare_slabs > min_spare) {
        const uint32_t ns = P + spare_slabs;
        const uint64_t fm = compute_fixed_meta(ns);
        if (fm + min_rg_bytes + static_cast<uint64_t>(ns) * kMinSpillSlabBytes + 32768ULL <= pool_budget) break;
        spare_slabs = std::max(min_spare, spare_slabs / 2u);
    }
    const uint32_t num_slab_slots = P + spare_slabs;
    const uint32_t fs_cap = NextPow2U32(std::max<uint32_t>(16u, num_slab_slots + 4u));
    const uint64_t fixed_meta_bytes = compute_fixed_meta(num_slab_slots);
    const uint64_t min_slab_pool_bytes = static_cast<uint64_t>(num_slab_slots) * kMinSpillSlabBytes;
    if (max_single_io_bytes > (60ULL << 20) ||
        fixed_meta_bytes + min_rg_bytes + min_slab_pool_bytes + 8192ULL > pool_budget) {
        return fail(TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS);
    }

    const uint64_t workspace_budget = pool_budget - fixed_meta_bytes;
    uint32_t num_rg_slots = 0u;
    if (!is_resident) {
        const uint32_t max_rg_by_ring = std::max<uint32_t>(1u, (ring_cap / 4u) / C);
        const uint64_t rg_budget = std::max<uint64_t>(min_rg_bytes, (workspace_budget - min_slab_pool_bytes) / 3ULL);
        num_rg_slots = static_cast<uint32_t>(std::min<uint64_t>(
            std::min<uint64_t>(num_rgs, std::min<uint32_t>(8u, max_rg_by_ring)),
            std::max<uint64_t>(1ULL, rg_slot_stride > 0ULL ? rg_budget / rg_slot_stride : 1ULL)));
    }
    const uint64_t rg_pool_bytes = is_resident ? 0ULL : AlignUpBytes(static_cast<uint64_t>(num_rg_slots) * rg_slot_stride, 256ULL);
    // Reserve modest L2-hot per-CTA buffer budget (up to 4 MiB, or <= 10% of remaining workspace).
    const uint64_t rem_after_rg = workspace_budget - rg_pool_bytes;
    const uint64_t cta_budget_target = (rem_after_rg > min_slab_pool_bytes + 8192ULL)
        ? std::min<uint64_t>(4ULL << 20, std::min<uint64_t>(rem_after_rg - min_slab_pool_bytes, rem_after_rg / 8ULL))
        : 0ULL;
    uint64_t slab_bytes = ((rem_after_rg - cta_budget_target) / num_slab_slots) & ~4095ULL;
    slab_bytes = std::max(kMinSpillSlabBytes, std::min(kMaxSpillSlabBytes, slab_bytes));
    const uint32_t slab_cap_rows = static_cast<uint32_t>((slab_bytes - kSpillSlabHeaderBytes) / rec_stride);
    if (slab_cap_rows == 0u) return fail(TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS);
    const uint64_t slab_pool_bytes = AlignUpBytes(static_cast<uint64_t>(num_slab_slots) * slab_bytes, 256ULL);

    uint32_t tile_rows = std::min<uint32_t>(slab_cap_rows, kMaxPhaseATileRows);
    const uint64_t avail_for_cta = (workspace_budget > rg_pool_bytes + slab_pool_bytes)
                                       ? (workspace_budget - rg_pool_bytes - slab_pool_bytes) : 0ULL;
    if (avail_for_cta < 256ULL) return fail(TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS);
    while (tile_rows > 64u && AlignUpBytes(static_cast<uint64_t>(tile_rows) * rec_stride, 256ULL) > avail_for_cta) {
        tile_rows /= 2u;
    }
    const uint64_t cta_buf_stride = AlignUpBytes(static_cast<uint64_t>(tile_rows) * rec_stride, 256ULL);
    if (cta_buf_stride > avail_for_cta) return fail(TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS);

    const uint32_t max_gpu_grid = std::max<uint32_t>(2u, ResolveWaveGridBlocks(device_id, kSpillMaxPhaseABlocks));
    const uint32_t max_workers_mem = static_cast<uint32_t>(std::min<uint64_t>(
        max_gpu_grid - 1u, std::max<uint64_t>(1ULL, avail_for_cta / cta_buf_stride)));
    const uint32_t phase_a_workers = std::max<uint32_t>(1u, max_workers_mem);
    const uint64_t cta_pool_bytes = AlignUpBytes(static_cast<uint64_t>(phase_a_workers) * cta_buf_stride, 256ULL);
    const uint64_t phase1_ws = rg_pool_bytes + slab_pool_bytes + cta_pool_bytes;

    const uint64_t slot_unit = sizeof(GroupHashSlot) + static_cast<uint64_t>(A) * 20ULL;
    uint32_t num_unspill_slots = 16u;
    while (num_unspill_slots > 2u && static_cast<uint64_t>(num_unspill_slots) * slab_bytes * 6ULL > workspace_budget) {
        num_unspill_slots /= 2u;
    }
    const uint64_t unspill_pool_bytes = AlignUpBytes(static_cast<uint64_t>(num_unspill_slots) * slab_bytes, 256ULL);
    if (unspill_pool_bytes + 4096ULL >= workspace_budget) return fail(TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS);
    const uint32_t max_ht_fit = LargestPow2LE((workspace_budget - unspill_pool_bytes - 4096ULL) / slot_unit);
    const uint32_t part_ht_cap_alloc = (K == 0u) ? 1u
        : std::max<uint32_t>(16u, std::min(max_ht_fit, NextPow2U32(static_cast<uint32_t>(
              std::min<uint64_t>(static_cast<uint64_t>(desc->max_groups) * 2ULL, max_ht_fit)))));
    const uint64_t phase2_ws = unspill_pool_bytes + 1024ULL +
        AlignUpBytes(static_cast<uint64_t>(part_ht_cap_alloc) * sizeof(GroupHashSlot), 256ULL) +
        AlignUpBytes(static_cast<uint64_t>(A) * part_ht_cap_alloc * 8ULL, 256ULL) * 2ULL +
        AlignUpBytes(static_cast<uint64_t>(A) * part_ht_cap_alloc * 4ULL, 256ULL);
    const uint64_t workspace_bytes = std::max(phase1_ws, phase2_ws);
    const uint64_t total_arena_bytes = fixed_meta_bytes + workspace_bytes;
    if (total_arena_bytes > pool_budget) return fail(TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS);

    // Precompute per-RG tile counts and total_tiles.
    std::vector<uint32_t> h_rg_num_tiles(std::max<uint32_t>(1u, num_rgs), 0u);
    uint32_t total_tiles = 0u;
    if (is_resident) {
        total_tiles = static_cast<uint32_t>((resident_total_rows + tile_rows - 1ULL) / tile_rows);
    } else {
        for (uint32_t rg = 0u; rg < num_rgs; ++rg) {
            const uint32_t nt = (h_rg_slots[rg].row_count + tile_rows - 1u) / tile_rows;
            h_rg_num_tiles[rg] = nt;
            total_tiles += nt;
        }
    }

    // 4. Allocate ONE transient VRAM arena attributed to desc->query_id + zero-copy MappedProgressTail.
    ScopedFenceDeviceGuard dev_guard(device_id);
    if (!dev_guard.ok) return fail(TENZZA_PRIM_ERR_INVALID_ARG);
    HostMappedProgressBuf progress_buf;
    if (!progress_buf.Init(device_id)) return fail(TENZZA_PRIM_ERR_DEVICE_ALLOC);

    const uint64_t eff_query_id = desc->query_id;
    void *arena_raw = nullptr;
    if (GetDeviceContext(device_id).Arbitrator().Alloc(eff_query_id, total_arena_bytes,
                                                       TENZZA_MEM_POOL_QUERY, &arena_raw) != TENZZA_PRIM_OK || !arena_raw) {
        return fail(TENZZA_PRIM_ERR_DEVICE_ALLOC);
    }
    std::shared_ptr<void> arena_owner(arena_raw, [device_id, eff_query_id](void *p) {
        if (p != nullptr) (void)GetDeviceContext(device_id).Arbitrator().Free(eff_query_id, p);
    });
    StreamSyncGuard comp_sync(s_comp, device_id);
    comp_sync.MarkDirty();

    tenzza::runtime::prim_core::BumpAlloc mb(static_cast<uint8_t *>(arena_raw), static_cast<size_t>(fixed_meta_bytes));
    SpillAggKernelState *d_state = mb.Alloc<SpillAggKernelState>(1u);
    SpillAggKernelState h_state{};
    h_state.is_resident = is_resident ? 1u : 0u; h_state.num_rgs = num_rgs; h_state.num_input_cols = C;
    h_state.num_group_keys = K; h_state.num_val_cols = U; h_state.num_aggs = A;
    h_state.num_preds = opts.num_preds; h_state.num_e3_progs = static_cast<uint32_t>(h_e3_progs.size());
    h_state.fd_stripped_mask = opts.fd_stripped_mask;
    h_state.num_partitions = P; h_state.part_mask = P - 1u; h_state.rec_stride = rec_stride;
    h_state.slab_bytes = static_cast<uint32_t>(slab_bytes); h_state.slab_cap_rows = slab_cap_rows;
    h_state.num_slab_slots = num_slab_slots; h_state.num_rg_slots = num_rg_slots;
    h_state.max_inflight_rg = is_resident ? 0u : std::min<uint32_t>(ring_cap / 4u, std::max<uint32_t>(1u, num_rg_slots * C));
    h_state.max_inflight_spill = std::min<uint32_t>(ring_cap / 2u, spare_slabs);
    h_state.tile_rows = tile_rows; h_state.total_tiles = total_tiles; h_state.phase_a_workers = phase_a_workers;
    h_state.part_ht_cap = part_ht_cap_alloc; h_state.part_ht_mask = part_ht_cap_alloc - 1u;
    h_state.part_max_groups = desc->max_groups; h_state.num_unspill_slots = num_unspill_slots;
    h_state.resident_total_rows = resident_total_rows; h_state.rg_slot_stride = rg_slot_stride;
    h_state.cta_buf_stride = cta_buf_stride;
    for (uint32_t k = 0u; k < K; ++k) h_state.group_key_col_slots[k] = desc->group_key_col_slots[k];
    for (uint32_t u = 0u; u < U; ++u) h_state.val_col_slots[u] = val_col_slots[u];
    for (uint32_t a = 0u; a < A; ++a) {
        const bool is_u64 = (h_aggs[a].flags & kWaveAggFlagInputU64) != 0u;
        uint64_t fill = 0ULL;
        if (desc->aggs[a].agg_op == TENZZA_GPUSCHED_AGG_MIN_I64)
            fill = is_u64 ? std::numeric_limits<uint64_t>::max() : static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
        else if (desc->aggs[a].agg_op == TENZZA_GPUSCHED_AGG_MAX_I64)
            fill = is_u64 ? 0ULL : static_cast<uint64_t>(std::numeric_limits<int64_t>::min());
        else if (desc->aggs[a].agg_op == TENZZA_GPUSCHED_AGG_MIN_F64 || desc->aggs[a].agg_op == TENZZA_GPUSCHED_AGG_MAX_F64)
            fill = kUnusedF64Sentinel;
        h_state.agg_init_lo[a] = fill;
    }

    h_state.rg_slots = mb.Alloc<DeviceRgSlot>(std::max<size_t>(1u, h_rg_slots.size()));
    h_state.chunk_metas = mb.Alloc<SpillChunkColMeta>(std::max<size_t>(1u, h_chunk_metas.size()));
    h_state.res_cols = mb.Alloc<SpillResidentCol>(std::max<size_t>(1u, h_res_cols.size()));
    h_state.aggs = mb.Alloc<WaveAggSpec>(A);
    h_state.preds = mb.Alloc<SpillPredSpec>(std::max<size_t>(1u, h_preds.size()));
    h_state.in_set_pool = mb.Alloc<int64_t>(std::max<size_t>(1u, h_in_set.size()));
    h_state.e3_progs = mb.Alloc<TenzzaExprProgramDesc>(std::max<size_t>(1u, h_e3_progs.size()));
    h_state.e3_metas = mb.Alloc<tenzza::expr::ExprProgramMeta>(std::max<size_t>(1u, h_e3_metas.size()));
    h_state.part_packed = mb.Alloc<uint64_t>(P);
    h_state.part_spilled_slabs = mb.Alloc<uint32_t>(P);
    h_state.slot_state = mb.Alloc<uint32_t>(num_slab_slots);
    h_state.slot_part_id = mb.Alloc<uint32_t>(num_slab_slots);
    h_state.slot_final_rows = mb.Alloc<uint32_t>(num_slab_slots);
    h_state.slot_writers_done = mb.Alloc<uint32_t>(num_slab_slots);
    h_state.rslot_rg_id = mb.Alloc<uint32_t>(std::max<uint32_t>(1u, num_rg_slots));
    h_state.rg_num_tiles = mb.Alloc<uint32_t>(std::max<uint32_t>(1u, num_rgs));
    h_state.rg_next_tile = mb.Alloc<uint32_t>(std::max<uint32_t>(1u, num_rgs));
    h_state.rg_tiles_done = mb.Alloc<uint32_t>(std::max<uint32_t>(1u, num_rgs));
    h_state.free_rg_q = {mb.Alloc<uint32_t>(rr_cap), 0u, num_rg_slots, rr_cap - 1u, 0u};
    h_state.free_slab_q = {mb.Alloc<uint32_t>(fs_cap), 0u, spare_slabs, fs_cap - 1u, 0u};
    h_state.free_unspill_q = {mb.Alloc<uint32_t>(us_cap), 0u, num_unspill_slots, us_cap - 1u, 0u};
    h_state.ready_unspill_q = {mb.Alloc<uint32_t>(us_cap), 0u, 0u, us_cap - 1u, 0u};

    uint8_t *ws_base = static_cast<uint8_t *>(arena_raw) + fixed_meta_bytes;
    h_state.rg_pool = is_resident ? nullptr : ws_base;
    h_state.slab_pool = ws_base + rg_pool_bytes;
    h_state.cta_buf_pool = ws_base + rg_pool_bytes + slab_pool_bytes;

    tenzza::runtime::prim_core::BumpAlloc p2b(ws_base, static_cast<size_t>(workspace_bytes));
    h_state.unspill_pool = static_cast<uint8_t *>(p2b.AllocBytes(static_cast<size_t>(unspill_pool_bytes)));
    h_state.ht_slots = p2b.Alloc<GroupHashSlot>(part_ht_cap_alloc);
    h_state.agg_lo = p2b.Alloc<uint64_t>(static_cast<size_t>(A) * part_ht_cap_alloc);
    h_state.agg_hi = p2b.Alloc<int64_t>(static_cast<size_t>(A) * part_ht_cap_alloc);
    h_state.agg_non_null = p2b.Alloc<uint32_t>(static_cast<size_t>(A) * part_ht_cap_alloc);
    if (!d_state || !h_state.agg_non_null) { comp_sync.Disarm(); return fail(TENZZA_PRIM_ERR_DEVICE_ALLOC); }

    std::vector<uint64_t> init_pp(P);
    std::vector<uint32_t> init_sstate(num_slab_slots, kSlotStateFree);
    for (uint32_t p = 0u; p < P; ++p) { init_pp[p] = (static_cast<uint64_t>(p) << 32u); init_sstate[p] = kSlotStateActive; }
    std::vector<uint32_t> init_rslot(std::max<uint32_t>(1u, num_rg_slots), kQueueEmptySentinel);
    std::vector<uint32_t> init_frg(rr_cap, kQueueEmptySentinel), init_fsl(fs_cap, kQueueEmptySentinel);
    std::vector<uint32_t> init_fus(us_cap, kQueueEmptySentinel), init_rus(us_cap, kQueueEmptySentinel);
    for (uint32_t i = 0u; i < num_rg_slots; ++i) init_frg[i] = i;
    for (uint32_t i = 0u; i < spare_slabs; ++i) init_fsl[i] = P + i;
    for (uint32_t i = 0u; i < num_unspill_slots; ++i) init_fus[i] = i;

    auto h2d = [&](void *dst, const void *src, size_t n) {
        if (n == 0u) return true;
        if (hipMemcpyAsync(dst, src, n, hipMemcpyHostToDevice, s_comp) != hipSuccess) { (void)hipGetLastError(); return false; }
        return true;
    };
    const bool upload_ok =
        h2d(h_state.rg_slots, h_rg_slots.data(), h_rg_slots.size() * sizeof(DeviceRgSlot)) &&
        h2d(h_state.chunk_metas, h_chunk_metas.data(), h_chunk_metas.size() * sizeof(SpillChunkColMeta)) &&
        h2d(h_state.res_cols, h_res_cols.data(), h_res_cols.size() * sizeof(SpillResidentCol)) &&
        h2d(h_state.aggs, h_aggs.data(), h_aggs.size() * sizeof(WaveAggSpec)) &&
        h2d(h_state.preds, h_preds.data(), h_preds.size() * sizeof(SpillPredSpec)) &&
        h2d(h_state.in_set_pool, h_in_set.data(), h_in_set.size() * sizeof(int64_t)) &&
        h2d(h_state.e3_progs, h_e3_progs.data(), h_e3_progs.size() * sizeof(TenzzaExprProgramDesc)) &&
        h2d(h_state.e3_metas, h_e3_metas.data(), h_e3_metas.size() * sizeof(tenzza::expr::ExprProgramMeta)) &&
        h2d(h_state.part_packed, init_pp.data(), P * sizeof(uint64_t)) &&
        (hipMemsetAsync(h_state.part_spilled_slabs, 0, P * 4u, s_comp) == hipSuccess) &&
        h2d(h_state.slot_state, init_sstate.data(), num_slab_slots * 4u) &&
        (hipMemsetAsync(h_state.slot_part_id, 0, num_slab_slots * 4u, s_comp) == hipSuccess) &&
        (hipMemsetAsync(h_state.slot_final_rows, 0, num_slab_slots * 4u, s_comp) == hipSuccess) &&
        (hipMemsetAsync(h_state.slot_writers_done, 0, num_slab_slots * 4u, s_comp) == hipSuccess) &&
        h2d(h_state.rslot_rg_id, init_rslot.data(), init_rslot.size() * 4u) &&
        h2d(h_state.rg_num_tiles, h_rg_num_tiles.data(), h_rg_num_tiles.size() * 4u) &&
        (hipMemsetAsync(h_state.rg_next_tile, 0, std::max<uint32_t>(1u, num_rgs) * 4u, s_comp) == hipSuccess) &&
        (hipMemsetAsync(h_state.rg_tiles_done, 0, std::max<uint32_t>(1u, num_rgs) * 4u, s_comp) == hipSuccess) &&
        h2d(h_state.free_rg_q.items, init_frg.data(), rr_cap * 4u) &&
        h2d(h_state.free_slab_q.items, init_fsl.data(), fs_cap * 4u) &&
        h2d(h_state.free_unspill_q.items, init_fus.data(), us_cap * 4u) &&
        h2d(h_state.ready_unspill_q.items, init_rus.data(), us_cap * 4u) &&
        (hipMemsetAsync(h_state.slab_pool, 0, static_cast<size_t>(slab_pool_bytes), s_comp) == hipSuccess) &&
        h2d(d_state, &h_state, sizeof(SpillAggKernelState));
    if (!upload_ok) { (void)hipGetLastError(); comp_sync.SyncNow(); return fail(TENZZA_PRIM_ERR_KERNEL_LAUNCH); }
    SyncStreamOnDevice(device_id, s_comp);

    // 5. Start ONE unified HostIoProxy session covering Phase A & Phase B.
    if (!is_resident) { ext_meta.filter_col_slot_caps = std::move(col_max_bytes); SetProxyExtendedMeta(&proxy, std::move(ext_meta)); }
    ProxySessionMeta pmeta{};
    pmeta.cancel_token_handle = eff_cancel; pmeta.num_rgs = num_rgs;
    pmeta.min_staging_slot_bytes = std::max<uint64_t>(max_single_io_bytes, slab_bytes);
    pmeta.spill_slab_bytes = slab_bytes;
    const int32_t start_rc = proxy.BeginQuerySession(pmeta);
    if (start_rc != TENZZA_PRIM_OK) { if (!is_resident) ClearProxyExtendedMeta(&proxy); comp_sync.Disarm(); return fail(start_rc); }

    const volatile uint32_t *d_cancel_flag = nullptr;
    if (eff_cancel != 0ULL) (void)tenzza_cancel_token_device_flag(eff_cancel, &d_cancel_flag);
    const uint64_t wave_max_cycles = ComputeWaveMaxCycles(device_id, cfg.wave_budget_ms);
    uint64_t ring_wait_ns = 0ULL;
    MappedProgressTail snap{};
    int32_t run_status = TENZZA_PRIM_OK;

    auto run_and_check_wave = [&]() -> bool {
        if (hipGetLastError() != hipSuccess || hipEventRecord(wave_ev, s_comp) != hipSuccess) {
            (void)hipGetLastError(); proxy.SignalAbort(TENZZA_PRIM_ERR_KERNEL_LAUNCH);
            run_status = TENZZA_PRIM_ERR_KERNEL_LAUNCH; return false;
        }
        const int32_t wrc = WaitEventCooperative(wave_ev, eff_cancel);
        if (wrc != TENZZA_PRIM_OK) {
            proxy.SignalAbort(wrc); SyncStreamOnDevice(device_id, s_comp);
            run_status = wrc; return false;
        }
        // Zero-copy host-mapped progress read (0 D2H hipMemcpyAsync!).
        (void)__atomic_load_n(&progress_buf.HostPtr()->wave_seq, __ATOMIC_ACQUIRE);
        snap = *progress_buf.HostPtr();
        if ((snap.error_flags & kProgressErrGroupOverflow) != 0u) {
            proxy.SignalAbort(TENZZA_PRIM_ERR_OVERFLOW); run_status = TENZZA_PRIM_ERR_OVERFLOW; return false;
        }
        if ((snap.error_flags & kProgressErrExprOverflow) != 0u) {
            proxy.SignalAbort(TENZZA_PRIM_ERR_OVERFLOW); run_status = TENZZA_PRIM_ERR_OVERFLOW; return false;
        }
        if (__atomic_load_n(&proxy.HostHeader()->host_abort_flag, __ATOMIC_ACQUIRE) != 0u ||
            (snap.error_flags & kProgressErrDeviceAbort) != 0u) {
            const int32_t herr = __atomic_load_n(&proxy.HostHeader()->last_host_errno, __ATOMIC_ACQUIRE);
            run_status = (herr == TENZZA_PRIM_ERR_CANCELLED || (eff_cancel != 0ULL && IsCancelTokenTriggered(eff_cancel)))
                             ? TENZZA_PRIM_ERR_CANCELLED : TENZZA_PRIM_ERR_IO;
            return false;
        }
        return true;
    };

    auto wait_ring_brief = [&](uint32_t target_cq) {
        const auto wt0 = std::chrono::steady_clock::now();
        while (__atomic_load_n(&proxy.HostHeader()->cq_tail, __ATOMIC_ACQUIRE) == target_cq &&
               __atomic_load_n(&proxy.HostHeader()->host_abort_flag, __ATOMIC_ACQUIRE) == 0u) {
            if (eff_cancel != 0ULL && IsCancelTokenTriggered(eff_cancel)) { proxy.SignalAbort(TENZZA_PRIM_ERR_CANCELLED); break; }
            if (std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - wt0).count() >= 150) break;
            std::this_thread::yield();
        }
        ring_wait_ns += static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - wt0).count());
    };

    // Phase A: Persistent Multi-Block Wave Loop (ZERO per-tile host sync!).
    const dim3 phase_a_grid(1u + phase_a_workers);
    while (run_status == TENZZA_PRIM_OK) {
        if (eff_cancel != 0ULL && IsCancelTokenTriggered(eff_cancel)) {
            proxy.SignalAbort(TENZZA_PRIM_ERR_CANCELLED); run_status = TENZZA_PRIM_ERR_CANCELLED; break;
        }
        SpillPhaseAWaveKernel<<<phase_a_grid, dim3(kSpillBlockThreads), 0u, s_comp>>>(
            d_state, proxy.DeviceHeader(), proxy.DeviceSq(), proxy.DeviceCq(),
            d_cancel_flag, wave_max_cycles, progress_buf.DevicePtr());
        if (!run_and_check_wave()) break;
        if (snap.wave_done_flag != 0u) break;
        if (snap.sq_inflight > 0u) wait_ring_brief(snap.cq_head);
    }

    std::vector<uint32_t> h_part_slabs(P, 0u);
    uint32_t partitions_spilled = 0u;
    if (run_status == TENZZA_PRIM_OK) {
        if (hipMemcpyAsync(h_part_slabs.data(), h_state.part_spilled_slabs, P * 4u, hipMemcpyDeviceToHost, s_comp) != hipSuccess) {
            (void)hipGetLastError(); run_status = TENZZA_PRIM_ERR_KERNEL_LAUNCH;
        } else {
            SyncStreamOnDevice(device_id, s_comp);
            for (uint32_t p = 0u; p < P; ++p) if (h_part_slabs[p] > 0u) ++partitions_spilled;
        }
    }

    // Phase B: Per-Partition Persistent Multi-Block Unspill Merge + GPU-Side Compaction / HAVING / TopN.
    const bool use_global_topn = opts.apply_topn_sort;
    const bool use_streaming_slice = (!use_global_topn) && (opts.limit_k > 0ULL || opts.offset_m > 0ULL);
    const uint32_t phase_b_workers = std::max<uint32_t>(
        1u, std::min<uint32_t>(num_unspill_slots, ResolveWaveGridBlocks(device_id, kSpillMaxPhaseBBlocks) - 1u));
    const dim3 phase_b_grid(1u + phase_b_workers);

    std::vector<int64_t> topn_gkeys[kMaxGroupKeys];
    std::vector<uint8_t> topn_gval[kMaxGroupKeys];
    std::vector<uint64_t> topn_alo[kMaxAggs];
    std::vector<int64_t> topn_ahi[kMaxAggs];
    std::vector<uint8_t> topn_aval[kMaxAggs];
    uint64_t total_out_groups = 0ULL;
    uint64_t skipped_offset_groups = 0ULL;

    const bool ord_col_signed = (h_aggs[order_agg_idx].flags & kSpillAggFlagInputSigned) != 0u;
    const bool ord_col_u64 = (h_aggs[order_agg_idx].flags & kWaveAggFlagInputU64) != 0u;
    auto sat_add_u64 = [](uint64_t a, uint64_t b) -> uint64_t {
        return (b > std::numeric_limits<uint64_t>::max() - a)
                   ? std::numeric_limits<uint64_t>::max()
                   : (a + b);
    };
    const uint64_t topn_keep_k =
        (opts.limit_k > 0ULL)
            ? sat_add_u64(opts.limit_k, opts.offset_m)
            : sat_add_u64(sat_add_u64(static_cast<uint64_t>(desc->max_groups), opts.offset_m), 1ULL);

    for (uint32_t p = 0u; run_status == TENZZA_PRIM_OK && p < P; ++p) {
        const uint32_t nslabs = h_part_slabs[p];
        if (nslabs == 0u) continue;
        if (use_streaming_slice && opts.limit_k > 0ULL && total_out_groups >= opts.limit_k) break;

        // Size active HT tightly to this partition's upper bound (keeps small partitions blazing fast).
        const uint64_t part_max_rows = static_cast<uint64_t>(nslabs) * slab_cap_rows;
        const uint32_t active_ht_cap = (K == 0u) ? 1u
            : std::max<uint32_t>(16u, std::min<uint32_t>(part_ht_cap_alloc, NextPow2U32(static_cast<uint32_t>(
                  std::min<uint64_t>(std::min<uint64_t>(desc->max_groups, part_max_rows) * 2ULL,
                                     part_ht_cap_alloc)))));
        const uint32_t merge_max_groups = (opts.having_expr != nullptr || use_global_topn || use_streaming_slice)
                                              ? active_ht_cap
                                              : static_cast<uint32_t>(desc->max_groups - total_out_groups);

        const uint32_t reset_blks = std::min<uint32_t>(256u, std::max<uint32_t>(1u, (active_ht_cap + 255u) / 256u));
        SpillResetPartitionHtKernel<<<dim3(reset_blks), dim3(kSpillBlockThreads), 0u, s_comp>>>(
            d_state, p, nslabs, active_ht_cap, merge_max_groups);

        while (run_status == TENZZA_PRIM_OK) {
            if (eff_cancel != 0ULL && IsCancelTokenTriggered(eff_cancel)) {
                proxy.SignalAbort(TENZZA_PRIM_ERR_CANCELLED); run_status = TENZZA_PRIM_ERR_CANCELLED; break;
            }
            SpillPhaseBMergeWaveKernel<<<phase_b_grid, dim3(kSpillBlockThreads), 0u, s_comp>>>(
                d_state, proxy.DeviceHeader(), proxy.DeviceSq(), proxy.DeviceCq(),
                d_cancel_flag, wave_max_cycles, progress_buf.DevicePtr());
            if (!run_and_check_wave()) break;
            if (snap.wave_done_flag != 0u) break;
            if (snap.sq_inflight > 0u) wait_ring_brief(snap.cq_head);
        }
        if (run_status != TENZZA_PRIM_OK) break;

        // GPU-side HT compaction (+ optional GPU HAVING & per-partition GPU TopN) — ZERO full HT D2H!
        GpuHtFinalizeParams fp{};
        fp.device_id = device_id; fp.stream = s_comp;
        fp.d_ht_slots = h_state.ht_slots; fp.d_agg_lo = h_state.agg_lo;
        fp.d_agg_hi = h_state.agg_hi; fp.d_agg_nn = h_state.agg_non_null;
        fp.ht_cap = active_ht_cap; fp.num_group_keys = K; fp.num_aggs = A;
        fp.h_aggs = h_aggs.data(); fp.having_expr = opts.having_expr;
        for (uint32_t k = 0u; k < K; ++k) fp.key_types[k] = key_types[k];

        if (use_global_topn) {
            const uint32_t part_cap = static_cast<uint32_t>(
                std::min<uint64_t>(active_ht_cap, topn_keep_k));
            std::vector<int64_t> pgk[kMaxGroupKeys];
            std::vector<uint8_t> pgv[kMaxGroupKeys];
            std::vector<uint64_t> palo[kMaxAggs];
            std::vector<int64_t> pahi[kMaxAggs];
            std::vector<uint8_t> paval[kMaxAggs];
            int64_t *gk_ptrs[kMaxGroupKeys]{};
            uint8_t *gv_ptrs[kMaxGroupKeys]{};
            uint64_t *alo_ptrs[kMaxAggs]{};
            int64_t *ahi_ptrs[kMaxAggs]{};
            uint8_t *av_ptrs[kMaxAggs]{};
            for (uint32_t k = 0u; k < K; ++k) {
                pgk[k].resize(part_cap); pgv[k].resize(part_cap);
                gk_ptrs[k] = pgk[k].data(); gv_ptrs[k] = pgv[k].data();
            }
            for (uint32_t a = 0u; a < A; ++a) {
                const uint32_t ds = h_aggs[a].dst_slot;
                palo[ds].resize(part_cap); pahi[ds].resize(part_cap); paval[ds].resize(part_cap);
                alo_ptrs[ds] = palo[ds].data(); ahi_ptrs[ds] = pahi[ds].data(); av_ptrs[ds] = paval[ds].data();
            }
            fp.max_groups = active_ht_cap; fp.dst_is_device = false;
            fp.apply_topn_sort = true; fp.limit_k = part_cap; fp.offset_m = 0ULL;
            fp.order_agg_idx = order_agg_idx; fp.order_desc = opts.order_desc;
            fp.ord_col_signed = ord_col_signed; fp.ord_col_u64 = ord_col_u64;
            fp.out_group_keys = gk_ptrs; fp.out_group_key_valid = gv_ptrs;
            fp.out_agg_lo = alo_ptrs; fp.out_agg_hi = ahi_ptrs; fp.out_agg_valid = av_ptrs;

            uint64_t part_n = 0ULL;
            const int32_t frc = FinalizeGroupHtOnGpu(fp, part_n);
            if (frc != TENZZA_PRIM_OK) { run_status = frc; break; }
            for (uint32_t k = 0u; k < K; ++k) {
                topn_gkeys[k].insert(topn_gkeys[k].end(), pgk[k].begin(), pgk[k].begin() + static_cast<ptrdiff_t>(part_n));
                topn_gval[k].insert(topn_gval[k].end(), pgv[k].begin(), pgv[k].begin() + static_cast<ptrdiff_t>(part_n));
            }
            for (uint32_t a = 0u; a < A; ++a) {
                const uint32_t ds = h_aggs[a].dst_slot;
                topn_alo[ds].insert(topn_alo[ds].end(), palo[ds].begin(), palo[ds].begin() + static_cast<ptrdiff_t>(part_n));
                topn_ahi[ds].insert(topn_ahi[ds].end(), pahi[ds].begin(), pahi[ds].begin() + static_cast<ptrdiff_t>(part_n));
                topn_aval[ds].insert(topn_aval[ds].end(), paval[ds].begin(), paval[ds].begin() + static_cast<ptrdiff_t>(part_n));
            }
        } else {
            const uint64_t rem_out_cap = desc->max_groups - total_out_groups;
            uint64_t part_off = 0ULL, part_lim = 0ULL;
            if (use_streaming_slice) {
                part_off = (opts.offset_m > skipped_offset_groups) ? (opts.offset_m - skipped_offset_groups) : 0ULL;
                if (opts.limit_k > 0ULL) part_lim = std::min<uint64_t>(rem_out_cap, opts.limit_k - total_out_groups);
            }
            if (part_off > 0ULL || (opts.having_expr != nullptr && active_ht_cap > rem_out_cap)) {
                // Stage into bounded host vectors whenever skipping cross-partition OFFSET
                // or evaluating HAVING whose active HT exceeds remaining caller output capacity.
                std::vector<int64_t> pgk[kMaxGroupKeys];
                std::vector<uint8_t> pgv[kMaxGroupKeys];
                std::vector<uint64_t> palo[kMaxAggs];
                std::vector<int64_t> pahi[kMaxAggs];
                std::vector<uint8_t> paval[kMaxAggs];
                int64_t *gk_ptrs[kMaxGroupKeys]{}; uint8_t *gv_ptrs[kMaxGroupKeys]{};
                uint64_t *alo_ptrs[kMaxAggs]{}; int64_t *ahi_ptrs[kMaxAggs]{}; uint8_t *av_ptrs[kMaxAggs]{};
                for (uint32_t k = 0u; k < K; ++k) { pgk[k].resize(active_ht_cap); pgv[k].resize(active_ht_cap); gk_ptrs[k] = pgk[k].data(); gv_ptrs[k] = pgv[k].data(); }
                for (uint32_t a = 0u; a < A; ++a) {
                    const uint32_t ds = h_aggs[a].dst_slot;
                    palo[ds].resize(active_ht_cap); pahi[ds].resize(active_ht_cap); paval[ds].resize(active_ht_cap);
                    alo_ptrs[ds] = palo[ds].data(); ahi_ptrs[ds] = pahi[ds].data(); av_ptrs[ds] = paval[ds].data();
                }
                fp.max_groups = active_ht_cap; fp.dst_is_device = false;
                fp.out_group_keys = gk_ptrs; fp.out_group_key_valid = gv_ptrs;
                fp.out_agg_lo = alo_ptrs; fp.out_agg_hi = ahi_ptrs; fp.out_agg_valid = av_ptrs;
                uint64_t part_all = 0ULL;
                const int32_t frc = FinalizeGroupHtOnGpu(fp, part_all);
                if (frc != TENZZA_PRIM_OK) { run_status = frc; break; }
                if (part_all <= part_off) { skipped_offset_groups += part_all; continue; }
                const uint64_t start_i = part_off;
                if (part_off > 0ULL) skipped_offset_groups = opts.offset_m;
                uint64_t take = part_all - start_i;
                if (opts.limit_k > 0ULL) take = std::min(take, opts.limit_k - total_out_groups);
                if (take > rem_out_cap) { run_status = TENZZA_PRIM_ERR_OVERFLOW; break; }
                for (uint32_t k = 0u; k < K && run_status == TENZZA_PRIM_OK; ++k) {
                    run_status = CopyWaveOutputBuffer(desc->out_group_keys[k] + total_out_groups, pgk[k].data() + start_i,
                                                      static_cast<size_t>(take) * 8u, desc->dst_is_device != 0u, device_id, s_comp);
                    if (run_status == TENZZA_PRIM_OK && desc->out_group_key_valid && desc->out_group_key_valid[k]) {
                        run_status = CopyWaveOutputBuffer(desc->out_group_key_valid[k] + total_out_groups, pgv[k].data() + start_i,
                                                          static_cast<size_t>(take), desc->dst_is_device != 0u, device_id, s_comp);
                    }
                }
                for (uint32_t a = 0u; a < A && run_status == TENZZA_PRIM_OK; ++a) {
                    const uint32_t ds = h_aggs[a].dst_slot;
                    run_status = CopyWaveOutputBuffer(desc->out_agg_lo[ds] + total_out_groups, palo[ds].data() + start_i,
                                                      static_cast<size_t>(take) * 8u, desc->dst_is_device != 0u, device_id, s_comp);
                    if (run_status == TENZZA_PRIM_OK && desc->out_agg_hi && desc->out_agg_hi[ds]) {
                        run_status = CopyWaveOutputBuffer(desc->out_agg_hi[ds] + total_out_groups, pahi[ds].data() + start_i,
                                                          static_cast<size_t>(take) * 8u, desc->dst_is_device != 0u, device_id, s_comp);
                    }
                    if (run_status == TENZZA_PRIM_OK && desc->out_agg_valid && desc->out_agg_valid[ds]) {
                        run_status = CopyWaveOutputBuffer(desc->out_agg_valid[ds] + total_out_groups, paval[ds].data() + start_i,
                                                          static_cast<size_t>(take), desc->dst_is_device != 0u, device_id, s_comp);
                    }
                }
                total_out_groups += take;
                continue;
            }

            // Direct zero-intermediate-copy GPU compaction right into caller's output slice!
            int64_t *gk_ptrs[kMaxGroupKeys]{}; uint8_t *gv_ptrs[kMaxGroupKeys]{};
            uint64_t *alo_ptrs[kMaxAggs]{}; int64_t *ahi_ptrs[kMaxAggs]{}; uint8_t *av_ptrs[kMaxAggs]{};
            for (uint32_t k = 0u; k < K; ++k) {
                gk_ptrs[k] = desc->out_group_keys[k] + total_out_groups;
                gv_ptrs[k] = (desc->out_group_key_valid && desc->out_group_key_valid[k])
                                 ? (desc->out_group_key_valid[k] + total_out_groups) : nullptr;
            }
            for (uint32_t a = 0u; a < A; ++a) {
                const uint32_t ds = h_aggs[a].dst_slot;
                alo_ptrs[ds] = desc->out_agg_lo[ds] + total_out_groups;
                ahi_ptrs[ds] = (desc->out_agg_hi && desc->out_agg_hi[ds]) ? (desc->out_agg_hi[ds] + total_out_groups) : nullptr;
                av_ptrs[ds] = (desc->out_agg_valid && desc->out_agg_valid[ds]) ? (desc->out_agg_valid[ds] + total_out_groups) : nullptr;
            }
            fp.max_groups = (part_lim > 0ULL) ? active_ht_cap : static_cast<uint32_t>(rem_out_cap);
            fp.dst_is_device = (desc->dst_is_device != 0u);
            fp.limit_k = part_lim;
            fp.out_group_keys = gk_ptrs; fp.out_group_key_valid = gv_ptrs;
            fp.out_agg_lo = alo_ptrs; fp.out_agg_hi = ahi_ptrs; fp.out_agg_valid = av_ptrs;

            uint64_t part_n = 0ULL;
            const int32_t frc = FinalizeGroupHtOnGpu(fp, part_n);
            if (frc != TENZZA_PRIM_OK) { run_status = frc; break; }
            if (part_n > rem_out_cap) { run_status = TENZZA_PRIM_ERR_OVERFLOW; break; }
            total_out_groups += part_n;
        }
    }

    // 6. Quiesce stream & Host Proxy cleanly and release VRAM arena -> query_live_bytes == 0.
    SyncStreamOnDevice(device_id, s_comp);
    comp_sync.MarkSynced();
    const ProxySessionSummary psum = proxy.EndQuerySession();
    if (run_status == TENZZA_PRIM_OK && psum.aborted) {
        run_status = (psum.last_host_errno == TENZZA_PRIM_ERR_CANCELLED)
                         ? TENZZA_PRIM_ERR_CANCELLED : TENZZA_PRIM_ERR_IO;
    }
    result_out->stats = {snap.waves_executed, snap.subpages_read, 0ULL, psum.coalesced_ios,
                         ring_wait_ns, psum.spill_bytes, psum.unspill_bytes,
                         total_arena_bytes, transport_kind, psum.io_error_count};
    result_out->partitions_spilled = partitions_spilled;

    // Release transient VRAM arena BEFORE final host TopN copy or early error return.
    arena_owner.reset();
    progress_buf.Release();
    if (run_status != TENZZA_PRIM_OK) return fail(run_status);

    // 7. Handle final cross-partition TopN merge (if enabled) or empty ungrouped fallback.
    if (use_global_topn && !(K == 0u && h_part_slabs[0] == 0u)) {
        const uint32_t ord_ds = h_aggs[order_agg_idx].dst_slot;
        const size_t cand_n = topn_alo[ord_ds].size();
        std::vector<TopNGroupRow> rows(cand_n);
        for (size_t i = 0u; i < cand_n; ++i) {
            rows[i].orig_index = static_cast<uint32_t>(i);
            uint32_t km = 0u;
            for (uint32_t k = 0u; k < K; ++k) {
                rows[i].keys[k] = topn_gkeys[k][i];
                if (topn_gval[k][i] != 0u) km |= (1u << k);
            }
            rows[i].key_valid_mask = km;
            rows[i].order_lo = topn_alo[ord_ds][i];
            rows[i].order_hi = topn_ahi[ord_ds][i];
            rows[i].order_valid = topn_aval[ord_ds][i];
        }
        const uint32_t keep32 = static_cast<uint32_t>(std::min<uint64_t>(cand_n, topn_keep_k));
        SortAndTruncateTopN(rows, keep32, opts.order_desc, h_aggs[order_agg_idx].agg_op,
                            ord_col_signed, ord_col_u64, K, key_types);
        if (opts.offset_m < rows.size()) {
            const size_t start_i = static_cast<size_t>(opts.offset_m);
            size_t emit_n = rows.size() - start_i;
            if (opts.limit_k > 0ULL && emit_n > static_cast<size_t>(opts.limit_k)) {
                emit_n = static_cast<size_t>(opts.limit_k);
            }
            if (emit_n > desc->max_groups) return fail(TENZZA_PRIM_ERR_OVERFLOW);
            std::vector<int64_t> sk(emit_n); std::vector<uint8_t> sv(emit_n);
            std::vector<uint64_t> slo(emit_n); std::vector<int64_t> shi(emit_n);
            for (uint32_t k = 0u; k < K; ++k) {
                for (size_t i = 0u; i < emit_n; ++i) {
                    const uint32_t oi = rows[start_i + i].orig_index;
                    sk[i] = topn_gkeys[k][oi]; sv[i] = topn_gval[k][oi];
                }
                int32_t c = CopyWaveOutputBuffer(desc->out_group_keys[k], sk.data(), emit_n * 8u,
                                                 desc->dst_is_device != 0u, device_id, s_comp);
                if (c != TENZZA_PRIM_OK) return fail(c);
                if (desc->out_group_key_valid && desc->out_group_key_valid[k]) {
                    c = CopyWaveOutputBuffer(desc->out_group_key_valid[k], sv.data(), emit_n,
                                             desc->dst_is_device != 0u, device_id, s_comp);
                    if (c != TENZZA_PRIM_OK) return fail(c);
                }
            }
            for (uint32_t a = 0u; a < A; ++a) {
                const uint32_t ds = h_aggs[a].dst_slot;
                for (size_t i = 0u; i < emit_n; ++i) {
                    const uint32_t oi = rows[start_i + i].orig_index;
                    slo[i] = topn_alo[ds][oi]; shi[i] = topn_ahi[ds][oi]; sv[i] = topn_aval[ds][oi];
                }
                int32_t c = CopyWaveOutputBuffer(desc->out_agg_lo[ds], slo.data(), emit_n * 8u,
                                                 desc->dst_is_device != 0u, device_id, s_comp);
                if (c != TENZZA_PRIM_OK) return fail(c);
                if (desc->out_agg_hi && desc->out_agg_hi[ds]) {
                    c = CopyWaveOutputBuffer(desc->out_agg_hi[ds], shi.data(), emit_n * 8u,
                                             desc->dst_is_device != 0u, device_id, s_comp);
                    if (c != TENZZA_PRIM_OK) return fail(c);
                }
                if (desc->out_agg_valid && desc->out_agg_valid[ds]) {
                    c = CopyWaveOutputBuffer(desc->out_agg_valid[ds], sv.data(), emit_n,
                                             desc->dst_is_device != 0u, device_id, s_comp);
                    if (c != TENZZA_PRIM_OK) return fail(c);
                }
            }
            total_out_groups = static_cast<uint64_t>(emit_n);
        }
    } else if (K == 0u && total_out_groups == 0ULL && h_part_slabs[0] == 0u) {
        uint64_t empty_cnt = 0ULL;
        const int32_t erc = FinalizeEmptyUngroupedOnGpu(
            device_id, s_comp, A, desc->aggs, desc->dst_is_device != 0u,
            opts.limit_k, opts.offset_m, opts.having_expr, desc->out_agg_lo, desc->out_agg_hi,
            desc->out_agg_valid, empty_cnt);
        if (erc != TENZZA_PRIM_OK) return fail(erc);
        total_out_groups = empty_cnt;
    }

    result_out->out_group_count = total_out_groups;
    return fail(TENZZA_PRIM_OK);
}

int32_t RunSpillAggWaveSession(int32_t device_id, const TenzzaGpuSchedulerConfig &cfg,
                               HostIoProxy &proxy, hipStream_t s_comp, hipEvent_t wave_ev,
                               const TenzzaGpuSchedSpillAggDesc *desc,
                               TenzzaGpuSchedSpillAggResult *result_out) {
    return RunSpillAggWaveSessionEx(device_id, cfg, proxy, s_comp, wave_ev, desc, nullptr, result_out);
}

} // namespace tenzza::pipeline::gpu_sched
