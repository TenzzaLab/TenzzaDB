// SPDX-License-Identifier: Apache-2.0
// Dedicated Wave-Sliced Out-of-Core Radix-Partitioned Spill/Unspill Grouped Aggregation
// TU for `tenzza_gpu_scheduler_exec_spill_agg`.
//   Phase A: Streams `.tzdb` cold chunks (OP_READ_RG via HostIoProxy) OR resident VRAM
//            columns in skew-proof bounded tiles, radix-partitions tuples into P VRAM slabs
//            inside a strictly bounded arena, and emits OP_SPILL_SLAB onto the SQ/CQ ring
//            whenever slabs fill -> Tier-1 pinned host RAM -> Tier-2 O_DIRECT NVMe temp.
//   Phase B: Reuses the exact same bounded VRAM arena for double-buffered OP_UNSPILL_SLAB
//            streaming + per-partition lockstep-safe DuckDB 1.3.0 exact merge.
// Portable across NVIDIA CUDA and AMD ROCm HIP (wave32/wave64 safe, zero stream-0 sync).

#include "common/semantics/duckdb_semantics.hpp"
#include "pipeline/gpu_scheduler/host_io_proxy.hpp"
#include "pipeline/gpu_scheduler/ring_protocol.hpp"
#include "pipeline/gpu_scheduler/subpage_decode.hpp"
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
constexpr uint32_t kSpillGridBlocks = 32u;
constexpr uint32_t kMinRadixPartitions = 4u;
constexpr uint32_t kMaxRadixPartitions = 256u;
constexpr uint32_t kDefaultRadixPartitions = 32u;
constexpr uint64_t kMinSpillSlabBytes = 8192ULL;
constexpr uint64_t kMaxSpillSlabBytes = 524288ULL;
constexpr uint32_t kSpillSlabHeaderBytes = 16u;
constexpr uint32_t kSpillAggFlagInputU64 = 1u << 0u;
constexpr uint32_t kSpillAggFlagInputSigned = 1u << 1u;
constexpr uint32_t kSpillAggFlagInputFloat = 1u << 2u;

struct SpillSlabHeader { uint32_t row_count, part_id, slab_seq, rec_stride; };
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

struct SpillAggSpec { uint32_t agg_op, val_slot_idx, dst_slot, flags; };
struct SpillGroupSlot { uint32_t state, key_valid_mask; int64_t keys[kMaxGroupKeys]; };

struct SpillPollStatus {
    uint32_t cq_head, sq_inflight_rg, sq_inflight_spill, sq_inflight_unspill;
    uint32_t cur_rg_id, cur_rg_slot, cur_unspill_slot, flush_pending;
    uint32_t slabs_merged, group_overflow, device_abort_seen, rgs_issued;
    unsigned long long stat_waves_executed, stat_subpages_read;
};

struct SpillAggKernelState {
    uint32_t is_resident, num_rgs, num_input_cols, num_group_keys, num_val_cols, num_aggs;
    uint32_t num_partitions, part_mask, rec_stride, slab_bytes, slab_cap_rows;
    uint32_t max_inflight_rg, max_inflight_spill, part_ht_cap, part_ht_mask, num_unspill_slots;
    uint64_t rg_slot_stride;
    uint32_t group_key_col_slots[kMaxGroupKeys], val_col_slots[kMaxAggs];

    SpillChunkColMeta *chunk_metas;
    SpillResidentCol *res_cols;
    SpillAggSpec *aggs;
    DeviceRgSlot *rg_slots;

    uint8_t *rg_pool, *slab_pool;
    uint32_t *part_active_slot, *part_row_count, *part_spilled_slabs, *tile_counts;
    DeviceRingQueue free_rg_q, ready_rg_q, free_slab_q;

    uint8_t *unspill_pool;
    SpillGroupSlot *ht_slots;
    uint64_t *agg_lo;
    int64_t  *agg_hi;
    uint32_t *agg_non_null;
    DeviceRingQueue free_unspill_q, ready_unspill_q;

    uint32_t active_part_id, active_part_total_slabs, active_part_next_seq, num_groups_inserted;
    uint32_t dev_sq_tail, cq_head, next_rg_to_issue, sq_inflight_rg, sq_inflight_spill, sq_inflight_unspill;
    uint32_t cur_rg_id, cur_rg_slot, cur_unspill_slot, flush_pending, slabs_merged;
    uint32_t group_overflow, device_abort_seen;
    unsigned long long stat_waves_executed, stat_subpages_read;
};

__device__ __forceinline__ uint64_t MakeSpillSlabKey(uint32_t part_id, uint32_t slab_seq) {
    return (static_cast<uint64_t>(part_id + 1u) << 32u) | static_cast<uint64_t>(slab_seq);
}

__device__ __forceinline__ bool SpillAbortTripped(const MappedRingHeader *hdr,
                                                  const volatile uint32_t *d_cancel_flag,
                                                  const SpillAggKernelState *st) {
    return tenzza::runtime::DeviceCancelFlagTripped(d_cancel_flag) ||
           tenzza_sys_atomic_load_u32(&hdr->host_abort_flag) != 0u ||
           tenzza_dev_atomic_load_u32(&st->device_abort_seen) != 0u ||
           tenzza_dev_atomic_load_u32(&st->group_overflow) != 0u;
}

__device__ __forceinline__ bool SpillQueueTryPop(DeviceRingQueue *q, uint32_t &out,
                                                 const MappedRingHeader *hdr,
                                                 const volatile uint32_t *d_cancel_flag,
                                                 const SpillAggKernelState *st) {
    while (true) {
        const uint32_t h = tenzza_dev_atomic_load_u32(&q->head);
        const uint32_t t = tenzza_dev_atomic_load_u32(&q->tail);
        if (h == t) return false;
        if (atomicCAS(&q->head, h, h + 1u) == h) {
            uint32_t v = kQueueEmptySentinel;
            while ((v = tenzza_dev_atomic_load_u32(&q->items[h & q->cap_mask])) == kQueueEmptySentinel) {
                if (SpillAbortTripped(hdr, d_cancel_flag, st)) return false;
            }
            tenzza_dev_atomic_store_u32(&q->items[h & q->cap_mask], kQueueEmptySentinel);
            out = v;
            return true;
        }
    }
}

__device__ __forceinline__ bool SpillQueuePush(DeviceRingQueue *q, uint32_t val,
                                               const MappedRingHeader *hdr,
                                               const volatile uint32_t *d_cancel_flag,
                                               const SpillAggKernelState *st) {
    const uint32_t pos = atomicAdd(&q->tail, 1u) & q->cap_mask;
    while (tenzza_dev_atomic_load_u32(&q->items[pos]) != kQueueEmptySentinel) {
        if (SpillAbortTripped(hdr, d_cancel_flag, st)) return false;
    }
    tenzza_dev_atomic_store_u32(&q->items[pos], val);
    return true;
}

__device__ __forceinline__ bool SpillEmitSqEntry(SpillAggKernelState *st, MappedRingHeader *hdr,
                                                 GpuIoSqEntry *sq, uint32_t opcode, uint32_t item_id,
                                                 uint32_t slot_idx, int32_t fd, uint32_t col_idx,
                                                 uint64_t file_off, uint64_t byte_len, uint64_t dst_ptr,
                                                 uint32_t flags, const volatile uint32_t *d_cancel_flag) {
    const uint32_t pos = atomicAdd(&st->dev_sq_tail, 1u) & hdr->ring_mask;
    while (tenzza_sys_atomic_load_u32(&sq[pos].ready) != 0u) {
        if (SpillAbortTripped(hdr, d_cancel_flag, st)) return false;
    }
    sq[pos].opcode = opcode; sq[pos].item_id = item_id; sq[pos].slot_idx = slot_idx;
    sq[pos].fd = fd; sq[pos].col_idx = col_idx; sq[pos].file_offset = file_off;
    sq[pos].byte_length = byte_len; sq[pos].dst_gpu_ptr = dst_ptr;
    sq[pos].aux_u64 = 0ULL; sq[pos].aux_len = 0u; sq[pos].flags = flags;
    tenzza_sys_threadfence();
    tenzza_sys_atomic_store_u32(&sq[pos].ready, 1u);
    return true;
}

__device__ __forceinline__ uint64_t SpillMix64(uint64_t x) {
    x ^= x >> 30u; x *= 0xBF58476D1CE4E5B9ULL;
    x ^= x >> 27u; x *= 0x94D049BB133111EBULL;
    return x ^ (x >> 31u);
}

__device__ __forceinline__ uint64_t SpillHashKeys(const int64_t keys[kMaxGroupKeys],
                                                  uint32_t valid_mask, uint32_t num_keys) {
    uint64_t h = SpillMix64(static_cast<uint64_t>(valid_mask) ^ 0x9E3779B97F4A7C15ULL);
    for (uint32_t k = 0u; k < num_keys; ++k) {
        h = SpillMix64(h ^ SpillMix64(static_cast<uint64_t>(keys[k]) + (static_cast<uint64_t>(k) + 1ULL) * 0xBF58476D1CE4E5B9ULL));
    }
    return h;
}

__device__ __forceinline__ uint32_t SpillSelectPartition(const SpillAggKernelState *st,
                                                         const int64_t keys[kMaxGroupKeys], uint32_t valid_mask) {
    if (st->num_group_keys == 0u) return 0u;
    return static_cast<uint32_t>(SpillHashKeys(keys, valid_mask, st->num_group_keys) >> 32u) & st->part_mask;
}

__device__ __forceinline__ bool DecodeResidentRow(const SpillResidentCol &rc, uint64_t row,
                                                  int64_t &key_out, uint64_t &val_bits_out) {
    if (rc.d_valid_bits != nullptr && (((rc.d_valid_bits[row >> 6u] >> (row & 63u)) & 1ULL) == 0ULL)) return false;
    switch (rc.dtype) {
        case TENZZA_DTYPE_I8:   key_out = static_cast<int64_t>(static_cast<const int8_t *>(rc.d_data)[row]); val_bits_out = static_cast<uint64_t>(key_out); return true;
        case TENZZA_DTYPE_I16:  key_out = static_cast<int64_t>(static_cast<const int16_t *>(rc.d_data)[row]); val_bits_out = static_cast<uint64_t>(key_out); return true;
        case TENZZA_DTYPE_I32:  key_out = static_cast<int64_t>(static_cast<const int32_t *>(rc.d_data)[row]); val_bits_out = static_cast<uint64_t>(key_out); return true;
        case TENZZA_DTYPE_I64:  key_out = static_cast<const int64_t *>(rc.d_data)[row]; val_bits_out = static_cast<uint64_t>(key_out); return true;
        case TENZZA_DTYPE_U8:   key_out = static_cast<int64_t>(static_cast<const uint8_t *>(rc.d_data)[row]); val_bits_out = static_cast<uint64_t>(key_out); return true;
        case TENZZA_DTYPE_BOOL: key_out = (static_cast<const uint8_t *>(rc.d_data)[row] != 0u) ? 1LL : 0LL; val_bits_out = static_cast<uint64_t>(key_out); return true;
        case TENZZA_DTYPE_U16:  key_out = static_cast<int64_t>(static_cast<const uint16_t *>(rc.d_data)[row]); val_bits_out = static_cast<uint64_t>(key_out); return true;
        case TENZZA_DTYPE_U32:  key_out = static_cast<int64_t>(static_cast<const uint32_t *>(rc.d_data)[row]); val_bits_out = static_cast<uint64_t>(key_out); return true;
        case TENZZA_DTYPE_U64:  val_bits_out = static_cast<const uint64_t *>(rc.d_data)[row]; key_out = static_cast<int64_t>(val_bits_out); return true;
        case TENZZA_DTYPE_F32: {
            const float f = static_cast<const float *>(rc.d_data)[row];
            key_out = static_cast<int64_t>(static_cast<uint64_t>(tenzza::common::semantics::FloatToBits(tenzza::common::semantics::CanonicalizeF32(f))));
            val_bits_out = tenzza::common::semantics::DoubleToBits(static_cast<double>(f));
            return true;
        }
        case TENZZA_DTYPE_F64: {
            const double d = static_cast<const double *>(rc.d_data)[row];
            key_out = static_cast<int64_t>(tenzza::common::semantics::DoubleToBits(tenzza::common::semantics::CanonicalizeF64(d)));
            val_bits_out = tenzza::common::semantics::DoubleToBits(d);
            return true;
        }
        case TENZZA_DTYPE_VARCHAR: {
            const uint32_t o0 = rc.d_offs[row], o1 = rc.d_offs[row + 1u];
            const uint64_t h = SpHashTwoPieceBytes64(static_cast<const uint8_t *>(rc.d_data) + o0, o1 - o0, nullptr, 0u);
            key_out = static_cast<int64_t>(h); val_bits_out = h;
            return true;
        }
        default: return false;
    }
}

__device__ __forceinline__ bool DecodeSpillInputCol(const SpillAggKernelState *st, uint32_t col_slot,
                                                    uint32_t rg, uint64_t row_idx,
                                                    const uint8_t *rg_slot_base,
                                                    int64_t &key_out, uint64_t &val_bits_out) {
    if (st->is_resident != 0u) return DecodeResidentRow(st->res_cols[col_slot], row_idx, key_out, val_bits_out);
    const SpillChunkColMeta &cm = st->chunk_metas[col_slot * st->num_rgs + rg];
    const CodecDecodeMeta dm{cm.row_count, cm.inner_codec, cm.validity_mode, cm.elem_bytes,
                             cm.is_signed, cm.is_floating, TZDB_SP_LAYOUT_WHOLE_RG, 0u};
    int64_t iv = 0LL; double fv = 0.0;
    const uint32_t r32 = static_cast<uint32_t>(row_idx);
    if (!DecodeSlotValue(rg_slot_base + cm.slot_byte_off, dm, r32, r32, iv, fv)) return false;
    key_out = iv;
    val_bits_out = (cm.is_floating != 0u && !IsVarcharInnerCodec(cm.inner_codec))
                       ? tenzza::common::semantics::DoubleToBits(fv) : static_cast<uint64_t>(iv);
    return true;
}

__device__ __forceinline__ void DrainSpillCqesDevice(SpillAggKernelState *st, MappedRingHeader *hdr,
                                                     GpuIoCqEntry *cq, const volatile uint32_t *d_cancel_flag,
                                                     int max_drain) {
    for (int d = 0; d < max_drain && !SpillAbortTripped(hdr, d_cancel_flag, st); ++d) {
        const uint32_t cqh = tenzza_dev_atomic_load_u32(&st->cq_head);
        if (cqh == tenzza_sys_atomic_load_u32(&hdr->cq_tail)) break;
        const uint32_t idx = cqh & hdr->ring_mask;
        uint32_t cstatus = CQ_STATUS_PENDING;
        while ((cstatus = tenzza_sys_atomic_load_u32(&cq[idx].status)) == CQ_STATUS_PENDING) {
            if (SpillAbortTripped(hdr, d_cancel_flag, st)) break;
        }
        if (cstatus == CQ_STATUS_PENDING) { tenzza_dev_atomic_store_u32(&st->device_abort_seen, 1u); break; }
        const uint32_t op = cq[idx].opcode, item = cq[idx].item_id, sidx = cq[idx].slot_idx;
        tenzza_sys_atomic_store_u32(&cq[idx].status, CQ_STATUS_PENDING);
        tenzza_dev_atomic_store_u32(&st->cq_head, cqh + 1u);
        if (cstatus != CQ_STATUS_OK) { tenzza_dev_atomic_store_u32(&st->device_abort_seen, 1u); break; }
        if (op == OP_READ_RG) {
            atomicSub(&st->sq_inflight_rg, 1u);
            if (tenzza_dev_atomic_sub_u32(&st->rg_slots[item].cols_pending, 1u) == 1u) {
                st->rg_slots[item].state = RG_STATE_READY;
                (void)SpillQueuePush(&st->ready_rg_q, item, hdr, d_cancel_flag, st);
            }
        } else if (op == OP_SPILL_SLAB) {
            atomicSub(&st->sq_inflight_spill, 1u);
            (void)SpillQueuePush(&st->free_slab_q, sidx, hdr, d_cancel_flag, st);
        } else if (op == OP_UNSPILL_SLAB) {
            atomicSub(&st->sq_inflight_unspill, 1u);
            (void)SpillQueuePush(&st->ready_unspill_q, sidx, hdr, d_cancel_flag, st);
        }
    }
}

__device__ __forceinline__ void SpillWavePollBackoff(uint32_t ns_hint) {
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    __nanosleep(ns_hint);
#else
    const uint64_t t_end = clock64() + static_cast<uint64_t>(ns_hint);
    while (clock64() < t_end) {
    }
#endif
}

__device__ __forceinline__ void PrefetchNextRgsDevice(SpillAggKernelState *st, MappedRingHeader *hdr,
                                                      GpuIoSqEntry *sq, const volatile uint32_t *d_cancel_flag) {
    if (st->is_resident != 0u) return;
    const uint32_t C = st->num_input_cols;
    for (int k = 0; k < 8 && !SpillAbortTripped(hdr, d_cancel_flag, st); ++k) {
        if (st->next_rg_to_issue >= st->num_rgs || st->sq_inflight_rg + C > st->max_inflight_rg) break;
        if ((tenzza_dev_atomic_load_u32(&st->dev_sq_tail) - tenzza_sys_atomic_load_u32(&hdr->sq_head)) +
            C + 16u >= hdr->ring_capacity) break;
        uint32_t rslot = 0u;
        if (!SpillQueueTryPop(&st->free_rg_q, rslot, hdr, d_cancel_flag, st)) break;
        const uint32_t rg = st->next_rg_to_issue++;
        st->rg_slots[rg].filter_slot = rslot; st->rg_slots[rg].cols_pending = C;
        st->rg_slots[rg].state = RG_STATE_IN_FLIGHT; st->sq_inflight_rg += C;
        st->stat_subpages_read += 1ULL;
        const uint64_t sbase = reinterpret_cast<uint64_t>(st->rg_pool + static_cast<uint64_t>(rslot) * st->rg_slot_stride);
        for (uint32_t c = 0u; c < C; ++c) {
            const SpillChunkColMeta &m = st->chunk_metas[c * st->num_rgs + rg];
            if (!SpillEmitSqEntry(st, hdr, sq, OP_READ_RG, rg, rslot, m.fd, c, m.file_offset,
                                  m.compressed_bytes, sbase + m.slot_byte_off, kSqFlagAssembleExtended, d_cancel_flag)) return;
        }
    }
}

__device__ __forceinline__ void CopyPollStatus(const SpillAggKernelState *st, SpillPollStatus *out) {
    *out = {st->cq_head, st->sq_inflight_rg, st->sq_inflight_spill, st->sq_inflight_unspill,
            st->cur_rg_id, st->cur_rg_slot, st->cur_unspill_slot, st->flush_pending,
            st->slabs_merged, st->group_overflow, st->device_abort_seen, st->next_rg_to_issue,
            st->stat_waves_executed, st->stat_subpages_read};
}

// ---------------- Phase A Kernels ----------------

__global__ void SpillAcquireRgKernel(SpillAggKernelState *st, MappedRingHeader *hdr, GpuIoSqEntry *sq,
                                     GpuIoCqEntry *cq, const volatile uint32_t *d_cancel_flag,
                                     uint64_t wave_max_cycles, uint32_t release_prev, SpillPollStatus *poll_out) {
    if (blockIdx.x != 0u || threadIdx.x != 0u) return;
    st->stat_waves_executed += 1ULL;
    const uint64_t t0 = clock64();
    if (release_prev != 0u && st->cur_rg_slot != kQueueEmptySentinel) {
        (void)SpillQueuePush(&st->free_rg_q, st->cur_rg_slot, hdr, d_cancel_flag, st);
        st->cur_rg_id = kQueueEmptySentinel; st->cur_rg_slot = kQueueEmptySentinel;
    }
    while (true) {
        if (SpillAbortTripped(hdr, d_cancel_flag, st)) {
            if (st->group_overflow == 0u) st->device_abort_seen = 1u;
            break;
        }
        DrainSpillCqesDevice(st, hdr, cq, d_cancel_flag, 64);
        PrefetchNextRgsDevice(st, hdr, sq, d_cancel_flag);
        uint32_t rg = 0u;
        if (SpillQueueTryPop(&st->ready_rg_q, rg, hdr, d_cancel_flag, st)) {
            st->cur_rg_id = rg; st->cur_rg_slot = st->rg_slots[rg].filter_slot; break;
        }
        if ((clock64() - t0) >= wave_max_cycles) break;
        SpillWavePollBackoff(1000u);
    }
    CopyPollStatus(st, poll_out);
}

__global__ void SpillCountTileKernel(SpillAggKernelState *st, uint32_t rg, uint64_t row_start, uint32_t tile_len) {
    __shared__ uint32_t s_counts[kMaxRadixPartitions];
    const uint32_t P = st->num_partitions;
    for (uint32_t p = threadIdx.x; p < P; p += blockDim.x) s_counts[p] = 0u;
    __syncthreads();
    const uint8_t *rg_base = (st->is_resident == 0u)
        ? (st->rg_pool + static_cast<uint64_t>(st->cur_rg_slot) * st->rg_slot_stride) : nullptr;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < tile_len; i += gridDim.x * blockDim.x) {
        int64_t gkeys[kMaxGroupKeys] = {0LL, 0LL, 0LL, 0LL};
        uint32_t gvalid = 0u;
        for (uint32_t k = 0u; k < st->num_group_keys; ++k) {
            int64_t kv = 0LL; uint64_t vb = 0ULL;
            if (DecodeSpillInputCol(st, st->group_key_col_slots[k], rg, row_start + i, rg_base, kv, vb)) {
                gkeys[k] = kv; gvalid |= (1u << k);
            }
        }
        atomicAdd(&s_counts[SpillSelectPartition(st, gkeys, gvalid)], 1u);
    }
    __syncthreads();
    for (uint32_t p = threadIdx.x; p < P; p += blockDim.x) if (s_counts[p] > 0u) atomicAdd(&st->tile_counts[p], s_counts[p]);
}

__global__ void SpillFlushSlabsKernel(SpillAggKernelState *st, MappedRingHeader *hdr, GpuIoSqEntry *sq,
                                      GpuIoCqEntry *cq, const volatile uint32_t *d_cancel_flag,
                                      uint64_t wave_max_cycles, uint32_t flush_all_final, SpillPollStatus *poll_out) {
    if (blockIdx.x != 0u || threadIdx.x != 0u) return;
    st->stat_waves_executed += 1ULL;
    const uint64_t t0 = clock64();
    while (true) {
        if (SpillAbortTripped(hdr, d_cancel_flag, st)) {
            if (st->group_overflow == 0u) st->device_abort_seen = 1u;
            st->flush_pending = 1u; break;
        }
        DrainSpillCqesDevice(st, hdr, cq, d_cancel_flag, 64);
        if (flush_all_final == 0u) PrefetchNextRgsDevice(st, hdr, sq, d_cancel_flag);
        bool any_rem = false;
        for (uint32_t p = 0u; p < st->num_partitions; ++p) {
            const uint32_t cur_rows = st->part_row_count[p];
            if (cur_rows == 0u || (flush_all_final == 0u && cur_rows + st->tile_counts[p] <= st->slab_cap_rows)) continue;
            const uint32_t pending_sq = tenzza_dev_atomic_load_u32(&st->dev_sq_tail) - tenzza_sys_atomic_load_u32(&hdr->sq_head);
            if (st->sq_inflight_spill >= st->max_inflight_spill || pending_sq + 8u >= hdr->ring_capacity) { any_rem = true; break; }
            uint32_t next_slot = kQueueEmptySentinel;
            if (flush_all_final == 0u && !SpillQueueTryPop(&st->free_slab_q, next_slot, hdr, d_cancel_flag, st)) { any_rem = true; break; }
            const uint32_t old_slot = st->part_active_slot[p], seq = st->part_spilled_slabs[p];
            uint8_t *old_ptr = st->slab_pool + static_cast<uint64_t>(old_slot) * st->slab_bytes;
            *reinterpret_cast<SpillSlabHeader *>(old_ptr) = {cur_rows, p, seq, st->rec_stride};
            tenzza_sys_threadfence();
            const uint64_t spill_bytes = kSpillSlabHeaderBytes + static_cast<uint64_t>(cur_rows) * st->rec_stride;
            if (!SpillEmitSqEntry(st, hdr, sq, OP_SPILL_SLAB, p, old_slot, -1, seq, MakeSpillSlabKey(p, seq),
                                  spill_bytes, reinterpret_cast<uint64_t>(old_ptr), 0u, d_cancel_flag)) { any_rem = true; break; }
            st->sq_inflight_spill += 1u; st->part_spilled_slabs[p] = seq + 1u;
            st->part_row_count[p] = 0u; st->part_active_slot[p] = next_slot;
        }
        const bool done = (flush_all_final != 0u) ? (!any_rem && st->sq_inflight_spill == 0u && st->sq_inflight_rg == 0u) : !any_rem;
        st->flush_pending = done ? 0u : 1u;
        if (done || (clock64() - t0) >= wave_max_cycles) break;
        SpillWavePollBackoff(1000u);
    }
    CopyPollStatus(st, poll_out);
}

__global__ void SpillScatterTileKernel(SpillAggKernelState *st, uint32_t rg, uint64_t row_start, uint32_t tile_len) {
    if (st->flush_pending != 0u || st->device_abort_seen != 0u) return;
    const uint8_t *rg_base = (st->is_resident == 0u)
        ? (st->rg_pool + static_cast<uint64_t>(st->cur_rg_slot) * st->rg_slot_stride) : nullptr;
    const uint32_t K = st->num_group_keys, U = st->num_val_cols;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < tile_len; i += gridDim.x * blockDim.x) {
        const uint64_t row_idx = row_start + i;
        int64_t gkeys[kMaxGroupKeys] = {0LL, 0LL, 0LL, 0LL};
        uint32_t gvalid = 0u, vvalid = 0u;
        for (uint32_t k = 0u; k < K; ++k) {
            int64_t kv = 0LL; uint64_t vb = 0ULL;
            if (DecodeSpillInputCol(st, st->group_key_col_slots[k], rg, row_idx, rg_base, kv, vb)) { gkeys[k] = kv; gvalid |= (1u << k); }
        }
        uint64_t vals[kMaxAggs];
        for (uint32_t u = 0u; u < U; ++u) {
            int64_t kv = 0LL; uint64_t vb = 0ULL;
            if (DecodeSpillInputCol(st, st->val_col_slots[u], rg, row_idx, rg_base, kv, vb)) { vals[u] = vb; vvalid |= (1u << u); }
            else vals[u] = 0ULL;
        }
        const uint32_t part = SpillSelectPartition(st, gkeys, gvalid);
        const uint32_t pos = atomicAdd(&st->part_row_count[part], 1u);
        uint8_t *rec = st->slab_pool + static_cast<uint64_t>(st->part_active_slot[part]) * st->slab_bytes +
                       kSpillSlabHeaderBytes + static_cast<uint64_t>(pos) * st->rec_stride;
        reinterpret_cast<uint32_t *>(rec)[0] = gvalid;
        reinterpret_cast<uint32_t *>(rec)[1] = vvalid;
        int64_t *kdst = reinterpret_cast<int64_t *>(rec + 8u);
        for (uint32_t k = 0u; k < K; ++k) kdst[k] = gkeys[k];
        uint64_t *vdst = reinterpret_cast<uint64_t *>(rec + 8u + static_cast<size_t>(K) * 8u);
        for (uint32_t u = 0u; u < U; ++u) vdst[u] = vals[u];
    }
}

// ---------------- Phase B Kernels (OP_UNSPILL_SLAB & Exact Partition Merge) ----------------

__device__ __forceinline__ uint32_t SpillMergeFindOrInsert(SpillAggKernelState *st,
                                                           const int64_t keys[kMaxGroupKeys], uint32_t valid_mask) {
    if (st->num_group_keys == 0u) return 0u;
    const uint64_t h = SpillHashKeys(keys, valid_mask, st->num_group_keys);
    uint32_t probe = 0u, found_slot = kQueueEmptySentinel;
    bool done = false;
    while (!done && probe < st->part_ht_cap) {
        const uint32_t slot = (static_cast<uint32_t>(h) + probe) & st->part_ht_mask;
        SpillGroupSlot *gs = &st->ht_slots[slot];
        const uint32_t cur = tenzza_dev_atomic_load_u32(&gs->state);
        if (cur == 2u) {
            bool eq = (gs->key_valid_mask == valid_mask);
            for (uint32_t k = 0u; eq && k < st->num_group_keys; ++k) if (gs->keys[k] != keys[k]) eq = false;
            if (eq) { found_slot = slot; done = true; } else { ++probe; }
        } else if (cur == 0u) {
            if (atomicCAS(&gs->state, 0u, 1u) == 0u) {
                gs->key_valid_mask = valid_mask;
                for (uint32_t k = 0u; k < st->num_group_keys; ++k) gs->keys[k] = keys[k];
                __threadfence();
                tenzza_dev_atomic_store_u32(&gs->state, 2u);
                atomicAdd(&st->num_groups_inserted, 1u);
                found_slot = slot; done = true;
            }
        }
    }
    if (!done) tenzza_dev_atomic_store_u32(&st->group_overflow, 1u);
    return found_slot;
}

__device__ __forceinline__ void SpillAtomicAddF64(uint64_t *addr, double val) {
    auto *uaddr = reinterpret_cast<unsigned long long *>(addr);
    unsigned long long old_val = *uaddr, assumed = 0ULL;
    do {
        assumed = old_val;
        const double next = tenzza::common::semantics::CanonicalizeNaNF64(
            tenzza::common::semantics::BitsToDouble(static_cast<uint64_t>(assumed)) + val);
        old_val = atomicCAS(uaddr, assumed, static_cast<unsigned long long>(tenzza::common::semantics::DoubleToBits(next)));
    } while (assumed != old_val);
}

template <typename T, bool IsMax>
__device__ __forceinline__ void SpillAtomicMinMaxInt(uint64_t *addr, T val) {
    auto *uaddr = reinterpret_cast<unsigned long long *>(addr);
    unsigned long long old_val = *uaddr;
    while (IsMax ? (val > static_cast<T>(old_val)) : (val < static_cast<T>(old_val))) {
        const unsigned long long assumed = old_val;
        old_val = atomicCAS(uaddr, assumed, static_cast<unsigned long long>(val));
        if (old_val == assumed) break;
    }
}

__device__ __forceinline__ void SpillAtomicMinMaxF64(uint64_t *addr, double val, bool is_max) {
    const double canon = tenzza::common::semantics::CanonicalizeNaNF64(val);
    const uint64_t new_bits = tenzza::common::semantics::DoubleToBits(canon);
    const uint64_t new_key = tenzza::common::semantics::DoubleSignPreservingOrderKey(canon);
    auto *uaddr = reinterpret_cast<unsigned long long *>(addr);
    unsigned long long old_val = *uaddr;
    while (true) {
        const uint64_t cur_bits = static_cast<uint64_t>(old_val);
        bool replace = (cur_bits == kUnusedF64Sentinel);
        if (!replace) {
            const uint64_t cur_key = tenzza::common::semantics::DoubleSignPreservingOrderKey(
                tenzza::common::semantics::BitsToDouble(cur_bits));
            replace = is_max ? (new_key > cur_key) : (new_key < cur_key);
        }
        if (!replace) break;
        const unsigned long long assumed = old_val;
        old_val = atomicCAS(uaddr, assumed, static_cast<unsigned long long>(new_bits));
        if (old_val == assumed) break;
    }
}

__global__ void SpillUnspillPumpKernel(SpillAggKernelState *st, MappedRingHeader *hdr, GpuIoSqEntry *sq,
                                       GpuIoCqEntry *cq, const volatile uint32_t *d_cancel_flag,
                                       uint64_t wave_max_cycles, uint32_t init_partition,
                                       uint32_t part_id, uint32_t total_slabs, SpillPollStatus *poll_out) {
    if (blockIdx.x != 0u || threadIdx.x != 0u) return;
    st->stat_waves_executed += 1ULL;
    const uint64_t t0 = clock64();
    if (init_partition != 0u) {
        st->active_part_id = part_id; st->active_part_total_slabs = total_slabs;
        st->active_part_next_seq = 0u; st->slabs_merged = 0u;
        st->num_groups_inserted = 0u; st->group_overflow = 0u; st->cur_unspill_slot = kQueueEmptySentinel;
    } else if (st->cur_unspill_slot != kQueueEmptySentinel) {
        (void)SpillQueuePush(&st->free_unspill_q, st->cur_unspill_slot, hdr, d_cancel_flag, st);
        st->cur_unspill_slot = kQueueEmptySentinel; st->slabs_merged += 1u;
    }
    while (true) {
        if (SpillAbortTripped(hdr, d_cancel_flag, st)) {
            if (st->group_overflow == 0u) st->device_abort_seen = 1u;
            break;
        }
        DrainSpillCqesDevice(st, hdr, cq, d_cancel_flag, 64);
        while (st->active_part_next_seq < st->active_part_total_slabs) {
            if ((tenzza_dev_atomic_load_u32(&st->dev_sq_tail) - tenzza_sys_atomic_load_u32(&hdr->sq_head)) +
                8u >= hdr->ring_capacity) break;
            uint32_t uslot = 0u;
            if (!SpillQueueTryPop(&st->free_unspill_q, uslot, hdr, d_cancel_flag, st)) break;
            const uint32_t seq = st->active_part_next_seq++;
            const uint64_t dst_ptr = reinterpret_cast<uint64_t>(st->unspill_pool + static_cast<uint64_t>(uslot) * st->slab_bytes);
            if (!SpillEmitSqEntry(st, hdr, sq, OP_UNSPILL_SLAB, st->active_part_id, uslot, -1, seq,
                                  MakeSpillSlabKey(st->active_part_id, seq), st->slab_bytes, dst_ptr, 0u, d_cancel_flag)) break;
            st->sq_inflight_unspill += 1u;
        }
        if (st->slabs_merged >= st->active_part_total_slabs && st->sq_inflight_unspill == 0u) break;
        uint32_t ready_slot = 0u;
        if (SpillQueueTryPop(&st->ready_unspill_q, ready_slot, hdr, d_cancel_flag, st)) { st->cur_unspill_slot = ready_slot; break; }
        if ((clock64() - t0) >= wave_max_cycles) break;
        SpillWavePollBackoff(1000u);
    }
    CopyPollStatus(st, poll_out);
}

__global__ void SpillMergeSlabKernel(SpillAggKernelState *st) {
    const uint32_t uslot = st->cur_unspill_slot;
    if (uslot == kQueueEmptySentinel || st->device_abort_seen != 0u || st->group_overflow != 0u) return;
    const uint8_t *base = st->unspill_pool + static_cast<uint64_t>(uslot) * st->slab_bytes;
    const SpillSlabHeader sh = *reinterpret_cast<const SpillSlabHeader *>(base);
    const uint32_t K = st->num_group_keys;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < sh.row_count; i += gridDim.x * blockDim.x) {
        const uint8_t *rec = base + kSpillSlabHeaderBytes + static_cast<uint64_t>(i) * sh.rec_stride;
        const uint32_t gvalid = reinterpret_cast<const uint32_t *>(rec)[0];
        const uint32_t vvalid = reinterpret_cast<const uint32_t *>(rec)[1];
        const int64_t *ksrc = reinterpret_cast<const int64_t *>(rec + 8u);
        const uint64_t *vsrc = reinterpret_cast<const uint64_t *>(rec + 8u + static_cast<size_t>(K) * 8u);
        int64_t gkeys[kMaxGroupKeys] = {0LL, 0LL, 0LL, 0LL};
        for (uint32_t k = 0u; k < K; ++k) gkeys[k] = ksrc[k];
        const uint32_t gslot = SpillMergeFindOrInsert(st, gkeys, gvalid);
        if (gslot == kQueueEmptySentinel) continue;
        for (uint32_t a = 0u; a < st->num_aggs; ++a) {
            const SpillAggSpec &agg = st->aggs[a];
            const uint32_t idx = a * st->part_ht_cap + gslot;
            if (agg.agg_op == TENZZA_GPUSCHED_AGG_COUNT_STAR) {
                atomicAdd(reinterpret_cast<unsigned long long *>(&st->agg_lo[idx]), 1ULL);
                continue;
            }
            if (((vvalid >> agg.val_slot_idx) & 1u) == 0u) continue;
            const uint64_t vb = vsrc[agg.val_slot_idx];
            switch (agg.agg_op) {
                case TENZZA_GPUSCHED_AGG_COUNT_COL:
                    atomicAdd(reinterpret_cast<unsigned long long *>(&st->agg_lo[idx]), 1ULL); break;
                case TENZZA_GPUSCHED_AGG_SUM_I128: {
                    const int64_t iv = static_cast<int64_t>(vb);
                    const int64_t hi_add = ((agg.flags & kSpillAggFlagInputSigned) != 0u && iv < 0LL) ? -1LL : 0LL;
                    const unsigned long long old_lo = atomicAdd(
                        reinterpret_cast<unsigned long long *>(&st->agg_lo[idx]), static_cast<unsigned long long>(vb));
                    const int64_t hi_delta = hi_add + ((static_cast<uint64_t>(old_lo) + vb < static_cast<uint64_t>(old_lo)) ? 1LL : 0LL);
                    if (hi_delta != 0LL) atomicAdd(reinterpret_cast<unsigned long long *>(&st->agg_hi[idx]), static_cast<unsigned long long>(hi_delta));
                    atomicAdd(&st->agg_non_null[idx], 1u); break;
                }
                case TENZZA_GPUSCHED_AGG_SUM_F64:
                case TENZZA_GPUSCHED_AGG_MIN_F64:
                case TENZZA_GPUSCHED_AGG_MAX_F64: {
                    const double fv = ((agg.flags & kSpillAggFlagInputFloat) != 0u)
                        ? tenzza::common::semantics::BitsToDouble(vb)
                        : (((agg.flags & kSpillAggFlagInputU64) != 0u)
                               ? static_cast<double>(vb)
                               : static_cast<double>(static_cast<int64_t>(vb)));
                    if (agg.agg_op == TENZZA_GPUSCHED_AGG_SUM_F64) SpillAtomicAddF64(&st->agg_lo[idx], fv);
                    else SpillAtomicMinMaxF64(&st->agg_lo[idx], fv, agg.agg_op == TENZZA_GPUSCHED_AGG_MAX_F64);
                    atomicAdd(&st->agg_non_null[idx], 1u);
                    break;
                }
                case TENZZA_GPUSCHED_AGG_MIN_I64:
                    if (agg.flags & kSpillAggFlagInputU64) SpillAtomicMinMaxInt<uint64_t, false>(&st->agg_lo[idx], vb);
                    else SpillAtomicMinMaxInt<int64_t, false>(&st->agg_lo[idx], static_cast<int64_t>(vb));
                    atomicAdd(&st->agg_non_null[idx], 1u); break;
                case TENZZA_GPUSCHED_AGG_MAX_I64:
                    if (agg.flags & kSpillAggFlagInputU64) SpillAtomicMinMaxInt<uint64_t, true>(&st->agg_lo[idx], vb);
                    else SpillAtomicMinMaxInt<int64_t, true>(&st->agg_lo[idx], static_cast<int64_t>(vb));
                    atomicAdd(&st->agg_non_null[idx], 1u); break;
                default: break;
            }
        }
    }
}

// ---------------- Host Helpers ----------------

inline uint64_t ComputeSpillWaveMaxCycles(int32_t device_id, uint32_t wave_budget_ms) noexcept {
    uint32_t ms = std::max<uint32_t>(kMinWaveBudgetMs, std::min<uint32_t>(kMaxWaveBudgetMs,
        wave_budget_ms == 0u ? kDefaultWaveBudgetMs : wave_budget_ms));
    int clock_khz = 1500000;
    if (hipDeviceGetAttribute(&clock_khz, hipDeviceAttributeClockRate, device_id) != hipSuccess || clock_khz <= 0) {
        (void)hipGetLastError(); clock_khz = 1500000;
    }
    return static_cast<uint64_t>(clock_khz) * static_cast<uint64_t>(ms);
}

inline int32_t SpillCopyOut(void *dst, const void *src, size_t bytes, bool dst_is_device,
                            int32_t device_id, hipStream_t stream) {
    if (bytes == 0u || dst == nullptr) return TENZZA_PRIM_OK;
    if (!dst_is_device) { std::memcpy(dst, src, bytes); return TENZZA_PRIM_OK; }
    if (hipMemcpyAsync(dst, src, bytes, hipMemcpyHostToDevice, stream) != hipSuccess) {
        (void)hipGetLastError(); return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
    }
    tenzza::runtime::SyncStreamOnDevice(device_id, stream);
    return TENZZA_PRIM_OK;
}

inline bool IsSupportedResidentDType(int32_t dt) noexcept {
    return (dt >= TENZZA_DTYPE_I8 && dt <= TENZZA_DTYPE_VARCHAR);
}

inline uint32_t LargestPow2LE(uint64_t v) noexcept {
    if (v < 2ULL) return 1u;
    uint32_t p = 1u;
    while (static_cast<uint64_t>(p) * 2ULL <= v && p < (1u << 28)) p <<= 1u;
    return p;
}

} // namespace

int32_t RunSpillAggWaveSession(int32_t device_id, const TenzzaGpuSchedulerConfig &cfg,
                               HostIoProxy &proxy, hipStream_t s_comp, hipEvent_t wave_ev,
                               const TenzzaGpuSchedSpillAggDesc *desc,
                               TenzzaGpuSchedSpillAggResult *result_out) {
    using namespace tenzza::runtime;
    const uint32_t transport_kind = proxy.TransportKind();
    result_out->stats.transport_kind = transport_kind;
    auto fail = [&](int32_t code) -> int32_t { result_out->status = code; return code; };

    // 1. Validate arguments & input mode (.tzdb cold chunks vs resident VRAM columns).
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
            if (desc->dst_is_device != 0u) {
                ScopedFenceDeviceGuard dev_guard(device_id);
                if (!dev_guard.ok) return fail(TENZZA_PRIM_ERR_INVALID_ARG);
            }
            const uint64_t z64 = 0ULL; const int64_t zi64 = 0LL;
            for (uint32_t a = 0u; a < desc->num_aggs; ++a) {
                const uint32_t ds = desc->aggs[a].dst_slot;
                const uint8_t v = (desc->aggs[a].agg_op == TENZZA_GPUSCHED_AGG_COUNT_STAR ||
                                   desc->aggs[a].agg_op == TENZZA_GPUSCHED_AGG_COUNT_COL) ? 1u : 0u;
                int32_t crc = SpillCopyOut(desc->out_agg_lo[ds], &z64, 8u, desc->dst_is_device != 0u, device_id, s_comp);
                if (crc != TENZZA_PRIM_OK) return fail(crc);
                if (desc->out_agg_hi && desc->out_agg_hi[ds]) {
                    crc = SpillCopyOut(desc->out_agg_hi[ds], &zi64, 8u, desc->dst_is_device != 0u, device_id, s_comp);
                    if (crc != TENZZA_PRIM_OK) return fail(crc);
                }
                if (desc->out_agg_valid && desc->out_agg_valid[ds]) {
                    crc = SpillCopyOut(desc->out_agg_valid[ds], &v, 1u, desc->dst_is_device != 0u, device_id, s_comp);
                    if (crc != TENZZA_PRIM_OK) return fail(crc);
                }
            }
            result_out->out_group_count = 1ULL;
        }
        return fail(TENZZA_PRIM_OK);
    }

    const uint32_t C = desc->num_input_cols, num_rgs = is_resident ? 0u : desc->num_rgs, K = desc->num_group_keys;
    std::vector<uint32_t> val_col_slots;
    std::vector<SpillAggSpec> h_aggs(desc->num_aggs);
    for (uint32_t a = 0u; a < desc->num_aggs; ++a) {
        h_aggs[a] = {desc->aggs[a].agg_op, 0u, desc->aggs[a].dst_slot, 0u};
        if (desc->aggs[a].agg_op == TENZZA_GPUSCHED_AGG_COUNT_STAR) continue;
        const uint32_t cs = desc->aggs[a].payload_col_slot;
        uint32_t u = static_cast<uint32_t>(val_col_slots.size());
        for (uint32_t j = 0u; j < val_col_slots.size(); ++j) if (val_col_slots[j] == cs) { u = j; break; }
        if (u == val_col_slots.size()) val_col_slots.push_back(cs);
        h_aggs[a].val_slot_idx = u;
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
        if (is_u64) h_aggs[a].flags |= kSpillAggFlagInputU64;
        if (is_signed) h_aggs[a].flags |= kSpillAggFlagInputSigned;
        if (is_float) h_aggs[a].flags |= kSpillAggFlagInputFloat;
    }
    const uint32_t U = static_cast<uint32_t>(val_col_slots.size()), rec_stride = 8u + (K + U) * 8u;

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

    // 3. Size partitions, slabs & Phase B Merge HT strictly inside pool_budget.
    uint32_t P = (K == 0u) ? 1u : NextPow2U32(desc->num_radix_partitions == 0u ? kDefaultRadixPartitions : desc->num_radix_partitions);
    if (K > 0u) P = std::max(kMinRadixPartitions, std::min(kMaxRadixPartitions, P));

    const uint64_t eff_free = QueryEffectiveFreeVramBytes(device_id);
    uint64_t pool_budget = eff_free / 2ULL;
    if (cfg.vram_pool_budget_bytes > 0ULL) pool_budget = std::min(pool_budget, cfg.vram_pool_budget_bytes);
    if (desc->vram_budget_bytes > 0ULL) pool_budget = std::min(pool_budget, desc->vram_budget_bytes);
    if (cfg.vram_pool_budget_bytes == 0ULL && desc->vram_budget_bytes == 0ULL) pool_budget = std::min<uint64_t>(pool_budget, 256ULL << 20);

    const uint32_t ring_cap = proxy.RingCapacity();
    const uint32_t spare_slabs = std::min<uint32_t>(8u, std::max<uint32_t>(2u, P / 2u));
    const uint32_t num_slab_slots = P + spare_slabs;
    const uint32_t rr_cap = NextPow2U32(std::max<uint32_t>(16u, num_rgs + 2u));
    const uint32_t fs_cap = NextPow2U32(std::max<uint32_t>(16u, num_slab_slots + 4u));
    const uint32_t us_cap = 16u;

    uint64_t fixed_meta_bytes = 4096ULL +
        AlignUpBytes(sizeof(SpillAggKernelState), 256ULL) + AlignUpBytes(sizeof(SpillPollStatus), 256ULL) +
        AlignUpBytes(std::max<size_t>(1u, h_rg_slots.size()) * sizeof(DeviceRgSlot), 256ULL) +
        AlignUpBytes(std::max<size_t>(1u, h_chunk_metas.size()) * sizeof(SpillChunkColMeta), 256ULL) +
        AlignUpBytes(std::max<size_t>(1u, h_res_cols.size()) * sizeof(SpillResidentCol), 256ULL) +
        AlignUpBytes(static_cast<uint64_t>(desc->num_aggs) * sizeof(SpillAggSpec), 256ULL) +
        AlignUpBytes(static_cast<uint64_t>(P) * sizeof(uint32_t), 256ULL) * 4ULL +
        AlignUpBytes(static_cast<uint64_t>(rr_cap) * sizeof(uint32_t), 256ULL) * 2ULL +
        AlignUpBytes(static_cast<uint64_t>(fs_cap) * sizeof(uint32_t), 256ULL) +
        AlignUpBytes(static_cast<uint64_t>(us_cap) * sizeof(uint32_t), 256ULL) * 2ULL;

    const uint64_t min_rg_bytes = is_resident ? 0ULL : AlignUpBytes(rg_slot_stride, 256ULL);
    const uint64_t min_slab_pool_bytes = static_cast<uint64_t>(num_slab_slots) * kMinSpillSlabBytes;
    if (max_single_io_bytes > (60ULL << 20) || fixed_meta_bytes + min_rg_bytes + min_slab_pool_bytes + 4096ULL > pool_budget) {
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
    uint64_t slab_bytes = ((workspace_budget - rg_pool_bytes) / num_slab_slots) & ~4095ULL;
    slab_bytes = std::max(kMinSpillSlabBytes, std::min(kMaxSpillSlabBytes, slab_bytes));
    const uint32_t slab_cap_rows = static_cast<uint32_t>((slab_bytes - kSpillSlabHeaderBytes) / rec_stride);
    if (slab_cap_rows == 0u) return fail(TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS);
    const uint64_t phase1_ws = rg_pool_bytes + AlignUpBytes(static_cast<uint64_t>(num_slab_slots) * slab_bytes, 256ULL);

    const uint64_t slot_unit = sizeof(SpillGroupSlot) + static_cast<uint64_t>(desc->num_aggs) * 20ULL;
    uint32_t num_unspill_slots = 4u;
    while (num_unspill_slots > 2u && static_cast<uint64_t>(num_unspill_slots) * slab_bytes * 4ULL > workspace_budget) --num_unspill_slots;
    const uint64_t unspill_pool_bytes = AlignUpBytes(static_cast<uint64_t>(num_unspill_slots) * slab_bytes, 256ULL);
    if (unspill_pool_bytes + 4096ULL >= workspace_budget) return fail(TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS);
    const uint32_t max_ht_fit = LargestPow2LE((workspace_budget - unspill_pool_bytes - 4096ULL) / slot_unit);
    const uint32_t part_ht_cap = (K == 0u) ? 1u
        : std::max<uint32_t>(16u, std::min(max_ht_fit, NextPow2U32(static_cast<uint32_t>(
              std::min<uint64_t>(static_cast<uint64_t>(desc->max_groups) * 2ULL, max_ht_fit)))));
    const uint64_t phase2_ws = unspill_pool_bytes + 1024ULL +
        AlignUpBytes(static_cast<uint64_t>(part_ht_cap) * sizeof(SpillGroupSlot), 256ULL) +
        AlignUpBytes(static_cast<uint64_t>(desc->num_aggs) * part_ht_cap * 8ULL, 256ULL) * 2ULL +
        AlignUpBytes(static_cast<uint64_t>(desc->num_aggs) * part_ht_cap * 4ULL, 256ULL);
    const uint64_t workspace_bytes = std::max(phase1_ws, phase2_ws);
    const uint64_t total_arena_bytes = fixed_meta_bytes + workspace_bytes;
    if (total_arena_bytes > pool_budget) return fail(TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS);

    // 4. Allocate ONE transient VRAM arena attributed to desc->query_id (100% freed before return).
    ScopedFenceDeviceGuard dev_guard(device_id);
    if (!dev_guard.ok) return fail(TENZZA_PRIM_ERR_INVALID_ARG);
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
    SpillPollStatus *d_poll = mb.Alloc<SpillPollStatus>(1u);
    SpillAggKernelState h_state{};
    h_state.is_resident = is_resident ? 1u : 0u; h_state.num_rgs = num_rgs; h_state.num_input_cols = C;
    h_state.num_group_keys = K; h_state.num_val_cols = U; h_state.num_aggs = desc->num_aggs;
    h_state.num_partitions = P; h_state.part_mask = P - 1u; h_state.rec_stride = rec_stride;
    h_state.slab_bytes = static_cast<uint32_t>(slab_bytes); h_state.slab_cap_rows = slab_cap_rows;
    h_state.max_inflight_rg = is_resident ? 0u : std::min<uint32_t>(ring_cap / 4u, std::max<uint32_t>(1u, num_rg_slots * C));
    h_state.max_inflight_spill = std::min<uint32_t>(ring_cap / 2u, spare_slabs);
    h_state.part_ht_cap = part_ht_cap; h_state.part_ht_mask = part_ht_cap - 1u;
    h_state.num_unspill_slots = num_unspill_slots; h_state.rg_slot_stride = rg_slot_stride;
    h_state.cur_rg_id = h_state.cur_rg_slot = h_state.cur_unspill_slot = kQueueEmptySentinel;
    for (uint32_t k = 0u; k < K; ++k) h_state.group_key_col_slots[k] = desc->group_key_col_slots[k];
    for (uint32_t u = 0u; u < U; ++u) h_state.val_col_slots[u] = val_col_slots[u];

    h_state.rg_slots = mb.Alloc<DeviceRgSlot>(std::max<size_t>(1u, h_rg_slots.size()));
    h_state.chunk_metas = mb.Alloc<SpillChunkColMeta>(std::max<size_t>(1u, h_chunk_metas.size()));
    h_state.res_cols = mb.Alloc<SpillResidentCol>(std::max<size_t>(1u, h_res_cols.size()));
    h_state.aggs = mb.Alloc<SpillAggSpec>(desc->num_aggs);
    h_state.part_active_slot = mb.Alloc<uint32_t>(P);
    h_state.part_row_count = mb.Alloc<uint32_t>(P);
    h_state.part_spilled_slabs = mb.Alloc<uint32_t>(P);
    h_state.tile_counts = mb.Alloc<uint32_t>(P);
    h_state.free_rg_q = {mb.Alloc<uint32_t>(rr_cap), 0u, num_rg_slots, rr_cap - 1u, 0u};
    h_state.ready_rg_q = {mb.Alloc<uint32_t>(rr_cap), 0u, 0u, rr_cap - 1u, 0u};
    h_state.free_slab_q = {mb.Alloc<uint32_t>(fs_cap), 0u, spare_slabs, fs_cap - 1u, 0u};
    h_state.free_unspill_q = {mb.Alloc<uint32_t>(us_cap), 0u, num_unspill_slots, us_cap - 1u, 0u};
    h_state.ready_unspill_q = {mb.Alloc<uint32_t>(us_cap), 0u, 0u, us_cap - 1u, 0u};

    uint8_t *ws_base = static_cast<uint8_t *>(arena_raw) + fixed_meta_bytes;
    h_state.rg_pool = is_resident ? nullptr : ws_base;
    h_state.slab_pool = ws_base + rg_pool_bytes;
    tenzza::runtime::prim_core::BumpAlloc p2b(ws_base, static_cast<size_t>(workspace_bytes));
    h_state.unspill_pool = static_cast<uint8_t *>(p2b.AllocBytes(static_cast<size_t>(unspill_pool_bytes)));
    h_state.ht_slots = p2b.Alloc<SpillGroupSlot>(part_ht_cap);
    h_state.agg_lo = p2b.Alloc<uint64_t>(static_cast<size_t>(desc->num_aggs) * part_ht_cap);
    h_state.agg_hi = p2b.Alloc<int64_t>(static_cast<size_t>(desc->num_aggs) * part_ht_cap);
    h_state.agg_non_null = p2b.Alloc<uint32_t>(static_cast<size_t>(desc->num_aggs) * part_ht_cap);
    if (!d_state || !d_poll || !h_state.agg_non_null) { comp_sync.Disarm(); return fail(TENZZA_PRIM_ERR_DEVICE_ALLOC); }

    std::vector<uint32_t> init_ps(P), init_frg(rr_cap, kQueueEmptySentinel), init_rrg(rr_cap, kQueueEmptySentinel),
        init_fsl(fs_cap, kQueueEmptySentinel), init_fus(us_cap, kQueueEmptySentinel), init_rus(us_cap, kQueueEmptySentinel);
    for (uint32_t p = 0u; p < P; ++p) init_ps[p] = p;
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
        h2d(h_state.aggs, h_aggs.data(), h_aggs.size() * sizeof(SpillAggSpec)) &&
        h2d(h_state.part_active_slot, init_ps.data(), P * 4u) &&
        (hipMemsetAsync(h_state.part_row_count, 0, P * 4u, s_comp) == hipSuccess) &&
        (hipMemsetAsync(h_state.part_spilled_slabs, 0, P * 4u, s_comp) == hipSuccess) &&
        (hipMemsetAsync(h_state.tile_counts, 0, P * 4u, s_comp) == hipSuccess) &&
        h2d(h_state.free_rg_q.items, init_frg.data(), rr_cap * 4u) &&
        h2d(h_state.ready_rg_q.items, init_rrg.data(), rr_cap * 4u) &&
        h2d(h_state.free_slab_q.items, init_fsl.data(), fs_cap * 4u) &&
        h2d(h_state.free_unspill_q.items, init_fus.data(), us_cap * 4u) &&
        h2d(h_state.ready_unspill_q.items, init_rus.data(), us_cap * 4u) &&
        h2d(d_state, &h_state, sizeof(SpillAggKernelState));
    if (!upload_ok) { (void)hipGetLastError(); comp_sync.SyncNow(); return fail(TENZZA_PRIM_ERR_KERNEL_LAUNCH); }
    SyncStreamOnDevice(device_id, s_comp);

    // 5. Start ONE unified HostIoProxy session covering both Phase A (READ/SPILL) & Phase B (UNSPILL).
    if (!is_resident) { ext_meta.filter_col_slot_caps = std::move(col_max_bytes); SetProxyExtendedMeta(&proxy, std::move(ext_meta)); }
    ProxySessionMeta pmeta{};
    pmeta.cancel_token_handle = eff_cancel; pmeta.num_rgs = num_rgs;
    pmeta.min_staging_slot_bytes = std::max<uint64_t>(max_single_io_bytes, slab_bytes);
    const int32_t start_rc = proxy.BeginQuerySession(pmeta);
    if (start_rc != TENZZA_PRIM_OK) { if (!is_resident) ClearProxyExtendedMeta(&proxy); comp_sync.Disarm(); return fail(start_rc); }

    const volatile uint32_t *d_cancel_flag = nullptr;
    if (eff_cancel != 0ULL) (void)tenzza_cancel_token_device_flag(eff_cancel, &d_cancel_flag);
    const uint64_t wave_max_cycles = ComputeSpillWaveMaxCycles(device_id, cfg.wave_budget_ms);
    const uint32_t tile_rows = std::min<uint32_t>(slab_cap_rows, 32768u);
    uint64_t ring_wait_ns = 0ULL;
    SpillPollStatus poll{};
    int32_t run_status = TENZZA_PRIM_OK;

    auto wait_and_read_poll = [&]() -> bool {
        if (hipGetLastError() != hipSuccess || hipEventRecord(wave_ev, s_comp) != hipSuccess) {
            (void)hipGetLastError(); proxy.SignalAbort(TENZZA_PRIM_ERR_KERNEL_LAUNCH);
            run_status = TENZZA_PRIM_ERR_KERNEL_LAUNCH; return false;
        }
        const int32_t wrc = WaitEventCooperative(wave_ev, eff_cancel);
        if (wrc != TENZZA_PRIM_OK) { proxy.SignalAbort(wrc); SyncStreamOnDevice(device_id, s_comp); run_status = wrc; return false; }
        if (hipMemcpyAsync(&poll, d_poll, sizeof(SpillPollStatus), hipMemcpyDeviceToHost, s_comp) != hipSuccess) {
            (void)hipGetLastError(); run_status = TENZZA_PRIM_ERR_KERNEL_LAUNCH; return false;
        }
        SyncStreamOnDevice(device_id, s_comp);
        if (poll.group_overflow != 0u) {
            proxy.SignalAbort(TENZZA_PRIM_ERR_OVERFLOW); run_status = TENZZA_PRIM_ERR_OVERFLOW; return false;
        }
        if (__atomic_load_n(&proxy.HostHeader()->host_abort_flag, __ATOMIC_ACQUIRE) != 0u || poll.device_abort_seen != 0u) {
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
            if (std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - wt0).count() >= 200) break;
            std::this_thread::yield();
        }
        ring_wait_ns += static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - wt0).count());
    };
    auto process_tile_range = [&](uint32_t rg, uint64_t total_rows) -> bool {
        for (uint64_t r0 = 0ULL; r0 < total_rows; r0 += tile_rows) {
            if (eff_cancel != 0ULL && IsCancelTokenTriggered(eff_cancel)) {
                proxy.SignalAbort(TENZZA_PRIM_ERR_CANCELLED); run_status = TENZZA_PRIM_ERR_CANCELLED; return false;
            }
            const uint32_t tlen = static_cast<uint32_t>(std::min<uint64_t>(tile_rows, total_rows - r0));
            if (hipMemsetAsync(h_state.tile_counts, 0, P * 4u, s_comp) != hipSuccess) {
                (void)hipGetLastError(); run_status = TENZZA_PRIM_ERR_KERNEL_LAUNCH; return false;
            }
            SpillCountTileKernel<<<dim3(kSpillGridBlocks), dim3(kSpillBlockThreads), 0u, s_comp>>>(d_state, rg, r0, tlen);
            while (true) {
                SpillFlushSlabsKernel<<<dim3(1u), dim3(1u), 0u, s_comp>>>(
                    d_state, proxy.DeviceHeader(), proxy.DeviceSq(), proxy.DeviceCq(), d_cancel_flag, wave_max_cycles, 0u, d_poll);
                if (!wait_and_read_poll()) return false;
                if (poll.flush_pending == 0u) break;
                wait_ring_brief(poll.cq_head);
            }
            SpillScatterTileKernel<<<dim3(kSpillGridBlocks), dim3(kSpillBlockThreads), 0u, s_comp>>>(d_state, rg, r0, tlen);
            if (hipGetLastError() != hipSuccess) { (void)hipGetLastError(); run_status = TENZZA_PRIM_ERR_KERNEL_LAUNCH; return false; }
        }
        return true;
    };

    // Phase A: Partition & Spill Slabs via SQ/CQ Ring.
    if (is_resident) {
        (void)process_tile_range(0u, resident_total_rows);
    } else {
        for (uint32_t proc = 0u; run_status == TENZZA_PRIM_OK && proc < num_rgs; ++proc) {
            bool first_try = true;
            while (true) {
                const uint32_t rel_prev = (proc > 0u && first_try) ? 1u : 0u;
                first_try = false;
                SpillAcquireRgKernel<<<dim3(1u), dim3(1u), 0u, s_comp>>>(
                    d_state, proxy.DeviceHeader(), proxy.DeviceSq(), proxy.DeviceCq(), d_cancel_flag, wave_max_cycles, rel_prev, d_poll);
                if (!wait_and_read_poll()) break;
                if (poll.cur_rg_id != kQueueEmptySentinel) break;
                wait_ring_brief(poll.cq_head);
            }
            if (run_status != TENZZA_PRIM_OK || !process_tile_range(poll.cur_rg_id, h_rg_slots[poll.cur_rg_id].row_count)) break;
        }
    }
    while (run_status == TENZZA_PRIM_OK) {
        SpillFlushSlabsKernel<<<dim3(1u), dim3(1u), 0u, s_comp>>>(
            d_state, proxy.DeviceHeader(), proxy.DeviceSq(), proxy.DeviceCq(), d_cancel_flag, wave_max_cycles, 1u, d_poll);
        if (!wait_and_read_poll()) break;
        if (poll.flush_pending == 0u) break;
        wait_ring_brief(poll.cq_head);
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

    // Phase B: Per-Partition OP_UNSPILL_SLAB & Exact Merge.
    std::vector<uint64_t> init_agg_lo(static_cast<size_t>(desc->num_aggs) * part_ht_cap, 0ULL);
    for (uint32_t a = 0u; a < desc->num_aggs; ++a) {
        const bool is_u64 = (h_aggs[a].flags & kSpillAggFlagInputU64) != 0u;
        uint64_t fill = 0ULL;
        if (desc->aggs[a].agg_op == TENZZA_GPUSCHED_AGG_MIN_I64)
            fill = is_u64 ? std::numeric_limits<uint64_t>::max() : static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
        else if (desc->aggs[a].agg_op == TENZZA_GPUSCHED_AGG_MAX_I64)
            fill = is_u64 ? 0ULL : static_cast<uint64_t>(std::numeric_limits<int64_t>::min());
        else if (desc->aggs[a].agg_op == TENZZA_GPUSCHED_AGG_MIN_F64 || desc->aggs[a].agg_op == TENZZA_GPUSCHED_AGG_MAX_F64)
            fill = kUnusedF64Sentinel;
        if (fill != 0ULL) std::fill_n(init_agg_lo.data() + static_cast<size_t>(a) * part_ht_cap, part_ht_cap, fill);
    }

    std::vector<std::vector<int64_t>> out_gkeys(K);
    std::vector<std::vector<uint8_t>> out_gvalid(K);
    std::vector<std::vector<uint64_t>> out_alo(desc->num_aggs);
    std::vector<std::vector<int64_t>> out_ahi(desc->num_aggs);
    std::vector<std::vector<uint8_t>> out_aval(desc->num_aggs);
    std::vector<SpillGroupSlot> h_ht(part_ht_cap);
    std::vector<uint64_t> h_agg_lo(static_cast<size_t>(desc->num_aggs) * part_ht_cap);
    std::vector<int64_t> h_agg_hi(static_cast<size_t>(desc->num_aggs) * part_ht_cap);
    std::vector<uint32_t> h_agg_nn(static_cast<size_t>(desc->num_aggs) * part_ht_cap);
    uint64_t total_out_groups = 0ULL;

    for (uint32_t p = 0u; run_status == TENZZA_PRIM_OK && p < P; ++p) {
        const uint32_t nslabs = h_part_slabs[p];
        if (nslabs == 0u) continue;
        const bool reset_ok =
            (hipMemsetAsync(h_state.ht_slots, 0, static_cast<size_t>(part_ht_cap) * sizeof(SpillGroupSlot), s_comp) == hipSuccess) &&
            h2d(h_state.agg_lo, init_agg_lo.data(), init_agg_lo.size() * 8u) &&
            (hipMemsetAsync(h_state.agg_hi, 0, static_cast<size_t>(desc->num_aggs) * part_ht_cap * 8u, s_comp) == hipSuccess) &&
            (hipMemsetAsync(h_state.agg_non_null, 0, static_cast<size_t>(desc->num_aggs) * part_ht_cap * 4u, s_comp) == hipSuccess);
        if (!reset_ok) { (void)hipGetLastError(); run_status = TENZZA_PRIM_ERR_KERNEL_LAUNCH; break; }

        bool init_part = true;
        while (run_status == TENZZA_PRIM_OK) {
            SpillUnspillPumpKernel<<<dim3(1u), dim3(1u), 0u, s_comp>>>(
                d_state, proxy.DeviceHeader(), proxy.DeviceSq(), proxy.DeviceCq(), d_cancel_flag,
                wave_max_cycles, init_part ? 1u : 0u, p, nslabs, d_poll);
            init_part = false;
            if (!wait_and_read_poll()) break;
            if (poll.cur_unspill_slot != kQueueEmptySentinel) {
                SpillMergeSlabKernel<<<dim3(kSpillGridBlocks), dim3(kSpillBlockThreads), 0u, s_comp>>>(d_state);
                if (hipGetLastError() != hipSuccess) { (void)hipGetLastError(); run_status = TENZZA_PRIM_ERR_KERNEL_LAUNCH; break; }
                continue;
            }
            if (poll.slabs_merged >= nslabs && poll.sq_inflight_unspill == 0u) break;
            wait_ring_brief(poll.cq_head);
        }
        if (run_status != TENZZA_PRIM_OK) break;

        const bool d2h_ok =
            (hipMemcpyAsync(h_ht.data(), h_state.ht_slots, h_ht.size() * sizeof(SpillGroupSlot), hipMemcpyDeviceToHost, s_comp) == hipSuccess) &&
            (hipMemcpyAsync(h_agg_lo.data(), h_state.agg_lo, h_agg_lo.size() * 8u, hipMemcpyDeviceToHost, s_comp) == hipSuccess) &&
            (hipMemcpyAsync(h_agg_hi.data(), h_state.agg_hi, h_agg_hi.size() * 8u, hipMemcpyDeviceToHost, s_comp) == hipSuccess) &&
            (hipMemcpyAsync(h_agg_nn.data(), h_state.agg_non_null, h_agg_nn.size() * 4u, hipMemcpyDeviceToHost, s_comp) == hipSuccess);
        SyncStreamOnDevice(device_id, s_comp);
        if (!d2h_ok) { (void)hipGetLastError(); run_status = TENZZA_PRIM_ERR_KERNEL_LAUNCH; break; }

        const uint32_t s_end = (K == 0u) ? 1u : part_ht_cap;
        for (uint32_t s = 0u; s < s_end; ++s) {
            if (K > 0u && h_ht[s].state != 2u) continue;
            if (total_out_groups >= desc->max_groups) { run_status = TENZZA_PRIM_ERR_OVERFLOW; break; }
            ++total_out_groups;
            for (uint32_t k = 0u; k < K; ++k) {
                out_gkeys[k].push_back(h_ht[s].keys[k]);
                out_gvalid[k].push_back(((h_ht[s].key_valid_mask >> k) & 1u) ? 1u : 0u);
            }
            for (uint32_t a = 0u; a < desc->num_aggs; ++a) {
                const bool is_cnt = (desc->aggs[a].agg_op == TENZZA_GPUSCHED_AGG_COUNT_STAR ||
                                     desc->aggs[a].agg_op == TENZZA_GPUSCHED_AGG_COUNT_COL);
                const uint32_t idx = a * part_ht_cap + s;
                const bool valid = is_cnt || (h_agg_nn[idx] > 0u);
                out_alo[a].push_back(valid ? h_agg_lo[idx] : 0ULL);
                out_ahi[a].push_back(valid ? h_agg_hi[idx] : 0LL);
                out_aval[a].push_back(valid ? 1u : 0u);
            }
        }
    }
    if (run_status == TENZZA_PRIM_OK && K == 0u && total_out_groups == 0ULL) {
        total_out_groups = 1ULL;
        for (uint32_t a = 0u; a < desc->num_aggs; ++a) {
            const bool is_cnt = (desc->aggs[a].agg_op == TENZZA_GPUSCHED_AGG_COUNT_STAR ||
                                 desc->aggs[a].agg_op == TENZZA_GPUSCHED_AGG_COUNT_COL);
            out_alo[a].push_back(0ULL); out_ahi[a].push_back(0LL); out_aval[a].push_back(is_cnt ? 1u : 0u);
        }
    }

    // 6. Quiesce stream & Host Proxy cleanly BEFORE copying results or releasing VRAM.
    SyncStreamOnDevice(device_id, s_comp);
    comp_sync.MarkSynced();
    const ProxySessionSummary psum = proxy.EndQuerySession();
    result_out->stats = {static_cast<uint64_t>(poll.stat_waves_executed), static_cast<uint64_t>(poll.stat_subpages_read),
                         0ULL, psum.coalesced_ios, ring_wait_ns, psum.spill_bytes, psum.unspill_bytes,
                         total_arena_bytes, transport_kind, psum.io_error_count};
    result_out->partitions_spilled = partitions_spilled;
    if (run_status != TENZZA_PRIM_OK) { arena_owner.reset(); return fail(run_status); }

    // 7. Copy compacted outputs & explicitly release transient VRAM arena -> query_live_bytes == 0.
    result_out->out_group_count = total_out_groups;
    const size_t out_n = static_cast<size_t>(total_out_groups);
    auto check_copy = [&](int32_t crc) { if (crc != TENZZA_PRIM_OK) arena_owner.reset(); return crc; };
    if (out_n > 0u) {
        for (uint32_t k = 0u; k < K; ++k) {
            int32_t c = check_copy(SpillCopyOut(desc->out_group_keys[k], out_gkeys[k].data(), out_n * 8u, desc->dst_is_device != 0u, device_id, s_comp));
            if (c != TENZZA_PRIM_OK) return fail(c);
            if (desc->out_group_key_valid && desc->out_group_key_valid[k]) {
                c = check_copy(SpillCopyOut(desc->out_group_key_valid[k], out_gvalid[k].data(), out_n, desc->dst_is_device != 0u, device_id, s_comp));
                if (c != TENZZA_PRIM_OK) return fail(c);
            }
        }
        for (uint32_t a = 0u; a < desc->num_aggs; ++a) {
            const uint32_t ds = desc->aggs[a].dst_slot;
            int32_t c = check_copy(SpillCopyOut(desc->out_agg_lo[ds], out_alo[a].data(), out_n * 8u, desc->dst_is_device != 0u, device_id, s_comp));
            if (c != TENZZA_PRIM_OK) return fail(c);
            if (desc->out_agg_hi && desc->out_agg_hi[ds]) {
                c = check_copy(SpillCopyOut(desc->out_agg_hi[ds], out_ahi[a].data(), out_n * 8u, desc->dst_is_device != 0u, device_id, s_comp));
                if (c != TENZZA_PRIM_OK) return fail(c);
            }
            if (desc->out_agg_valid && desc->out_agg_valid[ds]) {
                c = check_copy(SpillCopyOut(desc->out_agg_valid[ds], out_aval[a].data(), out_n, desc->dst_is_device != 0u, device_id, s_comp));
                if (c != TENZZA_PRIM_OK) return fail(c);
            }
        }
    }

    arena_owner.reset();
    return fail(TENZZA_PRIM_OK);
}

} // namespace tenzza::pipeline::gpu_sched
