// SPDX-License-Identifier: Apache-2.0
// Shared Block-0-Only Wave Control Plane, VRAM ReadyMorselQueue, Zero-Copy
// MappedProgressTail, Group Hash Table, DuckDB-Exact Atomic Aggregators, and
// GPU-Side HT Compaction + GPU HAVING + GPU TopN (LIMIT/OFFSET) Finalize Kernels.
// Portable across NVIDIA CUDA and AMD ROCm HIP (wave32/wave64 safe, zero stream-0 sync).
#pragma once

#include "common/semantics/duckdb_semantics.hpp"
#include "expr/expr_vm_device_eval.hpp"
#include "pipeline/gpu_scheduler/ring_protocol.hpp"
#include "pipeline/gpu_scheduler/subpage_decode.hpp"
#include "runtime/cancellation.hpp"
#include "runtime/device_context.hpp"
#include "runtime/gpu_compat.hpp"
#include "runtime/memory_arbitrator.hpp"
#include "runtime/primitives_internal.hpp"
#include "runtime/stream_scoped_buf.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace tenzza::pipeline::gpu_sched {

constexpr uint32_t kWaveAggFlagInputU64 = 1u << 0u;
constexpr uint32_t kWaveFinalizeBlockThreads = 256u;
constexpr uint32_t kWaveFinalizeMaxBlocks = 1024u;

struct WaveAggSpec {
    uint32_t agg_op;
    uint32_t payload_col_slot;
    uint32_t dst_slot;
    uint32_t flags;
};

struct GroupHashSlot {
    uint32_t state;          /* 0=EMPTY, 1=WRITING, 2=READY */
    uint32_t key_valid_mask; /* bit k = 1 iff group key k is non-null */
    int64_t  keys[kMaxGroupKeys];
};

// ============================================================================
// Portable Device Control-Plane Primitives (Block-0-Only PCIe Ring + VRAM Queues)
// ============================================================================

__device__ __forceinline__ void WavePollBackoff(uint32_t ns_hint) {
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    __nanosleep(ns_hint);
#else
    const uint64_t t_end = clock64() + static_cast<uint64_t>(ns_hint);
    while (clock64() < t_end) {
    }
#endif
}

__device__ __forceinline__ bool WaveVramAbortTripped(const uint32_t *d_abort_vram,
                                                     const uint32_t *d_group_ovf,
                                                     const uint32_t *d_expr_ovf) {
    if (d_abort_vram != nullptr && tenzza_dev_atomic_load_u32(d_abort_vram) != 0u) return true;
    if (d_group_ovf != nullptr && tenzza_dev_atomic_load_u32(d_group_ovf) != 0u) return true;
    if (d_expr_ovf != nullptr && tenzza_dev_atomic_load_u32(d_expr_ovf) != 0u) return true;
    return false;
}

// Block-0-only external abort poller: reads host-mapped cancel & host_abort_flag
// and mirrors any abort into VRAM flags so worker CTAs 1..N-1 never poll PCIe memory.
__device__ __forceinline__ bool WavePollExternalAbortBlock0(
    const MappedRingHeader *hdr,
    const volatile uint32_t *d_cancel_flag,
    uint32_t *d_device_abort_seen,
    uint32_t *d_wave_stop_flag,
    const uint32_t *d_group_ovf,
    const uint32_t *d_expr_ovf) {
    if (WaveVramAbortTripped(d_device_abort_seen, d_group_ovf, d_expr_ovf)) {
        if (d_wave_stop_flag != nullptr) tenzza_dev_atomic_store_u32(d_wave_stop_flag, 1u);
        return true;
    }
    const bool ext = tenzza::runtime::DeviceCancelFlagTripped(d_cancel_flag) ||
                     (hdr != nullptr && tenzza_sys_atomic_load_u32(&hdr->host_abort_flag) != 0u);
    if (ext) {
        if (d_device_abort_seen != nullptr) tenzza_dev_atomic_store_u32(d_device_abort_seen, 1u);
        if (d_wave_stop_flag != nullptr) tenzza_dev_atomic_store_u32(d_wave_stop_flag, 1u);
        return true;
    }
    return false;
}

// VRAM-only bounded lock-free ring pop (safe for worker CTAs 1..N-1, zero PCIe traffic).
__device__ __forceinline__ bool DevRingQueueTryPop(DeviceRingQueue *q,
                                                   uint32_t &out,
                                                   const uint32_t *d_abort_vram,
                                                   const uint32_t *d_group_ovf = nullptr,
                                                   const uint32_t *d_expr_ovf = nullptr) {
    while (true) {
        const uint32_t h = tenzza_dev_atomic_load_u32(&q->head);
        const uint32_t t = tenzza_dev_atomic_load_u32(&q->tail);
        if (h == t) return false;
        if (atomicCAS(&q->head, h, h + 1u) == h) {
            uint32_t v = kQueueEmptySentinel;
            while ((v = tenzza_dev_atomic_load_u32(&q->items[h & q->cap_mask])) ==
                   kQueueEmptySentinel) {
                if (WaveVramAbortTripped(d_abort_vram, d_group_ovf, d_expr_ovf)) return false;
            }
            tenzza_dev_atomic_store_u32(&q->items[h & q->cap_mask], kQueueEmptySentinel);
            out = v;
            return true;
        }
    }
}

// VRAM-only bounded lock-free ring push (safe for all CTAs, zero PCIe traffic).
__device__ __forceinline__ bool DevRingQueuePush(DeviceRingQueue *q,
                                                 uint32_t val,
                                                 const uint32_t *d_abort_vram,
                                                 const uint32_t *d_group_ovf = nullptr,
                                                 const uint32_t *d_expr_ovf = nullptr) {
    const uint32_t pos = atomicAdd(&q->tail, 1u) & q->cap_mask;
    while (tenzza_dev_atomic_load_u32(&q->items[pos]) != kQueueEmptySentinel) {
        if (WaveVramAbortTripped(d_abort_vram, d_group_ovf, d_expr_ovf)) return false;
    }
    tenzza_dev_atomic_store_u32(&q->items[pos], val);
    return true;
}

// VRAM-only ReadyMorselQueue pop (honors wave_stop_flag & kMorselExitSentinel).
__device__ __forceinline__ bool ReadyMorselQueueTryPop(ReadyMorselQueue *q,
                                                       uint32_t &out,
                                                       const uint32_t *d_abort_vram = nullptr,
                                                       const uint32_t *d_group_ovf = nullptr,
                                                       const uint32_t *d_expr_ovf = nullptr) {
    while (true) {
        if (tenzza_dev_atomic_load_u32(&q->wave_stop_flag) != 0u ||
            WaveVramAbortTripped(d_abort_vram, d_group_ovf, d_expr_ovf)) {
            return false;
        }
        const uint32_t h = tenzza_dev_atomic_load_u32(&q->head);
        const uint32_t t = tenzza_dev_atomic_load_u32(&q->tail);
        if (h == t) return false;
        if (atomicCAS(&q->head, h, h + 1u) == h) {
            uint32_t v = kQueueEmptySentinel;
            while ((v = tenzza_dev_atomic_load_u32(&q->items[h & q->cap_mask])) ==
                   kQueueEmptySentinel) {
                if (tenzza_dev_atomic_load_u32(&q->wave_stop_flag) != 0u ||
                    WaveVramAbortTripped(d_abort_vram, d_group_ovf, d_expr_ovf)) {
                    return false;
                }
            }
            tenzza_dev_atomic_store_u32(&q->items[h & q->cap_mask], kQueueEmptySentinel);
            if (v == kMorselExitSentinel) return false;
            out = v;
            return true;
        }
    }
}

__device__ __forceinline__ bool ReadyMorselQueuePush(ReadyMorselQueue *q,
                                                     uint32_t val,
                                                     const uint32_t *d_abort_vram = nullptr,
                                                     const uint32_t *d_group_ovf = nullptr,
                                                     const uint32_t *d_expr_ovf = nullptr) {
    const uint32_t pos = atomicAdd(&q->tail, 1u) & q->cap_mask;
    while (tenzza_dev_atomic_load_u32(&q->items[pos]) != kQueueEmptySentinel) {
        if (WaveVramAbortTripped(d_abort_vram, d_group_ovf, d_expr_ovf)) return false;
    }
    tenzza_dev_atomic_store_u32(&q->items[pos], val);
    return true;
}

// Block-0-only SQE submission into host-mapped SQ ring (zero PCIe RMW atomics -> WSL2 safe).
__device__ __forceinline__ bool WaveEmitSqEntryBlock0(
    uint32_t *dev_sq_tail,
    MappedRingHeader *hdr,
    GpuIoSqEntry *sq,
    uint32_t opcode,
    uint32_t item_id,
    uint32_t slot_idx,
    int32_t fd,
    uint32_t col_idx,
    uint64_t file_off,
    uint64_t byte_len,
    uint64_t dst_ptr,
    uint64_t aux_u64,
    uint32_t aux_len,
    uint32_t flags,
    const volatile uint32_t *d_cancel_flag,
    uint32_t *d_device_abort_seen,
    uint32_t *d_wave_stop_flag,
    const uint32_t *d_group_ovf,
    const uint32_t *d_expr_ovf) {
    const uint32_t pos = atomicAdd(dev_sq_tail, 1u) & hdr->ring_mask;
    while (tenzza_sys_atomic_load_u32(&sq[pos].ready) != 0u) {
        if (WavePollExternalAbortBlock0(hdr, d_cancel_flag, d_device_abort_seen, d_wave_stop_flag,
                                        d_group_ovf, d_expr_ovf)) {
            return false;
        }
    }
    sq[pos].opcode = opcode;
    sq[pos].item_id = item_id;
    sq[pos].slot_idx = slot_idx;
    sq[pos].fd = fd;
    sq[pos].col_idx = col_idx;
    sq[pos].file_offset = file_off;
    sq[pos].byte_length = byte_len;
    sq[pos].dst_gpu_ptr = dst_ptr;
    sq[pos].aux_u64 = aux_u64;
    sq[pos].aux_len = aux_len;
    sq[pos].flags = flags;
    tenzza_sys_threadfence();
    tenzza_sys_atomic_store_u32(&sq[pos].ready, 1u);
    return true;
}

// Block-0-only CQE drainer with release-clear and VRAM abort propagation.
template <typename OnCqeFn>
__device__ __forceinline__ void WaveDrainCqesBlock0(
    uint32_t *cq_head,
    MappedRingHeader *hdr,
    GpuIoCqEntry *cq,
    const volatile uint32_t *d_cancel_flag,
    uint32_t *d_device_abort_seen,
    uint32_t *d_wave_stop_flag,
    const uint32_t *d_group_ovf,
    const uint32_t *d_expr_ovf,
    uint32_t max_drain,
    OnCqeFn &&on_cqe) {
    for (uint32_t d = 0u; d < max_drain; ++d) {
        if (WavePollExternalAbortBlock0(hdr, d_cancel_flag, d_device_abort_seen, d_wave_stop_flag,
                                        d_group_ovf, d_expr_ovf)) {
            break;
        }
        const uint32_t cqh = tenzza_dev_atomic_load_u32(cq_head);
        const uint32_t cqt = tenzza_sys_atomic_load_u32(&hdr->cq_tail);
        if (cqh == cqt) break;
        if (atomicCAS(cq_head, cqh, cqh + 1u) != cqh) continue;
        const uint32_t idx = cqh & hdr->ring_mask;
        uint32_t cstatus = CQ_STATUS_PENDING;
        while ((cstatus = tenzza_sys_atomic_load_u32(&cq[idx].status)) == CQ_STATUS_PENDING) {
            if (WavePollExternalAbortBlock0(hdr, d_cancel_flag, d_device_abort_seen,
                                            d_wave_stop_flag, d_group_ovf, d_expr_ovf)) {
                break;
            }
        }
        if (cstatus == CQ_STATUS_PENDING) {
            tenzza_dev_atomic_store_u32(d_device_abort_seen, 1u);
            if (d_wave_stop_flag != nullptr) tenzza_dev_atomic_store_u32(d_wave_stop_flag, 1u);
            break;
        }
        const uint32_t op = cq[idx].opcode;
        const uint32_t item = cq[idx].item_id;
        const uint32_t slot = cq[idx].slot_idx;
        const uint32_t col = cq[idx].col_idx;
        const uint64_t bytes_done = cq[idx].bytes_done;
        tenzza_sys_atomic_store_u32(&cq[idx].status, CQ_STATUS_PENDING);
        if (cstatus == CQ_STATUS_ERROR) {
            tenzza_dev_atomic_store_u32(d_device_abort_seen, 1u);
            if (d_wave_stop_flag != nullptr) tenzza_dev_atomic_store_u32(d_wave_stop_flag, 1u);
            break;
        }
        on_cqe(op, item, slot, col, bytes_done);
    }
}

// Publishes 64B zero-copy host-mapped progress snapshot (system fence + release wave_seq).
__device__ __forceinline__ void PublishMappedProgressTail(MappedProgressTail *tail,
                                                          uint32_t cq_head,
                                                          uint32_t morsels_completed,
                                                          uint32_t morsels_total,
                                                          uint32_t wave_done_flag,
                                                          uint32_t error_flags,
                                                          uint32_t sq_inflight,
                                                          uint32_t ready_depth,
                                                          uint64_t waves_executed,
                                                          uint64_t rows_processed,
                                                          uint64_t subpages_read,
                                                          uint64_t subpages_skipped) {
    if (tail == nullptr) return;
    tail->cq_head = cq_head;
    tail->morsels_completed = morsels_completed;
    tail->morsels_total = morsels_total;
    tail->wave_done_flag = wave_done_flag;
    tail->error_flags = error_flags;
    tail->sq_inflight = sq_inflight;
    tail->ready_depth = ready_depth;
    tail->waves_executed = waves_executed;
    tail->rows_processed = rows_processed;
    tail->subpages_read = subpages_read;
    tail->subpages_skipped = subpages_skipped;
    tenzza_sys_threadfence();
    const uint32_t next_seq = tenzza_sys_atomic_load_u32(&tail->wave_seq) + 1u;
    tenzza_sys_atomic_store_u32(&tail->wave_seq, next_seq);
}

// ============================================================================
// Shared Group Hash Table & DuckDB-Exact Atomic Aggregators
// ============================================================================

__device__ __forceinline__ uint64_t WaveMix64(uint64_t x) {
    x ^= x >> 30u;
    x *= 0xBF58476D1CE4E5B9ULL;
    x ^= x >> 27u;
    x *= 0x94D049BB133111EBULL;
    return x ^ (x >> 31u);
}

__device__ __forceinline__ uint64_t WaveHashGroupKey(const int64_t keys[kMaxGroupKeys],
                                                     uint32_t valid_mask,
                                                     uint32_t num_keys,
                                                     uint32_t fd_stripped_mask) {
    const uint32_t active_vmask = valid_mask & ~fd_stripped_mask;
    uint64_t h = WaveMix64(static_cast<uint64_t>(active_vmask) ^ 0x9E3779B97F4A7C15ULL);
    for (uint32_t k = 0u; k < num_keys; ++k) {
        if (((fd_stripped_mask >> k) & 1u) != 0u) continue;
        h ^= WaveMix64(static_cast<uint64_t>(keys[k]) +
                       (static_cast<uint64_t>(k) + 1ULL) * 0xBF58476D1CE4E5B9ULL);
        h = WaveMix64(h);
    }
    return h;
}

// Lockstep-safe open-addressed group lookup/insert (ROCm wave32/wave64 & CUDA safe).
// Functionally-dependent stripped keys (`fd_stripped_mask`) are excluded from hashing &
// equality while still stored on first insert so all group key columns materialize accurately.
__device__ __forceinline__ uint32_t WaveFindOrInsertGroup(GroupHashSlot *ht_slots,
                                                          uint32_t ht_cap,
                                                          uint32_t ht_mask,
                                                          uint32_t num_group_keys,
                                                          uint32_t max_groups,
                                                          const int64_t keys[kMaxGroupKeys],
                                                          uint32_t valid_mask,
                                                          uint32_t fd_stripped_mask,
                                                          uint32_t *d_num_groups_inserted,
                                                          uint32_t *d_group_overflow) {
    if (num_group_keys == 0u) return 0u;
    if (tenzza_dev_atomic_load_u32(d_group_overflow) != 0u) return kQueueEmptySentinel;
    const uint64_t h = WaveHashGroupKey(keys, valid_mask, num_group_keys, fd_stripped_mask);
    const uint32_t active_mask = ~fd_stripped_mask;
    uint32_t probe = 0u;
    uint32_t spins = 0u;
    bool done = false;
    uint32_t found_slot = kQueueEmptySentinel;
    while (!done && probe < ht_cap) {
        if ((spins++ & 31u) == 0u && tenzza_dev_atomic_load_u32(d_group_overflow) != 0u) {
            return kQueueEmptySentinel;
        }
        const uint32_t slot = (static_cast<uint32_t>(h) + probe) & ht_mask;
        GroupHashSlot *gs = &ht_slots[slot];
        const uint32_t cur = tenzza_dev_atomic_load_u32(&gs->state);
        if (cur == 2u) {
            bool eq = ((gs->key_valid_mask & active_mask) == (valid_mask & active_mask));
            for (uint32_t k = 0u; eq && k < num_group_keys; ++k) {
                if (((fd_stripped_mask >> k) & 1u) != 0u) continue;
                if (gs->keys[k] != keys[k]) eq = false;
            }
            if (eq) {
                found_slot = slot;
                done = true;
            } else {
                ++probe;
            }
        } else if (cur == 0u) {
            if (atomicCAS(&gs->state, 0u, 1u) == 0u) {
                gs->key_valid_mask = valid_mask;
                for (uint32_t k = 0u; k < num_group_keys; ++k) {
                    gs->keys[k] = keys[k];
                }
                __threadfence();
                tenzza_dev_atomic_store_u32(&gs->state, 2u);
                const uint32_t prev_cnt = atomicAdd(d_num_groups_inserted, 1u);
                if (prev_cnt + 1u > max_groups) {
                    tenzza_dev_atomic_store_u32(d_group_overflow, 1u);
                    return kQueueEmptySentinel;
                }
                found_slot = slot;
                done = true;
            }
        }
    }
    if (!done) {
        tenzza_dev_atomic_store_u32(d_group_overflow, 1u);
    }
    return found_slot;
}

template <bool IsSmem = false>
__device__ __forceinline__ void WaveAtomicAddF64(uint64_t *addr, double val) {
    auto *uaddr = reinterpret_cast<unsigned long long *>(addr);
    unsigned long long old_val = IsSmem ? atomicAdd(uaddr, 0ULL) : *uaddr;
    unsigned long long assumed = 0ULL;
    do {
        assumed = old_val;
        const double next = tenzza::common::semantics::CanonicalizeNaNF64(
            tenzza::common::semantics::BitsToDouble(static_cast<uint64_t>(assumed)) + val);
        const uint64_t next_bits = tenzza::common::semantics::DoubleToBits(next);
        old_val = atomicCAS(uaddr, assumed, static_cast<unsigned long long>(next_bits));
    } while (assumed != old_val);
}

template <typename IntT, bool IsMax, bool IsSmem = false>
__device__ __forceinline__ void WaveAtomicMinMaxInt(uint64_t *addr, IntT val) {
    auto *uaddr = reinterpret_cast<unsigned long long *>(addr);
    unsigned long long old_val = IsSmem ? atomicAdd(uaddr, 0ULL) : *uaddr;
    while (IsMax ? (val > static_cast<IntT>(old_val)) : (val < static_cast<IntT>(old_val))) {
        const unsigned long long assumed = old_val;
        old_val = atomicCAS(uaddr, assumed, static_cast<unsigned long long>(val));
        if (old_val == assumed) break;
    }
}

template <bool IsSmem = false>
__device__ __forceinline__ void WaveAtomicMinMaxF64(uint64_t *addr, double val, bool is_max) {
    const double canon = tenzza::common::semantics::CanonicalizeNaNF64(val);
    const uint64_t new_bits = tenzza::common::semantics::DoubleToBits(canon);
    const uint64_t new_key = tenzza::common::semantics::DoubleSignPreservingOrderKey(canon);
    auto *uaddr = reinterpret_cast<unsigned long long *>(addr);
    unsigned long long old_val = IsSmem ? atomicAdd(uaddr, 0ULL) : *uaddr;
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

template <bool IsSmem = false>
__device__ __forceinline__ void WaveAccumulateAggSlot(uint64_t *dst_lo,
                                                      int64_t *dst_hi,
                                                      uint32_t *dst_nn,
                                                      uint32_t idx,
                                                      const WaveAggSpec &agg,
                                                      bool is_signed,
                                                      int64_t iv,
                                                      double fv) {
    switch (agg.agg_op) {
        case TENZZA_GPUSCHED_AGG_COUNT_COL:
            atomicAdd(reinterpret_cast<unsigned long long *>(&dst_lo[idx]), 1ULL);
            break;
        case TENZZA_GPUSCHED_AGG_SUM_I128: {
            const uint64_t lo_add = static_cast<uint64_t>(iv);
            const int64_t hi_add = (is_signed && iv < 0LL) ? -1LL : 0LL;
            const unsigned long long old_lo = atomicAdd(
                reinterpret_cast<unsigned long long *>(&dst_lo[idx]),
                static_cast<unsigned long long>(lo_add));
            const int64_t carry =
                (static_cast<uint64_t>(old_lo) + lo_add < static_cast<uint64_t>(old_lo))
                    ? 1LL
                    : 0LL;
            const int64_t hi_delta = hi_add + carry;
            if (hi_delta != 0LL) {
                atomicAdd(reinterpret_cast<unsigned long long *>(&dst_hi[idx]),
                          static_cast<unsigned long long>(hi_delta));
            }
            atomicAdd(&dst_nn[idx], 1u);
            break;
        }
        case TENZZA_GPUSCHED_AGG_SUM_F64:
            WaveAtomicAddF64<IsSmem>(&dst_lo[idx], fv);
            atomicAdd(&dst_nn[idx], 1u);
            break;
        case TENZZA_GPUSCHED_AGG_MIN_I64:
            if ((agg.flags & kWaveAggFlagInputU64) != 0u) {
                WaveAtomicMinMaxInt<uint64_t, false, IsSmem>(&dst_lo[idx], static_cast<uint64_t>(iv));
            } else {
                WaveAtomicMinMaxInt<int64_t, false, IsSmem>(&dst_lo[idx], iv);
            }
            atomicAdd(&dst_nn[idx], 1u);
            break;
        case TENZZA_GPUSCHED_AGG_MAX_I64:
            if ((agg.flags & kWaveAggFlagInputU64) != 0u) {
                WaveAtomicMinMaxInt<uint64_t, true, IsSmem>(&dst_lo[idx], static_cast<uint64_t>(iv));
            } else {
                WaveAtomicMinMaxInt<int64_t, true, IsSmem>(&dst_lo[idx], iv);
            }
            atomicAdd(&dst_nn[idx], 1u);
            break;
        case TENZZA_GPUSCHED_AGG_MIN_F64:
            WaveAtomicMinMaxF64<IsSmem>(&dst_lo[idx], fv, false);
            atomicAdd(&dst_nn[idx], 1u);
            break;
        case TENZZA_GPUSCHED_AGG_MAX_F64:
            WaveAtomicMinMaxF64<IsSmem>(&dst_lo[idx], fv, true);
            atomicAdd(&dst_nn[idx], 1u);
            break;
        default:
            break;
    }
}

// ============================================================================
// GPU-Side HT Compaction, GPU HAVING Filter, & GPU TopN (LIMIT/OFFSET) Kernels
// ============================================================================

struct GpuTopNConfig {
    uint32_t total_groups;
    uint32_t order_agg_idx;
    uint32_t order_agg_op;
    uint32_t num_group_keys;
    uint8_t  order_desc;
    uint8_t  agg_col_is_signed;
    uint8_t  agg_col_is_u64;
    uint8_t  _pad;
    TopNKeyTypeInfo key_types[kMaxGroupKeys];
};

struct GpuHavingConfig {
    uint32_t total_groups;
    uint32_t num_group_keys;
    uint32_t num_aggs;
    uint32_t keys_included; /* 1 if HAVING col 0..K-1 are keys and K..K+A-1 are aggs */
    uint32_t dst_to_agg_idx[kMaxAggs];
    uint32_t agg_ops[kMaxAggs];
    uint32_t agg_is_u64[kMaxAggs];
};

namespace detail {

static __global__ void CompactHtCountBlocksKernel(const GroupHashSlot *__restrict__ d_ht,
                                                  uint32_t ht_cap,
                                                  uint32_t num_group_keys,
                                                  uint32_t per_blk,
                                                  uint32_t *__restrict__ d_blk_counts) {
    __shared__ uint32_t s_cnt[kWaveFinalizeBlockThreads];
    const uint32_t tid = threadIdx.x;
    const uint32_t b_lo = blockIdx.x * per_blk;
    const uint32_t b_hi = (b_lo + per_blk < ht_cap) ? (b_lo + per_blk) : ht_cap;
    uint32_t local = 0u;
    for (uint32_t s = b_lo + tid; s < b_hi; s += blockDim.x) {
        const bool occ = (num_group_keys == 0u) ? (s == 0u) : (d_ht[s].state == 2u);
        if (occ) ++local;
    }
    s_cnt[tid] = local;
    __syncthreads();
    for (uint32_t off = kWaveFinalizeBlockThreads >> 1u; off > 0u; off >>= 1u) {
        if (tid < off) s_cnt[tid] += s_cnt[tid + off];
        __syncthreads();
    }
    if (tid == 0u) d_blk_counts[blockIdx.x] = s_cnt[0];
}

static __global__ void CompactScanBlocksKernel(const uint32_t *__restrict__ d_blk_counts,
                                               uint32_t num_blocks,
                                               uint32_t *__restrict__ d_blk_offsets,
                                               uint32_t *__restrict__ d_total_out) {
    if (blockIdx.x == 0u && threadIdx.x == 0u) {
        uint32_t sum = 0u;
        for (uint32_t i = 0u; i < num_blocks; ++i) {
            d_blk_offsets[i] = sum;
            sum += d_blk_counts[i];
        }
        *d_total_out = sum;
    }
}

static __global__ void CompactHtScatterSlotsKernel(const GroupHashSlot *__restrict__ d_ht,
                                                   uint32_t ht_cap,
                                                   uint32_t num_group_keys,
                                                   uint32_t per_blk,
                                                   const uint32_t *__restrict__ d_blk_offsets,
                                                   uint32_t *__restrict__ d_active_slots) {
    __shared__ uint32_t s_scan[kWaveFinalizeBlockThreads];
    const uint32_t tid = threadIdx.x;
    const uint32_t b_lo = blockIdx.x * per_blk;
    const uint32_t b_hi = (b_lo + per_blk < ht_cap) ? (b_lo + per_blk) : ht_cap;
    uint32_t base = d_blk_offsets[blockIdx.x];

    for (uint32_t t0 = b_lo; t0 < b_hi; t0 += kWaveFinalizeBlockThreads) {
        const uint32_t s = t0 + tid;
        const bool occ = (s < b_hi) && ((num_group_keys == 0u) ? (s == 0u) : (d_ht[s].state == 2u));
        s_scan[tid] = occ ? 1u : 0u;
        __syncthreads();
        for (uint32_t off = 1u; off < kWaveFinalizeBlockThreads; off <<= 1u) {
            const uint32_t add = (tid >= off) ? s_scan[tid - off] : 0u;
            __syncthreads();
            s_scan[tid] += add;
            __syncthreads();
        }
        if (occ) {
            d_active_slots[base + s_scan[tid] - 1u] = s;
        }
        base += s_scan[kWaveFinalizeBlockThreads - 1u];
        __syncthreads();
    }
}

static __global__ void CompactHtGatherColsKernel(const uint32_t *__restrict__ d_active_slots,
                                                 uint32_t total_groups,
                                                 uint32_t ht_cap,
                                                 uint32_t num_group_keys,
                                                 uint32_t num_aggs,
                                                 const GroupHashSlot *__restrict__ d_ht,
                                                 const uint64_t *__restrict__ d_agg_lo,
                                                 const int64_t *__restrict__ d_agg_hi,
                                                 const uint32_t *__restrict__ d_agg_nn,
                                                 const uint32_t *__restrict__ d_agg_ops,
                                                 int64_t *__restrict__ d_out_keys,
                                                 uint8_t *__restrict__ d_out_kval,
                                                 uint64_t *__restrict__ d_out_agg_lo,
                                                 int64_t *__restrict__ d_out_agg_hi,
                                                 uint8_t *__restrict__ d_out_agg_val) {
    const uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < total_groups; i += stride) {
        const uint32_t s = d_active_slots[i];
        const GroupHashSlot gs = d_ht[s];
        for (uint32_t k = 0u; k < num_group_keys; ++k) {
            d_out_keys[k * total_groups + i] = gs.keys[k];
            d_out_kval[k * total_groups + i] = ((gs.key_valid_mask >> k) & 1u) ? 1u : 0u;
        }
        for (uint32_t a = 0u; a < num_aggs; ++a) {
            const uint32_t idx = a * ht_cap + s;
            const uint32_t op = d_agg_ops[a];
            const bool is_cnt =
                (op == TENZZA_GPUSCHED_AGG_COUNT_STAR || op == TENZZA_GPUSCHED_AGG_COUNT_COL);
            const bool valid = is_cnt || (d_agg_nn[idx] > 0u);
            const uint32_t dst_i = a * total_groups + i;
            d_out_agg_val[dst_i] = valid ? 1u : 0u;
            d_out_agg_lo[dst_i] = valid ? d_agg_lo[idx] : 0ULL;
            d_out_agg_hi[dst_i] = valid ? d_agg_hi[idx] : 0LL;
        }
    }
}

static __global__ void EvalHavingCompactedKernel(const TenzzaExprProgramDesc *__restrict__ prog,
                                                 const tenzza::expr::ExprProgramMeta *__restrict__ meta,
                                                 GpuHavingConfig hcfg,
                                                 const int64_t *__restrict__ d_keys,
                                                 const uint8_t *__restrict__ d_kval,
                                                 const uint64_t *__restrict__ d_agg_lo,
                                                 const int64_t *__restrict__ d_agg_hi,
                                                 const uint8_t *__restrict__ d_agg_val,
                                                 uint8_t *__restrict__ d_keep_out,
                                                 uint32_t *__restrict__ d_ovf_out) {
    const uint32_t stride = gridDim.x * blockDim.x;
    const uint32_t N = hcfg.total_groups;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < N; i += stride) {
        auto loader = [&](uint8_t col_idx, uint64_t &val_out, bool &valid_out) {
            const uint32_t ci = static_cast<uint32_t>(col_idx);
            if (hcfg.keys_included != 0u && ci < hcfg.num_group_keys) {
                valid_out = (d_kval[ci * N + i] != 0u);
                val_out = valid_out ? static_cast<uint64_t>(d_keys[ci * N + i]) : 0ULL;
                return;
            }
            const uint32_t ds = (hcfg.keys_included != 0u) ? (ci - hcfg.num_group_keys) : ci;
            if (ds >= hcfg.num_aggs) {
                valid_out = false;
                val_out = 0ULL;
                return;
            }
            const uint32_t a = hcfg.dst_to_agg_idx[ds];
            valid_out = (d_agg_val[a * N + i] != 0u);
            if (!valid_out) {
                val_out = 0ULL;
                return;
            }
            const uint64_t lo = d_agg_lo[a * N + i];
            const int64_t hi = d_agg_hi[a * N + i];
            if (hcfg.agg_ops[a] == TENZZA_GPUSCHED_AGG_SUM_I128) {
                if (hcfg.agg_is_u64[a] != 0u) {
                    if (hi != 0LL) tenzza_dev_atomic_store_u32(d_ovf_out, 1u);
                } else {
                    const int64_t sign_ext = (static_cast<int64_t>(lo) < 0LL) ? -1LL : 0LL;
                    if (hi != sign_ext) tenzza_dev_atomic_store_u32(d_ovf_out, 1u);
                }
            }
            val_out = lo;
        };
        const auto res = tenzza::expr::inlined::EvalFixedExprWithLoader(*prog, *meta, loader);
        if (res.overflow != 0u) {
            tenzza_dev_atomic_store_u32(d_ovf_out, 1u);
            d_keep_out[i] = 0u;
        } else {
            d_keep_out[i] = (res.valid != 0u && res.val != 0ULL) ? 1u : 0u;
        }
    }
}

static __global__ void CompactMaskCountBlocksKernel(const uint8_t *__restrict__ d_mask,
                                                    uint32_t n,
                                                    uint32_t per_blk,
                                                    uint32_t *__restrict__ d_blk_counts) {
    __shared__ uint32_t s_cnt[kWaveFinalizeBlockThreads];
    const uint32_t tid = threadIdx.x;
    const uint32_t b_lo = blockIdx.x * per_blk;
    const uint32_t b_hi = (b_lo + per_blk < n) ? (b_lo + per_blk) : n;
    uint32_t local = 0u;
    for (uint32_t i = b_lo + tid; i < b_hi; i += blockDim.x) {
        if (d_mask[i] != 0u) ++local;
    }
    s_cnt[tid] = local;
    __syncthreads();
    for (uint32_t off = kWaveFinalizeBlockThreads >> 1u; off > 0u; off >>= 1u) {
        if (tid < off) s_cnt[tid] += s_cnt[tid + off];
        __syncthreads();
    }
    if (tid == 0u) d_blk_counts[blockIdx.x] = s_cnt[0];
}

static __global__ void CompactMaskScatterIdxKernel(const uint8_t *__restrict__ d_mask,
                                                   uint32_t n,
                                                   uint32_t per_blk,
                                                   const uint32_t *__restrict__ d_blk_offsets,
                                                   uint32_t *__restrict__ d_kept_idx) {
    __shared__ uint32_t s_scan[kWaveFinalizeBlockThreads];
    const uint32_t tid = threadIdx.x;
    const uint32_t b_lo = blockIdx.x * per_blk;
    const uint32_t b_hi = (b_lo + per_blk < n) ? (b_lo + per_blk) : n;
    uint32_t base = d_blk_offsets[blockIdx.x];

    for (uint32_t t0 = b_lo; t0 < b_hi; t0 += kWaveFinalizeBlockThreads) {
        const uint32_t i = t0 + tid;
        const bool keep = (i < b_hi) && (d_mask[i] != 0u);
        s_scan[tid] = keep ? 1u : 0u;
        __syncthreads();
        for (uint32_t off = 1u; off < kWaveFinalizeBlockThreads; off <<= 1u) {
            const uint32_t add = (tid >= off) ? s_scan[tid - off] : 0u;
            __syncthreads();
            s_scan[tid] += add;
            __syncthreads();
        }
        if (keep) d_kept_idx[base + s_scan[tid] - 1u] = i;
        base += s_scan[kWaveFinalizeBlockThreads - 1u];
        __syncthreads();
    }
}

__device__ __forceinline__ bool GpuTopNLess(uint32_t idx_a,
                                            uint32_t idx_b,
                                            const GpuTopNConfig &cfg,
                                            const int64_t *d_keys,
                                            const uint8_t *d_kval,
                                            const uint64_t *d_agg_lo,
                                            const int64_t *d_agg_hi,
                                            const uint8_t *d_agg_val) {
    if (idx_a == kQueueEmptySentinel) return false;
    if (idx_b == kQueueEmptySentinel) return true;
    const uint32_t N = cfg.total_groups;
    const uint32_t abase = cfg.order_agg_idx * N;
    const uint8_t va = d_agg_val[abase + idx_a];
    const uint8_t vb = d_agg_val[abase + idx_b];
    // DuckDB 1.3.0 default NULL ordering: NULLS LAST for both ASC and DESC.
    if (va != vb) return va > vb;
    if (va != 0u) {
        const uint64_t alo = d_agg_lo[abase + idx_a];
        const uint64_t blo = d_agg_lo[abase + idx_b];
        const int64_t ahi = d_agg_hi[abase + idx_a];
        const int64_t bhi = d_agg_hi[abase + idx_b];
        int cmp = 0;
        switch (cfg.order_agg_op) {
            case TENZZA_GPUSCHED_AGG_COUNT_STAR:
            case TENZZA_GPUSCHED_AGG_COUNT_COL:
                cmp = (alo < blo) ? -1 : ((alo > blo) ? 1 : 0);
                break;
            case TENZZA_GPUSCHED_AGG_SUM_I128:
                if (cfg.agg_col_is_signed != 0u) {
                    cmp = tenzza::common::semantics::CmpI128(
                        tenzza::common::semantics::SignedI128{alo, ahi},
                        tenzza::common::semantics::SignedI128{blo, bhi});
                } else {
                    const uint64_t uahi = static_cast<uint64_t>(ahi);
                    const uint64_t ubhi = static_cast<uint64_t>(bhi);
                    cmp = (uahi != ubhi) ? ((uahi < ubhi) ? -1 : 1)
                                         : ((alo < blo) ? -1 : ((alo > blo) ? 1 : 0));
                }
                break;
            case TENZZA_GPUSCHED_AGG_MIN_I64:
            case TENZZA_GPUSCHED_AGG_MAX_I64:
                if (cfg.agg_col_is_u64 != 0u) {
                    cmp = (alo < blo) ? -1 : ((alo > blo) ? 1 : 0);
                } else {
                    const int64_t sa = static_cast<int64_t>(alo);
                    const int64_t sb = static_cast<int64_t>(blo);
                    cmp = (sa < sb) ? -1 : ((sa > sb) ? 1 : 0);
                }
                break;
            case TENZZA_GPUSCHED_AGG_SUM_F64:
            case TENZZA_GPUSCHED_AGG_MIN_F64:
            case TENZZA_GPUSCHED_AGG_MAX_F64: {
                const uint64_t ka = tenzza::common::semantics::DoubleTotalOrderKey(
                    tenzza::common::semantics::BitsToDouble(alo));
                const uint64_t kb = tenzza::common::semantics::DoubleTotalOrderKey(
                    tenzza::common::semantics::BitsToDouble(blo));
                cmp = (ka < kb) ? -1 : ((ka > kb) ? 1 : 0);
                break;
            }
            default:
                cmp = (alo < blo) ? -1 : ((alo > blo) ? 1 : 0);
                break;
        }
        if (cmp != 0) return (cfg.order_desc != 0u) ? (cmp > 0) : (cmp < 0);
    }

    for (uint32_t k = 0u; k < cfg.num_group_keys; ++k) {
        const uint32_t kbase = k * N;
        const bool kva = (d_kval[kbase + idx_a] != 0u);
        const bool kvb = (d_kval[kbase + idx_b] != 0u);
        if (kva != kvb) return kva;
        if (!kva) continue;
        const int64_t ka_raw = d_keys[kbase + idx_a];
        const int64_t kb_raw = d_keys[kbase + idx_b];
        if (cfg.key_types[k].is_floating != 0u) {
            if (cfg.key_types[k].elem_bytes == 4u) {
                const uint32_t fa = tenzza::common::semantics::FloatTotalOrderKey(
                    tenzza::common::semantics::BitsToFloat(static_cast<uint32_t>(ka_raw)));
                const uint32_t fb = tenzza::common::semantics::FloatTotalOrderKey(
                    tenzza::common::semantics::BitsToFloat(static_cast<uint32_t>(kb_raw)));
                if (fa != fb) return fa < fb;
            } else {
                const uint64_t da = tenzza::common::semantics::DoubleTotalOrderKey(
                    tenzza::common::semantics::BitsToDouble(static_cast<uint64_t>(ka_raw)));
                const uint64_t db = tenzza::common::semantics::DoubleTotalOrderKey(
                    tenzza::common::semantics::BitsToDouble(static_cast<uint64_t>(kb_raw)));
                if (da != db) return da < db;
            }
        } else if (cfg.key_types[k].is_signed == 0u) {
            const uint64_t ua = static_cast<uint64_t>(ka_raw);
            const uint64_t ub = static_cast<uint64_t>(kb_raw);
            if (ua != ub) return ua < ub;
        } else {
            if (ka_raw != kb_raw) return ka_raw < kb_raw;
        }
    }
    return idx_a < idx_b;
}

static __global__ void GpuInitPermKernel(uint32_t *__restrict__ d_perm,
                                         uint32_t total_groups,
                                         uint32_t n_pow2) {
    const uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n_pow2; i += stride) {
        d_perm[i] = (i < total_groups) ? i : kQueueEmptySentinel;
    }
}

static __global__ void GpuTopNBitonicSmemKernel(uint32_t *__restrict__ d_perm,
                                                uint32_t n_pow2,
                                                GpuTopNConfig cfg,
                                                const int64_t *__restrict__ d_keys,
                                                const uint8_t *__restrict__ d_kval,
                                                const uint64_t *__restrict__ d_agg_lo,
                                                const int64_t *__restrict__ d_agg_hi,
                                                const uint8_t *__restrict__ d_agg_val) {
    __shared__ uint32_t s_perm[1024u];
    const uint32_t tid = threadIdx.x;
    for (uint32_t i = tid; i < n_pow2; i += blockDim.x) {
        s_perm[i] = (i < cfg.total_groups) ? i : kQueueEmptySentinel;
    }
    __syncthreads();
    for (uint32_t k = 2u; k <= n_pow2; k <<= 1u) {
        for (uint32_t j = k >> 1u; j > 0u; j >>= 1u) {
            for (uint32_t i = tid; i < n_pow2; i += blockDim.x) {
                const uint32_t ixj = i ^ j;
                if (ixj > i) {
                    const uint32_t a = s_perm[i];
                    const uint32_t b = s_perm[ixj];
                    const bool asc = ((i & k) == 0u);
                    const bool swap =
                        asc ? GpuTopNLess(b, a, cfg, d_keys, d_kval, d_agg_lo, d_agg_hi, d_agg_val)
                            : GpuTopNLess(a, b, cfg, d_keys, d_kval, d_agg_lo, d_agg_hi, d_agg_val);
                    if (swap) {
                        s_perm[i] = b;
                        s_perm[ixj] = a;
                    }
                }
            }
            __syncthreads();
        }
    }
    for (uint32_t i = tid; i < n_pow2; i += blockDim.x) {
        d_perm[i] = s_perm[i];
    }
}

static __global__ void GpuTopNBitonicStepKernel(uint32_t *__restrict__ d_perm,
                                                uint32_t n_pow2,
                                                uint32_t k,
                                                uint32_t j,
                                                GpuTopNConfig cfg,
                                                const int64_t *__restrict__ d_keys,
                                                const uint8_t *__restrict__ d_kval,
                                                const uint64_t *__restrict__ d_agg_lo,
                                                const int64_t *__restrict__ d_agg_hi,
                                                const uint8_t *__restrict__ d_agg_val) {
    const uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n_pow2; i += stride) {
        const uint32_t ixj = i ^ j;
        if (ixj > i) {
            const uint32_t a = d_perm[i];
            const uint32_t b = d_perm[ixj];
            const bool asc = ((i & k) == 0u);
            const bool swap =
                asc ? GpuTopNLess(b, a, cfg, d_keys, d_kval, d_agg_lo, d_agg_hi, d_agg_val)
                    : GpuTopNLess(a, b, cfg, d_keys, d_kval, d_agg_lo, d_agg_hi, d_agg_val);
            if (swap) {
                d_perm[i] = b;
                d_perm[ixj] = a;
            }
        }
    }
}

static __global__ void GpuGatherCompactedByPermKernel(const uint32_t *__restrict__ d_perm,
                                                      uint32_t src_n,
                                                      uint32_t out_n,
                                                      uint32_t offset_m,
                                                      uint32_t num_group_keys,
                                                      uint32_t num_aggs,
                                                      const int64_t *__restrict__ d_src_keys,
                                                      const uint8_t *__restrict__ d_src_kval,
                                                      const uint64_t *__restrict__ d_src_agg_lo,
                                                      const int64_t *__restrict__ d_src_agg_hi,
                                                      const uint8_t *__restrict__ d_src_agg_val,
                                                      int64_t *__restrict__ d_dst_keys,
                                                      uint8_t *__restrict__ d_dst_kval,
                                                      uint64_t *__restrict__ d_dst_agg_lo,
                                                      int64_t *__restrict__ d_dst_agg_hi,
                                                      uint8_t *__restrict__ d_dst_agg_val) {
    const uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < out_n; i += stride) {
        const uint32_t src_i = (d_perm != nullptr) ? d_perm[offset_m + i] : (offset_m + i);
        for (uint32_t k = 0u; k < num_group_keys; ++k) {
            d_dst_keys[k * out_n + i] = d_src_keys[k * src_n + src_i];
            d_dst_kval[k * out_n + i] = d_src_kval[k * src_n + src_i];
        }
        for (uint32_t a = 0u; a < num_aggs; ++a) {
            d_dst_agg_lo[a * out_n + i] = d_src_agg_lo[a * src_n + src_i];
            d_dst_agg_hi[a * out_n + i] = d_src_agg_hi[a * src_n + src_i];
            d_dst_agg_val[a * out_n + i] = d_src_agg_val[a * src_n + src_i];
        }
    }
}

} // namespace detail

// ============================================================================
// Host Control-Plane & GPU-Side Finalize Helpers
// ============================================================================

class HostMappedProgressBuf {
public:
    HostMappedProgressBuf() = default;
    ~HostMappedProgressBuf() { Release(); }
    HostMappedProgressBuf(const HostMappedProgressBuf &) = delete;
    HostMappedProgressBuf &operator=(const HostMappedProgressBuf &) = delete;

    bool Init(int32_t device_id) {
        Release();
        device_id_ = device_id;
        tenzza::runtime::ScopedFenceDeviceGuard dg(device_id);
        if (!dg.ok) return false;
        if (hipHostMalloc(&h_ptr_, sizeof(MappedProgressTail), hipHostMallocMapped) != hipSuccess ||
            h_ptr_ == nullptr) {
            (void)hipGetLastError();
            h_ptr_ = nullptr;
            return false;
        }
        if (hipHostGetDevicePointer(reinterpret_cast<void **>(&d_ptr_), h_ptr_, 0u) != hipSuccess ||
            d_ptr_ == nullptr) {
            (void)hipGetLastError();
            (void)hipHostFree(h_ptr_);
            h_ptr_ = nullptr;
            d_ptr_ = nullptr;
            return false;
        }
        std::memset(h_ptr_, 0, sizeof(MappedProgressTail));
        return true;
    }

    void Release() {
        if (h_ptr_ != nullptr) {
            tenzza::runtime::ScopedFenceDeviceGuard dg(device_id_);
            (void)hipHostFree(h_ptr_);
            h_ptr_ = nullptr;
            d_ptr_ = nullptr;
        }
    }

    MappedProgressTail *HostPtr() const noexcept { return h_ptr_; }
    MappedProgressTail *DevicePtr() const noexcept { return d_ptr_; }

private:
    int32_t device_id_ = 0;
    MappedProgressTail *h_ptr_ = nullptr;
    MappedProgressTail *d_ptr_ = nullptr;
};

inline uint32_t ResolveWaveGridBlocks(int32_t device_id, uint32_t desired_blocks) noexcept {
    int sm_count = 0;
    if (hipDeviceGetAttribute(&sm_count, hipDeviceAttributeMultiprocessorCount, device_id) !=
            hipSuccess ||
        sm_count <= 0) {
        (void)hipGetLastError();
        return (desired_blocks > 0u) ? desired_blocks : 2u;
    }
    if (sm_count <= 1) return 1u;
    const uint32_t cap = static_cast<uint32_t>(sm_count);
    const uint32_t clamped = (desired_blocks < cap) ? desired_blocks : cap;
    return (clamped < 2u) ? 2u : clamped;
}

// Zero-I/O warm wave kernels (WarmMorselAggWaveKernel & EmitWaveKernel) have no
// persistent Block-0 PCIe poller and exit as soon as ReadyMorselQueue drains, so
// they safely scale to multi-CTA-per-SM occupancy without risking Block-0 starvation.
inline uint32_t ResolveWarmWaveGridBlocks(int32_t device_id,
                                          uint32_t max_blocks,
                                          uint32_t ctas_per_sm = 2u) noexcept {
    int sm_count = 0;
    if (hipDeviceGetAttribute(&sm_count, hipDeviceAttributeMultiprocessorCount, device_id) !=
            hipSuccess ||
        sm_count <= 0) {
        (void)hipGetLastError();
        return (max_blocks > 0u) ? max_blocks : 2u;
    }
    if (sm_count <= 1) return 1u;
    const uint32_t mult = (ctas_per_sm > 0u) ? ctas_per_sm : 1u;
    const uint64_t scaled = static_cast<uint64_t>(sm_count) * static_cast<uint64_t>(mult);
    const uint32_t cap = (scaled > static_cast<uint64_t>(max_blocks))
                             ? max_blocks
                             : static_cast<uint32_t>(scaled);
    return (cap < 2u) ? 2u : cap;
}

inline uint64_t ComputeWaveMaxCycles(int32_t device_id, uint32_t wave_budget_ms) noexcept {
    uint32_t ms = (wave_budget_ms == 0u) ? kDefaultWaveBudgetMs : wave_budget_ms;
    if (ms < kMinWaveBudgetMs) ms = kMinWaveBudgetMs;
    if (ms > kMaxWaveBudgetMs) ms = kMaxWaveBudgetMs;
    int clock_khz = 1500000;
    if (hipDeviceGetAttribute(&clock_khz, hipDeviceAttributeClockRate, device_id) != hipSuccess ||
        clock_khz <= 0) {
        (void)hipGetLastError();
        clock_khz = 1500000;
    }
    return static_cast<uint64_t>(clock_khz) * static_cast<uint64_t>(ms);
}

inline int32_t CopyWaveOutputBuffer(void *dst, const void *src, size_t bytes, bool dst_is_device,
                                    int32_t device_id, hipStream_t stream) {
    if (bytes == 0u || dst == nullptr) return TENZZA_PRIM_OK;
    if (!dst_is_device) {
        std::memcpy(dst, src, bytes);
        return TENZZA_PRIM_OK;
    }
    if (hipMemcpyAsync(dst, src, bytes, hipMemcpyHostToDevice, stream) != hipSuccess) {
        (void)hipGetLastError();
        return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
    }
    tenzza::runtime::SyncStreamOnDevice(device_id, stream);
    return TENZZA_PRIM_OK;
}

inline int32_t ValidateFdStrippedGroupIndices(const uint32_t *indices,
                                              uint32_t count,
                                              uint32_t num_group_keys,
                                              uint32_t &mask_out) noexcept {
    mask_out = 0u;
    if (count == 0u) return TENZZA_PRIM_OK;
    if (indices == nullptr || num_group_keys == 0u || count >= num_group_keys) {
        return TENZZA_PRIM_ERR_INVALID_ARG;
    }
    for (uint32_t i = 0u; i < count; ++i) {
        const uint32_t idx = indices[i];
        if (idx >= num_group_keys || idx >= kMaxGroupKeys) return TENZZA_PRIM_ERR_INVALID_ARG;
        if (((mask_out >> idx) & 1u) != 0u) return TENZZA_PRIM_ERR_INVALID_ARG;
        mask_out |= (1u << idx);
    }
    return TENZZA_PRIM_OK;
}

struct GpuHtFinalizeParams {
    int32_t device_id = 0;
    hipStream_t stream = nullptr;
    const GroupHashSlot *d_ht_slots = nullptr;
    const uint64_t *d_agg_lo = nullptr;
    const int64_t *d_agg_hi = nullptr;
    const uint32_t *d_agg_nn = nullptr;
    uint32_t ht_cap = 0u;
    uint32_t num_group_keys = 0u;
    uint32_t num_aggs = 0u;
    uint32_t max_groups = 0u;
    const WaveAggSpec *h_aggs = nullptr;
    bool dst_is_device = false;

    uint64_t limit_k = 0ULL;
    uint64_t offset_m = 0ULL;
    bool apply_topn_sort = false;
    uint32_t order_agg_idx = 0u;
    bool order_desc = false;
    bool ord_col_signed = true;
    bool ord_col_u64 = false;
    TopNKeyTypeInfo key_types[kMaxGroupKeys]{};

    const TenzzaExprProgramDesc *having_expr = nullptr;

    int64_t *const *out_group_keys = nullptr;
    uint8_t *const *out_group_key_valid = nullptr;
    uint64_t *const *out_agg_lo = nullptr;
    int64_t *const *out_agg_hi = nullptr;
    uint8_t *const *out_agg_valid = nullptr;
};

// Compacts sparse GPU open-addressed HT directly on GPU (prefix-sum + scatter),
// optionally filters by GPU HAVING predicate, optionally sorts/truncates by GPU TopN
// (LIMIT K + OFFSET M), and copies ONLY the final compacted emit_n rows out!
inline int32_t FinalizeGroupHtOnGpu(const GpuHtFinalizeParams &p, uint64_t &out_group_count) {
    using namespace tenzza::runtime;
    out_group_count = 0ULL;
    const uint32_t K = p.num_group_keys;
    const uint32_t A = p.num_aggs;
    if (p.ht_cap == 0u || A == 0u || p.h_aggs == nullptr) return TENZZA_PRIM_ERR_INVALID_ARG;

    const uint32_t num_blocks = std::min<uint32_t>(
        kWaveFinalizeMaxBlocks,
        std::max<uint32_t>(1u, (p.ht_cap + kWaveFinalizeBlockThreads - 1u) /
                                   kWaveFinalizeBlockThreads));
    const uint32_t raw_per_blk = (p.ht_cap + num_blocks - 1u) / num_blocks;
    const uint32_t per_blk =
        ((raw_per_blk + kWaveFinalizeBlockThreads - 1u) / kWaveFinalizeBlockThreads) *
        kWaveFinalizeBlockThreads;

    // Step 1: Count & prefix-sum occupied HT slots on GPU (only 4 bytes copied D2H!).
    // Declare all transient VRAM owners BEFORE StreamSyncGuard so stream sync always
    // precedes VRAM release on any early error return.
    StreamScopedDeviceBuf meta_buf;
    StreamScopedDeviceBuf comp_buf;
    StreamScopedDeviceBuf stage2_buf;
    StreamScopedDeviceBuf final_buf;
    const size_t meta_bytes =
        AlignUpBytes(num_blocks * sizeof(uint32_t), 256ULL) * 2u +
        AlignUpBytes(sizeof(uint32_t) * 2u, 256ULL) +
        AlignUpBytes(std::max<uint32_t>(1u, A) * sizeof(uint32_t), 256ULL);
    if (!meta_buf.Alloc(meta_bytes, p.device_id, p.stream)) return TENZZA_PRIM_ERR_DEVICE_ALLOC;
    StreamSyncGuard sync_guard(p.stream, p.device_id);
    sync_guard.MarkDirty();

    uint8_t *mptr = meta_buf.As<uint8_t>();
    auto *d_blk_counts = reinterpret_cast<uint32_t *>(mptr);
    mptr += AlignUpBytes(num_blocks * sizeof(uint32_t), 256ULL);
    auto *d_blk_offsets = reinterpret_cast<uint32_t *>(mptr);
    mptr += AlignUpBytes(num_blocks * sizeof(uint32_t), 256ULL);
    auto *d_total_groups = reinterpret_cast<uint32_t *>(mptr);
    auto *d_having_ovf = d_total_groups + 1u;
    mptr += AlignUpBytes(sizeof(uint32_t) * 2u, 256ULL);
    auto *d_agg_ops = reinterpret_cast<uint32_t *>(mptr);

    std::vector<uint32_t> h_agg_ops(A);
    for (uint32_t a = 0u; a < A; ++a) h_agg_ops[a] = p.h_aggs[a].agg_op;
    if (hipMemcpyAsync(d_agg_ops, h_agg_ops.data(), A * sizeof(uint32_t), hipMemcpyHostToDevice,
                       p.stream) != hipSuccess) {
        (void)hipGetLastError();
        return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
    }

    detail::CompactHtCountBlocksKernel<<<dim3(num_blocks), dim3(kWaveFinalizeBlockThreads), 0u,
                                         p.stream>>>(
        p.d_ht_slots, p.ht_cap, K, per_blk, d_blk_counts);
    detail::CompactScanBlocksKernel<<<dim3(1u), dim3(1u), 0u, p.stream>>>(
        d_blk_counts, num_blocks, d_blk_offsets, d_total_groups);
    if (hipGetLastError() != hipSuccess) return TENZZA_PRIM_ERR_KERNEL_LAUNCH;

    uint32_t total_groups = 0u;
    if (hipMemcpyAsync(&total_groups, d_total_groups, sizeof(uint32_t), hipMemcpyDeviceToHost,
                       p.stream) != hipSuccess) {
        (void)hipGetLastError();
        return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
    }
    SyncStreamOnDevice(p.device_id, p.stream);
    if (total_groups > p.max_groups) return TENZZA_PRIM_ERR_OVERFLOW;
    if (total_groups == 0u) {
        sync_guard.MarkSynced();
        return TENZZA_PRIM_OK;
    }

    // Step 2: Allocate GPU compacted buffers sized strictly to total_groups (never ht_cap!).
    const size_t k_cnt = static_cast<size_t>(std::max<uint32_t>(1u, K)) * total_groups;
    const size_t a_cnt = static_cast<size_t>(A) * total_groups;
    const uint32_t n_pow2 = std::max<uint32_t>(2u, NextPow2U32(total_groups));
    const size_t comp_bytes =
        AlignUpBytes(total_groups * sizeof(uint32_t), 256ULL) +
        AlignUpBytes(k_cnt * sizeof(int64_t), 256ULL) +
        AlignUpBytes(k_cnt * sizeof(uint8_t), 256ULL) +
        AlignUpBytes(a_cnt * sizeof(uint64_t), 256ULL) +
        AlignUpBytes(a_cnt * sizeof(int64_t), 256ULL) +
        AlignUpBytes(a_cnt * sizeof(uint8_t), 256ULL) +
        AlignUpBytes(n_pow2 * sizeof(uint32_t), 256ULL) +
        AlignUpBytes(total_groups * sizeof(uint8_t), 256ULL) +
        AlignUpBytes(sizeof(TenzzaExprProgramDesc), 256ULL) +
        AlignUpBytes(sizeof(tenzza::expr::ExprProgramMeta), 256ULL);

    if (!comp_buf.Alloc(comp_bytes, p.device_id, p.stream)) return TENZZA_PRIM_ERR_DEVICE_ALLOC;
    uint8_t *cptr = comp_buf.As<uint8_t>();
    auto alloc_c = [&](size_t bytes) -> void * {
        void *r = cptr;
        cptr += AlignUpBytes(bytes, 256ULL);
        return r;
    };
    auto *d_active_slots = static_cast<uint32_t *>(alloc_c(total_groups * sizeof(uint32_t)));
    auto *d_keys = static_cast<int64_t *>(alloc_c(k_cnt * sizeof(int64_t)));
    auto *d_kval = static_cast<uint8_t *>(alloc_c(k_cnt * sizeof(uint8_t)));
    auto *d_alo = static_cast<uint64_t *>(alloc_c(a_cnt * sizeof(uint64_t)));
    auto *d_ahi = static_cast<int64_t *>(alloc_c(a_cnt * sizeof(int64_t)));
    auto *d_aval = static_cast<uint8_t *>(alloc_c(a_cnt * sizeof(uint8_t)));
    auto *d_perm = static_cast<uint32_t *>(alloc_c(n_pow2 * sizeof(uint32_t)));
    auto *d_hmask = static_cast<uint8_t *>(alloc_c(total_groups * sizeof(uint8_t)));
    auto *d_hprog = static_cast<TenzzaExprProgramDesc *>(alloc_c(sizeof(TenzzaExprProgramDesc)));
    auto *d_hmeta = static_cast<tenzza::expr::ExprProgramMeta *>(
        alloc_c(sizeof(tenzza::expr::ExprProgramMeta)));

    detail::CompactHtScatterSlotsKernel<<<dim3(num_blocks), dim3(kWaveFinalizeBlockThreads), 0u,
                                          p.stream>>>(
        p.d_ht_slots, p.ht_cap, K, per_blk, d_blk_offsets, d_active_slots);
    const uint32_t g_blks = std::min<uint32_t>(
        kWaveFinalizeMaxBlocks,
        std::max<uint32_t>(1u, (total_groups + kWaveFinalizeBlockThreads - 1u) /
                                   kWaveFinalizeBlockThreads));
    detail::CompactHtGatherColsKernel<<<dim3(g_blks), dim3(kWaveFinalizeBlockThreads), 0u,
                                        p.stream>>>(
        d_active_slots, total_groups, p.ht_cap, K, A, p.d_ht_slots, p.d_agg_lo, p.d_agg_hi,
        p.d_agg_nn, d_agg_ops, d_keys, d_kval, d_alo, d_ahi, d_aval);
    if (hipGetLastError() != hipSuccess) return TENZZA_PRIM_ERR_KERNEL_LAUNCH;

    // Optional second buffer (stage2_buf) for HAVING re-compaction on GPU.
    int64_t *cur_keys = d_keys;
    uint8_t *cur_kval = d_kval;
    uint64_t *cur_alo = d_alo;
    int64_t *cur_ahi = d_ahi;
    uint8_t *cur_aval = d_aval;
    uint32_t cur_n = total_groups;

    // Step 3: Optional GPU HAVING evaluation + GPU compaction of surviving groups.
    if (p.having_expr != nullptr) {
        const TenzzaExprProgramDesc &hp = *p.having_expr;
        if (hp.output_dtype != TENZZA_DTYPE_BOOL) return TENZZA_PRIM_ERR_UNSUPPORTED;
        const bool keys_incl = (K > 0u && hp.num_inputs > A && hp.num_inputs <= K + A);
        const uint32_t view_cnt = keys_incl ? (K + A) : A;
        if (hp.num_inputs > view_cnt) return TENZZA_PRIM_ERR_INVALID_ARG;

        GpuHavingConfig hcfg{};
        hcfg.total_groups = cur_n;
        hcfg.num_group_keys = K;
        hcfg.num_aggs = A;
        hcfg.keys_included = keys_incl ? 1u : 0u;
        std::vector<TenzzaColumnView> hviews(view_cnt);
        if (keys_incl) {
            for (uint32_t k = 0u; k < K; ++k) {
                if (p.key_types[k].is_floating != 0u) {
                    hviews[k].dtype = (p.key_types[k].elem_bytes == 4u) ? TENZZA_DTYPE_F32
                                                                        : TENZZA_DTYPE_F64;
                } else {
                    hviews[k].dtype = (p.key_types[k].is_signed == 0u) ? TENZZA_DTYPE_U64
                                                                       : TENZZA_DTYPE_I64;
                }
                hviews[k].storage_kind = TENZZA_STORAGE_FLAT;
            }
        }
        for (uint32_t a = 0u; a < A; ++a) {
            const uint32_t ds = p.h_aggs[a].dst_slot;
            hcfg.dst_to_agg_idx[ds] = a;
            hcfg.agg_ops[a] = p.h_aggs[a].agg_op;
            hcfg.agg_is_u64[a] = ((p.h_aggs[a].flags & kWaveAggFlagInputU64) != 0u) ? 1u : 0u;
            const uint32_t vidx = keys_incl ? (K + ds) : ds;
            const uint32_t op = p.h_aggs[a].agg_op;
            if (op == TENZZA_GPUSCHED_AGG_SUM_F64 || op == TENZZA_GPUSCHED_AGG_MIN_F64 ||
                op == TENZZA_GPUSCHED_AGG_MAX_F64) {
                hviews[vidx].dtype = TENZZA_DTYPE_F64;
            } else if (op == TENZZA_GPUSCHED_AGG_COUNT_STAR ||
                       op == TENZZA_GPUSCHED_AGG_COUNT_COL) {
                hviews[vidx].dtype = TENZZA_DTYPE_I64;
            } else {
                hviews[vidx].dtype = (hcfg.agg_is_u64[a] != 0u) ? TENZZA_DTYPE_U64
                                                               : TENZZA_DTYPE_I64;
            }
            hviews[vidx].storage_kind = TENZZA_STORAGE_FLAT;
        }
        for (uint16_t pc = 0u; pc < hp.num_instructions && pc < TENZZA_EXPR_MAX_INSTRUCTIONS; ++pc) {
            const auto &ins = hp.instructions[pc];
            if (ins.opcode == TENZZA_EOP_COLUMN && ins.src0_reg < view_cnt &&
                (ins.result_type == TENZZA_DTYPE_U64 || ins.result_type == TENZZA_DTYPE_I64)) {
                hviews[ins.src0_reg].dtype = ins.result_type;
            }
        }
        tenzza::expr::ExprProgramMeta hmeta{};
        const uint32_t eff_in = (hp.num_inputs > 0u) ? hp.num_inputs : view_cnt;
        if (!tenzza::expr::inlined::CanInlineEvalFixedProgram(&hp, hviews.data(), eff_in, 0ULL,
                                                              hmeta)) {
            return TENZZA_PRIM_ERR_UNSUPPORTED;
        }
        if (hipMemcpyAsync(d_hprog, &hp, sizeof(hp), hipMemcpyHostToDevice, p.stream) !=
                hipSuccess ||
            hipMemcpyAsync(d_hmeta, &hmeta, sizeof(hmeta), hipMemcpyHostToDevice, p.stream) !=
                hipSuccess ||
            hipMemsetAsync(d_having_ovf, 0, sizeof(uint32_t), p.stream) != hipSuccess) {
            (void)hipGetLastError();
            return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
        }
        detail::EvalHavingCompactedKernel<<<dim3(g_blks), dim3(kWaveFinalizeBlockThreads), 0u,
                                            p.stream>>>(
            d_hprog, d_hmeta, hcfg, cur_keys, cur_kval, cur_alo, cur_ahi, cur_aval, d_hmask,
            d_having_ovf);

        const uint32_t h_blks = std::min<uint32_t>(
            kWaveFinalizeMaxBlocks,
            std::max<uint32_t>(1u, (cur_n + kWaveFinalizeBlockThreads - 1u) /
                                       kWaveFinalizeBlockThreads));
        const uint32_t h_raw = (cur_n + h_blks - 1u) / h_blks;
        const uint32_t h_per =
            ((h_raw + kWaveFinalizeBlockThreads - 1u) / kWaveFinalizeBlockThreads) *
            kWaveFinalizeBlockThreads;
        detail::CompactMaskCountBlocksKernel<<<dim3(h_blks), dim3(kWaveFinalizeBlockThreads), 0u,
                                               p.stream>>>(
            d_hmask, cur_n, h_per, d_blk_counts);
        detail::CompactScanBlocksKernel<<<dim3(1u), dim3(1u), 0u, p.stream>>>(
            d_blk_counts, h_blks, d_blk_offsets, d_total_groups);
        if (hipGetLastError() != hipSuccess) return TENZZA_PRIM_ERR_KERNEL_LAUNCH;

        uint32_t h_counts_out[2] = {0u, 0u};
        if (hipMemcpyAsync(h_counts_out, d_total_groups, 2u * sizeof(uint32_t),
                           hipMemcpyDeviceToHost, p.stream) != hipSuccess) {
            (void)hipGetLastError();
            return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
        }
        SyncStreamOnDevice(p.device_id, p.stream);
        if (h_counts_out[1] != 0u) return TENZZA_PRIM_ERR_OVERFLOW;
        const uint32_t surv_n = h_counts_out[0];
        if (surv_n == 0u) {
            sync_guard.MarkSynced();
            out_group_count = 0ULL;
            return TENZZA_PRIM_OK;
        }
        if (surv_n < cur_n) {
            detail::CompactMaskScatterIdxKernel<<<dim3(h_blks), dim3(kWaveFinalizeBlockThreads), 0u,
                                                  p.stream>>>(
                d_hmask, cur_n, h_per, d_blk_offsets, d_perm);
            const size_t s2_k = static_cast<size_t>(std::max<uint32_t>(1u, K)) * surv_n;
            const size_t s2_a = static_cast<size_t>(A) * surv_n;
            const size_t s2_bytes =
                AlignUpBytes(s2_k * sizeof(int64_t), 256ULL) +
                AlignUpBytes(s2_k * sizeof(uint8_t), 256ULL) +
                AlignUpBytes(s2_a * sizeof(uint64_t), 256ULL) +
                AlignUpBytes(s2_a * sizeof(int64_t), 256ULL) +
                AlignUpBytes(s2_a * sizeof(uint8_t), 256ULL);
            if (!stage2_buf.Alloc(s2_bytes, p.device_id, p.stream)) {
                return TENZZA_PRIM_ERR_DEVICE_ALLOC;
            }
            uint8_t *sptr = stage2_buf.As<uint8_t>();
            auto alloc_s2 = [&](size_t bytes) -> void * {
                void *r = sptr;
                sptr += AlignUpBytes(bytes, 256ULL);
                return r;
            };
            auto *k2 = static_cast<int64_t *>(alloc_s2(s2_k * sizeof(int64_t)));
            auto *kv2 = static_cast<uint8_t *>(alloc_s2(s2_k * sizeof(uint8_t)));
            auto *lo2 = static_cast<uint64_t *>(alloc_s2(s2_a * sizeof(uint64_t)));
            auto *hi2 = static_cast<int64_t *>(alloc_s2(s2_a * sizeof(int64_t)));
            auto *av2 = static_cast<uint8_t *>(alloc_s2(s2_a * sizeof(uint8_t)));
            const uint32_t sb = std::min<uint32_t>(
                kWaveFinalizeMaxBlocks,
                std::max<uint32_t>(1u, (surv_n + kWaveFinalizeBlockThreads - 1u) /
                                           kWaveFinalizeBlockThreads));
            detail::GpuGatherCompactedByPermKernel<<<dim3(sb), dim3(kWaveFinalizeBlockThreads), 0u,
                                                     p.stream>>>(
                d_perm, cur_n, surv_n, 0u, K, A, cur_keys, cur_kval, cur_alo, cur_ahi, cur_aval,
                k2, kv2, lo2, hi2, av2);
            if (hipGetLastError() != hipSuccess) return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
            cur_keys = k2;
            cur_kval = kv2;
            cur_alo = lo2;
            cur_ahi = hi2;
            cur_aval = av2;
            cur_n = surv_n;
        }
    }

    // Step 4: Optional GPU TopN / LIMIT K + OFFSET M directly on GPU before transfer!
    uint32_t emit_n = cur_n;
    const bool do_topn_sort = p.apply_topn_sort || (p.limit_k > 0ULL);
    if (do_topn_sort || p.offset_m > 0ULL) {
        if (p.offset_m >= static_cast<uint64_t>(cur_n)) {
            SyncStreamOnDevice(p.device_id, p.stream);
            sync_guard.MarkSynced();
            out_group_count = 0ULL;
            return TENZZA_PRIM_OK;
        }
        const uint32_t off32 = static_cast<uint32_t>(p.offset_m);
        const uint32_t rem = cur_n - off32;
        emit_n = (p.limit_k > 0ULL && p.limit_k < static_cast<uint64_t>(rem))
                     ? static_cast<uint32_t>(p.limit_k)
                     : rem;
        const uint32_t *perm_ptr = nullptr;
        if (do_topn_sort && cur_n > 1u) {
            GpuTopNConfig tcfg{};
            tcfg.total_groups = cur_n;
            tcfg.order_agg_idx = p.order_agg_idx;
            tcfg.order_agg_op = p.h_aggs[p.order_agg_idx].agg_op;
            tcfg.num_group_keys = K;
            tcfg.order_desc = p.order_desc ? 1u : 0u;
            tcfg.agg_col_is_signed = p.ord_col_signed ? 1u : 0u;
            tcfg.agg_col_is_u64 = p.ord_col_u64 ? 1u : 0u;
            for (uint32_t k = 0u; k < K; ++k) tcfg.key_types[k] = p.key_types[k];

            const uint32_t sort_n = std::max<uint32_t>(2u, NextPow2U32(cur_n));
            if (sort_n <= 1024u) {
                detail::GpuTopNBitonicSmemKernel<<<dim3(1u), dim3(kWaveFinalizeBlockThreads), 0u,
                                                   p.stream>>>(
                    d_perm, sort_n, tcfg, cur_keys, cur_kval, cur_alo, cur_ahi, cur_aval);
            } else {
                const uint32_t sblks = std::min<uint32_t>(
                    kWaveFinalizeMaxBlocks,
                    std::max<uint32_t>(1u, (sort_n + kWaveFinalizeBlockThreads - 1u) /
                                               kWaveFinalizeBlockThreads));
                detail::GpuInitPermKernel<<<dim3(sblks), dim3(kWaveFinalizeBlockThreads), 0u,
                                            p.stream>>>(d_perm, cur_n, sort_n);
                for (uint32_t k = 2u; k <= sort_n; k <<= 1u) {
                    for (uint32_t j = k >> 1u; j > 0u; j >>= 1u) {
                        detail::GpuTopNBitonicStepKernel<<<dim3(sblks),
                                                           dim3(kWaveFinalizeBlockThreads), 0u,
                                                           p.stream>>>(
                            d_perm, sort_n, k, j, tcfg, cur_keys, cur_kval, cur_alo, cur_ahi,
                            cur_aval);
                    }
                }
            }
            if (hipGetLastError() != hipSuccess) return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
            perm_ptr = d_perm;
        }
        if (perm_ptr != nullptr || off32 > 0u || emit_n < cur_n) {
            const size_t fk = static_cast<size_t>(std::max<uint32_t>(1u, K)) * emit_n;
            const size_t fa = static_cast<size_t>(A) * emit_n;
            const size_t fbytes =
                AlignUpBytes(fk * sizeof(int64_t), 256ULL) +
                AlignUpBytes(fk * sizeof(uint8_t), 256ULL) +
                AlignUpBytes(fa * sizeof(uint64_t), 256ULL) +
                AlignUpBytes(fa * sizeof(int64_t), 256ULL) +
                AlignUpBytes(fa * sizeof(uint8_t), 256ULL);
            if (!final_buf.Alloc(fbytes, p.device_id, p.stream)) {
                return TENZZA_PRIM_ERR_DEVICE_ALLOC;
            }
            uint8_t *fptr = final_buf.As<uint8_t>();
            auto alloc_f = [&](size_t bytes) -> void * {
                void *r = fptr;
                fptr += AlignUpBytes(bytes, 256ULL);
                return r;
            };
            auto *kf = static_cast<int64_t *>(alloc_f(fk * sizeof(int64_t)));
            auto *kvf = static_cast<uint8_t *>(alloc_f(fk * sizeof(uint8_t)));
            auto *lof = static_cast<uint64_t *>(alloc_f(fa * sizeof(uint64_t)));
            auto *hif = static_cast<int64_t *>(alloc_f(fa * sizeof(int64_t)));
            auto *avf = static_cast<uint8_t *>(alloc_f(fa * sizeof(uint8_t)));
            const uint32_t fb = std::min<uint32_t>(
                kWaveFinalizeMaxBlocks,
                std::max<uint32_t>(1u, (emit_n + kWaveFinalizeBlockThreads - 1u) /
                                           kWaveFinalizeBlockThreads));
            detail::GpuGatherCompactedByPermKernel<<<dim3(fb), dim3(kWaveFinalizeBlockThreads), 0u,
                                                     p.stream>>>(
                perm_ptr, cur_n, emit_n, off32, K, A, cur_keys, cur_kval, cur_alo, cur_ahi,
                cur_aval, kf, kvf, lof, hif, avf);
            if (hipGetLastError() != hipSuccess) return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
            cur_keys = kf;
            cur_kval = kvf;
            cur_alo = lof;
            cur_ahi = hif;
            cur_aval = avf;
        }
    }

    // Step 5: Copy ONLY the final compacted `emit_n` rows (D2D or D2H — never full HT!).
    const auto kind = p.dst_is_device ? hipMemcpyDeviceToDevice : hipMemcpyDeviceToHost;
    auto copy_out = [&](void *dst, const void *d_src, size_t bytes) -> bool {
        if (dst == nullptr || bytes == 0u) return true;
        if (hipMemcpyAsync(dst, d_src, bytes, kind, p.stream) != hipSuccess) {
            (void)hipGetLastError();
            return false;
        }
        return true;
    };

    bool ok = true;
    for (uint32_t k = 0u; ok && k < K; ++k) {
        ok = copy_out(p.out_group_keys[k], cur_keys + static_cast<size_t>(k) * emit_n,
                      static_cast<size_t>(emit_n) * sizeof(int64_t));
        if (ok && p.out_group_key_valid != nullptr && p.out_group_key_valid[k] != nullptr) {
            ok = copy_out(p.out_group_key_valid[k], cur_kval + static_cast<size_t>(k) * emit_n,
                          static_cast<size_t>(emit_n) * sizeof(uint8_t));
        }
    }
    for (uint32_t a = 0u; ok && a < A; ++a) {
        const uint32_t ds = p.h_aggs[a].dst_slot;
        ok = copy_out(p.out_agg_lo[ds], cur_alo + static_cast<size_t>(a) * emit_n,
                      static_cast<size_t>(emit_n) * sizeof(uint64_t));
        if (ok && p.out_agg_hi != nullptr && p.out_agg_hi[ds] != nullptr) {
            ok = copy_out(p.out_agg_hi[ds], cur_ahi + static_cast<size_t>(a) * emit_n,
                          static_cast<size_t>(emit_n) * sizeof(int64_t));
        }
        if (ok && p.out_agg_valid != nullptr && p.out_agg_valid[ds] != nullptr) {
            ok = copy_out(p.out_agg_valid[ds], cur_aval + static_cast<size_t>(a) * emit_n,
                          static_cast<size_t>(emit_n) * sizeof(uint8_t));
        }
    }
    SyncStreamOnDevice(p.device_id, p.stream);
    sync_guard.MarkSynced();
    if (!ok) return TENZZA_PRIM_ERR_KERNEL_LAUNCH;

    out_group_count = static_cast<uint64_t>(emit_n);
    return TENZZA_PRIM_OK;
}

// Evaluates empty ungrouped aggregation (0 input rows): COUNT=0 valid, other aggs NULL.
// When having_expr != nullptr, routes a 1-slot empty HT through FinalizeGroupHtOnGpu so
// DuckDB 1.3.0 HAVING semantics (e.g. HAVING COUNT(*)=0 -> 1 row, HAVING COUNT(*)>0 -> 0 rows)
// and E3 expression validation/overflow handling match non-empty execution bit-for-bit.
inline int32_t FinalizeEmptyUngroupedOnGpu(int32_t device_id,
                                           hipStream_t stream,
                                           uint32_t num_aggs,
                                           const TenzzaGpuSchedAggSpec *aggs,
                                           bool dst_is_device,
                                           uint64_t limit_k,
                                           uint64_t offset_m,
                                           const TenzzaExprProgramDesc *having_expr,
                                           uint64_t *const *out_agg_lo,
                                           int64_t *const *out_agg_hi,
                                           uint8_t *const *out_agg_valid,
                                           uint64_t &out_group_count) {
    using namespace tenzza::runtime;
    out_group_count = 0ULL;
    if (having_expr == nullptr) {
        if (offset_m > 0ULL) return TENZZA_PRIM_OK;
        if (dst_is_device) {
            ScopedFenceDeviceGuard dg(device_id);
            if (!dg.ok) return TENZZA_PRIM_ERR_INVALID_ARG;
        }
        const uint64_t z64 = 0ULL;
        const int64_t zi64 = 0LL;
        for (uint32_t a = 0u; a < num_aggs; ++a) {
            const uint32_t ds = aggs[a].dst_slot;
            const uint8_t v = (aggs[a].agg_op <= TENZZA_GPUSCHED_AGG_COUNT_COL) ? 1u : 0u;
            int32_t crc = CopyWaveOutputBuffer(out_agg_lo[ds], &z64, 8u, dst_is_device, device_id, stream);
            if (crc != TENZZA_PRIM_OK) return crc;
            if (out_agg_hi != nullptr && out_agg_hi[ds] != nullptr &&
                (crc = CopyWaveOutputBuffer(out_agg_hi[ds], &zi64, 8u, dst_is_device, device_id, stream)) != TENZZA_PRIM_OK) {
                return crc;
            }
            if (out_agg_valid != nullptr && out_agg_valid[ds] != nullptr &&
                (crc = CopyWaveOutputBuffer(out_agg_valid[ds], &v, 1u, dst_is_device, device_id, stream)) != TENZZA_PRIM_OK) {
                return crc;
            }
        }
        out_group_count = 1ULL;
        return TENZZA_PRIM_OK;
    }

    ScopedFenceDeviceGuard dg(device_id);
    if (!dg.ok) return TENZZA_PRIM_ERR_INVALID_ARG;
    const size_t ht_b = AlignUpBytes(sizeof(GroupHashSlot), 256ULL);
    const size_t lo_b = AlignUpBytes(static_cast<size_t>(num_aggs) * sizeof(uint64_t), 256ULL);
    const size_t hi_b = AlignUpBytes(static_cast<size_t>(num_aggs) * sizeof(int64_t), 256ULL);
    const size_t nn_b = AlignUpBytes(static_cast<size_t>(num_aggs) * sizeof(uint32_t), 256ULL);
    StreamScopedDeviceBuf empty_ht;
    if (!empty_ht.Alloc(ht_b + lo_b + hi_b + nn_b, device_id, stream)) return TENZZA_PRIM_ERR_DEVICE_ALLOC;
    StreamSyncGuard sg(stream, device_id);
    sg.MarkDirty();
    if (hipMemsetAsync(empty_ht.ptr, 0, ht_b + lo_b + hi_b + nn_b, stream) != hipSuccess) {
        (void)hipGetLastError();
        return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
    }
    uint8_t *base = empty_ht.As<uint8_t>();
    std::vector<WaveAggSpec> h_aggs(num_aggs);
    for (uint32_t a = 0u; a < num_aggs; ++a) {
        h_aggs[a] = {aggs[a].agg_op, aggs[a].payload_col_slot, aggs[a].dst_slot, aggs[a].flags};
    }
    GpuHtFinalizeParams fp{};
    fp.device_id = device_id; fp.stream = stream;
    fp.d_ht_slots = reinterpret_cast<const GroupHashSlot *>(base);
    fp.d_agg_lo = reinterpret_cast<const uint64_t *>(base + ht_b);
    fp.d_agg_hi = reinterpret_cast<const int64_t *>(base + ht_b + lo_b);
    fp.d_agg_nn = reinterpret_cast<const uint32_t *>(base + ht_b + lo_b + hi_b);
    fp.ht_cap = 1u; fp.num_group_keys = 0u; fp.num_aggs = num_aggs; fp.max_groups = 1u;
    fp.h_aggs = h_aggs.data(); fp.dst_is_device = dst_is_device;
    fp.limit_k = limit_k; fp.offset_m = offset_m; fp.having_expr = having_expr;
    fp.out_agg_lo = out_agg_lo; fp.out_agg_hi = out_agg_hi; fp.out_agg_valid = out_agg_valid;
    const int32_t rc = FinalizeGroupHtOnGpu(fp, out_group_count);
    sg.MarkSynced();
    return rc;
}

struct ScanAggStageExtOpts {
    uint32_t fd_stripped_mask = 0u;
    bool force_whole_rg = false;
    bool override_limit = false;
    bool apply_topn_sort = false;
    uint64_t limit_k = 0ULL;
    uint64_t offset_m = 0ULL;
    const TenzzaExprProgramDesc *computed_agg_expr = nullptr;
    const TenzzaExprProgramDesc *having_expr = nullptr;
};

struct SipProbeStageExtOpts {
    uint32_t fd_stripped_mask = 0u;
    bool force_whole_rg = false;
    bool apply_topn_sort = false;
    uint64_t limit_k = 0ULL;
    uint64_t offset_m = 0ULL;
    uint32_t order_agg_slot = 0u;
    bool order_desc = false;
    const TenzzaExprProgramDesc *having_expr = nullptr;
};

struct SpillAggStageExtOpts {
    uint32_t num_preds = 0u;
    const TenzzaGpuSchedPredSpec *preds = nullptr;
    uint32_t fd_stripped_mask = 0u;
    bool apply_topn_sort = false;
    uint64_t limit_k = 0ULL;
    uint64_t offset_m = 0ULL;
    uint32_t order_agg_slot = 0u;
    bool order_desc = false;
    const TenzzaExprProgramDesc *having_expr = nullptr;
};

} // namespace tenzza::pipeline::gpu_sched
