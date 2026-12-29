// SPDX-License-Identifier: Apache-2.0
// GPU-Based Scheduler Wave-Sliced Persistent Worker & Pure-C11 Exports (7 symbols).
// Portable across NVIDIA CUDA and AMD ROCm HIP (wave32/wave64 safe).
// Zero idle GPU VRAM at create(), MemoryArbitrator transient slab pool,
// Oversized Chunk Pre-Check, fail-fast host abort & <2ms cancellation exit.

#include "common/semantics/duckdb_semantics.hpp"
#include "pipeline/gpu_scheduler/host_io_proxy.hpp"
#include "pipeline/gpu_scheduler/ring_protocol.hpp"
#include "runtime/cancellation.hpp"
#include "runtime/device_context.hpp"
#include "runtime/gpu_compat.hpp"
#include "runtime/memory_arbitrator.hpp"
#include "runtime/primitives_internal.hpp"
#include "runtime/stream_scoped_buf.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>

namespace tenzza::pipeline::gpu_sched {

namespace {

constexpr uint32_t kWorkerBlockThreads = 256u;
constexpr uint32_t kWorkerGridBlocks = 32u;
constexpr uint64_t kUnusedF64Sentinel = 0xFFF8000000000001ULL;
constexpr uint64_t kSlotPadBytes = 16ULL;

struct DeviceChunkColMeta {
    int32_t  fd;
    uint32_t compressed_bytes;
    uint64_t file_offset;
    uint32_t row_count;
    uint32_t valid_offset;
    uint32_t valid_bytes;
    uint32_t header_bytes;
    uint32_t slot_byte_off;
    uint32_t _pad0;
    int64_t  min_i64;
    int64_t  max_i64;
    double   min_f64;
    double   max_f64;
    uint64_t null_count;
    uint8_t  inner_codec;
    uint8_t  validity_mode;
    uint8_t  elem_bytes;
    uint8_t  is_signed;
    uint8_t  is_floating;
    uint8_t  has_zone_map;
    uint8_t  layout_kind;
    uint8_t  num_subpages;
    uint16_t rows_per_sp;
    uint16_t _pad1;
    uint32_t sp_offsets[17];
};

struct DevicePredSpec {
    uint32_t col_slot;
    uint32_t op;
    int64_t  lo_i64;
    int64_t  hi_i64;
    double   lo_f64;
    double   hi_f64;
    uint32_t in_set_offset;
    uint32_t in_set_count;
    uint32_t flags;
    uint32_t _pad;
};

struct DeviceAggSpec {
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

struct ScanAggKernelState {
    uint32_t num_rgs;
    uint32_t total_subpages;
    uint32_t num_filter_cols;
    uint32_t num_payload_cols;
    uint32_t num_preds;
    uint32_t num_group_keys;
    uint32_t num_aggs;
    uint32_t max_groups;
    uint32_t ht_cap;
    uint32_t ht_mask;
    uint32_t words_per_sp;
    uint32_t max_inflight_filter;
    uint32_t max_inflight_payload;
    uint32_t _pad0;
    uint64_t filter_slot_stride;
    uint64_t payload_slot_stride;

    uint32_t group_key_payload_slots[kMaxGroupKeys];

    DeviceRgSlot *rg_slots;
    DeviceSubPageSlot *sp_slots;
    DeviceChunkColMeta *filter_metas;   /* [fc * num_rgs + rg] */
    DeviceChunkColMeta *payload_metas;  /* [pc * num_rgs + rg] */
    DevicePredSpec *preds;
    int64_t *in_set_pool;
    DeviceAggSpec *aggs;

    uint64_t *sp_bitmasks;              /* [total_subpages * words_per_sp] */
    uint8_t *filter_pool;
    uint8_t *payload_pool;

    DeviceRingQueue free_filter_q;
    DeviceRingQueue free_payload_q;
    DeviceRingQueue ready_filter_q;
    DeviceRingQueue ready_payload_q;
    DeviceRingQueue deferred_sp_q;

    GroupHashSlot *ht_slots;
    uint64_t *agg_lo;                   /* [num_aggs * ht_cap] */
    int64_t  *agg_hi;                   /* [num_aggs * ht_cap] */
    uint32_t *agg_non_null;             /* [num_aggs * ht_cap] */

    // Progress & error tracking
    uint32_t dev_sq_tail;
    uint32_t next_rg_to_issue;
    uint32_t rgs_finished;
    uint32_t sps_scheduled;
    uint32_t sps_finished;
    uint32_t cq_head;
    uint32_t sq_inflight_filter;
    uint32_t sq_inflight_payload;
    uint32_t num_groups_inserted;
    uint32_t group_overflow;
    uint32_t device_abort_seen;

    // Telemetry counters
    unsigned long long stat_waves_executed;
    unsigned long long stat_subpages_read;
    unsigned long long stat_subpages_skipped;
    unsigned long long stat_matched_rows;
};

// ---------------- Device Helpers (Portable CUDA + ROCm HIP) ----------------

__device__ __forceinline__ bool DeviceAbortTripped(const MappedRingHeader *hdr,
                                                   const volatile uint32_t *d_cancel_flag,
                                                   const ScanAggKernelState *st) {
    if (tenzza::runtime::DeviceCancelFlagTripped(d_cancel_flag)) return true;
    if (tenzza_sys_atomic_load_u32(&hdr->host_abort_flag) != 0u) return true;
    if (tenzza_dev_atomic_load_u32(&st->device_abort_seen) != 0u) return true;
    if (tenzza_dev_atomic_load_u32(&st->group_overflow) != 0u) return true;
    return false;
}

__device__ __forceinline__ bool DevQueueTryPop(DeviceRingQueue *q, uint32_t &out,
                                               const MappedRingHeader *hdr,
                                               const volatile uint32_t *d_cancel_flag,
                                               const ScanAggKernelState *st) {
    while (true) {
        const uint32_t h = tenzza_dev_atomic_load_u32(&q->head);
        const uint32_t t = tenzza_dev_atomic_load_u32(&q->tail);
        if (h == t) return false;
        if (atomicCAS(&q->head, h, h + 1u) == h) {
            uint32_t v = kQueueEmptySentinel;
            while ((v = tenzza_dev_atomic_load_u32(&q->items[h & q->cap_mask])) ==
                   kQueueEmptySentinel) {
                if (DeviceAbortTripped(hdr, d_cancel_flag, st)) return false;
            }
            tenzza_dev_atomic_store_u32(&q->items[h & q->cap_mask], kQueueEmptySentinel);
            out = v;
            return true;
        }
    }
}

__device__ __forceinline__ bool DevQueuePush(DeviceRingQueue *q, uint32_t val,
                                             const MappedRingHeader *hdr,
                                             const volatile uint32_t *d_cancel_flag,
                                             const ScanAggKernelState *st) {
    const uint32_t pos = atomicAdd(&q->tail, 1u) & q->cap_mask;
    while (tenzza_dev_atomic_load_u32(&q->items[pos]) != kQueueEmptySentinel) {
        if (DeviceAbortTripped(hdr, d_cancel_flag, st)) return false;
    }
    tenzza_dev_atomic_store_u32(&q->items[pos], val);
    return true;
}

__device__ __forceinline__ bool EmitSqEntry(ScanAggKernelState *st,
                                            MappedRingHeader *hdr, GpuIoSqEntry *sq,
                                            uint32_t opcode, uint32_t item_id, uint32_t slot_idx,
                                            int32_t fd, uint32_t col_idx, uint64_t file_off,
                                            uint64_t byte_len, uint64_t dst_ptr, uint64_t aux_u64,
                                            uint32_t aux_len, uint32_t flags,
                                            const volatile uint32_t *d_cancel_flag) {
    // Allocate SQ slot strictly in device VRAM (zero PCIe RMW atomics -> WSL2/WDDM safe).
    const uint32_t pos = atomicAdd(&st->dev_sq_tail, 1u) & hdr->ring_mask;
    while (tenzza_sys_atomic_load_u32(&sq[pos].ready) != 0u) {
        if (DeviceAbortTripped(hdr, d_cancel_flag, st)) return false;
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

__device__ __forceinline__ uint32_t ReadU32LeDev(const uint8_t *p) {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8u) |
           (static_cast<uint32_t>(p[2]) << 16u) |
           (static_cast<uint32_t>(p[3]) << 24u);
}

__device__ __forceinline__ uint64_t ReadU64LeDev(const uint8_t *p) {
    return static_cast<uint64_t>(ReadU32LeDev(p)) |
           (static_cast<uint64_t>(ReadU32LeDev(p + 4u)) << 32u);
}

__device__ __forceinline__ uint64_t UnpackBitpackedU64Dev(const uint8_t *packed, uint32_t idx,
                                                          uint32_t bit_width) {
    if (bit_width == 0u) return 0ULL;
    if (bit_width <= 32u) {
        if (bit_width == 32u) return static_cast<uint64_t>(ReadU32LeDev(packed + static_cast<uint64_t>(idx) * 4ULL));
        const uint64_t bit_pos = static_cast<uint64_t>(idx) * static_cast<uint64_t>(bit_width);
        const uint64_t widx = bit_pos >> 5u;
        const uint32_t boff = static_cast<uint32_t>(bit_pos & 31ULL);
        const uint32_t w0 = ReadU32LeDev(packed + (widx << 2u));
        const uint32_t mask = (1u << bit_width) - 1u;
        if (boff + bit_width <= 32u) return static_cast<uint64_t>((w0 >> boff) & mask);
        const uint32_t w1 = ReadU32LeDev(packed + ((widx + 1ULL) << 2u));
        return static_cast<uint64_t>(((w0 >> boff) | (w1 << (32u - boff))) & mask);
    }
    if (bit_width >= 64u) return ReadU64LeDev(packed + static_cast<uint64_t>(idx) * 8ULL);
    const uint64_t bit_pos = static_cast<uint64_t>(idx) * static_cast<uint64_t>(bit_width);
    const uint64_t widx = bit_pos >> 6u;
    const uint32_t boff = static_cast<uint32_t>(bit_pos & 63ULL);
    const uint64_t w0 = ReadU64LeDev(packed + (widx << 3u));
    const uint64_t mask = (1ULL << bit_width) - 1ULL;
    if (boff + bit_width <= 64u) return (w0 >> boff) & mask;
    const uint64_t w1 = ReadU64LeDev(packed + ((widx + 1ULL) << 3u));
    return ((w0 >> boff) | (w1 << (64u - boff))) & mask;
}

__device__ __forceinline__ int64_t NarrowSignExtend(uint64_t raw, uint8_t elem_bytes,
                                                    uint8_t is_signed) {
    if (elem_bytes == 1u) {
        return is_signed ? static_cast<int64_t>(static_cast<int8_t>(raw & 0xFFULL))
                         : static_cast<int64_t>(raw & 0xFFULL);
    }
    if (elem_bytes == 2u) {
        return is_signed ? static_cast<int64_t>(static_cast<int16_t>(raw & 0xFFFFULL))
                         : static_cast<int64_t>(raw & 0xFFFFULL);
    }
    if (elem_bytes == 4u) {
        return is_signed ? static_cast<int64_t>(static_cast<int32_t>(raw & 0xFFFFFFFFULL))
                         : static_cast<int64_t>(raw & 0xFFFFFFFFULL);
    }
    return static_cast<int64_t>(raw);
}

// Decodes 1 row from a loaded RG filter chunk (always whole RG layout at col_base).
__device__ __forceinline__ bool DecodeRgFilterValue(const uint8_t *col_base,
                                                    const DeviceChunkColMeta &meta,
                                                    uint32_t row_in_rg,
                                                    int64_t &i64_out,
                                                    double &f64_out) {
    if (meta.validity_mode == TZDB_VAL_ALL_NULL) return false;
    uint64_t raw = 0ULL;
    uint32_t val_off = 0u;
    if (meta.inner_codec == TZDB_INNER_RAW_FIXED) {
        const uint8_t *data = col_base + 16u;
        const uint64_t data_bytes = static_cast<uint64_t>(meta.row_count) * meta.elem_bytes;
        val_off = static_cast<uint32_t>((16ULL + data_bytes + 7ULL) & ~7ULL);
        const uint8_t *p = data + static_cast<uint64_t>(row_in_rg) * meta.elem_bytes;
        if (meta.elem_bytes == 1u) raw = p[0];
        else if (meta.elem_bytes == 2u) raw = static_cast<uint64_t>(p[0]) | (static_cast<uint64_t>(p[1]) << 8u);
        else if (meta.elem_bytes == 4u) raw = ReadU32LeDev(p);
        else raw = ReadU64LeDev(p);
    } else {
        // TZDB_INNER_FOR_BP: 24-byte TzdbInnerForBpHeader + bitpacked offsets.
        const int64_t base_val = static_cast<int64_t>(ReadU64LeDev(col_base));
        const uint32_t bit_width = ReadU32LeDev(col_base + 8u);
        const uint32_t n_rows = ReadU32LeDev(col_base + 12u);
        const uint8_t *packed = col_base + 24u;
        const uint64_t delta = UnpackBitpackedU64Dev(packed, row_in_rg, bit_width);
        raw = static_cast<uint64_t>(base_val) + delta;
        const uint64_t packed_bytes =
            (bit_width == 0u) ? 0ULL
            : ((bit_width <= 32u)
                   ? (((static_cast<uint64_t>(n_rows) * bit_width + 31ULL) / 32ULL) * 4ULL)
                   : (((static_cast<uint64_t>(n_rows) * bit_width + 63ULL) / 64ULL) * 8ULL));
        val_off = static_cast<uint32_t>((24ULL + packed_bytes + 7ULL) & ~7ULL);
    }

    if (meta.validity_mode == TZDB_VAL_BITMASK) {
        const uint64_t word = ReadU64LeDev(col_base + val_off + (static_cast<uint64_t>(row_in_rg >> 6u) * 8ULL));
        if (((word >> (row_in_rg & 63u)) & 1ULL) == 0ULL) return false;
    }

    if (meta.is_floating != 0u) {
        if (meta.elem_bytes == 4u) {
            const float fv32 =
                tenzza::common::semantics::BitsToFloat(static_cast<uint32_t>(raw));
            const float cf32 = tenzza::common::semantics::CanonicalizeF32(fv32);
            f64_out = static_cast<double>(fv32);
            i64_out = static_cast<int64_t>(
                static_cast<uint64_t>(tenzza::common::semantics::FloatToBits(cf32)));
        } else {
            const double fv64 = tenzza::common::semantics::BitsToDouble(raw);
            const double cf64 = tenzza::common::semantics::CanonicalizeF64(fv64);
            f64_out = fv64;
            i64_out = static_cast<int64_t>(tenzza::common::semantics::DoubleToBits(cf64));
        }
    } else {
        i64_out = NarrowSignExtend(raw, meta.elem_bytes, meta.is_signed);
        f64_out = static_cast<double>(i64_out);
    }
    return true;
}

// Decodes 1 row from a loaded Sub-Page payload slot (supports CONTIGUOUS_INNER and WHOLE_RG).
__device__ __forceinline__ bool DecodePayloadValue(const uint8_t *col_base,
                                                   const DeviceChunkColMeta &meta,
                                                   uint32_t sp_local,
                                                   uint32_t sp_row_start,
                                                   uint32_t row_in_sp,
                                                   int64_t &i64_out,
                                                   double &f64_out) {
    if (meta.validity_mode == TZDB_VAL_ALL_NULL) return false;
    if (meta.layout_kind == TZDB_SP_LAYOUT_WHOLE_RG) {
        return DecodeRgFilterValue(col_base, meta, sp_row_start + row_in_sp, i64_out, f64_out);
    }

    // TZDB_SP_LAYOUT_CONTIGUOUS_INNER:
    const uint64_t sp_data_bytes =
        static_cast<uint64_t>(meta.sp_offsets[sp_local + 1u] - meta.sp_offsets[sp_local]);
    uint64_t raw = 0ULL;
    uint64_t val_off = 0ULL;

    if (meta.inner_codec == TZDB_INNER_RAW_FIXED) {
        val_off = (sp_data_bytes + 7ULL) & ~7ULL;
        const uint8_t *p = col_base + static_cast<uint64_t>(row_in_sp) * meta.elem_bytes;
        if (meta.elem_bytes == 1u) raw = p[0];
        else if (meta.elem_bytes == 2u) raw = static_cast<uint64_t>(p[0]) | (static_cast<uint64_t>(p[1]) << 8u);
        else if (meta.elem_bytes == 4u) raw = ReadU32LeDev(p);
        else raw = ReadU64LeDev(p);
    } else {
        // Host Proxy prepended 24B TzdbInnerForBpHeader at col_base[0..23], data at [24..].
        const int64_t base_val = static_cast<int64_t>(ReadU64LeDev(col_base));
        const uint32_t bit_width = ReadU32LeDev(col_base + 8u);
        const uint8_t *packed = col_base + 24u;
        const uint64_t delta = UnpackBitpackedU64Dev(packed, row_in_sp, bit_width);
        raw = static_cast<uint64_t>(base_val) + delta;
        val_off = (24ULL + sp_data_bytes + 7ULL) & ~7ULL;
    }

    if (meta.validity_mode == TZDB_VAL_BITMASK) {
        const uint64_t word = ReadU64LeDev(col_base + val_off + (static_cast<uint64_t>(row_in_sp >> 6u) * 8ULL));
        if (((word >> (row_in_sp & 63u)) & 1ULL) == 0ULL) return false;
    }

    if (meta.is_floating != 0u) {
        if (meta.elem_bytes == 4u) {
            const float fv32 =
                tenzza::common::semantics::BitsToFloat(static_cast<uint32_t>(raw));
            const float cf32 = tenzza::common::semantics::CanonicalizeF32(fv32);
            f64_out = static_cast<double>(fv32);
            i64_out = static_cast<int64_t>(
                static_cast<uint64_t>(tenzza::common::semantics::FloatToBits(cf32)));
        } else {
            const double fv64 = tenzza::common::semantics::BitsToDouble(raw);
            const double cf64 = tenzza::common::semantics::CanonicalizeF64(fv64);
            f64_out = fv64;
            i64_out = static_cast<int64_t>(tenzza::common::semantics::DoubleToBits(cf64));
        }
    } else {
        i64_out = NarrowSignExtend(raw, meta.elem_bytes, meta.is_signed);
        f64_out = static_cast<double>(i64_out);
    }
    return true;
}

__device__ __forceinline__ bool EvalPredicateRow(const DevicePredSpec &pred, bool valid,
                                                 int64_t iv, double fv,
                                                 const int64_t *in_set_pool) {
    if (pred.op == TENZZA_GPUSCHED_PRED_IS_NULL) return !valid;
    if (pred.op == TENZZA_GPUSCHED_PRED_IS_NOT_NULL) return valid;
    if (!valid) return false;

    const bool is_float = (pred.flags & 1u) != 0u;
    const bool is_uns = (pred.flags & 2u) != 0u;
    if (is_float) {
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
    if (is_uns) {
        const uint64_t uv = static_cast<uint64_t>(iv);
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
                    if (uv == static_cast<uint64_t>(in_set_pool[pred.in_set_offset + i])) return true;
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
                if (iv == in_set_pool[pred.in_set_offset + i]) return true;
            }
            return false;
        default: return false;
    }
}

__device__ __forceinline__ bool RgZoneMapMayMatch(const ScanAggKernelState *st, uint32_t rg) {
    for (uint32_t p = 0u; p < st->num_preds; ++p) {
        const DevicePredSpec &pred = st->preds[p];
        const DeviceChunkColMeta &m = st->filter_metas[pred.col_slot * st->num_rgs + rg];
        if (pred.op == TENZZA_GPUSCHED_PRED_IS_NULL) {
            if (m.validity_mode == TZDB_VAL_ALL_VALID) return false;
            if (m.has_zone_map != 0u && m.null_count == 0ULL) return false;
            continue;
        }
        if (m.validity_mode == TZDB_VAL_ALL_NULL) return false;
        if (m.has_zone_map != 0u && m.null_count >= m.row_count) return false;
        if (pred.op == TENZZA_GPUSCHED_PRED_IS_NOT_NULL) continue;
        if (m.has_zone_map == 0u) continue;

        const bool is_float = (pred.flags & 1u) != 0u;
        const bool is_uns = (pred.flags & 2u) != 0u;
        if (is_float) {
            if (tenzza::common::semantics::IsNaNF64(m.min_f64) ||
                tenzza::common::semantics::IsNaNF64(m.max_f64) ||
                tenzza::common::semantics::IsNaNF64(pred.lo_f64) ||
                (pred.op == TENZZA_GPUSCHED_PRED_BETWEEN &&
                 tenzza::common::semantics::IsNaNF64(pred.hi_f64))) {
                continue;
            }
            const uint64_t mnk = tenzza::common::semantics::DoubleTotalOrderKey(m.min_f64);
            const uint64_t mxk = tenzza::common::semantics::DoubleTotalOrderKey(m.max_f64);
            const uint64_t lok = tenzza::common::semantics::DoubleTotalOrderKey(pred.lo_f64);
            const uint64_t hik = tenzza::common::semantics::DoubleTotalOrderKey(pred.hi_f64);
            if (pred.op == TENZZA_GPUSCHED_PRED_EQ && (lok < mnk || lok > mxk)) return false;
            if (pred.op == TENZZA_GPUSCHED_PRED_LT && mnk >= lok) return false;
            if (pred.op == TENZZA_GPUSCHED_PRED_LE && mnk > lok) return false;
            if (pred.op == TENZZA_GPUSCHED_PRED_GT && mxk <= lok) return false;
            if (pred.op == TENZZA_GPUSCHED_PRED_GE && mxk < lok) return false;
            if (pred.op == TENZZA_GPUSCHED_PRED_BETWEEN && (mxk < lok || mnk > hik)) return false;
        } else if (is_uns) {
            const uint64_t mn = static_cast<uint64_t>(m.min_i64);
            const uint64_t mx = static_cast<uint64_t>(m.max_i64);
            const uint64_t lo = static_cast<uint64_t>(pred.lo_i64);
            const uint64_t hi = static_cast<uint64_t>(pred.hi_i64);
            if (pred.op == TENZZA_GPUSCHED_PRED_EQ && (lo < mn || lo > mx)) return false;
            if (pred.op == TENZZA_GPUSCHED_PRED_LT && mn >= lo) return false;
            if (pred.op == TENZZA_GPUSCHED_PRED_LE && mn > lo) return false;
            if (pred.op == TENZZA_GPUSCHED_PRED_GT && mx <= lo) return false;
            if (pred.op == TENZZA_GPUSCHED_PRED_GE && mx < lo) return false;
            if (pred.op == TENZZA_GPUSCHED_PRED_BETWEEN && (mx < lo || mn > hi)) return false;
        } else {
            if (pred.op == TENZZA_GPUSCHED_PRED_EQ && (pred.lo_i64 < m.min_i64 || pred.lo_i64 > m.max_i64)) return false;
            if (pred.op == TENZZA_GPUSCHED_PRED_LT && m.min_i64 >= pred.lo_i64) return false;
            if (pred.op == TENZZA_GPUSCHED_PRED_LE && m.min_i64 > pred.lo_i64) return false;
            if (pred.op == TENZZA_GPUSCHED_PRED_GT && m.max_i64 <= pred.lo_i64) return false;
            if (pred.op == TENZZA_GPUSCHED_PRED_GE && m.max_i64 < pred.lo_i64) return false;
            if (pred.op == TENZZA_GPUSCHED_PRED_BETWEEN && (m.max_i64 < pred.lo_i64 || m.min_i64 > pred.hi_i64)) return false;
        }
    }
    return true;
}

__device__ __forceinline__ uint64_t Mix64Dev(uint64_t x) {
    x ^= x >> 30u;
    x *= 0xBF58476D1CE4E5B9ULL;
    x ^= x >> 27u;
    x *= 0x94D049BB133111EBULL;
    return x ^ (x >> 31u);
}

__device__ __forceinline__ uint64_t HashGroupKey(const int64_t keys[kMaxGroupKeys],
                                                 uint32_t valid_mask, uint32_t num_keys) {
    uint64_t h = Mix64Dev(static_cast<uint64_t>(valid_mask) ^ 0x9E3779B97F4A7C15ULL);
    for (uint32_t k = 0u; k < num_keys; ++k) {
        h ^= Mix64Dev(static_cast<uint64_t>(keys[k]) + (static_cast<uint64_t>(k) + 1ULL) * 0xBF58476D1CE4E5B9ULL);
        h = Mix64Dev(h);
    }
    return h;
}

__device__ __forceinline__ uint32_t FindOrInsertGroup(ScanAggKernelState *st,
                                                      const int64_t keys[kMaxGroupKeys],
                                                      uint32_t valid_mask) {
    if (st->num_group_keys == 0u) return 0u;
    const uint64_t h = HashGroupKey(keys, valid_mask, st->num_group_keys);
    uint32_t probe = 0u;
    bool done = false;
    uint32_t found_slot = kQueueEmptySentinel;
    // Lockstep-safe for ROCm wave32/wave64 & CUDA: zero early return/continue in loop,
    // so any lane winning CAS unconditionally publishes keys + state=2u before loop back.
    while (!done && probe < st->ht_cap) {
        const uint32_t slot = (static_cast<uint32_t>(h) + probe) & st->ht_mask;
        GroupHashSlot *gs = &st->ht_slots[slot];
        const uint32_t cur = tenzza_dev_atomic_load_u32(&gs->state);
        if (cur == 2u) {
            bool eq = (gs->key_valid_mask == valid_mask);
            for (uint32_t k = 0u; eq && k < st->num_group_keys; ++k) {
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
                for (uint32_t k = 0u; k < st->num_group_keys; ++k) {
                    gs->keys[k] = keys[k];
                }
                __threadfence();
                tenzza_dev_atomic_store_u32(&gs->state, 2u);
                const uint32_t prev_cnt = atomicAdd(&st->num_groups_inserted, 1u);
                if (prev_cnt + 1u > st->max_groups) {
                    tenzza_dev_atomic_store_u32(&st->group_overflow, 1u);
                }
                found_slot = slot;
                done = true;
            }
        }
    }
    if (!done) {
        tenzza_dev_atomic_store_u32(&st->group_overflow, 1u);
    }
    return found_slot;
}

__device__ __forceinline__ void AtomicAddF64(uint64_t *addr, double val) {
    unsigned long long *uaddr = reinterpret_cast<unsigned long long *>(addr);
    unsigned long long old_val = *uaddr;
    unsigned long long assumed = 0ULL;
    do {
        assumed = old_val;
        const double next = tenzza::common::semantics::CanonicalizeNaNF64(
            tenzza::common::semantics::BitsToDouble(static_cast<uint64_t>(assumed)) + val);
        const uint64_t next_bits = tenzza::common::semantics::DoubleToBits(next);
        old_val = atomicCAS(uaddr, assumed, static_cast<unsigned long long>(next_bits));
    } while (assumed != old_val);
}

__device__ __forceinline__ void AtomicMinI64(uint64_t *addr, int64_t val) {
    unsigned long long *uaddr = reinterpret_cast<unsigned long long *>(addr);
    unsigned long long old_val = *uaddr;
    while (val < static_cast<int64_t>(old_val)) {
        const unsigned long long assumed = old_val;
        old_val = atomicCAS(uaddr, assumed, static_cast<unsigned long long>(val));
        if (old_val == assumed) break;
    }
}

__device__ __forceinline__ void AtomicMaxI64(uint64_t *addr, int64_t val) {
    unsigned long long *uaddr = reinterpret_cast<unsigned long long *>(addr);
    unsigned long long old_val = *uaddr;
    while (val > static_cast<int64_t>(old_val)) {
        const unsigned long long assumed = old_val;
        old_val = atomicCAS(uaddr, assumed, static_cast<unsigned long long>(val));
        if (old_val == assumed) break;
    }
}

__device__ __forceinline__ void AtomicMinMaxF64(uint64_t *addr, double val, bool is_max) {
    const double canon = tenzza::common::semantics::CanonicalizeNaNF64(val);
    const uint64_t new_bits = tenzza::common::semantics::DoubleToBits(canon);
    const uint64_t new_key = tenzza::common::semantics::DoubleSignPreservingOrderKey(canon);
    unsigned long long *uaddr = reinterpret_cast<unsigned long long *>(addr);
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

__device__ __forceinline__ bool IssueSubPagePayloadSqes(ScanAggKernelState *st,
                                                        MappedRingHeader *hdr,
                                                        GpuIoSqEntry *sq,
                                                        uint32_t sp_id,
                                                        uint32_t pslot,
                                                        const volatile uint32_t *d_cancel_flag) {
    const uint32_t rg = st->sp_slots[sp_id].rg_idx;
    const uint32_t sp_local = st->sp_slots[sp_id].sp_local;
    const uint32_t sp_rows = st->sp_slots[sp_id].sp_rows;
    const uint32_t P = st->num_payload_cols;

    st->sp_slots[sp_id].payload_slot = pslot;
    st->sp_slots[sp_id].pin_refcnt = 1u;
    st->sp_slots[sp_id].cols_pending = P;
    st->sp_slots[sp_id].state = SP_STATE_IN_FLIGHT;
    atomicAdd(&st->sq_inflight_payload, P);
    atomicAdd(&st->stat_subpages_read, 1ULL);

    const uint64_t slot_base =
        reinterpret_cast<uint64_t>(st->payload_pool + static_cast<uint64_t>(pslot) * st->payload_slot_stride);

    for (uint32_t pc = 0u; pc < P; ++pc) {
        const DeviceChunkColMeta &m = st->payload_metas[pc * st->num_rgs + rg];
        const uint64_t dst = slot_base + m.slot_byte_off;
        uint64_t foff = m.file_offset;
        uint64_t flen = m.compressed_bytes;
        uint64_t aux_off = 0ULL;
        uint32_t aux_len = 0u;
        uint32_t flags = 0u;

        if (m.layout_kind == TZDB_SP_LAYOUT_CONTIGUOUS_INNER) {
            foff = m.file_offset + m.sp_offsets[sp_local];
            flen = static_cast<uint64_t>(m.sp_offsets[sp_local + 1u] - m.sp_offsets[sp_local]);
            flags |= kSqFlagCoalescable;
            if (m.inner_codec == TZDB_INNER_FOR_BP) {
                flags |= kSqFlagPrependForBpHeader;
            }
            if (m.validity_mode == TZDB_VAL_BITMASK && m.valid_bytes > 0u) {
                const uint32_t sp_val_byte_off = (sp_local * static_cast<uint32_t>(m.rows_per_sp)) / 8u;
                aux_off = m.file_offset + m.valid_offset + sp_val_byte_off;
                aux_len = ((sp_rows + 63u) / 64u) * 8u;
                flags |= kSqFlagHasValidSpan;
            }
        }
        if (!EmitSqEntry(st, hdr, sq, OP_READ_SUBPAGE, sp_id, pslot, m.fd, pc, foff, flen, dst,
                         aux_off, aux_len, flags, d_cancel_flag)) {
            return false;
        }
    }
    return true;
}

// ---------------- Wave-Sliced Persistent Worker Kernel ----------------
// Each invocation executes for up to `wave_max_cycles` (~1-5 ms per wave) OR exits
// immediately once no ready work remains or abort/cancel trips. Every CTA reaches
// every __syncthreads() uniformly (zero divergent barriers).
__global__ void ScanAggWaveWorkerKernel(ScanAggKernelState *st,
                                        MappedRingHeader *hdr,
                                        GpuIoSqEntry *sq,
                                        GpuIoCqEntry *cq,
                                        const volatile uint32_t *d_cancel_flag,
                                        uint64_t wave_max_cycles) {
    const uint32_t tid = threadIdx.x;
    const uint64_t wave_t0 = clock64();

    __shared__ uint32_t s_task_kind; // 0=exit, 1=payload_sp, 2=filter_rg
    __shared__ uint32_t s_item_id;
    __shared__ uint32_t s_sp_popcnt[TZDB_SUBPAGES_PER_RG];

    if (blockIdx.x == 0u && tid == 0u) {
        atomicAdd(&st->stat_waves_executed, 1ULL);
    }

    while (true) {
        if (tid == 0u) {
            s_task_kind = 0u;
            s_item_id = 0u;

            if (DeviceAbortTripped(hdr, d_cancel_flag, st)) {
                tenzza_dev_atomic_store_u32(&st->device_abort_seen, 1u);
            } else {
                // Step A: Drain completed CQEs from Host Proxy into GPU ready queues.
                for (int d = 0; d < 16; ++d) {
                    if (DeviceAbortTripped(hdr, d_cancel_flag, st)) break;
                    const uint32_t cqh = tenzza_dev_atomic_load_u32(&st->cq_head);
                    const uint32_t cqt = tenzza_sys_atomic_load_u32(&hdr->cq_tail);
                    if (cqh == cqt) break;
                    if (atomicCAS(&st->cq_head, cqh, cqh + 1u) == cqh) {
                        const uint32_t idx = cqh & hdr->ring_mask;
                        uint32_t cstatus = CQ_STATUS_PENDING;
                        while ((cstatus = tenzza_sys_atomic_load_u32(&cq[idx].status)) ==
                               CQ_STATUS_PENDING) {
                            if (DeviceAbortTripped(hdr, d_cancel_flag, st)) break;
                        }
                        if (cstatus == CQ_STATUS_PENDING) {
                            tenzza_dev_atomic_store_u32(&st->device_abort_seen, 1u);
                            break;
                        }
                        const uint32_t op = cq[idx].opcode;
                        const uint32_t item = cq[idx].item_id;
                        tenzza_sys_atomic_store_u32(&cq[idx].status, CQ_STATUS_PENDING);

                        if (cstatus != CQ_STATUS_OK) {
                            tenzza_dev_atomic_store_u32(&st->device_abort_seen, 1u);
                            break;
                        }
                        if (op == OP_READ_RG) {
                            atomicSub(&st->sq_inflight_filter, 1u);
                            const uint32_t prev =
                                tenzza_dev_atomic_sub_u32(&st->rg_slots[item].cols_pending, 1u);
                            if (prev == 1u) {
                                st->rg_slots[item].state = RG_STATE_READY;
                                (void)DevQueuePush(&st->ready_filter_q, item, hdr, d_cancel_flag, st);
                            }
                        } else if (op == OP_READ_SUBPAGE) {
                            atomicSub(&st->sq_inflight_payload, 1u);
                            const uint32_t prev =
                                tenzza_dev_atomic_sub_u32(&st->sp_slots[item].cols_pending, 1u);
                            if (prev == 1u) {
                                st->sp_slots[item].state = SP_STATE_READY;
                                (void)DevQueuePush(&st->ready_payload_q, item, hdr, d_cancel_flag, st);
                            }
                        }
                    }
                }

                // Step B: Promote deferred sub-pages when payload slots and SQ space are available.
                if (!DeviceAbortTripped(hdr, d_cancel_flag, st) && st->num_payload_cols > 0u) {
                    for (int p = 0; p < 8; ++p) {
                        if (tenzza_dev_atomic_load_u32(&st->sq_inflight_payload) + st->num_payload_cols >
                            st->max_inflight_payload) {
                            break;
                        }
                        const uint32_t pending_sq =
                            tenzza_dev_atomic_load_u32(&st->dev_sq_tail) -
                            tenzza_sys_atomic_load_u32(&hdr->sq_head);
                        if (pending_sq + st->num_payload_cols + 16u >= hdr->ring_capacity) break;

                        uint32_t sp_id = 0u;
                        if (!DevQueueTryPop(&st->deferred_sp_q, sp_id, hdr, d_cancel_flag, st)) break;
                        uint32_t pslot = 0u;
                        if (DevQueueTryPop(&st->free_payload_q, pslot, hdr, d_cancel_flag, st)) {
                            if (!IssueSubPagePayloadSqes(st, hdr, sq, sp_id, pslot, d_cancel_flag)) {
                                break;
                            }
                        } else {
                            (void)DevQueuePush(&st->deferred_sp_q, sp_id, hdr, d_cancel_flag, st);
                            break;
                        }
                    }
                }

                // Step C: Prefetch Filter RGs (or schedule filter-free RGs) up to bounded concurrency.
                if (!DeviceAbortTripped(hdr, d_cancel_flag, st)) {
                    for (int r = 0; r < 4; ++r) {
                        const uint32_t F = st->num_filter_cols;
                        if (F == 0u) {
                            const uint32_t rg = atomicAdd(&st->next_rg_to_issue, 1u);
                            if (rg >= st->num_rgs) break;
                            st->rg_slots[rg].state = RG_STATE_READY;
                            (void)DevQueuePush(&st->ready_filter_q, rg, hdr, d_cancel_flag, st);
                            continue;
                        }
                        if (tenzza_dev_atomic_load_u32(&st->sq_inflight_filter) + F >
                            st->max_inflight_filter) {
                            break;
                        }
                        const uint32_t pending_sq =
                            tenzza_dev_atomic_load_u32(&st->dev_sq_tail) -
                            tenzza_sys_atomic_load_u32(&hdr->sq_head);
                        if (pending_sq + F + 16u >= hdr->ring_capacity) break;

                        if (tenzza_dev_atomic_load_u32(&st->next_rg_to_issue) >= st->num_rgs) {
                            break;
                        }
                        uint32_t fslot = 0u;
                        if (!DevQueueTryPop(&st->free_filter_q, fslot, hdr, d_cancel_flag, st)) break;
                        const uint32_t rg = atomicAdd(&st->next_rg_to_issue, 1u);
                        if (rg >= st->num_rgs) {
                            (void)DevQueuePush(&st->free_filter_q, fslot, hdr, d_cancel_flag, st);
                            break;
                        }
                        if (!RgZoneMapMayMatch(st, rg)) {
                            const uint32_t nsp = st->rg_slots[rg].num_subpages;
                            const uint32_t sp0 = st->rg_slots[rg].sp_base_id;
                            for (uint32_t s = 0u; s < nsp; ++s) {
                                st->sp_slots[sp0 + s].state = SP_STATE_DONE;
                            }
                            st->rg_slots[rg].state = RG_STATE_DONE;
                            atomicAdd(&st->stat_subpages_skipped, static_cast<unsigned long long>(nsp));
                            atomicAdd(&st->rgs_finished, 1u);
                            (void)DevQueuePush(&st->free_filter_q, fslot, hdr, d_cancel_flag, st);
                            continue;
                        }

                        st->rg_slots[rg].filter_slot = fslot;
                        st->rg_slots[rg].pin_refcnt = 1u;
                        st->rg_slots[rg].cols_pending = F;
                        st->rg_slots[rg].state = RG_STATE_IN_FLIGHT;
                        atomicAdd(&st->sq_inflight_filter, F);

                        const uint64_t slot_base = reinterpret_cast<uint64_t>(
                            st->filter_pool + static_cast<uint64_t>(fslot) * st->filter_slot_stride);
                        bool ok_emit = true;
                        for (uint32_t fc = 0u; fc < F; ++fc) {
                            const DeviceChunkColMeta &m = st->filter_metas[fc * st->num_rgs + rg];
                            if (!EmitSqEntry(st, hdr, sq, OP_READ_RG, rg, fslot, m.fd, fc,
                                             m.file_offset, m.compressed_bytes,
                                             slot_base + m.slot_byte_off, 0ULL, 0u, 0u,
                                             d_cancel_flag)) {
                                ok_emit = false;
                                break;
                            }
                        }
                        if (!ok_emit) break;
                    }
                }

                // Step D: Pick next ready compute task if within wave time-slice budget.
                const bool time_up = (clock64() - wave_t0) >= wave_max_cycles;
                if (!time_up && !DeviceAbortTripped(hdr, d_cancel_flag, st)) {
                    uint32_t item = 0u;
                    // Drain ready payload sub-pages first so VRAM slots recycle rapidly.
                    if (DevQueueTryPop(&st->ready_payload_q, item, hdr, d_cancel_flag, st)) {
                        s_task_kind = 1u;
                        s_item_id = item;
                    } else if (DevQueueTryPop(&st->ready_filter_q, item, hdr, d_cancel_flag, st)) {
                        s_task_kind = 2u;
                        s_item_id = item;
                    }
                }
            }
        }
        __syncthreads();

        if (s_task_kind == 0u) {
            break;
        }

        if (s_task_kind == 1u) {
            // ---------- Payload Sub-Page Decode & Grouped/Ungrouped Aggregation ----------
            const uint32_t sp_id = s_item_id;
            const DeviceSubPageSlot sp_info = st->sp_slots[sp_id];
            const uint32_t rg = sp_info.rg_idx;
            const uint32_t sp_local = sp_info.sp_local;
            const uint32_t sp_rows = sp_info.sp_rows;
            const uint32_t pslot = sp_info.payload_slot;
            const uint8_t *slot_base =
                st->payload_pool + static_cast<uint64_t>(pslot) * st->payload_slot_stride;
            const uint64_t *mask =
                st->sp_bitmasks + static_cast<uint64_t>(sp_id) * st->words_per_sp;

            for (uint32_t r = tid; r < sp_rows; r += blockDim.x) {
                if (((mask[r >> 6u] >> (r & 63u)) & 1ULL) == 0ULL) continue;

                int64_t gkeys[kMaxGroupKeys] = {0LL, 0LL, 0LL, 0LL};
                uint32_t gvalid_mask = 0u;
                for (uint32_t k = 0u; k < st->num_group_keys; ++k) {
                    const uint32_t pc = st->group_key_payload_slots[k];
                    const DeviceChunkColMeta &m = st->payload_metas[pc * st->num_rgs + rg];
                    int64_t kv = 0LL;
                    double kfv = 0.0;
                    if (DecodePayloadValue(slot_base + m.slot_byte_off, m, sp_local,
                                           sp_info.sp_row_start, r, kv, kfv)) {
                        gkeys[k] = kv;
                        gvalid_mask |= (1u << k);
                    }
                }

                const uint32_t gslot = FindOrInsertGroup(st, gkeys, gvalid_mask);
                if (gslot == kQueueEmptySentinel) continue;

                for (uint32_t a = 0u; a < st->num_aggs; ++a) {
                    const DeviceAggSpec &agg = st->aggs[a];
                    const uint32_t idx = a * st->ht_cap + gslot;
                    if (agg.agg_op == TENZZA_GPUSCHED_AGG_COUNT_STAR) {
                        atomicAdd(reinterpret_cast<unsigned long long *>(&st->agg_lo[idx]), 1ULL);
                        continue;
                    }
                    const DeviceChunkColMeta &m =
                        st->payload_metas[agg.payload_col_slot * st->num_rgs + rg];
                    int64_t iv = 0LL;
                    double fv = 0.0;
                    const bool valid = DecodePayloadValue(slot_base + m.slot_byte_off, m, sp_local,
                                                          sp_info.sp_row_start, r, iv, fv);
                    if (!valid) continue;

                    switch (agg.agg_op) {
                        case TENZZA_GPUSCHED_AGG_COUNT_COL:
                            atomicAdd(reinterpret_cast<unsigned long long *>(&st->agg_lo[idx]), 1ULL);
                            break;
                        case TENZZA_GPUSCHED_AGG_SUM_I128: {
                            const uint64_t lo_add = static_cast<uint64_t>(iv);
                            const int64_t hi_add =
                                (m.is_signed != 0u && iv < 0LL) ? -1LL : 0LL;
                            const unsigned long long old_lo = atomicAdd(
                                reinterpret_cast<unsigned long long *>(&st->agg_lo[idx]),
                                static_cast<unsigned long long>(lo_add));
                            const int64_t carry =
                                (static_cast<uint64_t>(old_lo) + lo_add < static_cast<uint64_t>(old_lo))
                                    ? 1LL
                                    : 0LL;
                            const int64_t hi_delta = hi_add + carry;
                            if (hi_delta != 0LL) {
                                atomicAdd(reinterpret_cast<unsigned long long *>(&st->agg_hi[idx]),
                                          static_cast<unsigned long long>(hi_delta));
                            }
                            atomicAdd(&st->agg_non_null[idx], 1u);
                            break;
                        }
                        case TENZZA_GPUSCHED_AGG_SUM_F64:
                            AtomicAddF64(&st->agg_lo[idx], fv);
                            atomicAdd(&st->agg_non_null[idx], 1u);
                            break;
                        case TENZZA_GPUSCHED_AGG_MIN_I64:
                            AtomicMinI64(&st->agg_lo[idx], iv);
                            atomicAdd(&st->agg_non_null[idx], 1u);
                            break;
                        case TENZZA_GPUSCHED_AGG_MAX_I64:
                            AtomicMaxI64(&st->agg_lo[idx], iv);
                            atomicAdd(&st->agg_non_null[idx], 1u);
                            break;
                        case TENZZA_GPUSCHED_AGG_MIN_F64:
                            AtomicMinMaxF64(&st->agg_lo[idx], fv, false);
                            atomicAdd(&st->agg_non_null[idx], 1u);
                            break;
                        case TENZZA_GPUSCHED_AGG_MAX_F64:
                            AtomicMinMaxF64(&st->agg_lo[idx], fv, true);
                            atomicAdd(&st->agg_non_null[idx], 1u);
                            break;
                        default:
                            break;
                    }
                }
            }
            __syncthreads();

            if (tid == 0u) {
                st->sp_slots[sp_id].pin_refcnt = 0u;
                st->sp_slots[sp_id].state = SP_STATE_DONE;
                (void)DevQueuePush(&st->free_payload_q, pslot, hdr, d_cancel_flag, st);
                atomicAdd(&st->sps_finished, 1u);
            }
            __syncthreads();
        } else if (s_task_kind == 2u) {
            // ---------- Filter RG Decode & 16-Way Sub-Page Popcount Pruning ----------
            const uint32_t rg = s_item_id;
            const DeviceRgSlot rg_info = st->rg_slots[rg];
            const uint8_t *fslot_base =
                (st->num_filter_cols > 0u)
                    ? (st->filter_pool + static_cast<uint64_t>(rg_info.filter_slot) * st->filter_slot_stride)
                    : nullptr;

            if (tid < TZDB_SUBPAGES_PER_RG) {
                s_sp_popcnt[tid] = 0u;
            }
            __syncthreads();

            const uint32_t nsp = rg_info.num_subpages;
            const uint32_t words_per_sp = st->words_per_sp;
            const uint32_t total_words = nsp * words_per_sp;

            for (uint32_t widx = tid; widx < total_words; widx += blockDim.x) {
                const uint32_t sp_local = widx / words_per_sp;
                const uint32_t w_local = widx - sp_local * words_per_sp;
                const uint32_t sp_id = rg_info.sp_base_id + sp_local;
                const uint32_t sp_rows = st->sp_slots[sp_id].sp_rows;
                const uint32_t sp_row0 = st->sp_slots[sp_id].sp_row_start;
                const uint32_t local_row0 = w_local * 64u;

                uint64_t mask_word = 0ULL;
                if (local_row0 < sp_rows) {
                    const uint32_t limit =
                        (sp_rows - local_row0 < 64u) ? (sp_rows - local_row0) : 64u;
                    if (st->num_preds == 0u) {
                        mask_word = (limit == 64u) ? ~0ULL : ((1ULL << limit) - 1ULL);
                    } else {
                        for (uint32_t b = 0u; b < limit; ++b) {
                            const uint32_t row_in_rg = sp_row0 + local_row0 + b;
                            bool match = true;
                            for (uint32_t p = 0u; p < st->num_preds; ++p) {
                                const DevicePredSpec &pred = st->preds[p];
                                const DeviceChunkColMeta &fm =
                                    st->filter_metas[pred.col_slot * st->num_rgs + rg];
                                int64_t iv = 0LL;
                                double fv = 0.0;
                                const bool v = DecodeRgFilterValue(fslot_base + fm.slot_byte_off,
                                                                   fm, row_in_rg, iv, fv);
                                if (!EvalPredicateRow(pred, v, iv, fv, st->in_set_pool)) {
                                    match = false;
                                    break;
                                }
                            }
                            if (match) mask_word |= (1ULL << b);
                        }
                    }
                }

                st->sp_bitmasks[static_cast<uint64_t>(sp_id) * words_per_sp + w_local] = mask_word;
                if (mask_word != 0ULL) {
                    atomicAdd(&s_sp_popcnt[sp_local], static_cast<uint32_t>(__popcll(mask_word)));
                }
            }
            __syncthreads();

            if (tid == 0u) {
                if (st->num_filter_cols > 0u) {
                    st->rg_slots[rg].pin_refcnt = 0u;
                    (void)DevQueuePush(&st->free_filter_q, rg_info.filter_slot, hdr, d_cancel_flag, st);
                }

                unsigned long long rg_matches = 0ULL;
                for (uint32_t sp_local = 0u; sp_local < nsp; ++sp_local) {
                    const uint32_t sp_id = rg_info.sp_base_id + sp_local;
                    const uint32_t pc = s_sp_popcnt[sp_local];
                    st->sp_slots[sp_id].surv_popcnt = pc;
                    rg_matches += static_cast<unsigned long long>(pc);

                    if (pc == 0u) {
                        st->sp_slots[sp_id].state = SP_STATE_DONE;
                        atomicAdd(&st->stat_subpages_skipped, 1ULL);
                        continue;
                    }

                    if (st->num_payload_cols == 0u && st->num_group_keys == 0u) {
                        // Pure COUNT(*) with zero payload columns: accumulate directly, 0 payload I/O.
                        for (uint32_t a = 0u; a < st->num_aggs; ++a) {
                            if (st->aggs[a].agg_op == TENZZA_GPUSCHED_AGG_COUNT_STAR) {
                                atomicAdd(reinterpret_cast<unsigned long long *>(&st->agg_lo[a * st->ht_cap]),
                                          static_cast<unsigned long long>(pc));
                            }
                        }
                        st->sp_slots[sp_id].state = SP_STATE_DONE;
                        continue;
                    }

                    atomicAdd(&st->sps_scheduled, 1u);
                    uint32_t pslot = 0u;
                    const uint32_t pending_sq =
                        tenzza_dev_atomic_load_u32(&st->dev_sq_tail) -
                        tenzza_sys_atomic_load_u32(&hdr->sq_head);
                    if (!DeviceAbortTripped(hdr, d_cancel_flag, st) &&
                        tenzza_dev_atomic_load_u32(&st->sq_inflight_payload) + st->num_payload_cols <=
                            st->max_inflight_payload &&
                        pending_sq + st->num_payload_cols + 16u < hdr->ring_capacity &&
                        DevQueueTryPop(&st->free_payload_q, pslot, hdr, d_cancel_flag, st)) {
                        (void)IssueSubPagePayloadSqes(st, hdr, sq, sp_id, pslot, d_cancel_flag);
                    } else {
                        st->sp_slots[sp_id].state = SP_STATE_DEFERRED;
                        (void)DevQueuePush(&st->deferred_sp_q, sp_id, hdr, d_cancel_flag, st);
                    }
                }

                if (rg_matches > 0ULL) {
                    atomicAdd(&st->stat_matched_rows, rg_matches);
                }
                st->rg_slots[rg].state = RG_STATE_DONE;
                atomicAdd(&st->rgs_finished, 1u);
            }
            __syncthreads();
        }
    }
}

// ---------------- Scheduler Instance Registry ----------------

struct SchedulerInstance {
    int32_t device_id = 0;
    TenzzaGpuSchedulerConfig cfg{};
    HostIoProxy proxy;
    hipStream_t s_comp = nullptr;
    hipEvent_t wave_ev = nullptr;
    std::mutex exec_mu;
    std::mutex stats_mu;
    TenzzaGpuSchedulerStats last_stats{};

    ~SchedulerInstance() {
        proxy.Shutdown();
        tenzza::runtime::ScopedFenceDeviceGuard dev_guard(device_id);
        if (wave_ev != nullptr) {
            (void)hipEventDestroy(wave_ev);
            wave_ev = nullptr;
        }
        if (s_comp != nullptr) {
            tenzza::runtime::SyncStreamOnDevice(device_id, s_comp);
            (void)hipStreamDestroy(s_comp);
            s_comp = nullptr;
        }
    }
};

struct SchedulerRegistry {
    std::mutex mu;
    std::atomic<uint64_t> next_handle{1ULL};
    std::unordered_map<uint64_t, std::shared_ptr<SchedulerInstance>> instances;
};

SchedulerRegistry &GetSchedulerRegistry() {
    static auto *reg = new SchedulerRegistry();
    return *reg;
}

std::shared_ptr<SchedulerInstance> LookupScheduler(uint64_t handle) {
    if (handle == 0ULL) return nullptr;
    auto &reg = GetSchedulerRegistry();
    std::lock_guard<std::mutex> lk(reg.mu);
    auto it = reg.instances.find(handle);
    return (it == reg.instances.end()) ? nullptr : it->second;
}

inline bool CodecSupportedS1(const TenzzaGpuSchedColChunkMeta &m) noexcept {
    if (m.outer_codec != 0u) return false;
    if (m.inner_codec != TZDB_INNER_RAW_FIXED && m.inner_codec != TZDB_INNER_FOR_BP) return false;
    if (m.elem_bytes != 1u && m.elem_bytes != 2u && m.elem_bytes != 4u && m.elem_bytes != 8u) {
        return false;
    }
    return true;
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

inline int32_t CopyOutputBuffer(void *dst, const void *src, size_t bytes, bool dst_is_device,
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

} // namespace

} // namespace tenzza::pipeline::gpu_sched

// ============================================================================
// Pure-C11 GPU-Based Scheduler Exports (7 symbols)
// ============================================================================

extern "C" {

TENZZA_INTERNAL_EXPORT int32_t tenzza_gpu_scheduler_probe(int32_t device_id,
                                                          TenzzaGpuSchedulerCaps *caps_out) {
    using namespace tenzza::pipeline::gpu_sched;
    using namespace tenzza::runtime::prim_core;
    if (caps_out == nullptr) return TENZZA_PRIM_ERR_INVALID_ARG;
    std::memset(caps_out, 0, sizeof(*caps_out));
    if (ValidateDeviceFast(device_id, false) != TENZZA_PRIM_OK) {
        return TENZZA_PRIM_ERR_INVALID_ARG;
    }

    int can_map = 0;
    if (hipDeviceGetAttribute(&can_map, hipDeviceAttributeCanMapHostMemory, device_id) != hipSuccess) {
        (void)hipGetLastError();
        can_map = 0;
    }
    const auto &prof = tenzza::runtime::hw::GetGpuDeviceProfile(device_id);
    const bool uring_ok = HostIoProxy::ProbeIoUring();
    const bool gds_ok = HostIoProxy::ProbeGds(device_id);

    caps_out->abi_version = TENZZA_PRIMITIVES_ABI_VERSION;
    caps_out->mapped_ring_ok = (can_map != 0) ? 1u : 0u;
    caps_out->io_uring_ok = uring_ok ? 1u : 0u;
    caps_out->uma_zero_dma = prof.unified_memory;
    caps_out->gds_ok = gds_ok ? 1u : 0u;
    caps_out->available = caps_out->mapped_ring_ok;
    caps_out->transport_kind = gds_ok
                                   ? TENZZA_GPUSCHED_TRANSPORT_GDS
                                   : (uring_ok ? TENZZA_GPUSCHED_TRANSPORT_IO_URING
                                               : TENZZA_GPUSCHED_TRANSPORT_PREAD);

    const uint64_t eff_free = tenzza::runtime::QueryEffectiveFreeVramBytes(device_id);
    uint64_t rec_pool = eff_free / 4ULL;
    if (rec_pool < (32ULL << 20)) rec_pool = std::min<uint64_t>(eff_free, 32ULL << 20);
    if (rec_pool > (512ULL << 20)) rec_pool = 512ULL << 20;
    caps_out->recommended_pool_bytes = rec_pool;
    return TENZZA_PRIM_OK;
}

TENZZA_INTERNAL_EXPORT int32_t tenzza_gpu_scheduler_create(int32_t device_id,
                                                           const TenzzaGpuSchedulerConfig *cfg,
                                                           uint64_t *handle_out) {
    using namespace tenzza::pipeline::gpu_sched;
    using namespace tenzza::runtime::prim_core;
    if (handle_out == nullptr) return TENZZA_PRIM_ERR_INVALID_ARG;
    *handle_out = 0ULL;
    if (ValidateDevice(device_id) != TENZZA_PRIM_OK) {
        return TENZZA_PRIM_ERR_INVALID_ARG;
    }

    TenzzaGpuSchedulerConfig eff_cfg{};
    if (cfg != nullptr) {
        eff_cfg = *cfg;
    } else {
        eff_cfg.sq_ring_capacity = kDefaultSqRingCapacity;
        eff_cfg.wave_budget_ms = kDefaultWaveBudgetMs;
        eff_cfg.max_in_flight_ios = kDefaultMaxInFlightIos;
        eff_cfg.enable_coalescing = 1u;
        eff_cfg.prefer_o_direct = 1u;
    }
    if (eff_cfg.wave_budget_ms == 0u) eff_cfg.wave_budget_ms = kDefaultWaveBudgetMs;
    if (eff_cfg.sq_ring_capacity == 0u) eff_cfg.sq_ring_capacity = kDefaultSqRingCapacity;
    if (eff_cfg.max_in_flight_ios == 0u) eff_cfg.max_in_flight_ios = kDefaultMaxInFlightIos;

    auto inst = std::make_shared<SchedulerInstance>();
    inst->device_id = device_id;
    inst->cfg = eff_cfg;

    tenzza::runtime::ScopedFenceDeviceGuard dev_guard(device_id);
    if (!dev_guard.ok) return TENZZA_PRIM_ERR_INVALID_ARG;

    if (hipStreamCreateWithFlags(&inst->s_comp, hipStreamNonBlocking) != hipSuccess ||
        inst->s_comp == nullptr ||
        hipEventCreateWithFlags(&inst->wave_ev, hipEventDisableTiming) != hipSuccess ||
        inst->wave_ev == nullptr) {
        (void)hipGetLastError();
        return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
    }

    // Allocates ONLY tiny (<256 KiB) host-mapped ring & proxy thread; 0 bytes GPU VRAM!
    const int32_t prc = inst->proxy.Init(device_id, eff_cfg);
    if (prc != TENZZA_PRIM_OK) return prc;

    inst->last_stats.transport_kind = inst->proxy.TransportKind();

    auto &reg = GetSchedulerRegistry();
    const uint64_t h = reg.next_handle.fetch_add(1ULL, std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> lk(reg.mu);
        reg.instances[h] = std::move(inst);
    }
    *handle_out = h;
    return TENZZA_PRIM_OK;
}

TENZZA_INTERNAL_EXPORT int32_t tenzza_gpu_scheduler_destroy(uint64_t handle) {
    using namespace tenzza::pipeline::gpu_sched;
    if (handle == 0ULL) return TENZZA_PRIM_OK;
    auto &reg = GetSchedulerRegistry();
    std::shared_ptr<SchedulerInstance> inst;
    {
        std::lock_guard<std::mutex> lk(reg.mu);
        auto it = reg.instances.find(handle);
        if (it == reg.instances.end()) return TENZZA_PRIM_OK;
        inst = std::move(it->second);
        reg.instances.erase(it);
    }
    inst.reset();
    return TENZZA_PRIM_OK;
}

TENZZA_INTERNAL_EXPORT int32_t tenzza_gpu_scheduler_stats(uint64_t handle,
                                                          TenzzaGpuSchedulerStats *stats_out) {
    using namespace tenzza::pipeline::gpu_sched;
    if (stats_out == nullptr) return TENZZA_PRIM_ERR_INVALID_ARG;
    auto inst = LookupScheduler(handle);
    if (!inst) return TENZZA_PRIM_ERR_INVALID_ARG;
    std::lock_guard<std::mutex> lk(inst->stats_mu);
    *stats_out = inst->last_stats;
    return TENZZA_PRIM_OK;
}

TENZZA_INTERNAL_EXPORT int32_t tenzza_gpu_scheduler_exec_sip_probe(
    uint64_t handle,
    const TenzzaGpuSchedSipProbeDesc *desc,
    TenzzaGpuSchedSipProbeResult *result_out) {
    using namespace tenzza::pipeline::gpu_sched;
    if (desc == nullptr || result_out == nullptr) return TENZZA_PRIM_ERR_INVALID_ARG;
    auto inst = LookupScheduler(handle);
    if (!inst) return TENZZA_PRIM_ERR_INVALID_ARG;
    std::memset(result_out, 0, sizeof(*result_out));
    result_out->stats.transport_kind = inst->proxy.TransportKind();
    result_out->status = TENZZA_PRIM_ERR_UNSUPPORTED;
    return TENZZA_PRIM_ERR_UNSUPPORTED;
}

TENZZA_INTERNAL_EXPORT int32_t tenzza_gpu_scheduler_exec_spill_agg(
    uint64_t handle,
    const TenzzaGpuSchedSpillAggDesc *desc,
    TenzzaGpuSchedSpillAggResult *result_out) {
    using namespace tenzza::pipeline::gpu_sched;
    if (desc == nullptr || result_out == nullptr) return TENZZA_PRIM_ERR_INVALID_ARG;
    auto inst = LookupScheduler(handle);
    if (!inst) return TENZZA_PRIM_ERR_INVALID_ARG;
    std::memset(result_out, 0, sizeof(*result_out));
    result_out->stats.transport_kind = inst->proxy.TransportKind();
    result_out->status = TENZZA_PRIM_ERR_UNSUPPORTED;
    return TENZZA_PRIM_ERR_UNSUPPORTED;
}

TENZZA_INTERNAL_EXPORT int32_t tenzza_gpu_scheduler_exec_scan_agg(
    uint64_t handle,
    const TenzzaGpuSchedScanAggDesc *desc,
    TenzzaGpuSchedScanAggResult *result_out) {
    using namespace tenzza::pipeline::gpu_sched;
    using namespace tenzza::runtime;
    if (desc == nullptr || result_out == nullptr) return TENZZA_PRIM_ERR_INVALID_ARG;
    std::memset(result_out, 0, sizeof(*result_out));

    auto inst = LookupScheduler(handle);
    if (!inst) {
        result_out->status = TENZZA_PRIM_ERR_INVALID_ARG;
        return TENZZA_PRIM_ERR_INVALID_ARG;
    }

    std::lock_guard<std::mutex> exec_lk(inst->exec_mu);
    const uint32_t transport_kind = inst->proxy.TransportKind();
    result_out->stats.transport_kind = transport_kind;

    // 1. Validate arguments & codec support.
    if (desc->limit_k != 0u) {
        result_out->status = TENZZA_PRIM_ERR_UNSUPPORTED;
        return TENZZA_PRIM_ERR_UNSUPPORTED;
    }
    if (desc->max_groups == 0u || desc->max_groups > (1u << 26) ||
        desc->num_filter_cols > kMaxFilterCols ||
        desc->num_payload_cols > kMaxPayloadCols || desc->num_preds > kMaxPreds ||
        desc->num_group_keys > kMaxGroupKeys || desc->num_aggs > kMaxAggs ||
        desc->num_aggs == 0u ||
        (desc->num_rgs > 0u && desc->num_filter_cols == 0u && desc->num_payload_cols == 0u)) {
        result_out->status = TENZZA_PRIM_ERR_INVALID_ARG;
        return TENZZA_PRIM_ERR_INVALID_ARG;
    }
    if ((desc->num_filter_cols > 0u && desc->filter_chunks == nullptr) ||
        (desc->num_payload_cols > 0u && desc->payload_chunks == nullptr) ||
        (desc->num_preds > 0u && desc->preds == nullptr) ||
        (desc->num_group_keys > 0u &&
         (desc->group_key_payload_slots == nullptr || desc->out_group_keys == nullptr)) ||
        desc->aggs == nullptr || desc->out_agg_lo == nullptr) {
        result_out->status = TENZZA_PRIM_ERR_INVALID_ARG;
        return TENZZA_PRIM_ERR_INVALID_ARG;
    }
    for (uint32_t k = 0u; k < desc->num_group_keys; ++k) {
        if (desc->group_key_payload_slots[k] >= desc->num_payload_cols ||
            desc->out_group_keys[k] == nullptr) {
            result_out->status = TENZZA_PRIM_ERR_INVALID_ARG;
            return TENZZA_PRIM_ERR_INVALID_ARG;
        }
    }
    uint32_t dst_slot_mask = 0u;
    for (uint32_t a = 0u; a < desc->num_aggs; ++a) {
        const uint32_t dslot = desc->aggs[a].dst_slot;
        if (dslot >= desc->num_aggs || ((dst_slot_mask >> dslot) & 1u) != 0u ||
            desc->out_agg_lo[dslot] == nullptr) {
            result_out->status = TENZZA_PRIM_ERR_INVALID_ARG;
            return TENZZA_PRIM_ERR_INVALID_ARG;
        }
        dst_slot_mask |= (1u << dslot);
        if (desc->aggs[a].agg_op != TENZZA_GPUSCHED_AGG_COUNT_STAR &&
            desc->aggs[a].payload_col_slot >= desc->num_payload_cols) {
            result_out->status = TENZZA_PRIM_ERR_INVALID_ARG;
            return TENZZA_PRIM_ERR_INVALID_ARG;
        }
    }
    for (uint32_t p = 0u; p < desc->num_preds; ++p) {
        if (desc->preds[p].e3_prog_or_null != nullptr) {
            result_out->status = TENZZA_PRIM_ERR_UNSUPPORTED;
            return TENZZA_PRIM_ERR_UNSUPPORTED;
        }
        if (desc->preds[p].col_slot >= desc->num_filter_cols) {
            result_out->status = TENZZA_PRIM_ERR_INVALID_ARG;
            return TENZZA_PRIM_ERR_INVALID_ARG;
        }
        if (desc->preds[p].op == TENZZA_GPUSCHED_PRED_IN_SET &&
            desc->preds[p].in_set_count > 0u && desc->preds[p].in_set_vals == nullptr) {
            result_out->status = TENZZA_PRIM_ERR_INVALID_ARG;
            return TENZZA_PRIM_ERR_INVALID_ARG;
        }
    }

    const uint64_t eff_cancel =
        (desc->cancel_token_handle != 0ULL) ? desc->cancel_token_handle
                                           : GetActiveThreadCancelTokenHandle();
    if (eff_cancel != 0ULL && IsCancelTokenTriggered(eff_cancel)) {
        result_out->status = TENZZA_PRIM_ERR_CANCELLED;
        return TENZZA_PRIM_ERR_CANCELLED;
    }

    // Empty input fast path (0 RGs).
    if (desc->num_rgs == 0u) {
        if (desc->num_group_keys == 0u) {
            result_out->out_group_count = 1ULL;
            const uint64_t zero_u64 = 0ULL;
            const int64_t zero_i64 = 0LL;
            const uint8_t zero_u8 = 0u;
            const uint8_t one_u8 = 1u;
            for (uint32_t a = 0u; a < desc->num_aggs; ++a) {
                const uint32_t dslot = desc->aggs[a].dst_slot;
                const bool is_cnt = (desc->aggs[a].agg_op == TENZZA_GPUSCHED_AGG_COUNT_STAR ||
                                     desc->aggs[a].agg_op == TENZZA_GPUSCHED_AGG_COUNT_COL);
                (void)CopyOutputBuffer(desc->out_agg_lo[dslot], &zero_u64, sizeof(uint64_t),
                                       desc->dst_is_device != 0u, inst->device_id, inst->s_comp);
                if (desc->out_agg_hi != nullptr && desc->out_agg_hi[dslot] != nullptr) {
                    (void)CopyOutputBuffer(desc->out_agg_hi[dslot], &zero_i64, sizeof(int64_t),
                                           desc->dst_is_device != 0u, inst->device_id, inst->s_comp);
                }
                if (desc->out_agg_valid != nullptr && desc->out_agg_valid[dslot] != nullptr) {
                    const uint8_t v = is_cnt ? one_u8 : zero_u8;
                    (void)CopyOutputBuffer(desc->out_agg_valid[dslot], &v, sizeof(uint8_t),
                                           desc->dst_is_device != 0u, inst->device_id, inst->s_comp);
                }
            }
        }
        result_out->status = TENZZA_PRIM_OK;
        return TENZZA_PRIM_OK;
    }

    // 2. Build RG & Sub-Page directory tables and compute exact per-slot byte bounds.
    const uint32_t num_rgs = desc->num_rgs;
    const uint32_t F = desc->num_filter_cols;
    const uint32_t P = desc->num_payload_cols;

    std::vector<DeviceRgSlot> h_rg_slots(num_rgs);
    std::vector<DeviceSubPageSlot> h_sp_slots;
    std::vector<uint32_t> sp_to_rg;
    uint32_t max_rows_per_sp = 64u;

    for (uint32_t rg = 0u; rg < num_rgs; ++rg) {
        const TenzzaGpuSchedColChunkMeta &ref_m =
            (F > 0u) ? desc->filter_chunks[rg] : desc->payload_chunks[rg];
        const TenzzaGpuSchedColChunkMeta *sp_ref_ptr = &ref_m;
        uint32_t best_nsp =
            (ref_m.subpage_entry.num_subpages <= TZDB_SUBPAGES_PER_RG)
                ? static_cast<uint32_t>(ref_m.subpage_entry.num_subpages)
                : 0u;
        for (uint32_t pc = 0u; pc < P; ++pc) {
            const auto &cand = desc->payload_chunks[pc * num_rgs + rg];
            const uint32_t cn = cand.subpage_entry.num_subpages;
            if (cn > best_nsp && cn <= TZDB_SUBPAGES_PER_RG) {
                best_nsp = cn;
                sp_ref_ptr = &cand;
            }
        }
        const TenzzaGpuSchedColChunkMeta &sp_ref = *sp_ref_ptr;
        const uint32_t rg_rows = ref_m.row_count;
        uint32_t rows_per_sp = sp_ref.subpage_entry.rows_per_sp;
        uint32_t nsp = sp_ref.subpage_entry.num_subpages;
        if (rows_per_sp == 0u) rows_per_sp = TZDB_SUBPAGE_ROWS;
        if (nsp == 0u || nsp > TZDB_SUBPAGES_PER_RG) {
            nsp = (rg_rows == 0u) ? 1u : std::min<uint32_t>(TZDB_SUBPAGES_PER_RG,
                                                            (rg_rows + rows_per_sp - 1u) / rows_per_sp);
        }
        if (rows_per_sp > max_rows_per_sp) max_rows_per_sp = rows_per_sp;

        DeviceRgSlot &rs = h_rg_slots[rg];
        rs.row_count = rg_rows;
        rs.sp_base_id = static_cast<uint32_t>(h_sp_slots.size());
        rs.num_subpages = nsp;
        rs.rows_per_sp = rows_per_sp;
        rs.filter_slot = 0u;
        rs.pin_refcnt = 0u;
        rs.cols_pending = 0u;
        rs.state = RG_STATE_COLD;

        for (uint32_t s = 0u; s < nsp; ++s) {
            const uint32_t r0 = s * rows_per_sp;
            const uint32_t rem = (r0 < rg_rows) ? (rg_rows - r0) : 0u;
            const uint32_t sp_rows = (s + 1u == nsp) ? rem : std::min<uint32_t>(rows_per_sp, rem);
            DeviceSubPageSlot sps{};
            sps.rg_idx = rg;
            sps.sp_local = s;
            sps.sp_row_start = r0;
            sps.sp_rows = sp_rows;
            sps.state = SP_STATE_COLD;
            h_sp_slots.push_back(sps);
            sp_to_rg.push_back(rg);
        }
    }
    const uint32_t total_subpages = static_cast<uint32_t>(h_sp_slots.size());
    const uint32_t words_per_sp = (max_rows_per_sp + 63u) / 64u;

    std::vector<DeviceChunkColMeta> h_filter_metas(static_cast<size_t>(F) * num_rgs);
    std::vector<DeviceChunkColMeta> h_payload_metas(static_cast<size_t>(P) * num_rgs);
    std::vector<uint64_t> filter_col_max_bytes(F, 0ULL);
    std::vector<uint64_t> payload_col_max_bytes(P, 0ULL);
    std::vector<uint64_t> payload_chunk_file_offs(static_cast<size_t>(P) * num_rgs, 0ULL);
    uint64_t max_single_io_bytes = 0ULL;

    for (uint32_t fc = 0u; fc < F; ++fc) {
        for (uint32_t rg = 0u; rg < num_rgs; ++rg) {
            const TenzzaGpuSchedColChunkMeta &src = desc->filter_chunks[fc * num_rgs + rg];
            if (!CodecSupportedS1(src)) {
                result_out->status = TENZZA_PRIM_ERR_UNSUPPORTED;
                return TENZZA_PRIM_ERR_UNSUPPORTED;
            }
            DeviceChunkColMeta &dst = h_filter_metas[fc * num_rgs + rg];
            dst.fd = src.fd;
            dst.compressed_bytes = src.compressed_bytes;
            dst.file_offset = src.file_offset;
            dst.row_count = src.row_count;
            dst.valid_offset = src.subpage_entry.valid_offset;
            dst.valid_bytes = src.subpage_entry.valid_bytes;
            dst.header_bytes = src.subpage_entry.header_bytes;
            dst.min_i64 = src.min_i64;
            dst.max_i64 = src.max_i64;
            dst.min_f64 = src.min_f64;
            dst.max_f64 = src.max_f64;
            dst.null_count = src.null_count;
            dst.inner_codec = src.inner_codec;
            dst.validity_mode = src.validity_mode;
            dst.elem_bytes = src.elem_bytes;
            dst.is_signed = src.is_signed;
            dst.is_floating = src.is_floating;
            dst.has_zone_map = src.has_zone_map;
            dst.layout_kind = TZDB_SP_LAYOUT_WHOLE_RG;
            dst.num_subpages = static_cast<uint8_t>(h_rg_slots[rg].num_subpages);
            dst.rows_per_sp = static_cast<uint16_t>(h_rg_slots[rg].rows_per_sp);
            std::memcpy(dst.sp_offsets, src.subpage_entry.sp_offsets, sizeof(dst.sp_offsets));

            const uint64_t need = AlignUpBytes(static_cast<uint64_t>(src.compressed_bytes) + kSlotPadBytes, 16ULL);
            if (need > filter_col_max_bytes[fc]) filter_col_max_bytes[fc] = need;
            if (src.compressed_bytes > max_single_io_bytes) max_single_io_bytes = src.compressed_bytes;
        }
    }

    for (uint32_t pc = 0u; pc < P; ++pc) {
        for (uint32_t rg = 0u; rg < num_rgs; ++rg) {
            const TenzzaGpuSchedColChunkMeta &src = desc->payload_chunks[pc * num_rgs + rg];
            if (!CodecSupportedS1(src)) {
                result_out->status = TENZZA_PRIM_ERR_UNSUPPORTED;
                return TENZZA_PRIM_ERR_UNSUPPORTED;
            }
            payload_chunk_file_offs[pc * num_rgs + rg] = src.file_offset;

            DeviceChunkColMeta &dst = h_payload_metas[pc * num_rgs + rg];
            dst.fd = src.fd;
            dst.compressed_bytes = src.compressed_bytes;
            dst.file_offset = src.file_offset;
            dst.row_count = src.row_count;
            dst.valid_offset = src.subpage_entry.valid_offset;
            dst.valid_bytes = src.subpage_entry.valid_bytes;
            dst.header_bytes = src.subpage_entry.header_bytes;
            dst.min_i64 = src.min_i64;
            dst.max_i64 = src.max_i64;
            dst.min_f64 = src.min_f64;
            dst.max_f64 = src.max_f64;
            dst.null_count = src.null_count;
            dst.inner_codec = src.inner_codec;
            dst.validity_mode = src.validity_mode;
            dst.elem_bytes = src.elem_bytes;
            dst.is_signed = src.is_signed;
            dst.is_floating = src.is_floating;
            dst.has_zone_map = src.has_zone_map;
            bool can_contiguous_sp =
                (src.subpage_entry.layout_kind == TZDB_SP_LAYOUT_CONTIGUOUS_INNER) &&
                (src.subpage_entry.num_subpages == h_rg_slots[rg].num_subpages) &&
                (src.validity_mode != TZDB_VAL_ALL_NULL) &&
                ((h_rg_slots[rg].rows_per_sp % 64u) == 0u) &&
                (src.validity_mode != TZDB_VAL_BITMASK ||
                 (src.subpage_entry.valid_bytes > 0u && src.subpage_entry.valid_offset > 0u &&
                  static_cast<uint64_t>(src.subpage_entry.valid_offset) +
                          static_cast<uint64_t>(src.subpage_entry.valid_bytes) <=
                      src.compressed_bytes));
            if (can_contiguous_sp) {
                for (uint32_t s = 0u; s < h_rg_slots[rg].num_subpages; ++s) {
                    if (src.subpage_entry.sp_offsets[s + 1u] < src.subpage_entry.sp_offsets[s] ||
                        src.subpage_entry.sp_offsets[s + 1u] > src.compressed_bytes) {
                        can_contiguous_sp = false;
                        break;
                    }
                }
            }
            dst.layout_kind =
                can_contiguous_sp ? TZDB_SP_LAYOUT_CONTIGUOUS_INNER : TZDB_SP_LAYOUT_WHOLE_RG;
            dst.num_subpages = static_cast<uint8_t>(h_rg_slots[rg].num_subpages);
            dst.rows_per_sp = static_cast<uint16_t>(h_rg_slots[rg].rows_per_sp);
            std::memcpy(dst.sp_offsets, src.subpage_entry.sp_offsets, sizeof(dst.sp_offsets));

            uint64_t col_sp_need = 0ULL;
            if (dst.layout_kind == TZDB_SP_LAYOUT_CONTIGUOUS_INNER) {
                const uint64_t hdr_extra = (src.inner_codec == TZDB_INNER_FOR_BP) ? 24ULL : 0ULL;
                for (uint32_t s = 0u; s < dst.num_subpages; ++s) {
                    const uint64_t dlen = static_cast<uint64_t>(dst.sp_offsets[s + 1u] - dst.sp_offsets[s]);
                    const uint64_t vlen =
                        (dst.validity_mode == TZDB_VAL_BITMASK)
                            ? (static_cast<uint64_t>(words_per_sp) * 8ULL)
                            : 0ULL;
                    const uint64_t sp_bytes =
                        AlignUpBytes(AlignUpBytes(hdr_extra + dlen, 8ULL) + vlen + kSlotPadBytes, 16ULL);
                    if (sp_bytes > col_sp_need) col_sp_need = sp_bytes;
                    if (dlen > max_single_io_bytes) max_single_io_bytes = dlen;
                }
            } else {
                col_sp_need = AlignUpBytes(static_cast<uint64_t>(src.compressed_bytes) + kSlotPadBytes, 16ULL);
                if (src.compressed_bytes > max_single_io_bytes) max_single_io_bytes = src.compressed_bytes;
            }
            if (col_sp_need > payload_col_max_bytes[pc]) payload_col_max_bytes[pc] = col_sp_need;
        }
    }

    uint64_t filter_slot_stride = 0ULL;
    for (uint32_t fc = 0u; fc < F; ++fc) {
        for (uint32_t rg = 0u; rg < num_rgs; ++rg) {
            h_filter_metas[fc * num_rgs + rg].slot_byte_off = static_cast<uint32_t>(filter_slot_stride);
        }
        filter_slot_stride = AlignUpBytes(filter_slot_stride + filter_col_max_bytes[fc], 16ULL);
    }
    uint64_t payload_slot_stride = 0ULL;
    for (uint32_t pc = 0u; pc < P; ++pc) {
        for (uint32_t rg = 0u; rg < num_rgs; ++rg) {
            h_payload_metas[pc * num_rgs + rg].slot_byte_off = static_cast<uint32_t>(payload_slot_stride);
        }
        payload_slot_stride = AlignUpBytes(payload_slot_stride + payload_col_max_bytes[pc], 16ULL);
    }

    // Build flattened predicate & IN_SET tables.
    std::vector<DevicePredSpec> h_preds(desc->num_preds);
    std::vector<int64_t> h_in_set_pool;
    for (uint32_t p = 0u; p < desc->num_preds; ++p) {
        h_preds[p].col_slot = desc->preds[p].col_slot;
        h_preds[p].op = desc->preds[p].op;
        h_preds[p].lo_i64 = desc->preds[p].lo_i64;
        h_preds[p].hi_i64 = desc->preds[p].hi_i64;
        h_preds[p].lo_f64 = desc->preds[p].lo_f64;
        h_preds[p].hi_f64 = desc->preds[p].hi_f64;
        h_preds[p].flags = desc->preds[p].flags;
        h_preds[p].in_set_offset = static_cast<uint32_t>(h_in_set_pool.size());
        h_preds[p].in_set_count = desc->preds[p].in_set_count;
        if (desc->preds[p].op == TENZZA_GPUSCHED_PRED_IN_SET && desc->preds[p].in_set_count > 0u) {
            h_in_set_pool.insert(h_in_set_pool.end(), desc->preds[p].in_set_vals,
                                 desc->preds[p].in_set_vals + desc->preds[p].in_set_count);
        }
    }

    std::vector<DeviceAggSpec> h_aggs(desc->num_aggs);
    for (uint32_t a = 0u; a < desc->num_aggs; ++a) {
        h_aggs[a].agg_op = desc->aggs[a].agg_op;
        h_aggs[a].payload_col_slot = desc->aggs[a].payload_col_slot;
        h_aggs[a].dst_slot = desc->aggs[a].dst_slot;
        h_aggs[a].flags = desc->aggs[a].flags;
    }

    // 3. Oversized Chunk Pre-Check & Bounded Transient VRAM Pool Sizing via MemoryArbitrator.
    const uint64_t ht_need = std::max<uint64_t>(16ULL, static_cast<uint64_t>(desc->max_groups) * 2ULL);
    const uint32_t ht_cap = (desc->num_group_keys == 0u)
                                ? 1u
                                : NextPow2U32(static_cast<uint32_t>(ht_need));
    const uint32_t rf_cap = NextPow2U32(std::max<uint32_t>(16u, num_rgs + 2u));
    const uint32_t rp_cap = NextPow2U32(std::max<uint32_t>(32u, total_subpages + 2u));
    const uint32_t ds_cap = NextPow2U32(std::max<uint32_t>(32u, total_subpages + 2u));

    const uint64_t eff_free = QueryEffectiveFreeVramBytes(inst->device_id);
    uint64_t pool_budget = (inst->cfg.vram_pool_budget_bytes > 0ULL)
                               ? std::min<uint64_t>(inst->cfg.vram_pool_budget_bytes, eff_free)
                               : std::min<uint64_t>(eff_free / 2ULL, 256ULL << 20);

    // Fixed metadata footprint inside the transient arena.
    uint64_t fixed_meta_bytes = 0ULL;
    fixed_meta_bytes += AlignUpBytes(sizeof(ScanAggKernelState), 256ULL);
    fixed_meta_bytes += AlignUpBytes(static_cast<uint64_t>(num_rgs) * sizeof(DeviceRgSlot), 256ULL);
    fixed_meta_bytes += AlignUpBytes(static_cast<uint64_t>(total_subpages) * sizeof(DeviceSubPageSlot), 256ULL);
    fixed_meta_bytes += AlignUpBytes(std::max<size_t>(1u, h_filter_metas.size()) * sizeof(DeviceChunkColMeta), 256ULL);
    fixed_meta_bytes += AlignUpBytes(std::max<size_t>(1u, h_payload_metas.size()) * sizeof(DeviceChunkColMeta), 256ULL);
    fixed_meta_bytes += AlignUpBytes(std::max<size_t>(1u, h_preds.size()) * sizeof(DevicePredSpec), 256ULL);
    fixed_meta_bytes += AlignUpBytes(std::max<size_t>(1u, h_in_set_pool.size()) * sizeof(int64_t), 256ULL);
    fixed_meta_bytes += AlignUpBytes(static_cast<uint64_t>(desc->num_aggs) * sizeof(DeviceAggSpec), 256ULL);
    fixed_meta_bytes += AlignUpBytes(static_cast<uint64_t>(total_subpages) * words_per_sp * sizeof(uint64_t), 256ULL);
    fixed_meta_bytes += AlignUpBytes(static_cast<uint64_t>(rf_cap) * sizeof(uint32_t), 256ULL);
    fixed_meta_bytes += AlignUpBytes(static_cast<uint64_t>(rp_cap) * sizeof(uint32_t), 256ULL);
    fixed_meta_bytes += AlignUpBytes(static_cast<uint64_t>(ds_cap) * sizeof(uint32_t), 256ULL);
    fixed_meta_bytes += AlignUpBytes(static_cast<uint64_t>(ht_cap) * sizeof(GroupHashSlot), 256ULL);
    fixed_meta_bytes += AlignUpBytes(static_cast<uint64_t>(desc->num_aggs) * ht_cap * sizeof(uint64_t), 256ULL);
    fixed_meta_bytes += AlignUpBytes(static_cast<uint64_t>(desc->num_aggs) * ht_cap * sizeof(int64_t), 256ULL);
    fixed_meta_bytes += AlignUpBytes(static_cast<uint64_t>(desc->num_aggs) * ht_cap * sizeof(uint32_t), 256ULL);
    // Reserve upper bound for free-slot queue rings (2 * 2 KiB).
    fixed_meta_bytes += 4096ULL;

    const uint64_t min_slots_bytes =
        (F > 0u ? filter_slot_stride : 0ULL) + (P > 0u ? payload_slot_stride : 0ULL);

    // Oversized Chunk Pre-Check: structurally prevents deferred_sp_q deadlock!
    if (max_single_io_bytes > (60ULL << 20) ||
        fixed_meta_bytes + min_slots_bytes > pool_budget) {
        result_out->status = TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS;
        return TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS;
    }

    const uint64_t slab_budget = pool_budget - fixed_meta_bytes;
    const uint32_t ring_cap = inst->proxy.RingCapacity();
    const uint32_t max_f_by_ring = (F > 0u) ? std::max<uint32_t>(1u, (ring_cap / 4u) / F) : 0u;
    const uint32_t max_p_by_ring = (P > 0u) ? std::max<uint32_t>(1u, (ring_cap / 2u) / P) : 0u;
    uint32_t num_filter_slots = 0u;
    uint32_t num_payload_slots = 0u;
    if (F > 0u && P > 0u) {
        const uint64_t rem_after_min = slab_budget - min_slots_bytes;
        const uint64_t f_extra_budget = rem_after_min / 3ULL;
        num_filter_slots = static_cast<uint32_t>(
            std::min<uint64_t>(std::min<uint64_t>(num_rgs, std::min<uint32_t>(32u, max_f_by_ring)),
                               1ULL + (filter_slot_stride > 0ULL ? f_extra_budget / filter_slot_stride : 0ULL)));
        const uint64_t used_f = static_cast<uint64_t>(num_filter_slots) * filter_slot_stride;
        const uint64_t rem_p = (slab_budget > used_f) ? (slab_budget - used_f) : payload_slot_stride;
        num_payload_slots = static_cast<uint32_t>(
            std::min<uint64_t>(std::min<uint64_t>(total_subpages, std::min<uint32_t>(256u, max_p_by_ring)),
                               std::max<uint64_t>(1ULL, payload_slot_stride > 0ULL ? rem_p / payload_slot_stride : 1ULL)));
    } else if (F > 0u) {
        num_filter_slots = static_cast<uint32_t>(
            std::min<uint64_t>(std::min<uint64_t>(num_rgs, std::min<uint32_t>(32u, max_f_by_ring)),
                               std::max<uint64_t>(1ULL, slab_budget / std::max<uint64_t>(1ULL, filter_slot_stride))));
    } else if (P > 0u) {
        num_payload_slots = static_cast<uint32_t>(
            std::min<uint64_t>(std::min<uint64_t>(total_subpages, std::min<uint32_t>(256u, max_p_by_ring)),
                               std::max<uint64_t>(1ULL, slab_budget / std::max<uint64_t>(1ULL, payload_slot_stride))));
    }

    const uint32_t ff_cap = NextPow2U32(std::max<uint32_t>(16u, num_filter_slots + 2u));
    const uint32_t fp_cap = NextPow2U32(std::max<uint32_t>(16u, num_payload_slots + 2u));

    const uint64_t total_arena_bytes =
        fixed_meta_bytes +
        AlignUpBytes(static_cast<uint64_t>(num_filter_slots) * filter_slot_stride, 256ULL) +
        AlignUpBytes(static_cast<uint64_t>(num_payload_slots) * payload_slot_stride, 256ULL);

    // 4. Allocate ONE transient VRAM slab arena via MemoryArbitrator (100% freed before return!).
    ScopedFenceDeviceGuard dev_guard(inst->device_id);
    if (!dev_guard.ok) {
        result_out->status = TENZZA_PRIM_ERR_INVALID_ARG;
        return TENZZA_PRIM_ERR_INVALID_ARG;
    }

    const uint64_t eff_query_id = desc->query_id;
    void *arena_raw = nullptr;
    const int32_t alloc_rc = GetDeviceContext(inst->device_id)
                                 .Arbitrator()
                                 .Alloc(eff_query_id, total_arena_bytes, TENZZA_MEM_POOL_QUERY, &arena_raw);
    if (alloc_rc != TENZZA_PRIM_OK || arena_raw == nullptr) {
        result_out->status = TENZZA_PRIM_ERR_DEVICE_ALLOC;
        return TENZZA_PRIM_ERR_DEVICE_ALLOC;
    }

    // Guaranteed synchronous cleanup after stream sync -> query_live_bytes == 0 before return!
    const int32_t dev_id_cap = inst->device_id;
    std::shared_ptr<void> arena_owner(arena_raw, [dev_id_cap, eff_query_id](void *p) {
        if (p != nullptr) {
            (void)GetDeviceContext(dev_id_cap).Arbitrator().Free(eff_query_id, p);
        }
    });

    StreamSyncGuard comp_sync(inst->s_comp, inst->device_id);
    comp_sync.MarkDirty();

    tenzza::runtime::prim_core::BumpAlloc bump(static_cast<uint8_t *>(arena_raw),
                                               static_cast<size_t>(total_arena_bytes));
    ScanAggKernelState *d_state = bump.Alloc<ScanAggKernelState>(1u);
    ScanAggKernelState h_state{};
    h_state.num_rgs = num_rgs;
    h_state.total_subpages = total_subpages;
    h_state.num_filter_cols = F;
    h_state.num_payload_cols = P;
    h_state.num_preds = desc->num_preds;
    h_state.num_group_keys = desc->num_group_keys;
    h_state.num_aggs = desc->num_aggs;
    h_state.max_groups = desc->max_groups;
    h_state.ht_cap = ht_cap;
    h_state.ht_mask = ht_cap - 1u;
    h_state.words_per_sp = words_per_sp;
    h_state.filter_slot_stride = filter_slot_stride;
    h_state.payload_slot_stride = payload_slot_stride;
    h_state.max_inflight_filter =
        std::min<uint32_t>(inst->proxy.RingCapacity() / 4u, std::max<uint32_t>(1u, num_filter_slots * std::max<uint32_t>(1u, F)));
    h_state.max_inflight_payload =
        std::min<uint32_t>(inst->proxy.RingCapacity() / 2u, std::max<uint32_t>(1u, num_payload_slots * std::max<uint32_t>(1u, P)));
    for (uint32_t k = 0u; k < desc->num_group_keys; ++k) {
        h_state.group_key_payload_slots[k] = desc->group_key_payload_slots[k];
    }

    h_state.rg_slots = bump.Alloc<DeviceRgSlot>(num_rgs);
    h_state.sp_slots = bump.Alloc<DeviceSubPageSlot>(total_subpages);
    h_state.filter_metas = bump.Alloc<DeviceChunkColMeta>(std::max<size_t>(1u, h_filter_metas.size()));
    h_state.payload_metas = bump.Alloc<DeviceChunkColMeta>(std::max<size_t>(1u, h_payload_metas.size()));
    h_state.preds = bump.Alloc<DevicePredSpec>(std::max<size_t>(1u, h_preds.size()));
    h_state.in_set_pool = bump.Alloc<int64_t>(std::max<size_t>(1u, h_in_set_pool.size()));
    h_state.aggs = bump.Alloc<DeviceAggSpec>(desc->num_aggs);
    h_state.sp_bitmasks = bump.Alloc<uint64_t>(static_cast<size_t>(total_subpages) * words_per_sp);
    h_state.free_filter_q.items = bump.Alloc<uint32_t>(ff_cap);
    h_state.free_filter_q.cap_mask = ff_cap - 1u;
    h_state.free_filter_q.tail = num_filter_slots;
    h_state.free_payload_q.items = bump.Alloc<uint32_t>(fp_cap);
    h_state.free_payload_q.cap_mask = fp_cap - 1u;
    h_state.free_payload_q.tail = num_payload_slots;
    h_state.ready_filter_q.items = bump.Alloc<uint32_t>(rf_cap);
    h_state.ready_filter_q.cap_mask = rf_cap - 1u;
    h_state.ready_payload_q.items = bump.Alloc<uint32_t>(rp_cap);
    h_state.ready_payload_q.cap_mask = rp_cap - 1u;
    h_state.deferred_sp_q.items = bump.Alloc<uint32_t>(ds_cap);
    h_state.deferred_sp_q.cap_mask = ds_cap - 1u;
    h_state.ht_slots = bump.Alloc<GroupHashSlot>(ht_cap);
    h_state.agg_lo = bump.Alloc<uint64_t>(static_cast<size_t>(desc->num_aggs) * ht_cap);
    h_state.agg_hi = bump.Alloc<int64_t>(static_cast<size_t>(desc->num_aggs) * ht_cap);
    h_state.agg_non_null = bump.Alloc<uint32_t>(static_cast<size_t>(desc->num_aggs) * ht_cap);
    h_state.filter_pool =
        (num_filter_slots > 0u && filter_slot_stride > 0ULL)
            ? static_cast<uint8_t *>(bump.AllocBytes(static_cast<size_t>(num_filter_slots) * filter_slot_stride))
            : nullptr;
    h_state.payload_pool =
        (num_payload_slots > 0u && payload_slot_stride > 0ULL)
            ? static_cast<uint8_t *>(bump.AllocBytes(static_cast<size_t>(num_payload_slots) * payload_slot_stride))
            : nullptr;

    if (d_state == nullptr || h_state.agg_non_null == nullptr ||
        (num_filter_slots > 0u && h_state.filter_pool == nullptr) ||
        (num_payload_slots > 0u && h_state.payload_pool == nullptr)) {
        comp_sync.Disarm();
        result_out->status = TENZZA_PRIM_ERR_DEVICE_ALLOC;
        return TENZZA_PRIM_ERR_DEVICE_ALLOC;
    }

    // Initialize device metadata, empty queues, and agg identity sentinels on s_comp.
    std::vector<uint32_t> init_ff(ff_cap, kQueueEmptySentinel);
    for (uint32_t i = 0u; i < num_filter_slots; ++i) init_ff[i] = i;
    std::vector<uint32_t> init_fp(fp_cap, kQueueEmptySentinel);
    for (uint32_t i = 0u; i < num_payload_slots; ++i) init_fp[i] = i;
    std::vector<uint32_t> init_rf(rf_cap, kQueueEmptySentinel);
    std::vector<uint32_t> init_rp(rp_cap, kQueueEmptySentinel);
    std::vector<uint32_t> init_ds(ds_cap, kQueueEmptySentinel);

    std::vector<uint64_t> init_agg_lo(static_cast<size_t>(desc->num_aggs) * ht_cap, 0ULL);
    for (uint32_t a = 0u; a < desc->num_aggs; ++a) {
        uint64_t fill = 0ULL;
        if (desc->aggs[a].agg_op == TENZZA_GPUSCHED_AGG_MIN_I64) {
            fill = static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
        } else if (desc->aggs[a].agg_op == TENZZA_GPUSCHED_AGG_MAX_I64) {
            fill = static_cast<uint64_t>(std::numeric_limits<int64_t>::min());
        } else if (desc->aggs[a].agg_op == TENZZA_GPUSCHED_AGG_MIN_F64 ||
                   desc->aggs[a].agg_op == TENZZA_GPUSCHED_AGG_MAX_F64) {
            fill = kUnusedF64Sentinel;
        }
        if (fill != 0ULL) {
            std::fill_n(init_agg_lo.data() + static_cast<size_t>(a) * ht_cap, ht_cap, fill);
        }
    }

    auto h2d_ok = [&](void *dst, const void *src, size_t n) -> bool {
        if (n == 0u) return true;
        if (hipMemcpyAsync(dst, src, n, hipMemcpyHostToDevice, inst->s_comp) != hipSuccess) {
            (void)hipGetLastError();
            return false;
        }
        return true;
    };

    bool upload_ok =
        h2d_ok(h_state.rg_slots, h_rg_slots.data(), h_rg_slots.size() * sizeof(DeviceRgSlot)) &&
        h2d_ok(h_state.sp_slots, h_sp_slots.data(), h_sp_slots.size() * sizeof(DeviceSubPageSlot)) &&
        (h_filter_metas.empty() ||
         h2d_ok(h_state.filter_metas, h_filter_metas.data(), h_filter_metas.size() * sizeof(DeviceChunkColMeta))) &&
        (h_payload_metas.empty() ||
         h2d_ok(h_state.payload_metas, h_payload_metas.data(), h_payload_metas.size() * sizeof(DeviceChunkColMeta))) &&
        (h_preds.empty() ||
         h2d_ok(h_state.preds, h_preds.data(), h_preds.size() * sizeof(DevicePredSpec))) &&
        (h_in_set_pool.empty() ||
         h2d_ok(h_state.in_set_pool, h_in_set_pool.data(), h_in_set_pool.size() * sizeof(int64_t))) &&
        h2d_ok(h_state.aggs, h_aggs.data(), h_aggs.size() * sizeof(DeviceAggSpec)) &&
        h2d_ok(h_state.free_filter_q.items, init_ff.data(), init_ff.size() * sizeof(uint32_t)) &&
        h2d_ok(h_state.free_payload_q.items, init_fp.data(), init_fp.size() * sizeof(uint32_t)) &&
        h2d_ok(h_state.ready_filter_q.items, init_rf.data(), init_rf.size() * sizeof(uint32_t)) &&
        h2d_ok(h_state.ready_payload_q.items, init_rp.data(), init_rp.size() * sizeof(uint32_t)) &&
        h2d_ok(h_state.deferred_sp_q.items, init_ds.data(), init_ds.size() * sizeof(uint32_t)) &&
        h2d_ok(h_state.agg_lo, init_agg_lo.data(), init_agg_lo.size() * sizeof(uint64_t)) &&
        (hipMemsetAsync(h_state.sp_bitmasks, 0,
                        static_cast<size_t>(total_subpages) * words_per_sp * sizeof(uint64_t),
                        inst->s_comp) == hipSuccess) &&
        (hipMemsetAsync(h_state.ht_slots, 0, static_cast<size_t>(ht_cap) * sizeof(GroupHashSlot),
                        inst->s_comp) == hipSuccess) &&
        (hipMemsetAsync(h_state.agg_hi, 0,
                        static_cast<size_t>(desc->num_aggs) * ht_cap * sizeof(int64_t),
                        inst->s_comp) == hipSuccess) &&
        (hipMemsetAsync(h_state.agg_non_null, 0,
                        static_cast<size_t>(desc->num_aggs) * ht_cap * sizeof(uint32_t),
                        inst->s_comp) == hipSuccess) &&
        h2d_ok(d_state, &h_state, sizeof(ScanAggKernelState));

    if (!upload_ok) {
        (void)hipGetLastError();
        comp_sync.SyncNow();
        result_out->status = TENZZA_PRIM_ERR_KERNEL_LAUNCH;
        return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
    }
    SyncStreamOnDevice(inst->device_id, inst->s_comp);

    // 5. Activate Host Proxy session and drive Wave-Sliced Persistent Worker loop!
    ProxySessionMeta pmeta{};
    pmeta.cancel_token_handle = eff_cancel;
    pmeta.num_rgs = num_rgs;
    pmeta.num_payload_cols = P;
    pmeta.min_staging_slot_bytes = max_single_io_bytes;
    pmeta.payload_chunk_file_offsets = std::move(payload_chunk_file_offs);
    pmeta.sp_to_rg = std::move(sp_to_rg);

    const int32_t start_rc = inst->proxy.BeginQuerySession(pmeta);
    if (start_rc != TENZZA_PRIM_OK) {
        comp_sync.Disarm();
        result_out->status = start_rc;
        return start_rc;
    }

    const volatile uint32_t *d_cancel_flag = nullptr;
    if (eff_cancel != 0ULL) {
        (void)tenzza_cancel_token_device_flag(eff_cancel, &d_cancel_flag);
    }

    const uint64_t wave_max_cycles = ComputeWaveMaxCycles(inst->device_id, inst->cfg.wave_budget_ms);
    uint64_t ring_wait_ns = 0ULL;
    ScanAggKernelState snap{};
    int32_t run_status = TENZZA_PRIM_OK;

    while (true) {
        if (eff_cancel != 0ULL && IsCancelTokenTriggered(eff_cancel)) {
            inst->proxy.SignalAbort(TENZZA_PRIM_ERR_CANCELLED);
            run_status = TENZZA_PRIM_ERR_CANCELLED;
            break;
        }

        ScanAggWaveWorkerKernel<<<dim3(kWorkerGridBlocks), dim3(kWorkerBlockThreads), 0u,
                                  inst->s_comp>>>(
            d_state,
            inst->proxy.DeviceHeader(),
            inst->proxy.DeviceSq(),
            inst->proxy.DeviceCq(),
            d_cancel_flag,
            wave_max_cycles);

        const hipError_t launch_err = hipGetLastError();
        if (launch_err != hipSuccess) {
            inst->proxy.SignalAbort(TENZZA_PRIM_ERR_KERNEL_LAUNCH);
            run_status = TENZZA_PRIM_ERR_KERNEL_LAUNCH;
            break;
        }

        if (hipEventRecord(inst->wave_ev, inst->s_comp) != hipSuccess) {
            (void)hipGetLastError();
            inst->proxy.SignalAbort(TENZZA_PRIM_ERR_KERNEL_LAUNCH);
            run_status = TENZZA_PRIM_ERR_KERNEL_LAUNCH;
            break;
        }

        const int32_t wrc = WaitEventCooperative(inst->wave_ev, eff_cancel);
        if (wrc == TENZZA_PRIM_ERR_CANCELLED) {
            inst->proxy.SignalAbort(TENZZA_PRIM_ERR_CANCELLED);
            SyncStreamOnDevice(inst->device_id, inst->s_comp);
            run_status = TENZZA_PRIM_ERR_CANCELLED;
            break;
        }
        if (wrc != TENZZA_PRIM_OK) {
            inst->proxy.SignalAbort(wrc);
            SyncStreamOnDevice(inst->device_id, inst->s_comp);
            run_status = wrc;
            break;
        }

        if (hipMemcpyAsync(&snap, d_state, sizeof(ScanAggKernelState), hipMemcpyDeviceToHost,
                           inst->s_comp) != hipSuccess) {
            (void)hipGetLastError();
            run_status = TENZZA_PRIM_ERR_KERNEL_LAUNCH;
            break;
        }
        SyncStreamOnDevice(inst->device_id, inst->s_comp);

        if (__atomic_load_n(&inst->proxy.HostHeader()->host_abort_flag, __ATOMIC_ACQUIRE) != 0u ||
            snap.device_abort_seen != 0u) {
            const int32_t herr =
                __atomic_load_n(&inst->proxy.HostHeader()->last_host_errno, __ATOMIC_ACQUIRE);
            if (herr == TENZZA_PRIM_ERR_CANCELLED ||
                (eff_cancel != 0ULL && IsCancelTokenTriggered(eff_cancel))) {
                run_status = TENZZA_PRIM_ERR_CANCELLED;
            } else {
                run_status = TENZZA_PRIM_ERR_IO;
            }
            break;
        }
        if (snap.group_overflow != 0u) {
            run_status = TENZZA_PRIM_ERR_OVERFLOW;
            break;
        }

        const bool all_done =
            (snap.rgs_finished >= num_rgs) &&
            (snap.sps_finished >= snap.sps_scheduled) &&
            (snap.sq_inflight_filter == 0u) &&
            (snap.sq_inflight_payload == 0u) &&
            (snap.deferred_sp_q.head == snap.deferred_sp_q.tail) &&
            (snap.ready_filter_q.head == snap.ready_filter_q.tail) &&
            (snap.ready_payload_q.head == snap.ready_payload_q.tail);
        if (all_done) {
            break;
        }

        // Briefly wait for Host Proxy CQEs if GPU drained all currently ready queues.
        if (snap.sq_inflight_filter > 0u || snap.sq_inflight_payload > 0u) {
            const auto wt0 = std::chrono::steady_clock::now();
            const uint32_t target_cq = snap.cq_head;
            while (__atomic_load_n(&inst->proxy.HostHeader()->cq_tail, __ATOMIC_ACQUIRE) == target_cq &&
                   __atomic_load_n(&inst->proxy.HostHeader()->host_abort_flag, __ATOMIC_ACQUIRE) == 0u) {
                if (eff_cancel != 0ULL && IsCancelTokenTriggered(eff_cancel)) {
                    inst->proxy.SignalAbort(TENZZA_PRIM_ERR_CANCELLED);
                    break;
                }
                const auto elapsed_us = std::chrono::duration_cast<std::chrono::microseconds>(
                                            std::chrono::steady_clock::now() - wt0)
                                            .count();
                if (elapsed_us >= 200) break;
                std::this_thread::yield();
            }
            ring_wait_ns += static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now() - wt0)
                    .count());
        }
    }

    // 6. Quiesce stream & Host Proxy cleanly BEFORE reading outputs or releasing VRAM.
    SyncStreamOnDevice(inst->device_id, inst->s_comp);
    comp_sync.MarkSynced();
    const ProxySessionSummary psum = inst->proxy.EndQuerySession();

    // Populate telemetry regardless of success/error.
    TenzzaGpuSchedulerStats qstats{};
    qstats.waves_executed = static_cast<uint64_t>(snap.stat_waves_executed);
    qstats.subpages_read = static_cast<uint64_t>(snap.stat_subpages_read);
    qstats.subpages_skipped = static_cast<uint64_t>(snap.stat_subpages_skipped);
    qstats.coalesced_ios = psum.coalesced_ios;
    qstats.ring_wait_ns = ring_wait_ns;
    qstats.spill_bytes = psum.spill_bytes;
    qstats.unspill_bytes = psum.unspill_bytes;
    qstats.vram_pool_bytes = total_arena_bytes;
    qstats.transport_kind = transport_kind;
    qstats.io_error_count = psum.io_error_count;

    {
        std::lock_guard<std::mutex> slk(inst->stats_mu);
        inst->last_stats = qstats;
    }
    result_out->stats = qstats;
    result_out->matched_rows = static_cast<uint64_t>(snap.stat_matched_rows);

    if (run_status != TENZZA_PRIM_OK) {
        result_out->status = run_status;
        return run_status;
    }

    // 7. Compact output groups from device hash table into caller buffers.
    std::vector<GroupHashSlot> h_ht(ht_cap);
    std::vector<uint64_t> h_agg_lo(static_cast<size_t>(desc->num_aggs) * ht_cap);
    std::vector<int64_t> h_agg_hi(static_cast<size_t>(desc->num_aggs) * ht_cap);
    std::vector<uint32_t> h_agg_nn(static_cast<size_t>(desc->num_aggs) * ht_cap);

    const bool d2h_ok =
        (hipMemcpyAsync(h_ht.data(), h_state.ht_slots, h_ht.size() * sizeof(GroupHashSlot),
                        hipMemcpyDeviceToHost, inst->s_comp) == hipSuccess) &&
        (hipMemcpyAsync(h_agg_lo.data(), h_state.agg_lo, h_agg_lo.size() * sizeof(uint64_t),
                        hipMemcpyDeviceToHost, inst->s_comp) == hipSuccess) &&
        (hipMemcpyAsync(h_agg_hi.data(), h_state.agg_hi, h_agg_hi.size() * sizeof(int64_t),
                        hipMemcpyDeviceToHost, inst->s_comp) == hipSuccess) &&
        (hipMemcpyAsync(h_agg_nn.data(), h_state.agg_non_null, h_agg_nn.size() * sizeof(uint32_t),
                        hipMemcpyDeviceToHost, inst->s_comp) == hipSuccess);
    SyncStreamOnDevice(inst->device_id, inst->s_comp);
    if (!d2h_ok) {
        (void)hipGetLastError();
        result_out->status = TENZZA_PRIM_ERR_KERNEL_LAUNCH;
        return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
    }

    std::vector<uint32_t> active_slots;
    if (desc->num_group_keys == 0u) {
        active_slots.push_back(0u);
    } else {
        for (uint32_t s = 0u; s < ht_cap; ++s) {
            if (h_ht[s].state == 2u) active_slots.push_back(s);
        }
    }
    if (active_slots.size() > desc->max_groups) {
        result_out->status = TENZZA_PRIM_ERR_OVERFLOW;
        return TENZZA_PRIM_ERR_OVERFLOW;
    }

    const size_t out_n = active_slots.size();
    result_out->out_group_count = static_cast<uint64_t>(out_n);

    if (out_n > 0u) {
        for (uint32_t k = 0u; k < desc->num_group_keys; ++k) {
            std::vector<int64_t> col_keys(out_n);
            std::vector<uint8_t> col_valid(out_n);
            for (size_t i = 0u; i < out_n; ++i) {
                const uint32_t s = active_slots[i];
                col_keys[i] = h_ht[s].keys[k];
                col_valid[i] = ((h_ht[s].key_valid_mask >> k) & 1u) ? 1u : 0u;
            }
            int32_t crc = CopyOutputBuffer(desc->out_group_keys[k], col_keys.data(),
                                           out_n * sizeof(int64_t), desc->dst_is_device != 0u,
                                           inst->device_id, inst->s_comp);
            if (crc != TENZZA_PRIM_OK) {
                result_out->status = crc;
                return crc;
            }
            if (desc->out_group_key_valid != nullptr && desc->out_group_key_valid[k] != nullptr) {
                crc = CopyOutputBuffer(desc->out_group_key_valid[k], col_valid.data(),
                                       out_n * sizeof(uint8_t), desc->dst_is_device != 0u,
                                       inst->device_id, inst->s_comp);
                if (crc != TENZZA_PRIM_OK) {
                    result_out->status = crc;
                    return crc;
                }
            }
        }

        for (uint32_t a = 0u; a < desc->num_aggs; ++a) {
            const uint32_t dslot = desc->aggs[a].dst_slot;
            const bool is_cnt = (desc->aggs[a].agg_op == TENZZA_GPUSCHED_AGG_COUNT_STAR ||
                                 desc->aggs[a].agg_op == TENZZA_GPUSCHED_AGG_COUNT_COL);
            std::vector<uint64_t> col_lo(out_n, 0ULL);
            std::vector<int64_t> col_hi(out_n, 0LL);
            std::vector<uint8_t> col_val(out_n, 0u);
            for (size_t i = 0u; i < out_n; ++i) {
                const uint32_t idx = a * ht_cap + active_slots[i];
                const bool valid = is_cnt || (h_agg_nn[idx] > 0u);
                col_val[i] = valid ? 1u : 0u;
                col_lo[i] = valid ? h_agg_lo[idx] : 0ULL;
                col_hi[i] = valid ? h_agg_hi[idx] : 0LL;
            }
            int32_t crc = CopyOutputBuffer(desc->out_agg_lo[dslot], col_lo.data(),
                                           out_n * sizeof(uint64_t), desc->dst_is_device != 0u,
                                           inst->device_id, inst->s_comp);
            if (crc != TENZZA_PRIM_OK) {
                result_out->status = crc;
                return crc;
            }
            if (desc->out_agg_hi != nullptr && desc->out_agg_hi[dslot] != nullptr) {
                crc = CopyOutputBuffer(desc->out_agg_hi[dslot], col_hi.data(),
                                       out_n * sizeof(int64_t), desc->dst_is_device != 0u,
                                       inst->device_id, inst->s_comp);
                if (crc != TENZZA_PRIM_OK) {
                    result_out->status = crc;
                    return crc;
                }
            }
            if (desc->out_agg_valid != nullptr && desc->out_agg_valid[dslot] != nullptr) {
                crc = CopyOutputBuffer(desc->out_agg_valid[dslot], col_val.data(),
                                       out_n * sizeof(uint8_t), desc->dst_is_device != 0u,
                                       inst->device_id, inst->s_comp);
                if (crc != TENZZA_PRIM_OK) {
                    result_out->status = crc;
                    return crc;
                }
            }
        }
    }

    // Explicitly release transient VRAM arena BEFORE returning -> query_live_bytes == 0!
    arena_owner.reset();
    result_out->status = TENZZA_PRIM_OK;
    return TENZZA_PRIM_OK;
}

} // extern "C"
