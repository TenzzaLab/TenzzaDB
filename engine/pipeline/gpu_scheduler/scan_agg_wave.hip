// SPDX-License-Identifier: Apache-2.0
// Dedicated Wave-Sliced Persistent Worker TU for `tenzza_gpu_scheduler_exec_scan_agg`.
// Supports all 12 standalone `.tzdb` inner codecs (8 fixed + 4 VARCHAR), all 6
// TzdbSubPageLayoutKind layouts, compressed outer frames (LZ4_RAW/RANS_32/LZ4_RANS/ZSTD),
// optional inline E3 bytecode predicates, DuckDB 1.3.0 exact aggregates, and Top-N sorting.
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
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <thread>
#include <vector>

namespace tenzza::pipeline::gpu_sched {

namespace {

constexpr uint32_t kWorkerBlockThreads = 256u;
constexpr uint32_t kWorkerGridBlocks = 32u;
constexpr uint32_t kSmemAggCap = 128u;
constexpr uint32_t kSmemAggMaxAggs = 8u;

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
    uint8_t  outer_codec;
    uint8_t  validity_mode;
    uint8_t  elem_bytes;
    uint8_t  is_signed;
    uint8_t  is_floating;
    uint8_t  has_zone_map;
    uint8_t  layout_kind;
    uint8_t  num_subpages;
    uint8_t  has_bloom64;
    uint16_t rows_per_sp;
    uint32_t sp_offsets[17];
    uint64_t bloom64;
    uint8_t  skip_pruned;
    uint8_t  _pad1[7];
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
    uint32_t e3_idx;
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
    uint32_t num_e3_progs;
    uint32_t fd_stripped_mask;
    uint32_t has_computed_agg_expr;
    uint32_t computed_agg_is_float;
    uint32_t computed_agg_is_signed;
    uint64_t filter_slot_stride;
    uint64_t payload_slot_stride;
    uint64_t filter_sp_slot_stride;

    uint32_t group_key_payload_slots[kMaxGroupKeys];

    DeviceRgSlot *rg_slots;
    DeviceSubPageSlot *sp_slots;
    DeviceChunkColMeta *filter_metas;   /* [fc * num_rgs + rg] */
    DeviceChunkColMeta *filter_sp_metas;/* [fc * num_rgs + rg] (null if !filter_sp_pool) */
    DeviceChunkColMeta *payload_metas;  /* [pc * num_rgs + rg] */
    TzdbSubPageStatsEntry *filter_sp_stats;  /* [fc * num_rgs * 16 + rg * 16 + s] */
    TzdbSubPageResetEntry *filter_sp_resets; /* [fc * num_rgs * 16 + rg * 16 + s] */
    TzdbSubPageResetEntry *payload_sp_resets;/* [pc * num_rgs * 16 + rg * 16 + s] */
    uint8_t  *rg_fsp_splittable;        /* [num_rgs] */
    uint16_t *rg_sp_surv_mask;          /* [num_rgs] */
    DevicePredSpec *preds;
    int64_t *in_set_pool;
    WaveAggSpec *aggs;
    TenzzaExprProgramDesc *e3_progs;
    tenzza::expr::ExprProgramMeta *e3_metas;
    TenzzaExprProgramDesc *computed_agg_prog;
    tenzza::expr::ExprProgramMeta *computed_agg_meta;

    uint64_t *sp_bitmasks;              /* [total_subpages * words_per_sp] */
    uint8_t *filter_pool;
    uint8_t *filter_sp_pool;
    uint8_t *payload_pool;

    DeviceRingQueue free_filter_q;
    DeviceRingQueue free_fsp_q;
    DeviceRingQueue free_payload_q;
    DeviceRingQueue ready_filter_q;
    DeviceRingQueue ready_fsp_q;
    DeviceRingQueue ready_payload_q;
    DeviceRingQueue deferred_sp_q;
    DeviceRingQueue deferred_fsp_q;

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
    uint32_t expr_overflow;
    uint32_t device_abort_seen;
    uint32_t wave_stop_flag;
    uint32_t wave_ctas_exited;

    // Telemetry counters
    unsigned long long stat_waves_executed;
    unsigned long long stat_subpages_read;
    unsigned long long stat_subpages_skipped;
    unsigned long long stat_matched_rows;
};

// ---------------- Device Helpers (Delegated to wave_control_plane.cuh) ----------------

__device__ __forceinline__ CodecDecodeMeta MakeDecodeMeta(const DeviceChunkColMeta &m) {
    CodecDecodeMeta dm{};
    dm.row_count = m.row_count;
    dm.inner_codec = m.inner_codec;
    dm.validity_mode = m.validity_mode;
    dm.elem_bytes = m.elem_bytes;
    dm.is_signed = m.is_signed;
    dm.is_floating = m.is_floating;
    dm.layout_kind = m.layout_kind;
    return dm;
}

// Out-of-line E3 bytecode payload computed-aggregate evaluator (e.g. SUM(a*(1-b))).
static __device__ __noinline__ bool EvalE3PayloadRowDevice(
    const TenzzaExprProgramDesc *prog,
    const tenzza::expr::ExprProgramMeta *meta,
    const DeviceChunkColMeta *payload_metas,
    const TzdbSubPageResetEntry *payload_sp_resets,
    uint32_t num_rgs, uint32_t rg, uint32_t sp_local,
    const uint8_t *pslot_base, uint32_t row_in_rg, uint32_t row_in_sp,
    uint32_t *d_expr_overflow, bool out_is_float, int64_t &iv_out, double &fv_out) {
    auto loader = [&](uint8_t col_idx, uint64_t &val_out, bool &valid_out) {
        const uint32_t slot = static_cast<uint32_t>(col_idx) * num_rgs + rg;
        const DeviceChunkColMeta &pm = payload_metas[slot];
        const CodecDecodeMeta dm = MakeDecodeMeta(pm);
        const TzdbSubPageResetEntry *sr =
            payload_sp_resets ? &payload_sp_resets[slot * TZDB_SUBPAGES_PER_RG + sp_local] : nullptr;
        int64_t iv = 0LL;
        double fv = 0.0;
        uint64_t raw_bits = 0ULL;
        valid_out = DecodeSlotValue(pslot_base + pm.slot_byte_off, dm, row_in_rg, row_in_sp,
                                    iv, fv, &raw_bits, nullptr, sr);
        val_out = valid_out ? raw_bits : 0ULL;
    };
    const auto r = tenzza::expr::inlined::EvalFixedExprWithLoader(*prog, *meta, loader);
    if (r.overflow != 0u) {
        tenzza_dev_atomic_store_u32(d_expr_overflow, 1u);
        return false;
    }
    if (r.valid == 0u) return false;
    if (out_is_float) {
        if (prog->output_dtype == TENZZA_DTYPE_F32) {
            fv_out = static_cast<double>(
                tenzza::common::semantics::BitsToFloat(static_cast<uint32_t>(r.val)));
        } else {
            fv_out = tenzza::common::semantics::BitsToDouble(r.val);
        }
        iv_out = static_cast<int64_t>(fv_out);
    } else {
        iv_out = static_cast<int64_t>(r.val);
        fv_out = (prog->output_dtype == TENZZA_DTYPE_U64)
                     ? static_cast<double>(r.val)
                     : static_cast<double>(iv_out);
    }
    return true;
}

// Out-of-line E3 bytecode predicate evaluator (keeps hot worker path low-register).
static __device__ __noinline__ bool EvalE3PredRowDevice(
    const TenzzaExprProgramDesc *prog,
    const tenzza::expr::ExprProgramMeta *meta,
    const DeviceChunkColMeta *filter_metas,
    const TzdbSubPageResetEntry *filter_sp_resets,
    uint32_t num_rgs, uint32_t rg, uint32_t sp_local,
    const uint8_t *fslot_base, uint32_t row_in_rg, uint32_t row_in_sp,
    uint32_t *d_expr_overflow) {
    auto loader = [&](uint8_t col_idx, uint64_t &val_out, bool &valid_out) {
        const uint32_t slot = static_cast<uint32_t>(col_idx) * num_rgs + rg;
        const DeviceChunkColMeta &fm = filter_metas[slot];
        const CodecDecodeMeta dm = MakeDecodeMeta(fm);
        const TzdbSubPageResetEntry *sr =
            filter_sp_resets ? &filter_sp_resets[slot * TZDB_SUBPAGES_PER_RG + sp_local] : nullptr;
        int64_t iv = 0LL;
        double fv = 0.0;
        uint64_t raw_bits = 0ULL;
        valid_out = DecodeSlotValue(fslot_base + fm.slot_byte_off, dm, row_in_rg, row_in_sp,
                                    iv, fv, &raw_bits, nullptr, sr);
        val_out = valid_out ? raw_bits : 0ULL;
    };
    const auto r = tenzza::expr::inlined::EvalFixedExprWithLoader(*prog, *meta, loader);
    if (r.overflow != 0u) {
        tenzza_dev_atomic_store_u32(d_expr_overflow, 1u);
        return false;
    }
    return (r.valid != 0u) && (r.val != 0ULL);
}

__device__ __forceinline__ bool EvalPredicateRow(const DevicePredSpec &pred, bool valid,
                                                 int64_t iv, double fv, uint64_t v_prefix8,
                                                 bool is_varchar, const int64_t *in_set_pool) {
    if (pred.op == TENZZA_GPUSCHED_PRED_IS_NULL) return !valid;
    if (pred.op == TENZZA_GPUSCHED_PRED_IS_NOT_NULL) return valid;
    if (!valid) return false;

    const bool is_float = (pred.flags & kPredFlagIsFloat) != 0u;
    const bool is_uns = (pred.flags & kPredFlagIsUnsigned) != 0u;
    const bool use_pfx8 = is_varchar && ((pred.flags & kPredFlagVarcharPrefix8) != 0u);
    if (is_float && !is_varchar) {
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
    if (is_uns || is_varchar) {
        const uint64_t uv = use_pfx8 ? v_prefix8 : static_cast<uint64_t>(iv);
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
                    if (uv == static_cast<uint64_t>(in_set_pool[pred.in_set_offset + i])) {
                        return true;
                    }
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

__device__ __forceinline__ void WavePollBackoff(uint32_t ns_hint) {
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    __nanosleep(ns_hint);
#else
    const uint64_t t_end = clock64() + static_cast<uint64_t>(ns_hint);
    while (clock64() < t_end) {
    }
#endif
}

__device__ __forceinline__ bool RgZoneMapAlwaysMatches(const ScanAggKernelState *st, uint32_t rg) {
    if (st->num_preds == 0u || st->num_filter_cols == 0u) return false;
    for (uint32_t fc = 0u; fc < st->num_filter_cols; ++fc) {
        if (st->filter_metas[fc * st->num_rgs + rg].fd < 0) return false;
    }
    for (uint32_t p = 0u; p < st->num_preds; ++p) {
        const DevicePredSpec &pred = st->preds[p];
        if (pred.e3_idx != kNoE3Idx) return false;
        const DeviceChunkColMeta &m = st->filter_metas[pred.col_slot * st->num_rgs + rg];
        if (pred.op == TENZZA_GPUSCHED_PRED_IS_NULL) {
            if (m.validity_mode == TZDB_VAL_ALL_NULL ||
                (m.has_zone_map != 0u && m.null_count >= m.row_count)) {
                continue;
            }
            return false;
        }
        const bool no_nulls =
            (m.validity_mode == TZDB_VAL_ALL_VALID) ||
            (m.has_zone_map != 0u && m.null_count == 0ULL && m.validity_mode != TZDB_VAL_ALL_NULL);
        if (!no_nulls) return false;
        if (pred.op == TENZZA_GPUSCHED_PRED_IS_NOT_NULL) continue;
        if (m.has_zone_map == 0u || m.is_floating != 0u || IsVarcharInnerCodec(m.inner_codec)) return false;
        if ((pred.flags & kPredFlagIsFloat) != 0u) return false;
        const bool pred_uns = (pred.flags & kPredFlagIsUnsigned) != 0u;
        if (pred_uns && m.is_signed != 0u) return false;
        if (!pred_uns && m.is_signed == 0u && m.elem_bytes == 8u) return false;
        if (pred_uns) {
            const uint64_t mn = static_cast<uint64_t>(m.min_i64);
            const uint64_t mx = static_cast<uint64_t>(m.max_i64);
            if (mn > mx) return false;
            const uint64_t lo = static_cast<uint64_t>(pred.lo_i64);
            const uint64_t hi = static_cast<uint64_t>(pred.hi_i64);
            bool ok = false;
            if (pred.op == TENZZA_GPUSCHED_PRED_EQ) ok = (mn == lo && mx == lo);
            else if (pred.op == TENZZA_GPUSCHED_PRED_NE) ok = (mx < lo || mn > lo);
            else if (pred.op == TENZZA_GPUSCHED_PRED_LT) ok = (mx < lo);
            else if (pred.op == TENZZA_GPUSCHED_PRED_LE) ok = (mx <= lo);
            else if (pred.op == TENZZA_GPUSCHED_PRED_GT) ok = (mn > lo);
            else if (pred.op == TENZZA_GPUSCHED_PRED_GE) ok = (mn >= lo);
            else if (pred.op == TENZZA_GPUSCHED_PRED_BETWEEN) ok = (mn >= lo && mx <= hi);
            if (!ok) return false;
        } else {
            if (m.min_i64 > m.max_i64) return false;
            bool ok = false;
            if (pred.op == TENZZA_GPUSCHED_PRED_EQ) ok = (m.min_i64 == pred.lo_i64 && m.max_i64 == pred.lo_i64);
            else if (pred.op == TENZZA_GPUSCHED_PRED_NE) ok = (m.max_i64 < pred.lo_i64 || m.min_i64 > pred.lo_i64);
            else if (pred.op == TENZZA_GPUSCHED_PRED_LT) ok = (m.max_i64 < pred.lo_i64);
            else if (pred.op == TENZZA_GPUSCHED_PRED_LE) ok = (m.max_i64 <= pred.lo_i64);
            else if (pred.op == TENZZA_GPUSCHED_PRED_GT) ok = (m.min_i64 > pred.lo_i64);
            else if (pred.op == TENZZA_GPUSCHED_PRED_GE) ok = (m.min_i64 >= pred.lo_i64);
            else if (pred.op == TENZZA_GPUSCHED_PRED_BETWEEN) ok = (m.min_i64 >= pred.lo_i64 && m.max_i64 <= pred.hi_i64);
            if (!ok) return false;
        }
    }
    return true;
}

__device__ __forceinline__ bool RgZoneMapMayMatch(const ScanAggKernelState *st, uint32_t rg) {
    for (uint32_t p = 0u; p < st->num_preds; ++p) {
        const DevicePredSpec &pred = st->preds[p];
        if (pred.e3_idx != kNoE3Idx) continue;
        const DeviceChunkColMeta &m = st->filter_metas[pred.col_slot * st->num_rgs + rg];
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

__device__ __forceinline__ bool SubPageStatsMayMatch(const ScanAggKernelState *st, uint32_t rg,
                                                     uint32_t sp_local, uint32_t sp_rows) {
    if (st->filter_sp_stats == nullptr) return true;
    for (uint32_t p = 0u; p < st->num_preds; ++p) {
        const DevicePredSpec &pred = st->preds[p];
        if (pred.e3_idx != kNoE3Idx) continue;
        const TzdbSubPageStatsEntry &se =
            st->filter_sp_stats[(pred.col_slot * st->num_rgs + rg) * TZDB_SUBPAGES_PER_RG + sp_local];
        if (!EvalSubPageStatsPredMayMatch(
                se, sp_rows, pred.op, pred.flags, pred.lo_i64, pred.hi_i64, pred.lo_f64,
                pred.hi_f64, pred.in_set_offset, pred.in_set_count, st->in_set_pool)) {
            return false;
        }
    }
    return true;
}

__device__ __forceinline__ bool IssueSubPageSqesBlock0(ScanAggKernelState *st,
                                                       MappedRingHeader *hdr,
                                                       GpuIoSqEntry *sq,
                                                       uint32_t sp_id,
                                                       uint32_t slot,
                                                       bool is_filter,
                                                       const volatile uint32_t *d_cancel_flag) {
    const uint32_t rg = st->sp_slots[sp_id].rg_idx;
    const uint32_t sp_local = st->sp_slots[sp_id].sp_local;
    const uint32_t ncols = is_filter ? st->num_filter_cols : st->num_payload_cols;
    const uint32_t col_base = is_filter ? st->num_payload_cols : 0u;
    const DeviceChunkColMeta *metas = is_filter ? st->filter_sp_metas : st->payload_metas;
    const uint64_t slot_base = reinterpret_cast<uint64_t>(
        is_filter ? (st->filter_sp_pool + static_cast<uint64_t>(slot) * st->filter_sp_slot_stride)
                  : (st->payload_pool + static_cast<uint64_t>(slot) * st->payload_slot_stride));

    st->sp_slots[sp_id].payload_slot = slot;
    st->sp_slots[sp_id].pin_refcnt = 1u;
    st->sp_slots[sp_id].cols_pending = ncols;
    st->sp_slots[sp_id].state = SP_STATE_IN_FLIGHT;
    atomicAdd(is_filter ? &st->sq_inflight_filter : &st->sq_inflight_payload, ncols);
    if (!is_filter || st->num_payload_cols == 0u) atomicAdd(&st->stat_subpages_read, 1ULL);

    for (uint32_t c = 0u; c < ncols; ++c) {
        const DeviceChunkColMeta &m = metas[c * st->num_rgs + rg];
        uint64_t foff = m.file_offset;
        uint64_t flen = m.compressed_bytes;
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
        if (!WaveEmitSqEntryBlock0(&st->dev_sq_tail, hdr, sq, OP_READ_SUBPAGE, sp_id, slot,
                                   m.fd, col_base + c, foff, flen, slot_base + m.slot_byte_off,
                                   0ULL, 0u, flags, d_cancel_flag, &st->device_abort_seen,
                                   &st->wave_stop_flag, &st->group_overflow, &st->expr_overflow)) {
            return false;
        }
    }
    return true;
}

__device__ __forceinline__ void ControlPlaneStepBlock0(ScanAggKernelState *st,
                                                       MappedRingHeader *hdr,
                                                       GpuIoSqEntry *sq,
                                                       GpuIoCqEntry *cq,
                                                       const volatile uint32_t *d_cancel_flag) {
    // Step A: Drain completed CQEs from Host Proxy into VRAM ready queues.
    WaveDrainCqesBlock0(&st->cq_head, hdr, cq, d_cancel_flag, &st->device_abort_seen,
                        &st->wave_stop_flag, &st->group_overflow, &st->expr_overflow, 64u,
                        [&](uint32_t op, uint32_t item, uint32_t, uint32_t col, uint64_t) {
                            if (op == OP_READ_RG) {
                                atomicSub(&st->sq_inflight_filter, 1u);
                                if (tenzza_dev_atomic_sub_u32(&st->rg_slots[item].cols_pending, 1u) == 1u) {
                                    st->rg_slots[item].state = RG_STATE_READY;
                                    (void)DevRingQueuePush(&st->ready_filter_q, item,
                                                           &st->device_abort_seen,
                                                           &st->group_overflow, &st->expr_overflow);
                                }
                            } else if (op == OP_READ_SUBPAGE) {
                                if (col >= st->num_payload_cols) {
                                    atomicSub(&st->sq_inflight_filter, 1u);
                                    if (tenzza_dev_atomic_sub_u32(&st->sp_slots[item].cols_pending, 1u) == 1u) {
                                        st->sp_slots[item].state = SP_STATE_READY;
                                        (void)DevRingQueuePush(&st->ready_fsp_q, item,
                                                               &st->device_abort_seen,
                                                               &st->group_overflow, &st->expr_overflow);
                                    }
                                } else {
                                    atomicSub(&st->sq_inflight_payload, 1u);
                                    if (tenzza_dev_atomic_sub_u32(&st->sp_slots[item].cols_pending, 1u) == 1u) {
                                        st->sp_slots[item].state = SP_STATE_READY;
                                        (void)DevRingQueuePush(&st->ready_payload_q, item,
                                                               &st->device_abort_seen,
                                                               &st->group_overflow, &st->expr_overflow);
                                    }
                                }
                            }
                        });

    // Step B: Promote deferred payload sub-pages when payload slots and SQ space are available.
    if (!WavePollExternalAbortBlock0(hdr, d_cancel_flag, &st->device_abort_seen,
                                     &st->wave_stop_flag, &st->group_overflow, &st->expr_overflow) &&
        st->num_payload_cols > 0u) {
        for (int p = 0; p < 32; ++p) {
            if (tenzza_dev_atomic_load_u32(&st->sq_inflight_payload) + st->num_payload_cols >
                st->max_inflight_payload) {
                break;
            }
            const uint32_t pending_sq = tenzza_dev_atomic_load_u32(&st->dev_sq_tail) -
                                        tenzza_sys_atomic_load_u32(&hdr->sq_head);
            if (pending_sq + st->num_payload_cols + 16u >= hdr->ring_capacity) break;
            uint32_t sp_id = 0u;
            if (!DevRingQueueTryPop(&st->deferred_sp_q, sp_id, &st->device_abort_seen,
                                    &st->group_overflow, &st->expr_overflow)) {
                break;
            }
            uint32_t pslot = 0u;
            if (DevRingQueueTryPop(&st->free_payload_q, pslot, &st->device_abort_seen,
                                   &st->group_overflow, &st->expr_overflow)) {
                if (!IssueSubPageSqesBlock0(st, hdr, sq, sp_id, pslot, false, d_cancel_flag)) break;
            } else {
                (void)DevRingQueuePush(&st->deferred_sp_q, sp_id, &st->device_abort_seen,
                                       &st->group_overflow, &st->expr_overflow);
                break;
            }
        }
    }

    // Step B2: Promote deferred surviving filter sub-pages (sub-page-level filter I/O!).
    if (!WavePollExternalAbortBlock0(hdr, d_cancel_flag, &st->device_abort_seen,
                                     &st->wave_stop_flag, &st->group_overflow, &st->expr_overflow) &&
        st->filter_sp_pool != nullptr && st->num_filter_cols > 0u) {
        const uint32_t F = st->num_filter_cols;
        for (int p = 0; p < 32; ++p) {
            if (tenzza_dev_atomic_load_u32(&st->sq_inflight_filter) + F > st->max_inflight_filter) break;
            const uint32_t pending_sq = tenzza_dev_atomic_load_u32(&st->dev_sq_tail) -
                                        tenzza_sys_atomic_load_u32(&hdr->sq_head);
            if (pending_sq + F + 16u >= hdr->ring_capacity) break;
            uint32_t sp_id = 0u;
            if (!DevRingQueueTryPop(&st->deferred_fsp_q, sp_id, &st->device_abort_seen,
                                    &st->group_overflow, &st->expr_overflow)) break;
            uint32_t fspslot = 0u;
            if (DevRingQueueTryPop(&st->free_fsp_q, fspslot, &st->device_abort_seen,
                                   &st->group_overflow, &st->expr_overflow)) {
                if (!IssueSubPageSqesBlock0(st, hdr, sq, sp_id, fspslot, true, d_cancel_flag)) break;
            } else {
                (void)DevRingQueuePush(&st->deferred_fsp_q, sp_id, &st->device_abort_seen,
                                       &st->group_overflow, &st->expr_overflow);
                break;
            }
        }
    }

    // Step C: Prefetch Filter RGs (or schedule filter-free / ZoneMap-pruned RGs).
    if (!WavePollExternalAbortBlock0(hdr, d_cancel_flag, &st->device_abort_seen,
                                     &st->wave_stop_flag, &st->group_overflow, &st->expr_overflow)) {
        for (int r = 0; r < 16; ++r) {
            const uint32_t F = st->num_filter_cols;
            if (F == 0u) {
                const uint32_t rg = atomicAdd(&st->next_rg_to_issue, 1u);
                if (rg >= st->num_rgs) break;
                st->rg_slots[rg].filter_slot = kQueueEmptySentinel;
                st->rg_slots[rg].state = RG_STATE_READY;
                (void)DevRingQueuePush(&st->ready_filter_q, rg, &st->device_abort_seen,
                                       &st->group_overflow, &st->expr_overflow);
                continue;
            }
            if (tenzza_dev_atomic_load_u32(&st->sq_inflight_filter) + F > st->max_inflight_filter) {
                break;
            }
            const uint32_t pending_sq = tenzza_dev_atomic_load_u32(&st->dev_sq_tail) -
                                        tenzza_sys_atomic_load_u32(&hdr->sq_head);
            if (pending_sq + F + 16u >= hdr->ring_capacity) break;
            if (tenzza_dev_atomic_load_u32(&st->next_rg_to_issue) >= st->num_rgs) break;
            uint32_t fslot = 0u;
            if (!DevRingQueueTryPop(&st->free_filter_q, fslot, &st->device_abort_seen,
                                    &st->group_overflow, &st->expr_overflow)) {
                break;
            }
            const uint32_t rg = atomicAdd(&st->next_rg_to_issue, 1u);
            if (rg >= st->num_rgs) {
                (void)DevRingQueuePush(&st->free_filter_q, fslot, &st->device_abort_seen,
                                       &st->group_overflow, &st->expr_overflow);
                break;
            }
            if (!RgZoneMapMayMatch(st, rg)) {
                const uint32_t nsp = st->rg_slots[rg].num_subpages;
                const uint32_t sp0 = st->rg_slots[rg].sp_base_id;
                for (uint32_t s = 0u; s < nsp; ++s) st->sp_slots[sp0 + s].state = SP_STATE_DONE;
                st->rg_slots[rg].state = RG_STATE_DONE;
                atomicAdd(&st->stat_subpages_skipped, static_cast<unsigned long long>(nsp));
                __threadfence();
                atomicAdd(&st->rgs_finished, 1u);
                (void)DevRingQueuePush(&st->free_filter_q, fslot, &st->device_abort_seen,
                                       &st->group_overflow, &st->expr_overflow);
                continue;
            }
            if (RgZoneMapAlwaysMatches(st, rg)) {
                st->rg_slots[rg].filter_slot = kQueueEmptySentinel;
                st->rg_slots[rg].state = RG_STATE_READY;
                (void)DevRingQueuePush(&st->free_filter_q, fslot, &st->device_abort_seen,
                                       &st->group_overflow, &st->expr_overflow);
                (void)DevRingQueuePush(&st->ready_filter_q, rg, &st->device_abort_seen,
                                       &st->group_overflow, &st->expr_overflow);
                continue;
            }
            if (st->filter_sp_stats != nullptr && st->rg_slots[rg].num_subpages >= 2u) {
                const uint32_t nsp = st->rg_slots[rg].num_subpages;
                const uint32_t sp0 = st->rg_slots[rg].sp_base_id;
                uint16_t surv_mask = 0u;
                uint32_t surv_cnt = 0u;
                for (uint32_t s = 0u; s < nsp; ++s) {
                    if (SubPageStatsMayMatch(st, rg, s, st->sp_slots[sp0 + s].sp_rows)) {
                        surv_mask |= static_cast<uint16_t>(1u << s);
                        ++surv_cnt;
                    }
                }
                if (surv_cnt == 0u) {
                    for (uint32_t s = 0u; s < nsp; ++s) st->sp_slots[sp0 + s].state = SP_STATE_DONE;
                    st->rg_slots[rg].state = RG_STATE_DONE;
                    atomicAdd(&st->stat_subpages_skipped, static_cast<unsigned long long>(nsp));
                    __threadfence();
                    atomicAdd(&st->rgs_finished, 1u);
                    (void)DevRingQueuePush(&st->free_filter_q, fslot, &st->device_abort_seen,
                                           &st->group_overflow, &st->expr_overflow);
                    continue;
                }
                if (surv_cnt < nsp && st->filter_sp_pool != nullptr &&
                    st->rg_fsp_splittable != nullptr && st->rg_fsp_splittable[rg] != 0u) {
                    st->rg_slots[rg].filter_slot = kQueueEmptySentinel;
                    st->rg_slots[rg].pin_refcnt = surv_cnt;
                    st->rg_slots[rg].state = RG_STATE_IN_FLIGHT;
                    __threadfence();
                    (void)DevRingQueuePush(&st->free_filter_q, fslot, &st->device_abort_seen,
                                           &st->group_overflow, &st->expr_overflow);
                    for (uint32_t s = 0u; s < nsp; ++s) {
                        const uint32_t sid = sp0 + s;
                        if (((surv_mask >> s) & 1u) == 0u) {
                            st->sp_slots[sid].state = SP_STATE_DONE;
                            atomicAdd(&st->stat_subpages_skipped, 1ULL);
                        } else {
                            st->sp_slots[sid].state = SP_STATE_DEFERRED;
                            (void)DevRingQueuePush(&st->deferred_fsp_q, sid, &st->device_abort_seen,
                                                   &st->group_overflow, &st->expr_overflow);
                        }
                    }
                    continue;
                }
                if (st->rg_sp_surv_mask != nullptr) st->rg_sp_surv_mask[rg] = surv_mask;
            } else if (st->rg_sp_surv_mask != nullptr) {
                st->rg_sp_surv_mask[rg] = 0xFFFFu;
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
                if (!WaveEmitSqEntryBlock0(&st->dev_sq_tail, hdr, sq, OP_READ_RG, rg, fslot, m.fd,
                                           fc, m.file_offset, m.compressed_bytes,
                                           slot_base + m.slot_byte_off, 0ULL, 0u,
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

__device__ __forceinline__ bool ScanAggAllDoneDevice(const ScanAggKernelState *st,
                                                     uint32_t &sq_in_out,
                                                     uint32_t &ready_depth_out,
                                                     uint32_t &rgs_done_out,
                                                     uint32_t &sps_sched_out,
                                                     uint32_t &sps_done_out) {
    rgs_done_out = tenzza_dev_atomic_load_u32(&st->rgs_finished);
    sps_sched_out = tenzza_dev_atomic_load_u32(&st->sps_scheduled);
    sps_done_out = tenzza_dev_atomic_load_u32(&st->sps_finished);
    sq_in_out = tenzza_dev_atomic_load_u32(&st->sq_inflight_filter) +
                tenzza_dev_atomic_load_u32(&st->sq_inflight_payload);
    const uint32_t rf_d = tenzza_dev_atomic_load_u32(&st->ready_filter_q.tail) -
                          tenzza_dev_atomic_load_u32(&st->ready_filter_q.head);
    const uint32_t rfsp_d = (st->filter_sp_pool != nullptr)
                                ? (tenzza_dev_atomic_load_u32(&st->ready_fsp_q.tail) -
                                   tenzza_dev_atomic_load_u32(&st->ready_fsp_q.head))
                                : 0u;
    const uint32_t rp_d = tenzza_dev_atomic_load_u32(&st->ready_payload_q.tail) -
                          tenzza_dev_atomic_load_u32(&st->ready_payload_q.head);
    const uint32_t ds_d = tenzza_dev_atomic_load_u32(&st->deferred_sp_q.tail) -
                          tenzza_dev_atomic_load_u32(&st->deferred_sp_q.head);
    const uint32_t dfsp_d = (st->filter_sp_pool != nullptr)
                                ? (tenzza_dev_atomic_load_u32(&st->deferred_fsp_q.tail) -
                                   tenzza_dev_atomic_load_u32(&st->deferred_fsp_q.head))
                                : 0u;
    ready_depth_out = rf_d + rfsp_d + rp_d;
    return (rgs_done_out >= st->num_rgs) && (sps_done_out >= sps_sched_out) &&
           (sq_in_out == 0u) && (ready_depth_out == 0u) && (ds_d == 0u) && (dfsp_d == 0u);
}

// ---------------- Wave-Sliced Persistent Worker Kernel ----------------
// Block 0 (when gridDim.x > 1) is the SOLE mapped-ring CQE poller & SQ emitter;
// worker CTAs 1..gridDim.x-1 consume ready items exclusively from VRAM queues with
// zero PCIe mapped-memory polling. Single-CTA mode (gridDim.x == 1) handles both.
__global__ void ScanAggWaveWorkerKernel(ScanAggKernelState *st,
                                        MappedRingHeader *hdr,
                                        GpuIoSqEntry *sq,
                                        GpuIoCqEntry *cq,
                                        MappedProgressTail *progress_tail,
                                        const volatile uint32_t *d_cancel_flag,
                                        uint64_t wave_max_cycles) {
    const uint32_t tid = threadIdx.x;
    const uint64_t wave_t0 = clock64();
    const bool dedicated_ctrl_cta = (gridDim.x > 1u && blockIdx.x == 0u);

    __shared__ uint32_t s_task_kind; // 0=exit, 1=payload_sp, 2=filter_rg, 3=continue_poll
    __shared__ uint32_t s_item_id;
    __shared__ uint32_t s_use_smem;
    __shared__ uint32_t s_sp_popcnt[TZDB_SUBPAGES_PER_RG];
    __shared__ uint32_t s_gslot[kSmemAggCap];
    __shared__ uint64_t s_agg_lo[kSmemAggMaxAggs * kSmemAggCap];
    __shared__ int64_t  s_agg_hi[kSmemAggMaxAggs * kSmemAggCap];
    __shared__ uint32_t s_agg_nn[kSmemAggMaxAggs * kSmemAggCap];

    if (blockIdx.x == 0u && tid == 0u) {
        atomicAdd(&st->stat_waves_executed, 1ULL);
    }

    if (dedicated_ctrl_cta) {
        // Dedicated Block-0-only PCIe mapped-ring poller & SQ emitter.
        if (tid == 0u) {
            uint32_t poll_iter = 0u;
            while (true) {
                if (WavePollExternalAbortBlock0(hdr, d_cancel_flag, &st->device_abort_seen,
                                                &st->wave_stop_flag, &st->group_overflow,
                                                &st->expr_overflow)) {
                    break;
                }
                ControlPlaneStepBlock0(st, hdr, sq, cq, d_cancel_flag);
                uint32_t sq_in = 0u, r_depth = 0u, rgs_done = 0u, sps_sched = 0u, sps_done = 0u;
                const bool done =
                    ScanAggAllDoneDevice(st, sq_in, r_depth, rgs_done, sps_sched, sps_done);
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
                        progress_tail, tenzza_dev_atomic_load_u32(&st->cq_head),
                        rgs_done + sps_done, st->num_rgs + sps_sched, 0u, 0u, sq_in, r_depth,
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
                s_task_kind = 0u;
                s_item_id = 0u;
                s_use_smem = 0u;

                if (gridDim.x == 1u) {
                    if (!WavePollExternalAbortBlock0(hdr, d_cancel_flag, &st->device_abort_seen,
                                                     &st->wave_stop_flag, &st->group_overflow,
                                                     &st->expr_overflow)) {
                        ControlPlaneStepBlock0(st, hdr, sq, cq, d_cancel_flag);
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
                        s_task_kind = 1u;
                        s_item_id = item;
                        s_use_smem =
                            (st->num_aggs <= kSmemAggMaxAggs &&
                             (st->num_group_keys == 0u ||
                              tenzza_dev_atomic_load_u32(&st->num_groups_inserted) <= kSmemAggCap))
                                ? 1u
                                : 0u;
                    } else if (st->filter_sp_pool != nullptr &&
                               DevRingQueueTryPop(&st->ready_fsp_q, item, &st->device_abort_seen,
                                                  &st->group_overflow, &st->expr_overflow)) {
                        s_task_kind = 4u;
                        s_item_id = item;
                    } else if (DevRingQueueTryPop(&st->ready_filter_q, item, &st->device_abort_seen,
                                                  &st->group_overflow, &st->expr_overflow)) {
                        s_task_kind = 2u;
                        s_item_id = item;
                    } else {
                        uint32_t sq_in = 0u, r_d = 0u, rg_d = 0u, sp_s = 0u, sp_d = 0u;
                        const bool all_done =
                            ScanAggAllDoneDevice(st, sq_in, r_d, rg_d, sp_s, sp_d);
                        if (!all_done) {
                            s_task_kind = 3u;
                            WavePollBackoff((gridDim.x == 1u) ? 1000u : 2000u);
                        }
                    }
                }
            }
            __syncthreads();

            const uint32_t task_kind = s_task_kind;
            const uint32_t item_id = s_item_id;
            const bool use_smem = (s_use_smem != 0u);
            __syncthreads();

            if (task_kind == 0u) break;
            if (task_kind == 3u) continue;

            if (task_kind == 1u) {
                // ---------- Payload Sub-Page Decode & Grouped/Ungrouped Aggregation ----------
                const uint32_t sp_id = item_id;
                const DeviceSubPageSlot sp_info = st->sp_slots[sp_id];
                const uint32_t rg = sp_info.rg_idx;
                const uint32_t sp_rows = sp_info.sp_rows;
                const uint32_t pslot = sp_info.payload_slot;
                const uint8_t *slot_base =
                    st->payload_pool + static_cast<uint64_t>(pslot) * st->payload_slot_stride;
                const uint64_t *mask =
                    st->sp_bitmasks + static_cast<uint64_t>(sp_id) * st->words_per_sp;

                if (use_smem) {
                    for (uint32_t c = tid; c < kSmemAggCap; c += blockDim.x) {
                        s_gslot[c] = kQueueEmptySentinel;
                    }
                    for (uint32_t a = 0u; a < st->num_aggs; ++a) {
                        const WaveAggSpec &agg = st->aggs[a];
                        uint64_t fill_lo = 0ULL;
                        const bool is_u64 = (agg.flags & kWaveAggFlagInputU64) != 0u;
                        if (agg.agg_op == TENZZA_GPUSCHED_AGG_MIN_I64) {
                            fill_lo = is_u64 ? 0xFFFFFFFFFFFFFFFFULL
                                             : static_cast<uint64_t>(0x7FFFFFFFFFFFFFFFLL);
                        } else if (agg.agg_op == TENZZA_GPUSCHED_AGG_MAX_I64) {
                            fill_lo = is_u64 ? 0ULL : static_cast<uint64_t>(0x8000000000000000ULL);
                        } else if (agg.agg_op == TENZZA_GPUSCHED_AGG_MIN_F64 ||
                                   agg.agg_op == TENZZA_GPUSCHED_AGG_MAX_F64) {
                            fill_lo = kUnusedF64Sentinel;
                        }
                        const uint32_t base = a * kSmemAggCap;
                        for (uint32_t c = tid; c < kSmemAggCap; c += blockDim.x) {
                            s_agg_lo[base + c] = fill_lo;
                            s_agg_hi[base + c] = 0LL;
                            s_agg_nn[base + c] = 0u;
                        }
                    }
                    __syncthreads();
                }

                for (uint32_t r = tid; r < sp_rows; r += blockDim.x) {
                    if (tenzza_dev_atomic_load_u32(&st->group_overflow) != 0u ||
                        tenzza_dev_atomic_load_u32(&st->expr_overflow) != 0u) break;
                    if (((mask[r >> 6u] >> (r & 63u)) & 1ULL) == 0ULL) continue;
                    const uint32_t row_in_rg = sp_info.sp_row_start + r;

                    int64_t gkeys[kMaxGroupKeys] = {0LL, 0LL, 0LL, 0LL};
                    uint32_t gvalid_mask = 0u;
                    for (uint32_t k = 0u; k < st->num_group_keys; ++k) {
                        const uint32_t pc = st->group_key_payload_slots[k];
                        const uint32_t pslot_m = pc * st->num_rgs + rg;
                        const DeviceChunkColMeta &m = st->payload_metas[pslot_m];
                        const CodecDecodeMeta dm = MakeDecodeMeta(m);
                        const TzdbSubPageResetEntry *sr =
                            st->payload_sp_resets
                                ? &st->payload_sp_resets[pslot_m * TZDB_SUBPAGES_PER_RG + sp_info.sp_local]
                                : nullptr;
                        int64_t kv = 0LL;
                        double kfv = 0.0;
                        if (DecodeSlotValue(slot_base + m.slot_byte_off, dm, row_in_rg, r, kv, kfv,
                                            nullptr, nullptr, sr)) {
                            gkeys[k] = kv;
                            gvalid_mask |= (1u << k);
                        }
                    }

                    const uint32_t gslot = WaveFindOrInsertGroup(
                        st->ht_slots, st->ht_cap, st->ht_mask, st->num_group_keys, st->max_groups,
                        gkeys, gvalid_mask, st->fd_stripped_mask, &st->num_groups_inserted,
                        &st->group_overflow);
                    if (gslot == kQueueEmptySentinel) break;

                    uint32_t cidx = kQueueEmptySentinel;
                    if (use_smem) {
                        const uint32_t base = (gslot ^ (gslot >> 7u)) & (kSmemAggCap - 1u);
                        for (uint32_t pr = 0u; pr < 8u; ++pr) {
                            const uint32_t cand = (base + pr) & (kSmemAggCap - 1u);
                            const uint32_t cur = tenzza_dev_atomic_load_u32(&s_gslot[cand]);
                            if (cur == gslot) {
                                cidx = cand;
                                break;
                            }
                            if (cur == kQueueEmptySentinel) {
                                const uint32_t prev = atomicCAS(&s_gslot[cand], kQueueEmptySentinel, gslot);
                                if (prev == kQueueEmptySentinel || prev == gslot) {
                                    cidx = cand;
                                    break;
                                }
                            }
                        }
                    }

                    uint64_t *dst_lo = (cidx != kQueueEmptySentinel) ? s_agg_lo : st->agg_lo;
                    int64_t  *dst_hi = (cidx != kQueueEmptySentinel) ? s_agg_hi : st->agg_hi;
                    uint32_t *dst_nn = (cidx != kQueueEmptySentinel) ? s_agg_nn : st->agg_non_null;
                    const uint32_t dst_stride = (cidx != kQueueEmptySentinel) ? kSmemAggCap : st->ht_cap;
                    const uint32_t dst_slot = (cidx != kQueueEmptySentinel) ? cidx : gslot;

                    for (uint32_t a = 0u; a < st->num_aggs; ++a) {
                        const WaveAggSpec &agg = st->aggs[a];
                        const uint32_t idx = a * dst_stride + dst_slot;
                        if (agg.agg_op == TENZZA_GPUSCHED_AGG_COUNT_STAR) {
                            atomicAdd(reinterpret_cast<unsigned long long *>(&dst_lo[idx]), 1ULL);
                            continue;
                        }
                        int64_t iv = 0LL;
                        double fv = 0.0;
                        bool valid = false;
                        bool is_signed = true;
                        if (agg.payload_col_slot == TENZZA_NO_COL &&
                            st->has_computed_agg_expr != 0u) {
                            valid = EvalE3PayloadRowDevice(
                                st->computed_agg_prog, st->computed_agg_meta, st->payload_metas,
                                st->payload_sp_resets, st->num_rgs, rg, sp_info.sp_local,
                                slot_base, row_in_rg, r, &st->expr_overflow,
                                st->computed_agg_is_float != 0u, iv, fv);
                            is_signed = (st->computed_agg_is_signed != 0u);
                        } else {
                            const uint32_t pslot_m = agg.payload_col_slot * st->num_rgs + rg;
                            const DeviceChunkColMeta &m = st->payload_metas[pslot_m];
                            const CodecDecodeMeta dm = MakeDecodeMeta(m);
                            const TzdbSubPageResetEntry *sr =
                                st->payload_sp_resets
                                    ? &st->payload_sp_resets[pslot_m * TZDB_SUBPAGES_PER_RG + sp_info.sp_local]
                                    : nullptr;
                            valid = DecodeSlotValue(slot_base + m.slot_byte_off, dm, row_in_rg, r,
                                                    iv, fv, nullptr, nullptr, sr);
                            is_signed = (m.is_signed != 0u);
                        }
                        if (!valid) continue;
                        WaveAccumulateAggSlot(dst_lo, dst_hi, dst_nn, idx, agg, is_signed, iv, fv);
                    }
                }
                __syncthreads();

                if (use_smem) {
                    for (uint32_t c = tid; c < kSmemAggCap; c += blockDim.x) {
                        const uint32_t gslot = s_gslot[c];
                        if (gslot == kQueueEmptySentinel) continue;
                        for (uint32_t a = 0u; a < st->num_aggs; ++a) {
                            const WaveAggSpec &agg = st->aggs[a];
                            const uint32_t sidx = a * kSmemAggCap + c;
                            const uint32_t gidx = a * st->ht_cap + gslot;
                            if (agg.agg_op == TENZZA_GPUSCHED_AGG_COUNT_STAR ||
                                agg.agg_op == TENZZA_GPUSCHED_AGG_COUNT_COL) {
                                const uint64_t cnt = s_agg_lo[sidx];
                                if (cnt != 0ULL) {
                                    atomicAdd(reinterpret_cast<unsigned long long *>(&st->agg_lo[gidx]),
                                              static_cast<unsigned long long>(cnt));
                                }
                                continue;
                            }
                            const uint32_t nn = s_agg_nn[sidx];
                            if (nn == 0u) continue;
                            switch (agg.agg_op) {
                                case TENZZA_GPUSCHED_AGG_SUM_I128: {
                                    const uint64_t lo_add = s_agg_lo[sidx];
                                    const int64_t hi_add = s_agg_hi[sidx];
                                    const unsigned long long old_lo = atomicAdd(
                                        reinterpret_cast<unsigned long long *>(&st->agg_lo[gidx]),
                                        static_cast<unsigned long long>(lo_add));
                                    const int64_t carry =
                                        (static_cast<uint64_t>(old_lo) + lo_add <
                                         static_cast<uint64_t>(old_lo))
                                            ? 1LL
                                            : 0LL;
                                    const int64_t hi_delta = hi_add + carry;
                                    if (hi_delta != 0LL) {
                                        atomicAdd(reinterpret_cast<unsigned long long *>(&st->agg_hi[gidx]),
                                                  static_cast<unsigned long long>(hi_delta));
                                    }
                                    atomicAdd(&st->agg_non_null[gidx], nn);
                                    break;
                                }
                                case TENZZA_GPUSCHED_AGG_SUM_F64:
                                    WaveAtomicAddF64(
                                        &st->agg_lo[gidx],
                                        tenzza::common::semantics::BitsToDouble(s_agg_lo[sidx]));
                                    atomicAdd(&st->agg_non_null[gidx], nn);
                                    break;
                                case TENZZA_GPUSCHED_AGG_MIN_I64:
                                    if ((agg.flags & kWaveAggFlagInputU64) != 0u) {
                                        WaveAtomicMinMaxInt<uint64_t, false>(&st->agg_lo[gidx],
                                                                             s_agg_lo[sidx]);
                                    } else {
                                        WaveAtomicMinMaxInt<int64_t, false>(
                                            &st->agg_lo[gidx], static_cast<int64_t>(s_agg_lo[sidx]));
                                    }
                                    atomicAdd(&st->agg_non_null[gidx], nn);
                                    break;
                                case TENZZA_GPUSCHED_AGG_MAX_I64:
                                    if ((agg.flags & kWaveAggFlagInputU64) != 0u) {
                                        WaveAtomicMinMaxInt<uint64_t, true>(&st->agg_lo[gidx],
                                                                            s_agg_lo[sidx]);
                                    } else {
                                        WaveAtomicMinMaxInt<int64_t, true>(
                                            &st->agg_lo[gidx], static_cast<int64_t>(s_agg_lo[sidx]));
                                    }
                                    atomicAdd(&st->agg_non_null[gidx], nn);
                                    break;
                                case TENZZA_GPUSCHED_AGG_MIN_F64:
                                    WaveAtomicMinMaxF64(
                                        &st->agg_lo[gidx],
                                        tenzza::common::semantics::BitsToDouble(s_agg_lo[sidx]),
                                        false);
                                    atomicAdd(&st->agg_non_null[gidx], nn);
                                    break;
                                case TENZZA_GPUSCHED_AGG_MAX_F64:
                                    WaveAtomicMinMaxF64(
                                        &st->agg_lo[gidx],
                                        tenzza::common::semantics::BitsToDouble(s_agg_lo[sidx]),
                                        true);
                                    atomicAdd(&st->agg_non_null[gidx], nn);
                                    break;
                                default:
                                    break;
                            }
                        }
                    }
                    __syncthreads();
                }

                if (tid == 0u) {
                    st->sp_slots[sp_id].pin_refcnt = 0u;
                    st->sp_slots[sp_id].state = SP_STATE_DONE;
                    (void)DevRingQueuePush(&st->free_payload_q, pslot, &st->device_abort_seen,
                                           &st->group_overflow, &st->expr_overflow);
                    __threadfence();
                    atomicAdd(&st->sps_finished, 1u);
                }
                __syncthreads();
            } else if (task_kind == 2u) {
                // ---------- Filter RG Decode & 16-Way Sub-Page Popcount Pruning ----------
                const uint32_t rg = item_id;
                const DeviceRgSlot rg_info = st->rg_slots[rg];
                const bool has_fslot =
                    (st->num_filter_cols > 0u && rg_info.filter_slot != kQueueEmptySentinel);
                const bool all_true_rg = (st->num_preds == 0u) || !has_fslot;
                const uint8_t *fslot_base =
                    has_fslot
                        ? (st->filter_pool +
                           static_cast<uint64_t>(rg_info.filter_slot) * st->filter_slot_stride)
                        : nullptr;

                if (tid < TZDB_SUBPAGES_PER_RG) s_sp_popcnt[tid] = 0u;
                __syncthreads();

                const uint32_t nsp = rg_info.num_subpages;
                const uint32_t words_per_sp = st->words_per_sp;
                const uint32_t total_words = nsp * words_per_sp;
                const uint16_t sp_surv_mask =
                    (st->rg_sp_surv_mask != nullptr && !all_true_rg) ? st->rg_sp_surv_mask[rg] : 0xFFFFu;

                for (uint32_t widx = tid; widx < total_words; widx += blockDim.x) {
                    const uint32_t sp_local = widx / words_per_sp;
                    const uint32_t w_local = widx - sp_local * words_per_sp;
                    const uint32_t sp_id = rg_info.sp_base_id + sp_local;
                    const uint32_t sp_rows = st->sp_slots[sp_id].sp_rows;
                    const uint32_t sp_row0 = st->sp_slots[sp_id].sp_row_start;
                    const uint32_t local_row0 = w_local * 64u;

                    uint64_t mask_word = 0ULL;
                    if (local_row0 < sp_rows && ((sp_surv_mask >> sp_local) & 1u) != 0u) {
                        const uint32_t limit =
                            (sp_rows - local_row0 < 64u) ? (sp_rows - local_row0) : 64u;
                        if (all_true_rg) {
                            mask_word = (limit == 64u) ? ~0ULL : ((1ULL << limit) - 1ULL);
                        } else {
                            for (uint32_t b = 0u; b < limit; ++b) {
                                const uint32_t row_in_rg = sp_row0 + local_row0 + b;
                                bool match = true;
                                for (uint32_t p = 0u; p < st->num_preds; ++p) {
                                    const DevicePredSpec &pred = st->preds[p];
                                    if (pred.e3_idx != kNoE3Idx) {
                                        if (!EvalE3PredRowDevice(
                                                &st->e3_progs[pred.e3_idx],
                                                &st->e3_metas[pred.e3_idx],
                                                st->filter_metas, st->filter_sp_resets,
                                                st->num_rgs, rg, sp_local,
                                                fslot_base, row_in_rg, row_in_rg, &st->expr_overflow)) {
                                            match = false;
                                            break;
                                        }
                                        continue;
                                    }
                                    const uint32_t fslot_m = pred.col_slot * st->num_rgs + rg;
                                    const DeviceChunkColMeta &fm = st->filter_metas[fslot_m];
                                    const CodecDecodeMeta dm = MakeDecodeMeta(fm);
                                    const TzdbSubPageResetEntry *sr =
                                        st->filter_sp_resets
                                            ? &st->filter_sp_resets[fslot_m * TZDB_SUBPAGES_PER_RG + sp_local]
                                            : nullptr;
                                    int64_t iv = 0LL;
                                    double fv = 0.0;
                                    uint64_t vpfx8 = 0ULL;
                                    const bool v = DecodeSlotValue(
                                        fslot_base + fm.slot_byte_off, dm, row_in_rg, row_in_rg,
                                        iv, fv, nullptr, &vpfx8, sr);
                                    if (!EvalPredicateRow(pred, v, iv, fv, vpfx8,
                                                          IsVarcharInnerCodec(fm.inner_codec),
                                                          st->in_set_pool)) {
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
                __threadfence();
                __syncthreads();

                if (tid == 0u) {
                    if (has_fslot) {
                        st->rg_slots[rg].pin_refcnt = 0u;
                        (void)DevRingQueuePush(&st->free_filter_q, rg_info.filter_slot,
                                               &st->device_abort_seen, &st->group_overflow,
                                               &st->expr_overflow);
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
                            for (uint32_t a = 0u; a < st->num_aggs; ++a) {
                                if (st->aggs[a].agg_op == TENZZA_GPUSCHED_AGG_COUNT_STAR) {
                                    atomicAdd(reinterpret_cast<unsigned long long *>(
                                                  &st->agg_lo[a * st->ht_cap]),
                                              static_cast<unsigned long long>(pc));
                                }
                            }
                            st->sp_slots[sp_id].state = SP_STATE_DONE;
                            continue;
                        }

                        // Worker CTAs enqueue exclusively to VRAM deferred_sp_q (Block 0 emits SQEs).
                        atomicAdd(&st->sps_scheduled, 1u);
                        st->sp_slots[sp_id].state = SP_STATE_DEFERRED;
                        (void)DevRingQueuePush(&st->deferred_sp_q, sp_id, &st->device_abort_seen,
                                               &st->group_overflow, &st->expr_overflow);
                    }

                    if (rg_matches > 0ULL) atomicAdd(&st->stat_matched_rows, rg_matches);
                    st->rg_slots[rg].state = RG_STATE_DONE;
                    __threadfence();
                    atomicAdd(&st->rgs_finished, 1u);
                }
                __syncthreads();
            } else if (task_kind == 4u) {
                // ---------- Surviving Filter Sub-Page Decode (Sub-Page Filter I/O) ----------
                const uint32_t sp_id = item_id;
                const DeviceSubPageSlot sp_info = st->sp_slots[sp_id];
                const uint32_t rg = sp_info.rg_idx;
                const uint32_t sp_local = sp_info.sp_local;
                const uint32_t sp_rows = sp_info.sp_rows;
                const uint32_t sp_row0 = sp_info.sp_row_start;
                const uint32_t fspslot = sp_info.payload_slot;
                const uint8_t *fsp_base =
                    st->filter_sp_pool + static_cast<uint64_t>(fspslot) * st->filter_sp_slot_stride;
                const uint32_t words_per_sp = st->words_per_sp;
                if (tid == 0u) s_sp_popcnt[0] = 0u;
                __syncthreads();

                for (uint32_t w = tid; w < words_per_sp; w += blockDim.x) {
                    const uint32_t lrow0 = w * 64u;
                    uint64_t mask_word = 0ULL;
                    if (lrow0 < sp_rows) {
                        const uint32_t limit = (sp_rows - lrow0 < 64u) ? (sp_rows - lrow0) : 64u;
                        for (uint32_t b = 0u; b < limit; ++b) {
                            const uint32_t row_in_sp = lrow0 + b;
                            const uint32_t row_in_rg = sp_row0 + row_in_sp;
                            bool match = true;
                            for (uint32_t p = 0u; p < st->num_preds; ++p) {
                                const DevicePredSpec &pred = st->preds[p];
                                if (pred.e3_idx != kNoE3Idx) {
                                    if (!EvalE3PredRowDevice(
                                            &st->e3_progs[pred.e3_idx], &st->e3_metas[pred.e3_idx],
                                            st->filter_sp_metas, st->filter_sp_resets,
                                            st->num_rgs, rg, sp_local, fsp_base,
                                            row_in_rg, row_in_sp, &st->expr_overflow)) {
                                        match = false;
                                        break;
                                    }
                                    continue;
                                }
                                const uint32_t fslot_m = pred.col_slot * st->num_rgs + rg;
                                const DeviceChunkColMeta &fm = st->filter_sp_metas[fslot_m];
                                const CodecDecodeMeta dm = MakeDecodeMeta(fm);
                                const TzdbSubPageResetEntry *sr =
                                    st->filter_sp_resets
                                        ? &st->filter_sp_resets[fslot_m * TZDB_SUBPAGES_PER_RG + sp_local]
                                        : nullptr;
                                int64_t iv = 0LL;
                                double fv = 0.0;
                                uint64_t vpfx8 = 0ULL;
                                const bool v = DecodeSlotValue(
                                    fsp_base + fm.slot_byte_off, dm, row_in_rg, row_in_sp,
                                    iv, fv, nullptr, &vpfx8, sr);
                                if (!EvalPredicateRow(pred, v, iv, fv, vpfx8,
                                                      IsVarcharInnerCodec(fm.inner_codec),
                                                      st->in_set_pool)) {
                                    match = false;
                                    break;
                                }
                            }
                            if (match) mask_word |= (1ULL << b);
                        }
                    }
                    st->sp_bitmasks[static_cast<uint64_t>(sp_id) * words_per_sp + w] = mask_word;
                    if (mask_word != 0ULL) {
                        atomicAdd(&s_sp_popcnt[0], static_cast<uint32_t>(__popcll(mask_word)));
                    }
                }
                __threadfence();
                __syncthreads();

                if (tid == 0u) {
                    const uint32_t pc = s_sp_popcnt[0];
                    st->sp_slots[sp_id].surv_popcnt = pc;
                    (void)DevRingQueuePush(&st->free_fsp_q, fspslot, &st->device_abort_seen,
                                           &st->group_overflow, &st->expr_overflow);
                    if (pc > 0u) atomicAdd(&st->stat_matched_rows, static_cast<unsigned long long>(pc));
                    if (pc == 0u) {
                        st->sp_slots[sp_id].state = SP_STATE_DONE;
                        if (st->num_payload_cols > 0u) atomicAdd(&st->stat_subpages_skipped, 1ULL);
                    } else if (st->num_payload_cols == 0u && st->num_group_keys == 0u) {
                        for (uint32_t a = 0u; a < st->num_aggs; ++a) {
                            if (st->aggs[a].agg_op == TENZZA_GPUSCHED_AGG_COUNT_STAR) {
                                atomicAdd(reinterpret_cast<unsigned long long *>(
                                              &st->agg_lo[a * st->ht_cap]),
                                          static_cast<unsigned long long>(pc));
                            }
                        }
                        st->sp_slots[sp_id].state = SP_STATE_DONE;
                    } else {
                        atomicAdd(&st->sps_scheduled, 1u);
                        st->sp_slots[sp_id].state = SP_STATE_DEFERRED;
                        (void)DevRingQueuePush(&st->deferred_sp_q, sp_id, &st->device_abort_seen,
                                               &st->group_overflow, &st->expr_overflow);
                    }
                    __threadfence();
                    if (tenzza_dev_atomic_sub_u32(&st->rg_slots[rg].pin_refcnt, 1u) == 1u) {
                        st->rg_slots[rg].state = RG_STATE_DONE;
                        __threadfence();
                        atomicAdd(&st->rgs_finished, 1u);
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
            uint32_t sq_in = 0u, r_depth = 0u, rgs_done = 0u, sps_sched = 0u, sps_done = 0u;
            const bool done =
                ScanAggAllDoneDevice(st, sq_in, r_depth, rgs_done, sps_sched, sps_done);
            uint32_t errs = 0u;
            if (tenzza_dev_atomic_load_u32(&st->group_overflow) != 0u) errs |= kProgressErrGroupOverflow;
            if (tenzza_dev_atomic_load_u32(&st->expr_overflow) != 0u) errs |= kProgressErrExprOverflow;
            if (tenzza_dev_atomic_load_u32(&st->device_abort_seen) != 0u) errs |= kProgressErrDeviceAbort;
            PublishMappedProgressTail(
                progress_tail, tenzza_dev_atomic_load_u32(&st->cq_head), rgs_done + sps_done,
                st->num_rgs + sps_sched, done ? 1u : 0u, errs, sq_in, r_depth,
                static_cast<uint64_t>(atomicAdd(&st->stat_waves_executed, 0ULL)),
                static_cast<uint64_t>(atomicAdd(&st->stat_matched_rows, 0ULL)),
                static_cast<uint64_t>(atomicAdd(&st->stat_subpages_read, 0ULL)),
                static_cast<uint64_t>(atomicAdd(&st->stat_subpages_skipped, 0ULL)));
        }
    }
}

// ---------------- Host Helpers ----------------

inline int32_t MapChunkMetaToDType(const TenzzaGpuSchedColChunkMeta &m) noexcept {
    if (IsVarcharInnerCodec(m.inner_codec)) return TENZZA_DTYPE_VARCHAR;
    if (m.is_floating != 0u) {
        return (m.elem_bytes == 4u) ? TENZZA_DTYPE_F32 : TENZZA_DTYPE_F64;
    }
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

int32_t RunScanAggWaveSessionEx(int32_t device_id,
                                const TenzzaGpuSchedulerConfig &cfg,
                                HostIoProxy &proxy,
                                hipStream_t s_comp,
                                hipEvent_t wave_ev,
                                const TenzzaGpuSchedScanAggDesc *desc,
                                const ScanAggStageExtOpts *ext_opts,
                                TenzzaGpuSchedScanAggResult *result_out) {
    using namespace tenzza::runtime;
    const ScanAggStageExtOpts opts = (ext_opts != nullptr) ? *ext_opts : ScanAggStageExtOpts{};
    const uint32_t transport_kind = proxy.TransportKind();
    result_out->stats.transport_kind = transport_kind;

    // 1. Validate arguments & Top-N parameters.
    const uint64_t eff_limit_k = opts.override_limit ? opts.limit_k : static_cast<uint64_t>(desc->limit_k);
    const uint64_t eff_offset_m = opts.offset_m;
    const bool apply_topn = opts.apply_topn_sort || (eff_limit_k > 0ULL);
    if (desc->max_groups == 0u || desc->max_groups > (1u << 26) ||
        desc->num_filter_cols > kMaxFilterCols ||
        desc->num_payload_cols > kMaxPayloadCols || desc->num_preds > kMaxPreds ||
        desc->num_group_keys > kMaxGroupKeys || desc->num_aggs > kMaxAggs ||
        desc->num_aggs == 0u ||
        (desc->num_rgs > 0u && desc->num_filter_cols == 0u && desc->num_payload_cols == 0u)) {
        result_out->status = TENZZA_PRIM_ERR_INVALID_ARG;
        return TENZZA_PRIM_ERR_INVALID_ARG;
    }
    if (apply_topn && desc->order_agg_slot >= desc->num_aggs) {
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
    uint32_t order_agg_idx = 0u;
    bool uses_computed_agg = false;
    for (uint32_t a = 0u; a < desc->num_aggs; ++a) {
        const uint32_t dslot = desc->aggs[a].dst_slot;
        if (dslot >= desc->num_aggs || ((dst_slot_mask >> dslot) & 1u) != 0u ||
            desc->out_agg_lo[dslot] == nullptr) {
            result_out->status = TENZZA_PRIM_ERR_INVALID_ARG;
            return TENZZA_PRIM_ERR_INVALID_ARG;
        }
        dst_slot_mask |= (1u << dslot);
        if (dslot == desc->order_agg_slot) order_agg_idx = a;
        if (desc->aggs[a].agg_op != TENZZA_GPUSCHED_AGG_COUNT_STAR) {
            const uint32_t ps = desc->aggs[a].payload_col_slot;
            if (ps == TENZZA_NO_COL && opts.computed_agg_expr != nullptr) {
                uses_computed_agg = true;
            } else if (ps >= desc->num_payload_cols) {
                result_out->status = TENZZA_PRIM_ERR_INVALID_ARG;
                return TENZZA_PRIM_ERR_INVALID_ARG;
            }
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
            uint64_t out_n = 0ULL;
            const int32_t erc = FinalizeEmptyUngroupedOnGpu(
                device_id, s_comp, desc->num_aggs, desc->aggs, desc->dst_is_device != 0u,
                eff_limit_k, eff_offset_m, opts.having_expr, desc->out_agg_lo, desc->out_agg_hi,
                desc->out_agg_valid, out_n);
            if (erc != TENZZA_PRIM_OK) {
                result_out->status = erc;
                return erc;
            }
            result_out->out_group_count = out_n;
        }
        result_out->status = TENZZA_PRIM_OK;
        return TENZZA_PRIM_OK;
    }

    const uint32_t num_rgs = desc->num_rgs;
    const uint32_t F = desc->num_filter_cols;
    const uint32_t P = desc->num_payload_cols;

    // Validate optional computed aggregate expression program over payload columns.
    bool has_comp_agg = false;
    TenzzaExprProgramDesc comp_agg_prog{};
    tenzza::expr::ExprProgramMeta comp_agg_meta{};
    bool comp_agg_is_float = false;
    bool comp_agg_is_signed = true;
    bool comp_agg_is_u64 = false;
    if (uses_computed_agg && opts.computed_agg_expr != nullptr) {
        if (P == 0u) {
            result_out->status = TENZZA_PRIM_ERR_INVALID_ARG;
            return TENZZA_PRIM_ERR_INVALID_ARG;
        }
        comp_agg_prog = *opts.computed_agg_expr;
        if (comp_agg_prog.num_inputs > P) {
            result_out->status = TENZZA_PRIM_ERR_UNSUPPORTED;
            return TENZZA_PRIM_ERR_UNSUPPORTED;
        }
        std::vector<TenzzaColumnView> p_views(P);
        for (uint32_t pc = 0u; pc < P; ++pc) {
            p_views[pc].dtype = MapChunkMetaToDType(desc->payload_chunks[pc * num_rgs]);
            p_views[pc].storage_kind = TENZZA_STORAGE_FLAT;
        }
        const uint32_t eff_in = (comp_agg_prog.num_inputs > 0u) ? comp_agg_prog.num_inputs : P;
        if (!tenzza::expr::inlined::CanInlineEvalFixedProgram(&comp_agg_prog, p_views.data(),
                                                              eff_in, 0ULL, comp_agg_meta)) {
            result_out->status = TENZZA_PRIM_ERR_UNSUPPORTED;
            return TENZZA_PRIM_ERR_UNSUPPORTED;
        }
        comp_agg_is_float = (comp_agg_prog.output_dtype == TENZZA_DTYPE_F32 ||
                             comp_agg_prog.output_dtype == TENZZA_DTYPE_F64);
        comp_agg_is_u64 = (comp_agg_prog.output_dtype == TENZZA_DTYPE_U64);
        comp_agg_is_signed = (comp_agg_prog.output_dtype == TENZZA_DTYPE_I8 ||
                              comp_agg_prog.output_dtype == TENZZA_DTYPE_I16 ||
                              comp_agg_prog.output_dtype == TENZZA_DTYPE_I32 ||
                              comp_agg_prog.output_dtype == TENZZA_DTYPE_I64);
        has_comp_agg = true;
    }

    // Validate predicates & optional E3 bytecode programs.
    std::vector<DevicePredSpec> h_preds(desc->num_preds);
    std::vector<int64_t> h_in_set_pool;
    std::vector<TenzzaExprProgramDesc> h_e3_progs;
    std::vector<tenzza::expr::ExprProgramMeta> h_e3_metas;

    std::vector<TenzzaColumnView> synth_views(F);
    for (uint32_t fc = 0u; fc < F; ++fc) {
        synth_views[fc].dtype = MapChunkMetaToDType(desc->filter_chunks[fc * num_rgs]);
        synth_views[fc].storage_kind = TENZZA_STORAGE_FLAT;
        synth_views[fc].row_count = 0ULL;
    }

    for (uint32_t p = 0u; p < desc->num_preds; ++p) {
        const TenzzaGpuSchedPredSpec &ps = desc->preds[p];
        h_preds[p].col_slot = ps.col_slot;
        h_preds[p].op = ps.op;
        h_preds[p].lo_i64 = ps.lo_i64;
        h_preds[p].hi_i64 = ps.hi_i64;
        h_preds[p].lo_f64 = ps.lo_f64;
        h_preds[p].hi_f64 = ps.hi_f64;
        h_preds[p].flags = ps.flags;
        h_preds[p].in_set_offset = static_cast<uint32_t>(h_in_set_pool.size());
        h_preds[p].in_set_count = ps.in_set_count;
        h_preds[p].e3_idx = kNoE3Idx;

        if (ps.e3_prog_or_null != nullptr) {
            if (F == 0u) {
                result_out->status = TENZZA_PRIM_ERR_INVALID_ARG;
                return TENZZA_PRIM_ERR_INVALID_ARG;
            }
            const TenzzaExprProgramDesc &prog = *ps.e3_prog_or_null;
            if (prog.output_dtype != TENZZA_DTYPE_BOOL || prog.num_inputs > F) {
                result_out->status = TENZZA_PRIM_ERR_UNSUPPORTED;
                return TENZZA_PRIM_ERR_UNSUPPORTED;
            }
            std::vector<TenzzaColumnView> p_views = synth_views;
            for (uint16_t pc = 0u; pc < prog.num_instructions; ++pc) {
                const TenzzaExprInstr &ins = prog.instructions[pc];
                if (ins.opcode == TENZZA_EOP_COLUMN && ins.src0_reg < F &&
                    ins.result_type == TENZZA_DTYPE_BOOL) {
                    const auto &fm0 = desc->filter_chunks[static_cast<size_t>(ins.src0_reg) * num_rgs];
                    if (fm0.elem_bytes == 1u && fm0.is_floating == 0u &&
                        !IsVarcharInnerCodec(fm0.inner_codec)) {
                        p_views[ins.src0_reg].dtype = TENZZA_DTYPE_BOOL;
                    }
                }
            }
            tenzza::expr::ExprProgramMeta e3_meta{};
            const uint32_t eff_inputs =
                (prog.num_inputs > 0u && prog.num_inputs <= F) ? prog.num_inputs : F;
            if (!tenzza::expr::inlined::CanInlineEvalFixedProgram(&prog, p_views.data(), eff_inputs,
                                                                  0ULL, e3_meta)) {
                result_out->status = TENZZA_PRIM_ERR_UNSUPPORTED;
                return TENZZA_PRIM_ERR_UNSUPPORTED;
            }
            h_preds[p].e3_idx = static_cast<uint32_t>(h_e3_progs.size());
            h_e3_progs.push_back(prog);
            h_e3_metas.push_back(e3_meta);
            continue;
        }

        if (ps.col_slot >= F) {
            result_out->status = TENZZA_PRIM_ERR_INVALID_ARG;
            return TENZZA_PRIM_ERR_INVALID_ARG;
        }
        if (ps.op == TENZZA_GPUSCHED_PRED_IN_SET && ps.in_set_count > 0u &&
            ps.in_set_vals == nullptr) {
            result_out->status = TENZZA_PRIM_ERR_INVALID_ARG;
            return TENZZA_PRIM_ERR_INVALID_ARG;
        }
        if (ps.op == TENZZA_GPUSCHED_PRED_IN_SET && ps.in_set_count > 0u) {
            h_in_set_pool.insert(h_in_set_pool.end(), ps.in_set_vals,
                                 ps.in_set_vals + ps.in_set_count);
        }
    }

    // 2. Build RG & Sub-Page directory tables and compute exact per-slot byte bounds.
    std::vector<DeviceRgSlot> h_rg_slots(num_rgs);
    std::vector<uint32_t> rg_max_sp_rows(num_rgs, 64u);
    std::vector<DeviceSubPageSlot> h_sp_slots;
    std::vector<uint32_t> sp_to_rg;
    std::vector<uint32_t> sp_to_local;
    std::vector<uint32_t> sp_to_rows;
    std::vector<uint32_t> sp_to_row_start;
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
            nsp = (rg_rows == 0u)
                      ? 1u
                      : std::min<uint32_t>(TZDB_SUBPAGES_PER_RG,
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
            if (sp_rows > rg_max_sp_rows[rg]) rg_max_sp_rows[rg] = sp_rows;
            if (sp_rows > max_rows_per_sp) max_rows_per_sp = sp_rows;
            DeviceSubPageSlot sps{};
            sps.rg_idx = rg;
            sps.sp_local = s;
            sps.sp_row_start = r0;
            sps.sp_rows = sp_rows;
            sps.state = SP_STATE_COLD;
            h_sp_slots.push_back(sps);
            sp_to_rg.push_back(rg);
            sp_to_local.push_back(s);
            sp_to_rows.push_back(sp_rows);
            sp_to_row_start.push_back(r0);
        }
    }
    const uint32_t total_subpages = static_cast<uint32_t>(h_sp_slots.size());
    const uint32_t words_per_sp = (max_rows_per_sp + 63u) / 64u;

    // Hydrate bloom64, opt-in SkipIndex, TZDB_SEC_SUBPAGE_STATS, and v2 reset points.
    TzdbHydratedSessionMeta hydrated{};
    HydrateTzdbSchedulerMeta(desc->filter_chunks, F, desc->payload_chunks, P, num_rgs,
                             desc->preds, desc->num_preds, hydrated);
    bool any_filter_resets = false;
    for (uint8_t fl : hydrated.filter_has_resets) if (fl != 0u) { any_filter_resets = true; break; }
    bool any_payload_resets = false;
    for (uint8_t fl : hydrated.payload_has_resets) if (fl != 0u) { any_payload_resets = true; break; }
    const bool want_fsp_stats = (F > 0u && hydrated.has_filter_sp_stats);

    std::vector<DeviceChunkColMeta> h_filter_metas(static_cast<size_t>(F) * num_rgs);
    std::vector<DeviceChunkColMeta> h_filter_sp_metas(want_fsp_stats ? static_cast<size_t>(F) * num_rgs : 0u);
    std::vector<DeviceChunkColMeta> h_payload_metas(static_cast<size_t>(P) * num_rgs);
    std::vector<uint64_t> filter_col_max_bytes(F, 0ULL);
    std::vector<uint64_t> filter_sp_col_max_bytes(F, 0ULL);
    std::vector<uint64_t> payload_col_max_bytes(P, 0ULL);
    std::vector<uint64_t> payload_chunk_file_offs(static_cast<size_t>(P) * num_rgs, 0ULL);
    std::vector<uint8_t> h_rg_fsp_splittable(num_rgs, want_fsp_stats && !opts.force_whole_rg ? 1u : 0u);
    std::vector<ProxyChunkAssemblyMeta> fsp_proxy_chunks(want_fsp_stats ? static_cast<size_t>(F) * num_rgs : 0u);
    uint64_t max_single_io_bytes = 0ULL;

    ProxyExtendedMeta ext_meta{};
    ext_meta.num_rgs = num_rgs;
    ext_meta.num_filter_cols = F;
    ext_meta.num_payload_cols = P;
    ext_meta.filter_chunks.resize(static_cast<size_t>(F) * num_rgs);
    ext_meta.payload_chunks.resize(static_cast<size_t>(P) * num_rgs);

    for (uint32_t rg = 0u; rg < num_rgs; ++rg) {
        if (h_rg_slots[rg].num_subpages < 2u) h_rg_fsp_splittable[rg] = 0u;
    }

    for (uint32_t fc = 0u; fc < F; ++fc) {
        for (uint32_t rg = 0u; rg < num_rgs; ++rg) {
            const size_t slot = static_cast<size_t>(fc) * num_rgs + rg;
            const TenzzaGpuSchedColChunkMeta &src = desc->filter_chunks[slot];
            if (!IsSupportedScanAggChunk(src)) {
                result_out->status = TENZZA_PRIM_ERR_UNSUPPORTED;
                return TENZZA_PRIM_ERR_UNSUPPORTED;
            }
            DeviceChunkColMeta &dst = h_filter_metas[slot];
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
            dst.outer_codec = src.outer_codec;
            dst.validity_mode = src.validity_mode;
            dst.elem_bytes = src.elem_bytes;
            dst.is_signed = src.is_signed;
            dst.is_floating = src.is_floating;
            dst.has_zone_map = src.has_zone_map;
            if (hydrated.filter_vc_has_minmax[slot] != 0u && dst.has_zone_map == 0u) {
                dst.min_i64 = static_cast<int64_t>(hydrated.filter_vc_min_str8[slot]);
                dst.max_i64 = static_cast<int64_t>(hydrated.filter_vc_max_str8[slot]);
                dst.has_zone_map = 1u;
            }
            dst.bloom64 = hydrated.filter_bloom64[slot];
            dst.has_bloom64 = hydrated.filter_has_bloom64[slot];
            dst.skip_pruned = hydrated.filter_skip_pruned[slot];
            dst.layout_kind = TZDB_SP_LAYOUT_WHOLE_RG;
            dst.num_subpages = static_cast<uint8_t>(h_rg_slots[rg].num_subpages);
            dst.rows_per_sp = static_cast<uint16_t>(h_rg_slots[rg].rows_per_sp);
            std::memcpy(dst.sp_offsets, src.subpage_entry.sp_offsets, sizeof(dst.sp_offsets));

            ProxyChunkAssemblyMeta &pm = ext_meta.filter_chunks[slot];
            pm.fd = src.fd;
            pm.file_offset = src.file_offset;
            pm.compressed_bytes = src.compressed_bytes;
            pm.uncompressed_bytes = src.uncompressed_bytes;
            pm.row_count = src.row_count;
            pm.inner_codec = src.inner_codec;
            pm.outer_codec = src.outer_codec;
            pm.validity_mode = src.validity_mode;
            pm.elem_bytes = src.elem_bytes;
            pm.eff_layout_kind = TZDB_SP_LAYOUT_WHOLE_RG;
            pm.subpage_entry = src.subpage_entry;

            const uint64_t need = ComputeWholeRgSlotUpperBound(src);
            if (need > filter_col_max_bytes[fc]) filter_col_max_bytes[fc] = need;
            if (need > max_single_io_bytes) max_single_io_bytes = need;
            if (src.compressed_bytes > max_single_io_bytes) max_single_io_bytes = src.compressed_bytes;

            if (want_fsp_stats) {
                const uint8_t eff_f = opts.force_whole_rg
                    ? static_cast<uint8_t>(TZDB_SP_LAYOUT_WHOLE_RG)
                    : ResolveEffectivePayloadLayout(src, h_rg_slots[rg].num_subpages,
                                                    h_rg_slots[rg].rows_per_sp,
                                                    hydrated.filter_has_resets[slot] != 0u);
                if (eff_f == TZDB_SP_LAYOUT_WHOLE_RG) h_rg_fsp_splittable[rg] = 0u;
                h_filter_sp_metas[slot] = dst;
                h_filter_sp_metas[slot].layout_kind = eff_f;
                fsp_proxy_chunks[slot] = pm;
                fsp_proxy_chunks[slot].eff_layout_kind = eff_f;
                const uint64_t sp_need = ComputeSubPageSlotUpperBound(
                    src, eff_f, h_rg_slots[rg].num_subpages, rg_max_sp_rows[rg]);
                if (sp_need > filter_sp_col_max_bytes[fc]) filter_sp_col_max_bytes[fc] = sp_need;
                if (sp_need > max_single_io_bytes) max_single_io_bytes = sp_need;
            }
        }
    }

    for (uint32_t pc = 0u; pc < P; ++pc) {
        for (uint32_t rg = 0u; rg < num_rgs; ++rg) {
            const size_t slot = static_cast<size_t>(pc) * num_rgs + rg;
            const TenzzaGpuSchedColChunkMeta &src = desc->payload_chunks[slot];
            if (!IsSupportedScanAggChunk(src)) {
                result_out->status = TENZZA_PRIM_ERR_UNSUPPORTED;
                return TENZZA_PRIM_ERR_UNSUPPORTED;
            }
            payload_chunk_file_offs[slot] = src.file_offset;

            const uint32_t rg_nsp = h_rg_slots[rg].num_subpages;
            const uint32_t rg_rps = h_rg_slots[rg].rows_per_sp;
            const uint8_t eff_layout =
                opts.force_whole_rg
                    ? static_cast<uint8_t>(TZDB_SP_LAYOUT_WHOLE_RG)
                    : ResolveEffectivePayloadLayout(src, rg_nsp, rg_rps,
                                                    hydrated.payload_has_resets[slot] != 0u);

            DeviceChunkColMeta &dst = h_payload_metas[slot];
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
            dst.outer_codec = src.outer_codec;
            dst.validity_mode = src.validity_mode;
            dst.elem_bytes = src.elem_bytes;
            dst.is_signed = src.is_signed;
            dst.is_floating = src.is_floating;
            dst.has_zone_map = src.has_zone_map;
            dst.layout_kind = eff_layout;
            dst.num_subpages = static_cast<uint8_t>(rg_nsp);
            dst.rows_per_sp = static_cast<uint16_t>(rg_rps);
            std::memcpy(dst.sp_offsets, src.subpage_entry.sp_offsets, sizeof(dst.sp_offsets));

            ProxyChunkAssemblyMeta &pm = ext_meta.payload_chunks[slot];
            pm.fd = src.fd;
            pm.file_offset = src.file_offset;
            pm.compressed_bytes = src.compressed_bytes;
            pm.uncompressed_bytes = src.uncompressed_bytes;
            pm.row_count = src.row_count;
            pm.inner_codec = src.inner_codec;
            pm.outer_codec = src.outer_codec;
            pm.validity_mode = src.validity_mode;
            pm.elem_bytes = src.elem_bytes;
            pm.eff_layout_kind = eff_layout;
            pm.subpage_entry = src.subpage_entry;

            const uint64_t col_sp_need =
                ComputeSubPageSlotUpperBound(src, eff_layout, rg_nsp, rg_max_sp_rows[rg]);
            if (col_sp_need > payload_col_max_bytes[pc]) payload_col_max_bytes[pc] = col_sp_need;
            if (col_sp_need > max_single_io_bytes) max_single_io_bytes = col_sp_need;
            if (eff_layout == TZDB_SP_LAYOUT_WHOLE_RG &&
                src.compressed_bytes > max_single_io_bytes) {
                max_single_io_bytes = src.compressed_bytes;
            }
        }
    }

    uint64_t filter_slot_stride = 0ULL;
    uint64_t filter_sp_slot_stride = 0ULL;
    for (uint32_t fc = 0u; fc < F; ++fc) {
        for (uint32_t rg = 0u; rg < num_rgs; ++rg) {
            const size_t slot = static_cast<size_t>(fc) * num_rgs + rg;
            h_filter_metas[slot].slot_byte_off = static_cast<uint32_t>(filter_slot_stride);
            if (want_fsp_stats) {
                h_filter_sp_metas[slot].slot_byte_off = static_cast<uint32_t>(filter_sp_slot_stride);
            }
        }
        filter_slot_stride = AlignUpBytes(filter_slot_stride + filter_col_max_bytes[fc], 16ULL);
        if (want_fsp_stats) {
            filter_sp_slot_stride = AlignUpBytes(filter_sp_slot_stride + filter_sp_col_max_bytes[fc], 16ULL);
        }
    }
    bool has_any_fsp_splittable = false;
    if (want_fsp_stats && filter_sp_slot_stride > 0ULL) {
        for (uint8_t s : h_rg_fsp_splittable) if (s != 0u) { has_any_fsp_splittable = true; break; }
    }
    uint64_t payload_slot_stride = 0ULL;
    for (uint32_t pc = 0u; pc < P; ++pc) {
        for (uint32_t rg = 0u; rg < num_rgs; ++rg) {
            h_payload_metas[pc * num_rgs + rg].slot_byte_off =
                static_cast<uint32_t>(payload_slot_stride);
        }
        payload_slot_stride = AlignUpBytes(payload_slot_stride + payload_col_max_bytes[pc], 16ULL);
    }

    std::vector<WaveAggSpec> h_aggs(desc->num_aggs);
    for (uint32_t a = 0u; a < desc->num_aggs; ++a) {
        h_aggs[a].agg_op = desc->aggs[a].agg_op;
        h_aggs[a].payload_col_slot = desc->aggs[a].payload_col_slot;
        h_aggs[a].dst_slot = desc->aggs[a].dst_slot;
        h_aggs[a].flags = desc->aggs[a].flags;
        if (desc->aggs[a].agg_op != TENZZA_GPUSCHED_AGG_COUNT_STAR && P > 0u) {
            if (desc->aggs[a].payload_col_slot == TENZZA_NO_COL && has_comp_agg) {
                if (comp_agg_is_u64) h_aggs[a].flags |= kWaveAggFlagInputU64;
            } else {
                const auto &pm0 = desc->payload_chunks[desc->aggs[a].payload_col_slot * num_rgs];
                if (!IsVarcharInnerCodec(pm0.inner_codec) && pm0.is_floating == 0u &&
                    pm0.is_signed == 0u && pm0.elem_bytes == 8u) {
                    h_aggs[a].flags |= kWaveAggFlagInputU64;
                }
            }
        }
    }

    // 3. Oversized Chunk Pre-Check & Bounded Transient VRAM Pool Sizing via MemoryArbitrator.
    const uint64_t ht_need = std::max<uint64_t>(16ULL, static_cast<uint64_t>(desc->max_groups) * 2ULL);
    const uint32_t ht_cap = (desc->num_group_keys == 0u)
                                ? 1u
                                : NextPow2U32(static_cast<uint32_t>(ht_need));
    const uint32_t rf_cap = NextPow2U32(std::max<uint32_t>(16u, num_rgs + 2u));
    const uint32_t rp_cap = NextPow2U32(std::max<uint32_t>(32u, total_subpages + 2u));
    const uint32_t ds_cap = NextPow2U32(std::max<uint32_t>(32u, total_subpages + 2u));

    const uint64_t eff_free = QueryEffectiveFreeVramBytes(device_id);
    const uint64_t pool_budget =
        (cfg.vram_pool_budget_bytes > 0ULL)
            ? std::min<uint64_t>(cfg.vram_pool_budget_bytes, eff_free)
            : std::min<uint64_t>(eff_free / 2ULL, 256ULL << 20);

    uint64_t fixed_meta_bytes = 0ULL;
    fixed_meta_bytes += AlignUpBytes(sizeof(ScanAggKernelState), 256ULL);
    fixed_meta_bytes += AlignUpBytes(static_cast<uint64_t>(num_rgs) * sizeof(DeviceRgSlot), 256ULL);
    fixed_meta_bytes += AlignUpBytes(static_cast<uint64_t>(total_subpages) * sizeof(DeviceSubPageSlot), 256ULL);
    fixed_meta_bytes += AlignUpBytes(std::max<size_t>(1u, h_filter_metas.size()) * sizeof(DeviceChunkColMeta), 256ULL);
    fixed_meta_bytes += AlignUpBytes(std::max<size_t>(1u, h_payload_metas.size()) * sizeof(DeviceChunkColMeta), 256ULL);
    fixed_meta_bytes += AlignUpBytes(std::max<size_t>(1u, h_preds.size()) * sizeof(DevicePredSpec), 256ULL);
    fixed_meta_bytes += AlignUpBytes(std::max<size_t>(1u, h_in_set_pool.size()) * sizeof(int64_t), 256ULL);
    fixed_meta_bytes += AlignUpBytes(static_cast<uint64_t>(desc->num_aggs) * sizeof(WaveAggSpec), 256ULL);
    fixed_meta_bytes += AlignUpBytes(std::max<size_t>(1u, h_e3_progs.size()) * sizeof(TenzzaExprProgramDesc), 256ULL);
    fixed_meta_bytes += AlignUpBytes(std::max<size_t>(1u, h_e3_metas.size()) * sizeof(tenzza::expr::ExprProgramMeta), 256ULL);
    fixed_meta_bytes += AlignUpBytes(sizeof(TenzzaExprProgramDesc), 256ULL);
    fixed_meta_bytes += AlignUpBytes(sizeof(tenzza::expr::ExprProgramMeta), 256ULL);
    fixed_meta_bytes += AlignUpBytes(static_cast<uint64_t>(total_subpages) * words_per_sp * sizeof(uint64_t), 256ULL);
    fixed_meta_bytes += AlignUpBytes(static_cast<uint64_t>(rf_cap) * sizeof(uint32_t), 256ULL);
    fixed_meta_bytes += AlignUpBytes(static_cast<uint64_t>(rp_cap) * sizeof(uint32_t), 256ULL);
    fixed_meta_bytes += AlignUpBytes(static_cast<uint64_t>(ds_cap) * sizeof(uint32_t), 256ULL);
    fixed_meta_bytes += AlignUpBytes(static_cast<uint64_t>(ht_cap) * sizeof(GroupHashSlot), 256ULL);
    fixed_meta_bytes += AlignUpBytes(static_cast<uint64_t>(desc->num_aggs) * ht_cap * sizeof(uint64_t), 256ULL);
    fixed_meta_bytes += AlignUpBytes(static_cast<uint64_t>(desc->num_aggs) * ht_cap * sizeof(int64_t), 256ULL);
    fixed_meta_bytes += AlignUpBytes(static_cast<uint64_t>(desc->num_aggs) * ht_cap * sizeof(uint32_t), 256ULL);
    if (want_fsp_stats) {
        fixed_meta_bytes += AlignUpBytes(hydrated.filter_sp_stats.size() * sizeof(TzdbSubPageStatsEntry), 256ULL);
        fixed_meta_bytes += AlignUpBytes(static_cast<uint64_t>(num_rgs) * sizeof(uint16_t), 256ULL);
    }
    if (any_filter_resets) {
        fixed_meta_bytes += AlignUpBytes(hydrated.filter_sp_resets.size() * sizeof(TzdbSubPageResetEntry), 256ULL);
    }
    if (any_payload_resets) {
        fixed_meta_bytes += AlignUpBytes(hydrated.payload_sp_resets.size() * sizeof(TzdbSubPageResetEntry), 256ULL);
    }
    fixed_meta_bytes += 4096ULL;

    const uint64_t min_slots_bytes =
        (F > 0u ? filter_slot_stride : 0ULL) + (P > 0u ? payload_slot_stride : 0ULL);

    if (max_single_io_bytes > (60ULL << 20) ||
        fixed_meta_bytes + min_slots_bytes > pool_budget) {
        result_out->status = TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS;
        return TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS;
    }

    uint64_t slab_budget = pool_budget - fixed_meta_bytes;
    const uint32_t ring_cap = proxy.RingCapacity();
    const uint32_t safe_ring = (ring_cap > 32u) ? (ring_cap - 32u) : ring_cap;
    const uint32_t filter_ring_cap =
        (F > 0u) ? std::min<uint32_t>(ring_cap / 4u, std::max<uint32_t>(F, 32u * F)) : 0u;
    const uint32_t payload_ring_cap =
        (P > 0u && safe_ring > filter_ring_cap) ? (safe_ring - filter_ring_cap) : 0u;
    const uint32_t max_f_by_ring = (F > 0u) ? std::max<uint32_t>(1u, filter_ring_cap / F) : 0u;
    const uint32_t max_p_by_ring = (P > 0u) ? std::max<uint32_t>(1u, payload_ring_cap / P) : 0u;

    uint32_t num_fsp_slots = 0u;
    uint32_t ffsp_cap = 0u;
    uint64_t fsp_meta_extra = 0ULL;
    if (has_any_fsp_splittable) {
        const uint64_t req_meta =
            AlignUpBytes(h_filter_sp_metas.size() * sizeof(DeviceChunkColMeta), 256ULL) +
            AlignUpBytes(static_cast<uint64_t>(num_rgs), 256ULL) +
            AlignUpBytes(static_cast<uint64_t>(ds_cap) * sizeof(uint32_t), 256ULL) * 2ULL + 1024ULL;
        const uint64_t avail_for_fsp =
            (slab_budget > min_slots_bytes + req_meta) ? (slab_budget - min_slots_bytes - req_meta) : 0ULL;
        if (avail_for_fsp >= filter_sp_slot_stride) {
            const uint64_t fsp_cap_budget = std::max<uint64_t>(filter_sp_slot_stride, avail_for_fsp / 4ULL);
            num_fsp_slots = static_cast<uint32_t>(std::min<uint64_t>(
                std::min<uint64_t>(total_subpages, std::min<uint32_t>(64u, std::max<uint32_t>(1u, max_f_by_ring * 2u))),
                std::max<uint64_t>(1ULL, fsp_cap_budget / filter_sp_slot_stride)));
            ffsp_cap = NextPow2U32(std::max<uint32_t>(16u, num_fsp_slots + 2u));
            fsp_meta_extra = req_meta + AlignUpBytes(static_cast<uint64_t>(ffsp_cap) * sizeof(uint32_t), 256ULL);
            const uint64_t fsp_pool_b = AlignUpBytes(static_cast<uint64_t>(num_fsp_slots) * filter_sp_slot_stride, 256ULL);
            if (fsp_meta_extra + fsp_pool_b + min_slots_bytes <= slab_budget) {
                slab_budget -= (fsp_meta_extra + fsp_pool_b);
            } else {
                num_fsp_slots = 0u;
                ffsp_cap = 0u;
                fsp_meta_extra = 0ULL;
            }
        }
    }
    const bool use_filter_sp = (num_fsp_slots > 0u);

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
        fixed_meta_bytes + fsp_meta_extra +
        AlignUpBytes(static_cast<uint64_t>(num_filter_slots) * filter_slot_stride, 256ULL) +
        AlignUpBytes(static_cast<uint64_t>(num_fsp_slots) * filter_sp_slot_stride, 256ULL) +
        AlignUpBytes(static_cast<uint64_t>(num_payload_slots) * payload_slot_stride, 256ULL);

    // 4. Allocate ONE transient VRAM slab arena via MemoryArbitrator (100% freed before return).
    ScopedFenceDeviceGuard dev_guard(device_id);
    if (!dev_guard.ok) {
        result_out->status = TENZZA_PRIM_ERR_INVALID_ARG;
        return TENZZA_PRIM_ERR_INVALID_ARG;
    }

    HostMappedProgressBuf progress_buf;
    if (!progress_buf.Init(device_id)) {
        result_out->status = TENZZA_PRIM_ERR_DEVICE_ALLOC;
        return TENZZA_PRIM_ERR_DEVICE_ALLOC;
    }

    const uint64_t eff_query_id = desc->query_id;
    void *arena_raw = nullptr;
    const int32_t alloc_rc = GetDeviceContext(device_id)
                                 .Arbitrator()
                                 .Alloc(eff_query_id, total_arena_bytes, TENZZA_MEM_POOL_QUERY, &arena_raw);
    if (alloc_rc != TENZZA_PRIM_OK || arena_raw == nullptr) {
        result_out->status = TENZZA_PRIM_ERR_DEVICE_ALLOC;
        return TENZZA_PRIM_ERR_DEVICE_ALLOC;
    }

    std::shared_ptr<void> arena_owner(arena_raw, [device_id, eff_query_id](void *p) {
        if (p != nullptr) {
            (void)GetDeviceContext(device_id).Arbitrator().Free(eff_query_id, p);
        }
    });

    StreamSyncGuard comp_sync(s_comp, device_id);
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
    h_state.num_e3_progs = static_cast<uint32_t>(h_e3_progs.size());
    h_state.fd_stripped_mask = opts.fd_stripped_mask;
    h_state.has_computed_agg_expr = has_comp_agg ? 1u : 0u;
    h_state.computed_agg_is_float = comp_agg_is_float ? 1u : 0u;
    h_state.computed_agg_is_signed = comp_agg_is_signed ? 1u : 0u;
    h_state.filter_slot_stride = filter_slot_stride;
    h_state.filter_sp_slot_stride = use_filter_sp ? filter_sp_slot_stride : 0ULL;
    h_state.payload_slot_stride = payload_slot_stride;
    h_state.max_inflight_filter =
        (F > 0u) ? std::min<uint32_t>(filter_ring_cap,
                                      std::max<uint32_t>(F, std::max(num_filter_slots, num_fsp_slots) * F))
                 : 0u;
    h_state.max_inflight_payload =
        (P > 0u) ? std::min<uint32_t>(payload_ring_cap, std::max<uint32_t>(P, num_payload_slots * P))
                 : 0u;
    for (uint32_t k = 0u; k < desc->num_group_keys; ++k) {
        h_state.group_key_payload_slots[k] = desc->group_key_payload_slots[k];
    }

    h_state.rg_slots = bump.Alloc<DeviceRgSlot>(num_rgs);
    h_state.sp_slots = bump.Alloc<DeviceSubPageSlot>(total_subpages);
    h_state.filter_metas = bump.Alloc<DeviceChunkColMeta>(std::max<size_t>(1u, h_filter_metas.size()));
    h_state.filter_sp_metas = use_filter_sp ? bump.Alloc<DeviceChunkColMeta>(h_filter_sp_metas.size()) : nullptr;
    h_state.payload_metas = bump.Alloc<DeviceChunkColMeta>(std::max<size_t>(1u, h_payload_metas.size()));
    h_state.filter_sp_stats = want_fsp_stats ? bump.Alloc<TzdbSubPageStatsEntry>(hydrated.filter_sp_stats.size()) : nullptr;
    h_state.filter_sp_resets = any_filter_resets ? bump.Alloc<TzdbSubPageResetEntry>(hydrated.filter_sp_resets.size()) : nullptr;
    h_state.payload_sp_resets = any_payload_resets ? bump.Alloc<TzdbSubPageResetEntry>(hydrated.payload_sp_resets.size()) : nullptr;
    h_state.rg_fsp_splittable = use_filter_sp ? bump.Alloc<uint8_t>(num_rgs) : nullptr;
    h_state.rg_sp_surv_mask = want_fsp_stats ? bump.Alloc<uint16_t>(num_rgs) : nullptr;
    h_state.preds = bump.Alloc<DevicePredSpec>(std::max<size_t>(1u, h_preds.size()));
    h_state.in_set_pool = bump.Alloc<int64_t>(std::max<size_t>(1u, h_in_set_pool.size()));
    h_state.aggs = bump.Alloc<WaveAggSpec>(desc->num_aggs);
    h_state.e3_progs = bump.Alloc<TenzzaExprProgramDesc>(std::max<size_t>(1u, h_e3_progs.size()));
    h_state.e3_metas = bump.Alloc<tenzza::expr::ExprProgramMeta>(std::max<size_t>(1u, h_e3_metas.size()));
    h_state.computed_agg_prog = bump.Alloc<TenzzaExprProgramDesc>(1u);
    h_state.computed_agg_meta = bump.Alloc<tenzza::expr::ExprProgramMeta>(1u);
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
    if (use_filter_sp) {
        h_state.free_fsp_q.items = bump.Alloc<uint32_t>(ffsp_cap);
        h_state.free_fsp_q.cap_mask = ffsp_cap - 1u;
        h_state.free_fsp_q.tail = num_fsp_slots;
        h_state.ready_fsp_q.items = bump.Alloc<uint32_t>(ds_cap);
        h_state.ready_fsp_q.cap_mask = ds_cap - 1u;
        h_state.deferred_fsp_q.items = bump.Alloc<uint32_t>(ds_cap);
        h_state.deferred_fsp_q.cap_mask = ds_cap - 1u;
    }
    h_state.ht_slots = bump.Alloc<GroupHashSlot>(ht_cap);
    h_state.agg_lo = bump.Alloc<uint64_t>(static_cast<size_t>(desc->num_aggs) * ht_cap);
    h_state.agg_hi = bump.Alloc<int64_t>(static_cast<size_t>(desc->num_aggs) * ht_cap);
    h_state.agg_non_null = bump.Alloc<uint32_t>(static_cast<size_t>(desc->num_aggs) * ht_cap);
    h_state.filter_pool =
        (num_filter_slots > 0u && filter_slot_stride > 0ULL)
            ? static_cast<uint8_t *>(bump.AllocBytes(static_cast<size_t>(num_filter_slots) * filter_slot_stride))
            : nullptr;
    h_state.filter_sp_pool =
        use_filter_sp
            ? static_cast<uint8_t *>(bump.AllocBytes(static_cast<size_t>(num_fsp_slots) * filter_sp_slot_stride))
            : nullptr;
    h_state.payload_pool =
        (num_payload_slots > 0u && payload_slot_stride > 0ULL)
            ? static_cast<uint8_t *>(bump.AllocBytes(static_cast<size_t>(num_payload_slots) * payload_slot_stride))
            : nullptr;

    if (d_state == nullptr || h_state.agg_non_null == nullptr ||
        (num_filter_slots > 0u && h_state.filter_pool == nullptr) ||
        (use_filter_sp && h_state.filter_sp_pool == nullptr) ||
        (num_payload_slots > 0u && h_state.payload_pool == nullptr)) {
        comp_sync.Disarm();
        result_out->status = TENZZA_PRIM_ERR_DEVICE_ALLOC;
        return TENZZA_PRIM_ERR_DEVICE_ALLOC;
    }

    std::vector<uint32_t> init_ff(ff_cap, kQueueEmptySentinel);
    for (uint32_t i = 0u; i < num_filter_slots; ++i) init_ff[i] = i;
    std::vector<uint32_t> init_fp(fp_cap, kQueueEmptySentinel);
    for (uint32_t i = 0u; i < num_payload_slots; ++i) init_fp[i] = i;
    std::vector<uint32_t> init_rf(rf_cap, kQueueEmptySentinel);
    std::vector<uint32_t> init_rp(rp_cap, kQueueEmptySentinel);
    std::vector<uint32_t> init_ds(ds_cap, kQueueEmptySentinel);
    std::vector<uint32_t> init_ffsp(use_filter_sp ? ffsp_cap : 0u, kQueueEmptySentinel);
    for (uint32_t i = 0u; i < num_fsp_slots; ++i) init_ffsp[i] = i;
    std::vector<uint16_t> init_surv_mask(want_fsp_stats ? num_rgs : 0u, 0xFFFFu);

    std::vector<uint64_t> init_agg_lo(static_cast<size_t>(desc->num_aggs) * ht_cap, 0ULL);
    for (uint32_t a = 0u; a < desc->num_aggs; ++a) {
        uint64_t fill = 0ULL;
        const bool is_u64 = (h_aggs[a].flags & kWaveAggFlagInputU64) != 0u;
        if (desc->aggs[a].agg_op == TENZZA_GPUSCHED_AGG_MIN_I64) {
            fill = is_u64 ? std::numeric_limits<uint64_t>::max()
                          : static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
        } else if (desc->aggs[a].agg_op == TENZZA_GPUSCHED_AGG_MAX_I64) {
            fill = is_u64 ? 0ULL
                          : static_cast<uint64_t>(std::numeric_limits<int64_t>::min());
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
        if (hipMemcpyAsync(dst, src, n, hipMemcpyHostToDevice, s_comp) != hipSuccess) {
            (void)hipGetLastError();
            return false;
        }
        return true;
    };

    const bool upload_ok =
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
        h2d_ok(h_state.aggs, h_aggs.data(), h_aggs.size() * sizeof(WaveAggSpec)) &&
        (h_e3_progs.empty() ||
         h2d_ok(h_state.e3_progs, h_e3_progs.data(), h_e3_progs.size() * sizeof(TenzzaExprProgramDesc))) &&
        (h_e3_metas.empty() ||
         h2d_ok(h_state.e3_metas, h_e3_metas.data(), h_e3_metas.size() * sizeof(tenzza::expr::ExprProgramMeta))) &&
        (!has_comp_agg ||
         (h2d_ok(h_state.computed_agg_prog, &comp_agg_prog, sizeof(comp_agg_prog)) &&
          h2d_ok(h_state.computed_agg_meta, &comp_agg_meta, sizeof(comp_agg_meta)))) &&
        h2d_ok(h_state.free_filter_q.items, init_ff.data(), init_ff.size() * sizeof(uint32_t)) &&
        h2d_ok(h_state.free_payload_q.items, init_fp.data(), init_fp.size() * sizeof(uint32_t)) &&
        h2d_ok(h_state.ready_filter_q.items, init_rf.data(), init_rf.size() * sizeof(uint32_t)) &&
        h2d_ok(h_state.ready_payload_q.items, init_rp.data(), init_rp.size() * sizeof(uint32_t)) &&
        h2d_ok(h_state.deferred_sp_q.items, init_ds.data(), init_ds.size() * sizeof(uint32_t)) &&
        (!want_fsp_stats ||
         (h2d_ok(h_state.filter_sp_stats, hydrated.filter_sp_stats.data(),
                 hydrated.filter_sp_stats.size() * sizeof(TzdbSubPageStatsEntry)) &&
          h2d_ok(h_state.rg_sp_surv_mask, init_surv_mask.data(),
                 init_surv_mask.size() * sizeof(uint16_t)))) &&
        (!any_filter_resets ||
         h2d_ok(h_state.filter_sp_resets, hydrated.filter_sp_resets.data(),
                hydrated.filter_sp_resets.size() * sizeof(TzdbSubPageResetEntry))) &&
        (!any_payload_resets ||
         h2d_ok(h_state.payload_sp_resets, hydrated.payload_sp_resets.data(),
                hydrated.payload_sp_resets.size() * sizeof(TzdbSubPageResetEntry))) &&
        (!use_filter_sp ||
         (h2d_ok(h_state.filter_sp_metas, h_filter_sp_metas.data(),
                 h_filter_sp_metas.size() * sizeof(DeviceChunkColMeta)) &&
          h2d_ok(h_state.rg_fsp_splittable, h_rg_fsp_splittable.data(), num_rgs) &&
          h2d_ok(h_state.free_fsp_q.items, init_ffsp.data(), init_ffsp.size() * sizeof(uint32_t)) &&
          h2d_ok(h_state.ready_fsp_q.items, init_ds.data(), init_ds.size() * sizeof(uint32_t)) &&
          h2d_ok(h_state.deferred_fsp_q.items, init_ds.data(), init_ds.size() * sizeof(uint32_t)))) &&
        h2d_ok(h_state.agg_lo, init_agg_lo.data(), init_agg_lo.size() * sizeof(uint64_t)) &&
        (hipMemsetAsync(h_state.sp_bitmasks, 0,
                        static_cast<size_t>(total_subpages) * words_per_sp * sizeof(uint64_t),
                        s_comp) == hipSuccess) &&
        (hipMemsetAsync(h_state.ht_slots, 0, static_cast<size_t>(ht_cap) * sizeof(GroupHashSlot),
                        s_comp) == hipSuccess) &&
        (hipMemsetAsync(h_state.agg_hi, 0,
                        static_cast<size_t>(desc->num_aggs) * ht_cap * sizeof(int64_t),
                        s_comp) == hipSuccess) &&
        (hipMemsetAsync(h_state.agg_non_null, 0,
                        static_cast<size_t>(desc->num_aggs) * ht_cap * sizeof(uint32_t),
                        s_comp) == hipSuccess) &&
        h2d_ok(d_state, &h_state, sizeof(ScanAggKernelState));

    if (!upload_ok) {
        (void)hipGetLastError();
        comp_sync.SyncNow();
        result_out->status = TENZZA_PRIM_ERR_KERNEL_LAUNCH;
        return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
    }
    SyncStreamOnDevice(device_id, s_comp);

    // 5. Register extended chunk assembly metadata & activate Host Proxy session.
    ext_meta.filter_col_slot_caps = std::move(filter_col_max_bytes);
    if (use_filter_sp) {
        ext_meta.num_payload_cols = P + F;
        ext_meta.payload_chunks.insert(ext_meta.payload_chunks.end(),
                                       fsp_proxy_chunks.begin(), fsp_proxy_chunks.end());
        payload_col_max_bytes.insert(payload_col_max_bytes.end(),
                                     filter_sp_col_max_bytes.begin(), filter_sp_col_max_bytes.end());
    }
    ext_meta.payload_col_slot_caps = std::move(payload_col_max_bytes);
    ext_meta.sp_to_rg = sp_to_rg;
    ext_meta.sp_to_local = std::move(sp_to_local);
    ext_meta.sp_to_rows = std::move(sp_to_rows);
    ext_meta.sp_to_row_start = std::move(sp_to_row_start);
    SetProxyExtendedMeta(&proxy, std::move(ext_meta));

    ProxySessionMeta pmeta{};
    pmeta.cancel_token_handle = eff_cancel;
    pmeta.num_rgs = num_rgs;
    pmeta.num_payload_cols = P;
    pmeta.min_staging_slot_bytes = max_single_io_bytes;
    pmeta.payload_chunk_file_offsets = std::move(payload_chunk_file_offs);
    pmeta.sp_to_rg = std::move(sp_to_rg);

    const int32_t start_rc = proxy.BeginQuerySession(pmeta);
    if (start_rc != TENZZA_PRIM_OK) {
        ClearProxyExtendedMeta(&proxy);
        comp_sync.Disarm();
        result_out->status = start_rc;
        return start_rc;
    }

    const volatile uint32_t *d_cancel_flag = nullptr;
    if (eff_cancel != 0ULL) {
        (void)tenzza_cancel_token_device_flag(eff_cancel, &d_cancel_flag);
    }

    const uint32_t grid_blocks = ResolveWaveGridBlocks(device_id, kWorkerGridBlocks);
    const uint64_t wave_max_cycles = ComputeWaveMaxCycles(device_id, cfg.wave_budget_ms);
    uint64_t ring_wait_ns = 0ULL;
    MappedProgressTail progress{};
    int32_t run_status = TENZZA_PRIM_OK;

    while (true) {
        if (eff_cancel != 0ULL && IsCancelTokenTriggered(eff_cancel)) {
            proxy.SignalAbort(TENZZA_PRIM_ERR_CANCELLED);
            run_status = TENZZA_PRIM_ERR_CANCELLED;
            break;
        }

        ScanAggWaveWorkerKernel<<<dim3(grid_blocks), dim3(kWorkerBlockThreads), 0u, s_comp>>>(
            d_state, proxy.DeviceHeader(), proxy.DeviceSq(), proxy.DeviceCq(),
            progress_buf.DevicePtr(), d_cancel_flag, wave_max_cycles);

        const hipError_t launch_err = hipGetLastError();
        if (launch_err != hipSuccess) {
            proxy.SignalAbort(TENZZA_PRIM_ERR_KERNEL_LAUNCH);
            run_status = TENZZA_PRIM_ERR_KERNEL_LAUNCH;
            break;
        }

        if (hipEventRecord(wave_ev, s_comp) != hipSuccess) {
            (void)hipGetLastError();
            proxy.SignalAbort(TENZZA_PRIM_ERR_KERNEL_LAUNCH);
            run_status = TENZZA_PRIM_ERR_KERNEL_LAUNCH;
            break;
        }

        const int32_t wrc = WaitEventCooperative(wave_ev, eff_cancel);
        if (wrc == TENZZA_PRIM_ERR_CANCELLED) {
            proxy.SignalAbort(TENZZA_PRIM_ERR_CANCELLED);
            SyncStreamOnDevice(device_id, s_comp);
            run_status = TENZZA_PRIM_ERR_CANCELLED;
            break;
        }
        if (wrc != TENZZA_PRIM_OK) {
            proxy.SignalAbort(wrc);
            SyncStreamOnDevice(device_id, s_comp);
            run_status = wrc;
            break;
        }

        // Zero-copy MappedProgressTail read (0 D2H hipMemcpyAsync round-trips per wave!).
        (void)__atomic_load_n(&progress_buf.HostPtr()->wave_seq, __ATOMIC_ACQUIRE);
        progress = *progress_buf.HostPtr();

        if ((progress.error_flags & (kProgressErrGroupOverflow | kProgressErrExprOverflow)) != 0u) {
            proxy.SignalAbort(TENZZA_PRIM_ERR_OVERFLOW);
            run_status = TENZZA_PRIM_ERR_OVERFLOW;
            break;
        }
        if (__atomic_load_n(&proxy.HostHeader()->host_abort_flag, __ATOMIC_ACQUIRE) != 0u ||
            (progress.error_flags & kProgressErrDeviceAbort) != 0u) {
            const int32_t herr =
                __atomic_load_n(&proxy.HostHeader()->last_host_errno, __ATOMIC_ACQUIRE);
            if (herr == TENZZA_PRIM_ERR_CANCELLED ||
                (eff_cancel != 0ULL && IsCancelTokenTriggered(eff_cancel))) {
                run_status = TENZZA_PRIM_ERR_CANCELLED;
            } else {
                run_status = TENZZA_PRIM_ERR_IO;
            }
            break;
        }

        if (progress.wave_done_flag != 0u) {
            break;
        }

        if (progress.ready_depth == 0u && progress.sq_inflight > 0u) {
            const auto wt0 = std::chrono::steady_clock::now();
            const uint32_t target_cq = progress.cq_head;
            while (__atomic_load_n(&proxy.HostHeader()->cq_tail, __ATOMIC_ACQUIRE) == target_cq &&
                   __atomic_load_n(&proxy.HostHeader()->host_abort_flag, __ATOMIC_ACQUIRE) == 0u) {
                if (eff_cancel != 0ULL && IsCancelTokenTriggered(eff_cancel)) {
                    proxy.SignalAbort(TENZZA_PRIM_ERR_CANCELLED);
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

    // 6. Quiesce stream & Host Proxy cleanly BEFORE GPU-side finalize or releasing VRAM.
    SyncStreamOnDevice(device_id, s_comp);
    comp_sync.MarkSynced();
    const ProxySessionSummary psum = proxy.EndQuerySession();

    TenzzaGpuSchedulerStats qstats{};
    qstats.waves_executed = progress.waves_executed;
    qstats.subpages_read = progress.subpages_read;
    qstats.subpages_skipped = progress.subpages_skipped;
    qstats.coalesced_ios = psum.coalesced_ios;
    qstats.ring_wait_ns = ring_wait_ns;
    qstats.spill_bytes = psum.spill_bytes;
    qstats.unspill_bytes = psum.unspill_bytes;
    qstats.vram_pool_bytes = total_arena_bytes;
    qstats.transport_kind = transport_kind;
    qstats.io_error_count = psum.io_error_count;
    result_out->stats = qstats;
    result_out->matched_rows = progress.rows_processed;

    if (run_status != TENZZA_PRIM_OK) {
        result_out->status = run_status;
        return run_status;
    }

    // 7. GPU-side HT compaction, optional GPU HAVING, & optional GPU TopN (LIMIT/OFFSET).
    // Zero full-HT D2H copies: only final compacted emit_n rows are transferred!
    GpuHtFinalizeParams fp{};
    fp.device_id = device_id;
    fp.stream = s_comp;
    fp.d_ht_slots = h_state.ht_slots;
    fp.d_agg_lo = h_state.agg_lo;
    fp.d_agg_hi = h_state.agg_hi;
    fp.d_agg_nn = h_state.agg_non_null;
    fp.ht_cap = ht_cap;
    fp.num_group_keys = desc->num_group_keys;
    fp.num_aggs = desc->num_aggs;
    fp.max_groups = desc->max_groups;
    fp.h_aggs = h_aggs.data();
    fp.dst_is_device = (desc->dst_is_device != 0u);
    fp.limit_k = eff_limit_k;
    fp.offset_m = eff_offset_m;
    fp.apply_topn_sort = apply_topn;
    fp.order_agg_idx = order_agg_idx;
    fp.order_desc = (desc->order_desc != 0u);
    fp.having_expr = opts.having_expr;
    fp.out_group_keys = desc->out_group_keys;
    fp.out_group_key_valid = desc->out_group_key_valid;
    fp.out_agg_lo = desc->out_agg_lo;
    fp.out_agg_hi = desc->out_agg_hi;
    fp.out_agg_valid = desc->out_agg_valid;

    const uint32_t ord_op = desc->aggs[order_agg_idx].agg_op;
    const bool ord_is_cnt =
        (ord_op == TENZZA_GPUSCHED_AGG_COUNT_STAR || ord_op == TENZZA_GPUSCHED_AGG_COUNT_COL);
    if (!ord_is_cnt && P > 0u) {
        if (desc->aggs[order_agg_idx].payload_col_slot == TENZZA_NO_COL && has_comp_agg) {
            fp.ord_col_signed = comp_agg_is_signed;
            fp.ord_col_u64 = comp_agg_is_u64;
        } else {
            const auto &om0 =
                desc->payload_chunks[desc->aggs[order_agg_idx].payload_col_slot * num_rgs];
            fp.ord_col_signed = (om0.is_signed != 0u);
            fp.ord_col_u64 = (h_aggs[order_agg_idx].flags & kWaveAggFlagInputU64) != 0u;
        }
    }
    for (uint32_t k = 0u; k < desc->num_group_keys; ++k) {
        const auto &km0 = desc->payload_chunks[desc->group_key_payload_slots[k] * num_rgs];
        if (IsVarcharInnerCodec(km0.inner_codec)) {
            fp.key_types[k] = TopNKeyTypeInfo{0u, 0u, 8u};
        } else {
            fp.key_types[k] = TopNKeyTypeInfo{km0.is_signed, km0.is_floating, km0.elem_bytes};
        }
    }

    uint64_t out_n = 0ULL;
    const int32_t fin_rc = FinalizeGroupHtOnGpu(fp, out_n);
    arena_owner.reset();
    if (fin_rc != TENZZA_PRIM_OK) {
        result_out->status = fin_rc;
        return fin_rc;
    }
    result_out->out_group_count = out_n;
    result_out->status = TENZZA_PRIM_OK;
    return TENZZA_PRIM_OK;
}

int32_t RunScanAggWaveSession(int32_t device_id,
                              const TenzzaGpuSchedulerConfig &cfg,
                              HostIoProxy &proxy,
                              hipStream_t s_comp,
                              hipEvent_t wave_ev,
                              const TenzzaGpuSchedScanAggDesc *desc,
                              TenzzaGpuSchedScanAggResult *result_out) {
    return RunScanAggWaveSessionEx(device_id, cfg, proxy, s_comp, wave_ev, desc, nullptr,
                                   result_out);
}

} // namespace tenzza::pipeline::gpu_sched
