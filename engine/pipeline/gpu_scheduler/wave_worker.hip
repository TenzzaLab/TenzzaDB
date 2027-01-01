// SPDX-License-Identifier: Apache-2.0
// GPU-Based Scheduler Pure-C11 Exports (8 symbols) & Handle Lifecycle Registry.
// Delegates `exec_scan_agg`, `exec_sip_probe`, and `exec_spill_agg` into dedicated
// wave-worker TUs (`scan_agg_wave.hip`, `sip_probe_wave.hip`, `spill_agg_wave.hip`)
// keeping every TU well below the 1,500 LOC soft cap while retaining `probe`/
// `create`/`destroy`/`stats` with zero idle GPU VRAM at create().
// Portable across NVIDIA CUDA and AMD ROCm HIP.

#include "common/semantics/duckdb_semantics.hpp"
#include "expr/expr_vm_device_eval.hpp"
#include "expr/jit_codegen/cuda_hip_dialect.hpp"
#include "expr/jit_codegen/rtc_loader.hpp"
#include "expr/jit_codegen/stage_cache.hpp"
#include "expr/jit_codegen/stage_emitter.hpp"
#include "expr/jit_codegen/stage_ir.hpp"
#include "pipeline/gpu_scheduler/host_io_proxy.hpp"
#include "pipeline/gpu_scheduler/ring_protocol.hpp"
#include "pipeline/gpu_scheduler/wave_control_plane.cuh"
#include "runtime/cancellation.hpp"
#include "runtime/device_context.hpp"
#include "runtime/gpu_compat.hpp"
#include "runtime/memory_arbitrator.hpp"
#include "runtime/primitives_internal.hpp"
#include "runtime/stream_scoped_buf.hpp"
#include "storage/column_store_internal.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace tenzza::pipeline::gpu_sched {

// Defined in scan_agg_wave.hip, sip_probe_wave.hip, and spill_agg_wave.hip.
int32_t RunScanAggWaveSession(int32_t device_id,
                              const TenzzaGpuSchedulerConfig &cfg,
                              HostIoProxy &proxy,
                              hipStream_t s_comp,
                              hipEvent_t wave_ev,
                              const TenzzaGpuSchedScanAggDesc *desc,
                              TenzzaGpuSchedScanAggResult *result_out);

int32_t RunScanAggWaveSessionEx(int32_t device_id,
                                const TenzzaGpuSchedulerConfig &cfg,
                                HostIoProxy &proxy,
                                hipStream_t s_comp,
                                hipEvent_t wave_ev,
                                const TenzzaGpuSchedScanAggDesc *desc,
                                const ScanAggStageExtOpts *ext_opts,
                                TenzzaGpuSchedScanAggResult *result_out);

int32_t RunSipProbeWaveSession(int32_t device_id,
                               const TenzzaGpuSchedulerConfig &cfg,
                               HostIoProxy &proxy,
                               hipStream_t s_comp,
                               hipEvent_t wave_ev,
                               const TenzzaGpuSchedSipProbeDesc *desc,
                               TenzzaGpuSchedSipProbeResult *result_out);

int32_t RunSipProbeWaveSessionEx(int32_t device_id,
                                 const TenzzaGpuSchedulerConfig &cfg,
                                 HostIoProxy &proxy,
                                 hipStream_t s_comp,
                                 hipEvent_t wave_ev,
                                 const TenzzaGpuSchedSipProbeDesc *desc,
                                 const SipProbeStageExtOpts *ext_opts,
                                 TenzzaGpuSchedSipProbeResult *result_out);

int32_t RunSpillAggWaveSession(int32_t device_id,
                               const TenzzaGpuSchedulerConfig &cfg,
                               HostIoProxy &proxy,
                               hipStream_t s_comp,
                               hipEvent_t wave_ev,
                               const TenzzaGpuSchedSpillAggDesc *desc,
                               TenzzaGpuSchedSpillAggResult *result_out);

int32_t RunSpillAggWaveSessionEx(int32_t device_id,
                                 const TenzzaGpuSchedulerConfig &cfg,
                                 HostIoProxy &proxy,
                                 hipStream_t s_comp,
                                 hipEvent_t wave_ev,
                                 const TenzzaGpuSchedSpillAggDesc *desc,
                                 const SpillAggStageExtOpts *ext_opts,
                                 TenzzaGpuSchedSpillAggResult *result_out);

namespace {

constexpr uint32_t kWarmStageBlockThreads = 256u;
constexpr uint32_t kWarmStageGridBlocks = 256u;
constexpr uint32_t kWarmMorselRows = 65536u;
constexpr uint32_t kWarmSmemAggCap = 128u;
constexpr uint32_t kWarmSmemMaxAggs = 7u;
constexpr unsigned long long kWarmSmemEmptyKey64 = 0x8000000000000000ULL;
constexpr uint32_t kWaveStageBlobMagic = 0x57535A54u; /* "TZSW" */

struct WaveStageBlobHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t has_computed_expr;
    uint32_t has_having_expr;
};

struct WarmPredSpec {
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

struct WarmAggKernelState {
    uint32_t num_morsels;
    uint32_t num_cols;
    uint32_t num_preds;
    uint32_t num_group_keys;
    uint32_t num_aggs;
    uint32_t max_groups;
    uint32_t ht_cap;
    uint32_t ht_mask;
    uint32_t fd_stripped_mask;
    uint32_t computed_col_slot;
    uint32_t num_e3_progs;
    uint32_t group_key_col_slots[kMaxGroupKeys];

    DeviceMorselSlot *morsels;
    ReadyMorselQueue ready_morsel_q;
    WarmPredSpec *preds;
    int64_t *in_set_pool;
    WaveAggSpec *aggs;
    TenzzaExprProgramDesc *e3_progs;
    tenzza::expr::ExprProgramMeta *e3_metas;

    GroupHashSlot *ht_slots;
    uint64_t *agg_lo;
    int64_t *agg_hi;
    uint32_t *agg_non_null;

    uint32_t num_groups_inserted;
    uint32_t group_overflow;
    uint32_t expr_overflow;
    uint32_t device_abort_seen;
    uint32_t morsels_completed;
    uint32_t wave_ctas_exited;
    unsigned long long stat_matched_rows;
};

__device__ __forceinline__ bool DecodeWarmMorselValue(const DeviceMorselSlot &ms,
                                                      uint32_t col,
                                                      uint64_t row,
                                                      int64_t &iv_out,
                                                      double &fv_out,
                                                      bool &is_signed_out,
                                                      uint64_t *raw_bits_out = nullptr) {
    if (col >= ms.num_cols || ms.col_ptrs[col] == 0ULL) return false;
    if (ms.col_valid_ptrs[col] != 0ULL) {
        const auto *vbits = reinterpret_cast<const uint64_t *>(ms.col_valid_ptrs[col]);
        if (((vbits[row >> 6u] >> (row & 63u)) & 1ULL) == 0ULL) return false;
    }
    const uint8_t sk = ms.col_storage_kinds[col];
    if (sk == TENZZA_STORAGE_VARCHAR_DICT_REF || sk == TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT) {
        const uint32_t code = reinterpret_cast<const uint32_t *>(ms.col_ptrs[col])[row];
        if (code == 0xFFFFFFFFu) return false;
        iv_out = static_cast<int64_t>(code);
        fv_out = static_cast<double>(code);
        is_signed_out = false;
        if (raw_bits_out != nullptr) *raw_bits_out = static_cast<uint64_t>(code);
        return true;
    }
    const uint8_t dt = ms.col_dtypes[col];
    is_signed_out = (dt == TENZZA_DTYPE_I8 || dt == TENZZA_DTYPE_I16 ||
                     dt == TENZZA_DTYPE_I32 || dt == TENZZA_DTYPE_I64);
    switch (dt) {
        case TENZZA_DTYPE_I8: {
            const int64_t v = static_cast<int64_t>(reinterpret_cast<const int8_t *>(ms.col_ptrs[col])[row]);
            iv_out = v; fv_out = static_cast<double>(v);
            if (raw_bits_out) *raw_bits_out = static_cast<uint64_t>(v);
            return true;
        }
        case TENZZA_DTYPE_I16: {
            const int64_t v = static_cast<int64_t>(reinterpret_cast<const int16_t *>(ms.col_ptrs[col])[row]);
            iv_out = v; fv_out = static_cast<double>(v);
            if (raw_bits_out) *raw_bits_out = static_cast<uint64_t>(v);
            return true;
        }
        case TENZZA_DTYPE_I32: {
            const int64_t v = static_cast<int64_t>(reinterpret_cast<const int32_t *>(ms.col_ptrs[col])[row]);
            iv_out = v; fv_out = static_cast<double>(v);
            if (raw_bits_out) *raw_bits_out = static_cast<uint64_t>(v);
            return true;
        }
        case TENZZA_DTYPE_I64: {
            const int64_t v = reinterpret_cast<const int64_t *>(ms.col_ptrs[col])[row];
            iv_out = v; fv_out = static_cast<double>(v);
            if (raw_bits_out) *raw_bits_out = static_cast<uint64_t>(v);
            return true;
        }
        case TENZZA_DTYPE_U8:
        case TENZZA_DTYPE_BOOL: {
            const uint64_t v = static_cast<uint64_t>(reinterpret_cast<const uint8_t *>(ms.col_ptrs[col])[row]);
            iv_out = static_cast<int64_t>(v); fv_out = static_cast<double>(v);
            if (raw_bits_out) *raw_bits_out = v;
            return true;
        }
        case TENZZA_DTYPE_U16: {
            const uint64_t v = static_cast<uint64_t>(reinterpret_cast<const uint16_t *>(ms.col_ptrs[col])[row]);
            iv_out = static_cast<int64_t>(v); fv_out = static_cast<double>(v);
            if (raw_bits_out) *raw_bits_out = v;
            return true;
        }
        case TENZZA_DTYPE_U32: {
            const uint64_t v = static_cast<uint64_t>(reinterpret_cast<const uint32_t *>(ms.col_ptrs[col])[row]);
            iv_out = static_cast<int64_t>(v); fv_out = static_cast<double>(v);
            if (raw_bits_out) *raw_bits_out = v;
            return true;
        }
        case TENZZA_DTYPE_U64: {
            const uint64_t v = reinterpret_cast<const uint64_t *>(ms.col_ptrs[col])[row];
            iv_out = static_cast<int64_t>(v); fv_out = static_cast<double>(v);
            if (raw_bits_out) *raw_bits_out = v;
            return true;
        }
        case TENZZA_DTYPE_F32: {
            const float f = reinterpret_cast<const float *>(ms.col_ptrs[col])[row];
            const float cf = tenzza::common::semantics::CanonicalizeF32(f);
            fv_out = static_cast<double>(f);
            iv_out = static_cast<int64_t>(static_cast<uint64_t>(tenzza::common::semantics::FloatToBits(cf)));
            if (raw_bits_out) *raw_bits_out = static_cast<uint64_t>(tenzza::common::semantics::FloatToBits(f));
            return true;
        }
        case TENZZA_DTYPE_F64: {
            const double d = reinterpret_cast<const double *>(ms.col_ptrs[col])[row];
            const double cd = tenzza::common::semantics::CanonicalizeF64(d);
            fv_out = d;
            iv_out = static_cast<int64_t>(tenzza::common::semantics::DoubleToBits(cd));
            if (raw_bits_out) *raw_bits_out = tenzza::common::semantics::DoubleToBits(d);
            return true;
        }
        default:
            return false;
    }
}

__device__ __forceinline__ bool EvalWarmPredRow(const WarmPredSpec &pred, bool valid, int64_t iv,
                                                double fv, const int64_t *in_set_pool) {
    if (pred.op == TENZZA_GPUSCHED_PRED_IS_NULL) return !valid;
    if (pred.op == TENZZA_GPUSCHED_PRED_IS_NOT_NULL) return valid;
    if (!valid) return false;
    if ((pred.flags & kPredFlagIsFloat) != 0u) {
        const uint64_t vk = tenzza::common::semantics::DoubleTotalOrderKey(fv);
        const uint64_t lk = tenzza::common::semantics::DoubleTotalOrderKey(pred.lo_f64);
        const uint64_t hk = tenzza::common::semantics::DoubleTotalOrderKey(pred.hi_f64);
        switch (pred.op) {
            case TENZZA_GPUSCHED_PRED_EQ: return vk == lk;
            case TENZZA_GPUSCHED_PRED_NE: return vk != lk;
            case TENZZA_GPUSCHED_PRED_LT: return vk < lk;
            case TENZZA_GPUSCHED_PRED_LE: return vk <= lk;
            case TENZZA_GPUSCHED_PRED_GT: return vk > lk;
            case TENZZA_GPUSCHED_PRED_GE: return vk >= lk;
            case TENZZA_GPUSCHED_PRED_BETWEEN: return vk >= lk && vk <= hk;
            default: return false;
        }
    }
    if (pred.op == TENZZA_GPUSCHED_PRED_IN_SET) {
        for (uint32_t i = 0u; i < pred.in_set_count; ++i) {
            if (iv == in_set_pool[pred.in_set_offset + i]) return true;
        }
        return false;
    }
    if ((pred.flags & kPredFlagIsUnsigned) != 0u) {
        const uint64_t uv = static_cast<uint64_t>(iv);
        const uint64_t ul = static_cast<uint64_t>(pred.lo_i64);
        const uint64_t uh = static_cast<uint64_t>(pred.hi_i64);
        switch (pred.op) {
            case TENZZA_GPUSCHED_PRED_EQ: return uv == ul;
            case TENZZA_GPUSCHED_PRED_NE: return uv != ul;
            case TENZZA_GPUSCHED_PRED_LT: return uv < ul;
            case TENZZA_GPUSCHED_PRED_LE: return uv <= ul;
            case TENZZA_GPUSCHED_PRED_GT: return uv > ul;
            case TENZZA_GPUSCHED_PRED_GE: return uv >= ul;
            case TENZZA_GPUSCHED_PRED_BETWEEN: return uv >= ul && uv <= uh;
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
        default: return false;
    }
}

static __device__ __noinline__ bool EvalWarmE3PredRow(
    const TenzzaExprProgramDesc *prog,
    const tenzza::expr::ExprProgramMeta *meta,
    const DeviceMorselSlot &ms,
    uint64_t row,
    uint32_t *d_expr_overflow) {
    auto loader = [&](uint8_t col_idx, uint64_t &val_out, bool &valid_out) {
        int64_t iv = 0LL; double fv = 0.0; bool is_s = true; uint64_t raw = 0ULL;
        valid_out = DecodeWarmMorselValue(ms, col_idx, row, iv, fv, is_s, &raw);
        val_out = valid_out ? raw : 0ULL;
    };
    const auto r = tenzza::expr::inlined::EvalFixedExprWithLoader(*prog, *meta, loader);
    if (r.overflow != 0u) { tenzza_dev_atomic_store_u32(d_expr_overflow, 1u); return false; }
    return (r.valid != 0u) && (r.val != 0ULL);
}

__device__ __forceinline__ uint64_t WarmInitAggFillLo(const WaveAggSpec &agg) {
    const bool is_u64 = (agg.flags & kWaveAggFlagInputU64) != 0u;
    if (agg.agg_op == TENZZA_GPUSCHED_AGG_MIN_I64) {
        return is_u64 ? 0xFFFFFFFFFFFFFFFFULL : static_cast<uint64_t>(0x7FFFFFFFFFFFFFFFLL);
    }
    if (agg.agg_op == TENZZA_GPUSCHED_AGG_MAX_I64) {
        return is_u64 ? 0ULL : static_cast<uint64_t>(0x8000000000000000ULL);
    }
    if (agg.agg_op == TENZZA_GPUSCHED_AGG_MIN_F64 || agg.agg_op == TENZZA_GPUSCHED_AGG_MAX_F64) {
        return kUnusedF64Sentinel;
    }
    return 0ULL;
}

__device__ __forceinline__ void WarmRegAccumOne(uint64_t &r_lo,
                                                int64_t &r_hi,
                                                uint32_t &r_nn,
                                                const WaveAggSpec &agg,
                                                bool is_signed,
                                                int64_t iv,
                                                double fv) {
    switch (agg.agg_op) {
        case TENZZA_GPUSCHED_AGG_COUNT_STAR:
        case TENZZA_GPUSCHED_AGG_COUNT_COL:
            ++r_lo;
            break;
        case TENZZA_GPUSCHED_AGG_SUM_I128: {
            const uint64_t add_lo = static_cast<uint64_t>(iv);
            const int64_t add_hi = (is_signed && iv < 0LL) ? -1LL : 0LL;
            const uint64_t next_lo = r_lo + add_lo;
            r_hi += add_hi + ((next_lo < r_lo) ? 1LL : 0LL);
            r_lo = next_lo;
            ++r_nn;
            break;
        }
        case TENZZA_GPUSCHED_AGG_SUM_F64: {
            const double nxt = (r_nn == 0u)
                ? tenzza::common::semantics::CanonicalizeNaNF64(fv)
                : tenzza::common::semantics::CanonicalizeNaNF64(
                      tenzza::common::semantics::BitsToDouble(r_lo) + fv);
            r_lo = tenzza::common::semantics::DoubleToBits(nxt);
            ++r_nn;
            break;
        }
        case TENZZA_GPUSCHED_AGG_MIN_I64: {
            const bool is_u64 = (agg.flags & kWaveAggFlagInputU64) != 0u;
            if (r_nn == 0u || (is_u64 ? (static_cast<uint64_t>(iv) < r_lo)
                                      : (iv < static_cast<int64_t>(r_lo)))) {
                r_lo = static_cast<uint64_t>(iv);
            }
            ++r_nn;
            break;
        }
        case TENZZA_GPUSCHED_AGG_MAX_I64: {
            const bool is_u64 = (agg.flags & kWaveAggFlagInputU64) != 0u;
            if (r_nn == 0u || (is_u64 ? (static_cast<uint64_t>(iv) > r_lo)
                                      : (iv > static_cast<int64_t>(r_lo)))) {
                r_lo = static_cast<uint64_t>(iv);
            }
            ++r_nn;
            break;
        }
        case TENZZA_GPUSCHED_AGG_MIN_F64:
        case TENZZA_GPUSCHED_AGG_MAX_F64: {
            const double canon = tenzza::common::semantics::CanonicalizeNaNF64(fv);
            const uint64_t new_bits = tenzza::common::semantics::DoubleToBits(canon);
            if (r_nn == 0u) {
                r_lo = new_bits;
            } else {
                const uint64_t nk = tenzza::common::semantics::DoubleSignPreservingOrderKey(canon);
                const uint64_t ck = tenzza::common::semantics::DoubleSignPreservingOrderKey(
                    tenzza::common::semantics::BitsToDouble(r_lo));
                const bool is_max = (agg.agg_op == TENZZA_GPUSCHED_AGG_MAX_F64);
                if (is_max ? (nk > ck) : (nk < ck)) r_lo = new_bits;
            }
            ++r_nn;
            break;
        }
        default: break;
    }
}

__device__ __forceinline__ void WarmCombinePartialPair(uint64_t &d_lo,
                                                       int64_t &d_hi,
                                                       uint32_t &d_nn,
                                                       uint64_t o_lo,
                                                       int64_t o_hi,
                                                       uint32_t o_nn,
                                                       const WaveAggSpec &agg) {
    if (agg.agg_op == TENZZA_GPUSCHED_AGG_COUNT_STAR || agg.agg_op == TENZZA_GPUSCHED_AGG_COUNT_COL) {
        d_lo += o_lo;
        return;
    }
    if (o_nn == 0u) return;
    switch (agg.agg_op) {
        case TENZZA_GPUSCHED_AGG_SUM_I128: {
            const uint64_t next_lo = d_lo + o_lo;
            d_hi += o_hi + ((next_lo < d_lo) ? 1LL : 0LL);
            d_lo = next_lo;
            d_nn += o_nn;
            break;
        }
        case TENZZA_GPUSCHED_AGG_SUM_F64: {
            if (d_nn == 0u) d_lo = o_lo;
            else {
                const double sum = tenzza::common::semantics::CanonicalizeNaNF64(
                    tenzza::common::semantics::BitsToDouble(d_lo) +
                    tenzza::common::semantics::BitsToDouble(o_lo));
                d_lo = tenzza::common::semantics::DoubleToBits(sum);
            }
            d_nn += o_nn;
            break;
        }
        case TENZZA_GPUSCHED_AGG_MIN_I64: {
            const bool is_u64 = (agg.flags & kWaveAggFlagInputU64) != 0u;
            if (d_nn == 0u || (is_u64 ? (o_lo < d_lo)
                                      : (static_cast<int64_t>(o_lo) < static_cast<int64_t>(d_lo)))) {
                d_lo = o_lo;
            }
            d_nn += o_nn;
            break;
        }
        case TENZZA_GPUSCHED_AGG_MAX_I64: {
            const bool is_u64 = (agg.flags & kWaveAggFlagInputU64) != 0u;
            if (d_nn == 0u || (is_u64 ? (o_lo > d_lo)
                                      : (static_cast<int64_t>(o_lo) > static_cast<int64_t>(d_lo)))) {
                d_lo = o_lo;
            }
            d_nn += o_nn;
            break;
        }
        case TENZZA_GPUSCHED_AGG_MIN_F64:
        case TENZZA_GPUSCHED_AGG_MAX_F64: {
            if (d_nn == 0u) {
                d_lo = o_lo;
            } else {
                const uint64_t ok = tenzza::common::semantics::DoubleSignPreservingOrderKey(
                    tenzza::common::semantics::BitsToDouble(o_lo));
                const uint64_t dk = tenzza::common::semantics::DoubleSignPreservingOrderKey(
                    tenzza::common::semantics::BitsToDouble(d_lo));
                const bool is_max = (agg.agg_op == TENZZA_GPUSCHED_AGG_MAX_F64);
                if (is_max ? (ok > dk) : (ok < dk)) d_lo = o_lo;
            }
            d_nn += o_nn;
            break;
        }
        default: break;
    }
}

__device__ __forceinline__ void WarmFlushPartialToGlobal(uint64_t *g_lo,
                                                         int64_t *g_hi,
                                                         uint32_t *g_nn,
                                                         uint32_t gidx,
                                                         const WaveAggSpec &agg,
                                                         uint64_t src_lo,
                                                         int64_t src_hi,
                                                         uint32_t src_nn) {
    if (agg.agg_op == TENZZA_GPUSCHED_AGG_COUNT_STAR || agg.agg_op == TENZZA_GPUSCHED_AGG_COUNT_COL) {
        if (src_lo != 0ULL) {
            atomicAdd(reinterpret_cast<unsigned long long *>(&g_lo[gidx]),
                      static_cast<unsigned long long>(src_lo));
        }
        return;
    }
    if (src_nn == 0u) return;
    switch (agg.agg_op) {
        case TENZZA_GPUSCHED_AGG_SUM_I128: {
            const unsigned long long old_lo = atomicAdd(
                reinterpret_cast<unsigned long long *>(&g_lo[gidx]),
                static_cast<unsigned long long>(src_lo));
            const int64_t hi_delta = src_hi +
                ((static_cast<uint64_t>(old_lo) + src_lo < static_cast<uint64_t>(old_lo)) ? 1LL : 0LL);
            if (hi_delta != 0LL) {
                atomicAdd(reinterpret_cast<unsigned long long *>(&g_hi[gidx]),
                          static_cast<unsigned long long>(hi_delta));
            }
            atomicAdd(&g_nn[gidx], src_nn);
            break;
        }
        case TENZZA_GPUSCHED_AGG_SUM_F64:
            WaveAtomicAddF64(&g_lo[gidx], tenzza::common::semantics::BitsToDouble(src_lo));
            atomicAdd(&g_nn[gidx], src_nn);
            break;
        case TENZZA_GPUSCHED_AGG_MIN_I64:
            if ((agg.flags & kWaveAggFlagInputU64) != 0u)
                WaveAtomicMinMaxInt<uint64_t, false>(&g_lo[gidx], src_lo);
            else
                WaveAtomicMinMaxInt<int64_t, false>(&g_lo[gidx], static_cast<int64_t>(src_lo));
            atomicAdd(&g_nn[gidx], src_nn);
            break;
        case TENZZA_GPUSCHED_AGG_MAX_I64:
            if ((agg.flags & kWaveAggFlagInputU64) != 0u)
                WaveAtomicMinMaxInt<uint64_t, true>(&g_lo[gidx], src_lo);
            else
                WaveAtomicMinMaxInt<int64_t, true>(&g_lo[gidx], static_cast<int64_t>(src_lo));
            atomicAdd(&g_nn[gidx], src_nn);
            break;
        case TENZZA_GPUSCHED_AGG_MIN_F64:
            WaveAtomicMinMaxF64(&g_lo[gidx], tenzza::common::semantics::BitsToDouble(src_lo), false);
            atomicAdd(&g_nn[gidx], src_nn);
            break;
        case TENZZA_GPUSCHED_AGG_MAX_F64:
            WaveAtomicMinMaxF64(&g_lo[gidx], tenzza::common::semantics::BitsToDouble(src_lo), true);
            atomicAdd(&g_nn[gidx], src_nn);
            break;
        default: break;
    }
}

// Zero-I/O persistent work-stealing wave kernel over VRAM ReadyMorselQueue + DeviceMorselSlot[].
__global__ void WarmMorselAggWaveKernel(WarmAggKernelState *st,
                                        MappedProgressTail *progress_tail,
                                        const volatile uint32_t *d_cancel_flag) {
    const uint32_t tid = threadIdx.x;
    const uint32_t num_gkeys = st->num_group_keys;
    const uint32_t num_aggs = st->num_aggs;
    const uint32_t fd_stripped = st->fd_stripped_mask;
    const bool use_ungrouped_reg = (num_gkeys == 0u && num_aggs <= kWarmSmemMaxAggs);
    const bool use_grouped_smem = (num_gkeys > 0u && num_aggs <= kWarmSmemMaxAggs);
    const bool use_smem_1key = (use_grouped_smem && num_gkeys == 1u && (fd_stripped & 1u) == 0u);

    __shared__ uint32_t s_slot;
    __shared__ uint32_t s_try_smem;
    __shared__ DeviceMorselSlot s_ms;
    __shared__ uint32_t s_kstate[kWarmSmemAggCap];
    __shared__ uint32_t s_kvalid[kWarmSmemAggCap];
    __shared__ unsigned long long s_keys[kWarmSmemAggCap][kMaxGroupKeys];
    __shared__ uint64_t s_agg_lo[kWarmSmemMaxAggs * kWarmSmemAggCap];
    __shared__ int64_t  s_agg_hi[kWarmSmemMaxAggs * kWarmSmemAggCap];
    __shared__ uint32_t s_agg_nn[kWarmSmemMaxAggs * kWarmSmemAggCap];

    uint64_t reg_lo[kWarmSmemMaxAggs];
    int64_t  reg_hi[kWarmSmemMaxAggs];
    uint32_t reg_nn[kWarmSmemMaxAggs];

    if (use_ungrouped_reg) {
        for (uint32_t a = 0u; a < num_aggs; ++a) {
            reg_lo[a] = WarmInitAggFillLo(st->aggs[a]);
            reg_hi[a] = 0LL;
            reg_nn[a] = 0u;
        }
    } else if (use_grouped_smem) {
        if (use_smem_1key) {
            for (uint32_t c = tid; c < kWarmSmemAggCap; c += blockDim.x) {
                s_keys[c][0] = kWarmSmemEmptyKey64;
            }
        } else {
            for (uint32_t c = tid; c < kWarmSmemAggCap; c += blockDim.x) {
                s_kstate[c] = 0u;
                s_kvalid[c] = 0u;
                for (uint32_t k = 0u; k < num_gkeys; ++k) s_keys[c][k] = 0ULL;
            }
        }
        for (uint32_t a = 0u; a < num_aggs; ++a) {
            const uint64_t fill_lo = WarmInitAggFillLo(st->aggs[a]);
            const uint32_t base = a * kWarmSmemAggCap;
            for (uint32_t c = tid; c < kWarmSmemAggCap; c += blockDim.x) {
                s_agg_lo[base + c] = fill_lo;
                s_agg_hi[base + c] = 0LL;
                s_agg_nn[base + c] = 0u;
            }
        }
        __syncthreads();
    }
    const uint32_t active_vmask = ~fd_stripped;
    unsigned long long cta_local_matched = 0ULL;

    while (true) {
        if (tid == 0u) {
            if (blockIdx.x == 0u && tenzza::runtime::DeviceCancelFlagTripped(d_cancel_flag)) {
                tenzza_dev_atomic_store_u32(&st->device_abort_seen, 1u);
                tenzza_dev_atomic_store_u32(&st->ready_morsel_q.wave_stop_flag, 1u);
            }
            uint32_t popped = kMorselExitSentinel;
            if (!WaveVramAbortTripped(&st->device_abort_seen, &st->group_overflow, &st->expr_overflow) &&
                ReadyMorselQueueTryPop(&st->ready_morsel_q, popped, &st->device_abort_seen,
                                       &st->group_overflow, &st->expr_overflow)) {
                s_slot = popped;
                s_try_smem =
                    (use_grouped_smem &&
                     tenzza_dev_atomic_load_u32(&st->num_groups_inserted) <= kWarmSmemAggCap)
                        ? 1u
                        : 0u;
            } else {
                s_slot = kMorselExitSentinel;
                s_try_smem = 0u;
            }
        }
        __syncthreads();
        const uint32_t slot_idx = s_slot;
        const bool try_smem = (s_try_smem != 0u);
        if (slot_idx == kMorselExitSentinel || slot_idx == kQueueEmptySentinel) break;

        {
            const auto *src_u32 = reinterpret_cast<const uint32_t *>(&st->morsels[slot_idx]);
            auto *dst_u32 = reinterpret_cast<uint32_t *>(&s_ms);
            constexpr uint32_t kMorselWords = static_cast<uint32_t>(sizeof(DeviceMorselSlot) / sizeof(uint32_t));
            for (uint32_t i = tid; i < kMorselWords; i += blockDim.x) dst_u32[i] = src_u32[i];
        }
        __syncthreads();
        const DeviceMorselSlot &ms = s_ms;
        const uint64_t r0 = ms.row_offset;
        const uint64_t r_end = r0 + static_cast<uint64_t>(ms.row_count);
        const uint32_t num_preds = st->num_preds;

        uint32_t iter = 0u;
        for (uint64_t r = r0 + tid; r < r_end; r += blockDim.x, ++iter) {
            if ((iter & 63u) == 0u) {
                if (tenzza_dev_atomic_load_u32(&st->group_overflow) != 0u ||
                    tenzza_dev_atomic_load_u32(&st->expr_overflow) != 0u) break;
            }
            bool match = true;
            for (uint32_t p = 0u; p < num_preds; ++p) {
                const WarmPredSpec &pred = st->preds[p];
                if (pred.e3_idx != kNoE3Idx) {
                    if (!EvalWarmE3PredRow(&st->e3_progs[pred.e3_idx], &st->e3_metas[pred.e3_idx],
                                           ms, r, &st->expr_overflow)) {
                        match = false; break;
                    }
                    continue;
                }
                int64_t iv = 0LL; double fv = 0.0; bool is_s = true;
                const bool v = DecodeWarmMorselValue(ms, pred.col_slot, r, iv, fv, is_s);
                if (!EvalWarmPredRow(pred, v, iv, fv, st->in_set_pool)) { match = false; break; }
            }
            if (!match) continue;
            ++cta_local_matched;

            if (use_ungrouped_reg) {
                for (uint32_t a = 0u; a < num_aggs; ++a) {
                    const WaveAggSpec &agg = st->aggs[a];
                    if (agg.agg_op == TENZZA_GPUSCHED_AGG_COUNT_STAR) {
                        ++reg_lo[a];
                        continue;
                    }
                    const uint32_t col =
                        (agg.payload_col_slot == TENZZA_NO_COL) ? st->computed_col_slot : agg.payload_col_slot;
                    int64_t iv = 0LL; double fv = 0.0; bool is_signed = true;
                    if (!DecodeWarmMorselValue(ms, col, r, iv, fv, is_signed)) continue;
                    WarmRegAccumOne(reg_lo[a], reg_hi[a], reg_nn[a], agg, is_signed, iv, fv);
                }
                continue;
            }

            int64_t gkeys[kMaxGroupKeys] = {0LL, 0LL, 0LL, 0LL};
            uint32_t gvalid_mask = 0u;
            for (uint32_t k = 0u; k < num_gkeys; ++k) {
                int64_t kv = 0LL; double kfv = 0.0; bool ks = true;
                if (DecodeWarmMorselValue(ms, st->group_key_col_slots[k], r, kv, kfv, ks)) {
                    gkeys[k] = kv; gvalid_mask |= (1u << k);
                }
            }

            uint32_t cidx = kQueueEmptySentinel;
            if (try_smem) {
                if (use_smem_1key) {
                    const unsigned long long ukey = static_cast<unsigned long long>(gkeys[0]);
                    if (gvalid_mask == 1u && ukey != kWarmSmemEmptyKey64) {
                        const uint64_t h = WaveHashGroupKey(gkeys, gvalid_mask, 1u, 0u);
                        const uint32_t base = static_cast<uint32_t>(h) & (kWarmSmemAggCap - 1u);
                        for (uint32_t pr = 0u; pr < 8u; ++pr) {
                            const uint32_t cand = (base + pr) & (kWarmSmemAggCap - 1u);
                            const unsigned long long cur = atomicAdd(&s_keys[cand][0], 0ULL);
                            if (cur == ukey) { cidx = cand; break; }
                            if (cur == kWarmSmemEmptyKey64) {
                                const unsigned long long prev = atomicCAS(&s_keys[cand][0], kWarmSmemEmptyKey64, ukey);
                                if (prev == kWarmSmemEmptyKey64 || prev == ukey) { cidx = cand; break; }
                            }
                        }
                    }
                } else {
                    const uint64_t h = WaveHashGroupKey(gkeys, gvalid_mask, num_gkeys, fd_stripped);
                    const uint32_t base = static_cast<uint32_t>(h) & (kWarmSmemAggCap - 1u);
                    for (uint32_t pr = 0u; pr < 8u; ++pr) {
                        const uint32_t cand = (base + pr) & (kWarmSmemAggCap - 1u);
                        const uint32_t cur = atomicAdd(&s_kstate[cand], 0u);
                        if (cur == 2u) {
                            __threadfence_block();
                            const uint32_t sv = atomicAdd(&s_kvalid[cand], 0u);
                            bool eq = ((sv & active_vmask) == (gvalid_mask & active_vmask));
                            for (uint32_t k = 0u; eq && k < num_gkeys; ++k) {
                                if (((fd_stripped >> k) & 1u) != 0u) continue;
                                const int64_t sk = static_cast<int64_t>(atomicAdd(&s_keys[cand][k], 0ULL));
                                if (sk != gkeys[k]) eq = false;
                            }
                            if (eq) { cidx = cand; break; }
                        } else if (cur == 0u) {
                            if (atomicCAS(&s_kstate[cand], 0u, 1u) == 0u) {
                                atomicExch(&s_kvalid[cand], gvalid_mask);
                                for (uint32_t k = 0u; k < num_gkeys; ++k) {
                                    atomicExch(&s_keys[cand][k], static_cast<unsigned long long>(gkeys[k]));
                                }
                                __threadfence_block();
                                atomicExch(&s_kstate[cand], 2u);
                                cidx = cand;
                                break;
                            }
                            break;
                        } else {
                            break;
                        }
                    }
                }
            }

            uint32_t gslot = kQueueEmptySentinel;
            const bool to_smem = (cidx != kQueueEmptySentinel);
            if (!to_smem) {
                gslot = WaveFindOrInsertGroup(
                    st->ht_slots, st->ht_cap, st->ht_mask, num_gkeys, st->max_groups,
                    gkeys, gvalid_mask, fd_stripped, &st->num_groups_inserted, &st->group_overflow);
                if (gslot == kQueueEmptySentinel) break;
            }

            uint64_t *dst_lo = to_smem ? s_agg_lo : st->agg_lo;
            int64_t *dst_hi = to_smem ? s_agg_hi : st->agg_hi;
            uint32_t *dst_nn = to_smem ? s_agg_nn : st->agg_non_null;
            const uint32_t dst_stride = to_smem ? kWarmSmemAggCap : st->ht_cap;
            const uint32_t dst_slot = to_smem ? cidx : gslot;

            for (uint32_t a = 0u; a < num_aggs; ++a) {
                const WaveAggSpec &agg = st->aggs[a];
                const uint32_t idx = a * dst_stride + dst_slot;
                if (agg.agg_op == TENZZA_GPUSCHED_AGG_COUNT_STAR) {
                    atomicAdd(reinterpret_cast<unsigned long long *>(&dst_lo[idx]), 1ULL);
                    continue;
                }
                const uint32_t col =
                    (agg.payload_col_slot == TENZZA_NO_COL) ? st->computed_col_slot : agg.payload_col_slot;
                int64_t iv = 0LL; double fv = 0.0; bool is_signed = true;
                if (!DecodeWarmMorselValue(ms, col, r, iv, fv, is_signed)) continue;
                if (to_smem) {
                    WaveAccumulateAggSlot<true>(dst_lo, dst_hi, dst_nn, idx, agg, is_signed, iv, fv);
                } else {
                    WaveAccumulateAggSlot<false>(dst_lo, dst_hi, dst_nn, idx, agg, is_signed, iv, fv);
                }
            }
        }
        __syncthreads();
        if (tid == 0u) atomicAdd(&st->morsels_completed, 1u);
        __syncthreads();
    }

    if (cta_local_matched > 0ULL) atomicAdd(&st->stat_matched_rows, cta_local_matched);
    __syncthreads();

    if (use_ungrouped_reg) {
        const bool ok_flush = (tenzza_dev_atomic_load_u32(&st->expr_overflow) == 0u &&
                               tenzza_dev_atomic_load_u32(&st->device_abort_seen) == 0u);
        for (uint32_t a = 0u; a < num_aggs; ++a) {
            const WaveAggSpec &agg = st->aggs[a];
            s_agg_lo[tid] = reg_lo[a];
            s_agg_hi[tid] = reg_hi[a];
            s_agg_nn[tid] = reg_nn[a];
            __syncthreads();
            for (uint32_t off = blockDim.x >> 1u; off > 0u; off >>= 1u) {
                if (tid < off) {
                    WarmCombinePartialPair(s_agg_lo[tid], s_agg_hi[tid], s_agg_nn[tid],
                                           s_agg_lo[tid + off], s_agg_hi[tid + off], s_agg_nn[tid + off],
                                           agg);
                }
                __syncthreads();
            }
            if (tid == 0u && ok_flush) {
                WarmFlushPartialToGlobal(st->agg_lo, st->agg_hi, st->agg_non_null,
                                         a * st->ht_cap, agg, s_agg_lo[0], s_agg_hi[0], s_agg_nn[0]);
            }
            __syncthreads();
        }
    } else if (use_grouped_smem) {
        if (tenzza_dev_atomic_load_u32(&st->group_overflow) == 0u &&
            tenzza_dev_atomic_load_u32(&st->expr_overflow) == 0u &&
            tenzza_dev_atomic_load_u32(&st->device_abort_seen) == 0u) {
            for (uint32_t c = tid; c < kWarmSmemAggCap; c += blockDim.x) {
                int64_t fkeys[kMaxGroupKeys] = {0LL, 0LL, 0LL, 0LL};
                uint32_t fvalid = 0u;
                if (use_smem_1key) {
                    const unsigned long long uk = s_keys[c][0];
                    if (uk == kWarmSmemEmptyKey64) continue;
                    fkeys[0] = static_cast<int64_t>(uk);
                    fvalid = 1u;
                } else {
                    if (s_kstate[c] != 2u) continue;
                    for (uint32_t k = 0u; k < num_gkeys; ++k) fkeys[k] = static_cast<int64_t>(s_keys[c][k]);
                    fvalid = s_kvalid[c];
                }
                const uint32_t gslot = WaveFindOrInsertGroup(
                    st->ht_slots, st->ht_cap, st->ht_mask, num_gkeys, st->max_groups,
                    fkeys, fvalid, fd_stripped, &st->num_groups_inserted, &st->group_overflow);
                if (gslot == kQueueEmptySentinel) continue;
                for (uint32_t a = 0u; a < num_aggs; ++a) {
                    const uint32_t sidx = a * kWarmSmemAggCap + c;
                    WarmFlushPartialToGlobal(st->agg_lo, st->agg_hi, st->agg_non_null,
                                             a * st->ht_cap + gslot, st->aggs[a],
                                             s_agg_lo[sidx], s_agg_hi[sidx], s_agg_nn[sidx]);
                }
            }
        }
        __syncthreads();
    }
    if (tid == 0u) {
        __threadfence();
        if (atomicAdd(&st->wave_ctas_exited, 1u) + 1u == gridDim.x) {
            st->wave_ctas_exited = 0u;
            uint32_t errs = 0u;
            if (tenzza_dev_atomic_load_u32(&st->group_overflow) != 0u) errs |= kProgressErrGroupOverflow;
            if (tenzza_dev_atomic_load_u32(&st->expr_overflow) != 0u) errs |= kProgressErrExprOverflow;
            if (tenzza_dev_atomic_load_u32(&st->device_abort_seen) != 0u) errs |= kProgressErrDeviceAbort;
            PublishMappedProgressTail(
                progress_tail, 0u, tenzza_dev_atomic_load_u32(&st->morsels_completed),
                st->num_morsels, 1u, errs, 0u, 0u, 1ULL,
                static_cast<uint64_t>(atomicAdd(&st->stat_matched_rows, 0ULL)), 0ULL, 0ULL);
        }
    }
}

tenzza::jit::StageModuleCache &GetWaveStageModuleCache() {
    static auto *cache = [] {
        tenzza::jit::StageCompileCallbacks cbs{};
        tenzza::jit::PopulateDefaultDiskCallbacks(cbs);
        cbs.compile_to_binary = [](const tenzza::jit::StageCompileRequest &req,
                                   std::vector<uint8_t> &bytes_out,
                                   const std::atomic<bool> &stopping) -> bool {
            bytes_out.clear();
            if (stopping.load(std::memory_order_acquire) || req.source_code.empty()) return false;
            return tenzza::jit::CompileToBinaryBytes(req.key.device_id, req.key.gpu_arch,
                                                     req.source_code, bytes_out);
        };
        cbs.load_binary = [](const tenzza::jit::StageCacheKey &key,
                             const std::vector<uint8_t> &bytes,
                             const std::atomic<bool> &stopping) -> tenzza::jit::StageModuleHandle {
            if (stopping.load(std::memory_order_acquire) || bytes.empty()) return {};
            auto mod = tenzza::jit::LoadFromBinaryBytes(bytes, key.kernel_name, key.device_id);
            return std::static_pointer_cast<void>(std::move(mod));
        };
        return new tenzza::jit::StageModuleCache(/*capacity=*/256u, /*max_pending=*/0u, std::move(cbs));
    }();
    return *cache;
}

inline size_t WarmDTypeBytes(int32_t dtype) noexcept {
    switch (dtype) {
        case TENZZA_DTYPE_I8:
        case TENZZA_DTYPE_U8:
        case TENZZA_DTYPE_BOOL: return 1u;
        case TENZZA_DTYPE_I16:
        case TENZZA_DTYPE_U16: return 2u;
        case TENZZA_DTYPE_I32:
        case TENZZA_DTYPE_U32:
        case TENZZA_DTYPE_F32: return 4u;
        case TENZZA_DTYPE_I64:
        case TENZZA_DTYPE_U64:
        case TENZZA_DTYPE_F64: return 8u;
        default: return 0u;
    }
}

inline TopNKeyTypeInfo WarmViewKeyType(const TenzzaColumnView &v) noexcept {
    if (v.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_REF ||
        v.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT) {
        return TopNKeyTypeInfo{0u, 0u, 4u};
    }
    const bool is_flt = (v.dtype == TENZZA_DTYPE_F32 || v.dtype == TENZZA_DTYPE_F64);
    const bool is_sgn = (v.dtype == TENZZA_DTYPE_I8 || v.dtype == TENZZA_DTYPE_I16 ||
                         v.dtype == TENZZA_DTYPE_I32 || v.dtype == TENZZA_DTYPE_I64);
    return TopNKeyTypeInfo{static_cast<uint8_t>(is_sgn ? 1u : 0u),
                           static_cast<uint8_t>(is_flt ? 1u : 0u),
                           static_cast<uint8_t>(WarmDTypeBytes(v.dtype))};
}

// Compiles & executes a computed expression (e.g. a * (1 - b)) through StageEmitter::EmitWaveKernel()
// + StageModuleCache/rtc_loader directly over VRAM ReadyMorselQueue + DeviceMorselSlot[].
int32_t RunStageIrExprProjectWave(int32_t device_id,
                                  hipStream_t s_comp,
                                  const TenzzaExprProgramDesc &prog,
                                  const TenzzaColumnView *views,
                                  uint32_t num_views,
                                  uint64_t row_count,
                                  const volatile uint32_t *d_cancel_flag,
                                  tenzza::runtime::StreamScopedDeviceBuf &out_buf_owner,
                                  TenzzaColumnView &computed_view_out) {
    using namespace tenzza::jit;
    using namespace tenzza::runtime;
    computed_view_out = {};
    const size_t elem_b = WarmDTypeBytes(prog.output_dtype);
    if (elem_b == 0u || !RtcAvailable()) return TENZZA_PRIM_ERR_UNSUPPORTED;

    std::vector<TenzzaColumnView> norm_views(views, views + num_views);
    for (auto &nv : norm_views) {
        nv.has_nulls = (nv.has_nulls != 0u || nv.d_valid_bits != nullptr) ? 1u : 0u;
    }
    StageIR raw_ir{}, canon_ir{};
    StageLiteralBindings raw_lits{}, canon_lits{};
    StageSignature sig{};
    std::string err;
    if (!LowerExprProgramToStageIR(prog, norm_views.data(), num_views, prog.output_dtype, raw_ir, raw_lits, err)) {
        return TENZZA_PRIM_ERR_UNSUPPORTED;
    }
    if (!CanonicalizeStageIR(raw_ir, &raw_lits, canon_ir, canon_lits, sig, err)) {
        return TENZZA_PRIM_ERR_UNSUPPORTED;
    }
    if (canon_ir.col_loads.Size() > kMaxMorselCols) return TENZZA_PRIM_ERR_UNSUPPORTED;

    CudaHipDialect dialect;
    StageEmitResult emitted{};
    if (!StageEmitter::EmitWaveKernel(canon_ir, dialect, emitted, /*emit_persistent_wave_loop=*/true) ||
        !emitted.ok) {
        return TENZZA_PRIM_ERR_UNSUPPORTED;
    }

    std::string arch_hint;
#ifdef TENZZA_GPU_BACKEND_ROCM
    hipDeviceProp_t prop{};
    if (hipGetDeviceProperties(&prop, device_id) == hipSuccess) arch_hint = prop.gcnArchName;
    else (void)hipGetLastError();
#endif
    const std::string arch = RtcTargetArchTag(device_id, arch_hint);
    StageCompileRequest creq{};
    creq.key = {arch, "v1_wave_stage", "wave_expr_" + sig.FormatHex(), emitted.entry_name, device_id};
    creq.source_code = emitted.source;
    StageModuleHandle handle;
    const StageCacheStatus st = GetWaveStageModuleCache().LookupOrCompileSync(creq, handle, /*allow_seed=*/false);
    auto mod = std::static_pointer_cast<CompiledJitModule>(handle);
    if (!StageCacheStatusHasModule(st) || !mod) return TENZZA_PRIM_ERR_UNSUPPORTED;

    const uint32_t num_morsels =
        (row_count == 0ULL) ? 0u : static_cast<uint32_t>((row_count + kWarmMorselRows - 1ULL) / kWarmMorselRows);
    const uint32_t q_cap = NextPow2U32(std::max<uint32_t>(16u, num_morsels + 2u));
    const size_t val_bytes = AlignUpBytes(row_count * elem_b, 256ULL);
    const size_t vbit_words = static_cast<size_t>((row_count + 63ULL) / 64ULL);
    const size_t vbit_bytes = AlignUpBytes(std::max<size_t>(1u, vbit_words) * sizeof(uint64_t), 256ULL);
    if (!out_buf_owner.Alloc(val_bytes + vbit_bytes, device_id, s_comp)) return TENZZA_PRIM_ERR_DEVICE_ALLOC;

    void *d_out_data = out_buf_owner.ptr;
    auto *d_out_vbits = reinterpret_cast<uint64_t *>(out_buf_owner.As<uint8_t>() + val_bytes);

    StreamScopedDeviceBuf meta_buf;
    const size_t meta_bytes =
        AlignUpBytes(std::max<uint32_t>(1u, num_morsels) * sizeof(DeviceMorselSlot), 256ULL) +
        AlignUpBytes(sizeof(ReadyMorselQueue), 256ULL) +
        AlignUpBytes(q_cap * sizeof(uint32_t), 256ULL) +
        AlignUpBytes(sizeof(StageKernelCols), 256ULL) +
        AlignUpBytes(std::max<size_t>(1u, canon_lits.words.size()) * sizeof(uint64_t), 256ULL) +
        AlignUpBytes(sizeof(StageProjectOutArg), 256ULL) +
        AlignUpBytes(64ULL, 256ULL);
    if (!meta_buf.Alloc(meta_bytes, device_id, s_comp)) return TENZZA_PRIM_ERR_DEVICE_ALLOC;
    StreamSyncGuard sync_guard(s_comp, device_id);
    sync_guard.MarkDirty();

    uint8_t *mptr = meta_buf.As<uint8_t>();
    auto alloc_m = [&](size_t bytes) -> void * { void *p = mptr; mptr += AlignUpBytes(bytes, 256ULL); return p; };
    auto *d_morsels = static_cast<DeviceMorselSlot *>(alloc_m(std::max<uint32_t>(1u, num_morsels) * sizeof(DeviceMorselSlot)));
    auto *d_ready_q = static_cast<ReadyMorselQueue *>(alloc_m(sizeof(ReadyMorselQueue)));
    auto *d_q_items = static_cast<uint32_t *>(alloc_m(q_cap * sizeof(uint32_t)));
    auto *d_kcols = static_cast<StageKernelCols *>(alloc_m(sizeof(StageKernelCols)));
    auto *d_consts = static_cast<uint64_t *>(alloc_m(std::max<size_t>(1u, canon_lits.words.size()) * sizeof(uint64_t)));
    auto *d_out_arg = static_cast<StageProjectOutArg *>(alloc_m(sizeof(StageProjectOutArg)));
    auto *d_scalars = static_cast<uint64_t *>(alloc_m(64ULL));
    auto *d_rows_proc = d_scalars;
    auto *d_morsels_done = reinterpret_cast<uint32_t *>(d_scalars + 1u);
    auto *d_flags = d_morsels_done + 1u; // 3 uint32_t flags

    std::vector<DeviceMorselSlot> h_morsels(num_morsels);
    std::vector<uint32_t> h_q_items(q_cap, kQueueEmptySentinel);
    for (uint32_t m = 0u; m < num_morsels; ++m) {
        h_q_items[m] = m;
        DeviceMorselSlot &ms = h_morsels[m];
        ms.morsel_kind = TENZZA_MORSEL_WARM_STORE_REF;
        ms.rg_index = m;
        ms.state = MORSEL_STATE_READY;
        ms.row_offset = static_cast<uint64_t>(m) * kWarmMorselRows;
        ms.row_count = static_cast<uint32_t>(std::min<uint64_t>(kWarmMorselRows, row_count - ms.row_offset));
        ms.num_cols = static_cast<uint32_t>(canon_ir.col_loads.Size());
        ms.pool_slot_idx = kQueueEmptySentinel;
        ms.task_kind = MORSEL_TASK_STAGE_COMPUTE;
        for (uint32_t li = 0u; li < ms.num_cols; ++li) {
            const auto &e = canon_ir.col_loads.entries[li];
            const TenzzaColumnView &v = views[e.orig_col_idx];
            const bool is_dict = (v.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_REF ||
                                  v.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT);
            ms.col_ptrs[li] = reinterpret_cast<uint64_t>(is_dict ? static_cast<const void *>(v.d_dict_codes) : v.d_data);
            ms.col_valid_ptrs[li] = reinterpret_cast<uint64_t>(v.d_valid_bits);
            ms.col_storage_kinds[li] = static_cast<uint8_t>(v.storage_kind);
            ms.col_dtypes[li] = static_cast<uint8_t>(v.dtype);
        }
    }
    ReadyMorselQueue h_rq{d_q_items, 0u, num_morsels, q_cap - 1u, 0u};
    StageKernelCols h_kcols{};
    StageProjectOutArg h_oarg{d_out_data, d_out_vbits, nullptr};

    const bool up_ok =
        (hipMemsetAsync(d_out_vbits, 0, vbit_bytes, s_comp) == hipSuccess) &&
        (hipMemsetAsync(d_scalars, 0, 64u, s_comp) == hipSuccess) &&
        (num_morsels == 0u || hipMemcpyAsync(d_morsels, h_morsels.data(), num_morsels * sizeof(DeviceMorselSlot), hipMemcpyHostToDevice, s_comp) == hipSuccess) &&
        (hipMemcpyAsync(d_q_items, h_q_items.data(), q_cap * sizeof(uint32_t), hipMemcpyHostToDevice, s_comp) == hipSuccess) &&
        (hipMemcpyAsync(d_ready_q, &h_rq, sizeof(h_rq), hipMemcpyHostToDevice, s_comp) == hipSuccess) &&
        (hipMemcpyAsync(d_kcols, &h_kcols, sizeof(h_kcols), hipMemcpyHostToDevice, s_comp) == hipSuccess) &&
        (canon_lits.words.empty() || hipMemcpyAsync(d_consts, canon_lits.words.data(), canon_lits.words.size() * sizeof(uint64_t), hipMemcpyHostToDevice, s_comp) == hipSuccess) &&
        (hipMemcpyAsync(d_out_arg, &h_oarg, sizeof(h_oarg), hipMemcpyHostToDevice, s_comp) == hipSuccess);
    if (!up_ok) { (void)hipGetLastError(); return TENZZA_PRIM_ERR_KERNEL_LAUNCH; }

    const uint64_t *d_in_filter_null = nullptr;
    double *d_dual_sum_null = nullptr;
    const uint8_t *d_spreds_null = nullptr;
    const uint32_t *d_abort_ptr = const_cast<const uint32_t *>(d_cancel_flag);
    uint64_t num_rows_arg = row_count;
    void *args[] = {
        &d_morsels, &d_ready_q, &d_morsels_done, &d_rows_proc,
        &d_kcols, &d_consts, &d_in_filter_null, &num_rows_arg,
        &d_out_arg, &d_dual_sum_null, &d_flags, &d_abort_ptr, &d_spreds_null
    };
    const uint32_t grid = std::min<uint32_t>(std::max<uint32_t>(1u, num_morsels),
                                             ResolveWarmWaveGridBlocks(device_id, kWarmStageGridBlocks, 2u));
    if (!mod->Launch(grid, 256u, s_comp, args, 0u)) return TENZZA_PRIM_ERR_KERNEL_LAUNCH;

    uint32_t h_flags[3] = {0u, 0u, 0u};
    if (hipMemcpyAsync(h_flags, d_flags, sizeof(h_flags), hipMemcpyDeviceToHost, s_comp) != hipSuccess) {
        (void)hipGetLastError(); return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
    }
    SyncStreamOnDevice(device_id, s_comp);
    sync_guard.MarkSynced();
    if (h_flags[0] != 0u) return TENZZA_PRIM_ERR_OVERFLOW;
    if (h_flags[1] != 0u) return TENZZA_PRIM_ERR_UNSUPPORTED;

    computed_view_out.d_data = d_out_data;
    computed_view_out.d_valid_bits = d_out_vbits;
    computed_view_out.row_count = row_count;
    computed_view_out.dtype = prog.output_dtype;
    computed_view_out.storage_kind = TENZZA_STORAGE_FLAT;
    computed_view_out.has_nulls = (h_flags[2] != 0u) ? 1u : 0u;
    return TENZZA_PRIM_OK;
}

int32_t ParseStageIrBlob(const void *blob, uint64_t bytes, uint32_t stage_op_kind,
                         bool aux_is_having,
                         const TenzzaExprProgramDesc *&comp_out,
                         const TenzzaExprProgramDesc *&having_out) noexcept {
    comp_out = nullptr;
    having_out = nullptr;
    if (blob == nullptr || bytes == 0ULL) return TENZZA_PRIM_OK;
    if (bytes == sizeof(TenzzaExprProgramDesc)) {
        const auto *prog = static_cast<const TenzzaExprProgramDesc *>(blob);
        if ((stage_op_kind & TENZZA_SCHED_STAGE_OP_POST_AGG_HAVING) != 0u &&
            !aux_is_having && prog->output_dtype == TENZZA_DTYPE_BOOL) {
            having_out = prog;
        } else {
            comp_out = prog;
        }
        return TENZZA_PRIM_OK;
    }
    if (bytes >= sizeof(WaveStageBlobHeader)) {
        WaveStageBlobHeader hdr{};
        std::memcpy(&hdr, blob, sizeof(hdr));
        if (hdr.magic == kWaveStageBlobMagic && hdr.version == 1u) {
            uint64_t off = sizeof(WaveStageBlobHeader);
            const auto *base = static_cast<const uint8_t *>(blob);
            if (hdr.has_computed_expr != 0u) {
                if (off + sizeof(TenzzaExprProgramDesc) > bytes) return TENZZA_PRIM_ERR_INVALID_ARG;
                comp_out = reinterpret_cast<const TenzzaExprProgramDesc *>(base + off);
                off += sizeof(TenzzaExprProgramDesc);
            }
            if (hdr.has_having_expr != 0u) {
                if (off + sizeof(TenzzaExprProgramDesc) > bytes) return TENZZA_PRIM_ERR_INVALID_ARG;
                having_out = reinterpret_cast<const TenzzaExprProgramDesc *>(base + off);
                off += sizeof(TenzzaExprProgramDesc);
            }
            return (off == bytes) ? TENZZA_PRIM_OK : TENZZA_PRIM_ERR_INVALID_ARG;
        }
    }
    return TENZZA_PRIM_ERR_INVALID_ARG;
}

int32_t RunWarmStoreStageWaveSession(int32_t device_id,
                                     uint32_t transport_kind,
                                     hipStream_t s_comp,
                                     const TenzzaTableDesc &table,
                                     const TenzzaGpuSchedScanAggDesc &desc,
                                     uint32_t fd_stripped_mask,
                                     uint64_t eff_limit_k,
                                     uint64_t eff_offset_m,
                                     bool apply_topn_sort,
                                     const TenzzaExprProgramDesc *computed_expr,
                                     const TenzzaExprProgramDesc *having_expr,
                                     TenzzaGpuSchedulerStageResult *out) {
    using namespace tenzza::runtime;
    out->executed_morsel_kind = TENZZA_MORSEL_WARM_STORE_REF;
    out->stats.transport_kind = transport_kind;
    auto fail = [&](int32_t code) -> int32_t { out->status = code; return code; };

    const uint32_t C = table.num_cols;
    const uint64_t row_count = table.row_count;
    const bool do_topn = apply_topn_sort || (eff_limit_k > 0ULL);
    if (C == 0u || C > kMaxMorselCols || table.cols == nullptr ||
        desc.max_groups == 0u || desc.max_groups > (1u << 26) ||
        desc.num_preds > kMaxPreds || desc.num_group_keys > kMaxGroupKeys ||
        desc.num_aggs == 0u || desc.num_aggs > kMaxAggs ||
        (desc.num_preds > 0u && desc.preds == nullptr) ||
        (desc.num_group_keys > 0u && (desc.group_key_payload_slots == nullptr || desc.out_group_keys == nullptr)) ||
        desc.aggs == nullptr || desc.out_agg_lo == nullptr ||
        (do_topn && desc.order_agg_slot >= desc.num_aggs)) {
        return fail(TENZZA_PRIM_ERR_INVALID_ARG);
    }

    // Pin resolved GpuColumnStore entries for the full stream lifetime (destroyed after comp_sync).
    std::vector<std::shared_ptr<tenzza::storage::internal::GpuColEntry>> pinned_store_entries;
    std::vector<TenzzaColumnView> resolved_cols(C);
    for (uint32_t c = 0u; c < C; ++c) {
        TenzzaColumnView v = table.cols[c];
        if (v.row_count != row_count) return fail(TENZZA_PRIM_ERR_INVALID_ARG);
        if (v.storage_kind == TENZZA_STORAGE_FIXED_COMP_REF) {
            const uint8_t eb = WarmDTypeBytes(v.dtype);
            if (device_id != 0 || v.d_indexed_row_ids != nullptr || eb == 0u) {
                return fail(TENZZA_PRIM_ERR_UNSUPPORTED);
            }
            if (row_count > 0ULL) {
                const uint64_t ref_rows = (v.store_table_rows != 0ULL) ? v.store_table_rows : row_count;
                auto entry = tenzza::storage::internal::Store().Find(
                    TenzzaColKey{v.store_table_hash, ref_rows, v.store_col_idx, 0u});
                if (!entry || entry->layout != TENZZA_COL_FIXED_COMP || !entry->fixed_comp ||
                    entry->fixed_comp->num_segs != 1u || entry->fixed_comp->h_segs.size() != 1u ||
                    entry->fixed_comp->total_rows < row_count || entry->fixed_comp->d_payload == nullptr) {
                    return fail(TENZZA_PRIM_ERR_UNSUPPORTED);
                }
                const auto &fc = *entry->fixed_comp;
                const auto &seg = fc.h_segs[0];
                if (seg.encoding != TENZZA_FIXED_SEG_UNCOMPRESSED || seg.row_start != 0ULL ||
                    static_cast<uint64_t>(seg.row_count) < row_count || fc.src_width != eb) {
                    return fail(TENZZA_PRIM_ERR_UNSUPPORTED);
                }
                if (v.dtype != TENZZA_DTYPE_F32 && v.dtype != TENZZA_DTYPE_F64) {
                    const bool want_signed =
                        (v.dtype == TENZZA_DTYPE_I8 || v.dtype == TENZZA_DTYPE_I16 ||
                         v.dtype == TENZZA_DTYPE_I32 || v.dtype == TENZZA_DTYPE_I64);
                    if (fc.is_signed != want_signed) return fail(TENZZA_PRIM_ERR_UNSUPPORTED);
                }
                if (seg.valid_kind == TENZZA_VALID_ALL_VALID) {
                    v.d_valid_bits = nullptr;
                    v.has_nulls = 0u;
                } else if (seg.valid_kind == TENZZA_VALID_BITMASK && fc.d_valid_bits != nullptr) {
                    v.d_valid_bits = reinterpret_cast<uint64_t *>(
                        reinterpret_cast<uint8_t *>(fc.d_valid_bits) + seg.valid_off);
                    v.has_nulls = 1u;
                } else {
                    return fail(TENZZA_PRIM_ERR_UNSUPPORTED);
                }
                v.storage_kind = TENZZA_STORAGE_FLAT;
                v.d_data = fc.d_payload + seg.payload_off;
                pinned_store_entries.push_back(std::move(entry));
            } else {
                v.storage_kind = TENZZA_STORAGE_FLAT;
                v.d_data = nullptr;
                v.d_valid_bits = nullptr;
                v.has_nulls = 0u;
            }
        }
        const bool is_dict = (v.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_REF ||
                              v.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT);
        if (v.storage_kind != TENZZA_STORAGE_FLAT && !is_dict) return fail(TENZZA_PRIM_ERR_UNSUPPORTED);
        if (!is_dict && WarmDTypeBytes(v.dtype) == 0u) return fail(TENZZA_PRIM_ERR_UNSUPPORTED);
        if (row_count > 0ULL && (is_dict ? (v.d_dict_codes == nullptr) : (v.d_data == nullptr))) {
            return fail(TENZZA_PRIM_ERR_INVALID_ARG);
        }
        resolved_cols[c] = v;
    }
    for (uint32_t k = 0u; k < desc.num_group_keys; ++k) {
        if (desc.group_key_payload_slots[k] >= C || desc.out_group_keys[k] == nullptr) {
            return fail(TENZZA_PRIM_ERR_INVALID_ARG);
        }
    }
    uint32_t dst_mask = 0u, order_agg_idx = 0u;
    bool uses_computed = false;
    for (uint32_t a = 0u; a < desc.num_aggs; ++a) {
        const uint32_t ds = desc.aggs[a].dst_slot;
        if (desc.aggs[a].agg_op > TENZZA_GPUSCHED_AGG_MAX_F64 ||
            ds >= desc.num_aggs || ((dst_mask >> ds) & 1u) != 0u || desc.out_agg_lo[ds] == nullptr) {
            return fail(TENZZA_PRIM_ERR_INVALID_ARG);
        }
        dst_mask |= (1u << ds);
        if (ds == desc.order_agg_slot) order_agg_idx = a;
        if (desc.aggs[a].agg_op != TENZZA_GPUSCHED_AGG_COUNT_STAR) {
            const uint32_t ps = desc.aggs[a].payload_col_slot;
            if (ps == TENZZA_NO_COL && computed_expr != nullptr) uses_computed = true;
            else if (ps >= C) return fail(TENZZA_PRIM_ERR_INVALID_ARG);
        }
    }
    if (uses_computed && C >= kMaxMorselCols) return fail(TENZZA_PRIM_ERR_UNSUPPORTED);

    const uint64_t eff_cancel =
        (desc.cancel_token_handle != 0ULL) ? desc.cancel_token_handle : GetActiveThreadCancelTokenHandle();
    if (eff_cancel != 0ULL && IsCancelTokenTriggered(eff_cancel)) return fail(TENZZA_PRIM_ERR_CANCELLED);

    if (row_count == 0ULL) {
        if (desc.num_group_keys == 0u) {
            uint64_t out_n = 0ULL;
            const int32_t erc = FinalizeEmptyUngroupedOnGpu(
                device_id, s_comp, desc.num_aggs, desc.aggs, desc.dst_is_device != 0u,
                eff_limit_k, eff_offset_m, having_expr, desc.out_agg_lo, desc.out_agg_hi,
                desc.out_agg_valid, out_n);
            if (erc != TENZZA_PRIM_OK) return fail(erc);
            out->out_num_groups = out_n;
            out->rows_emitted = out_n;
        }
        out->stats.waves_executed = 1ULL;
        return fail(TENZZA_PRIM_OK);
    }

    ScopedFenceDeviceGuard dev_guard(device_id);
    if (!dev_guard.ok) return fail(TENZZA_PRIM_ERR_INVALID_ARG);
    const volatile uint32_t *d_cancel_flag = nullptr;
    if (eff_cancel != 0ULL) (void)tenzza_cancel_token_device_flag(eff_cancel, &d_cancel_flag);

    // Optional StageIR persistent-wave computed expression projection (StageEmitter::EmitWaveKernel!).
    StreamScopedDeviceBuf comp_expr_buf;
    TenzzaColumnView computed_view{};
    uint32_t total_cols = C;
    uint32_t computed_col_slot = TENZZA_NO_COL;
    if (uses_computed && computed_expr != nullptr) {
        const int32_t prc = RunStageIrExprProjectWave(device_id, s_comp, *computed_expr, resolved_cols.data(),
                                                      C, row_count, d_cancel_flag, comp_expr_buf,
                                                      computed_view);
        if (prc != TENZZA_PRIM_OK) return fail(prc);
        computed_col_slot = C;
        total_cols = C + 1u;
    }

    std::vector<TenzzaColumnView> all_views(total_cols);
    for (uint32_t c = 0u; c < C; ++c) all_views[c] = resolved_cols[c];
    if (computed_col_slot != TENZZA_NO_COL) all_views[computed_col_slot] = computed_view;

    // Validate predicates & optional E3 bytecode filters.
    std::vector<WarmPredSpec> h_preds(desc.num_preds);
    std::vector<int64_t> h_in_set_pool;
    std::vector<TenzzaExprProgramDesc> h_e3_progs;
    std::vector<tenzza::expr::ExprProgramMeta> h_e3_metas;
    for (uint32_t p = 0u; p < desc.num_preds; ++p) {
        const auto &ps = desc.preds[p];
        h_preds[p] = {ps.col_slot, ps.op, ps.lo_i64, ps.hi_i64, ps.lo_f64, ps.hi_f64,
                      static_cast<uint32_t>(h_in_set_pool.size()), ps.in_set_count, ps.flags, kNoE3Idx};
        if (ps.e3_prog_or_null != nullptr) {
            const auto &prog = *ps.e3_prog_or_null;
            if (prog.output_dtype != TENZZA_DTYPE_BOOL || prog.num_inputs > C) return fail(TENZZA_PRIM_ERR_UNSUPPORTED);
            tenzza::expr::ExprProgramMeta meta{};
            const uint32_t eff_in = (prog.num_inputs > 0u) ? prog.num_inputs : C;
            if (!tenzza::expr::inlined::CanInlineEvalFixedProgram(&prog, all_views.data(), eff_in, 0ULL, meta)) {
                return fail(TENZZA_PRIM_ERR_UNSUPPORTED);
            }
            h_preds[p].e3_idx = static_cast<uint32_t>(h_e3_progs.size());
            h_e3_progs.push_back(prog); h_e3_metas.push_back(meta);
            continue;
        }
        if (ps.op > TENZZA_GPUSCHED_PRED_IN_SET || ps.col_slot >= C ||
            (ps.op == TENZZA_GPUSCHED_PRED_IN_SET && ps.in_set_count > 0u && !ps.in_set_vals)) {
            return fail(TENZZA_PRIM_ERR_INVALID_ARG);
        }
        if (ps.op == TENZZA_GPUSCHED_PRED_IN_SET && ps.in_set_count > 0u) {
            h_in_set_pool.insert(h_in_set_pool.end(), ps.in_set_vals, ps.in_set_vals + ps.in_set_count);
        }
    }

    std::vector<WaveAggSpec> h_aggs(desc.num_aggs);
    for (uint32_t a = 0u; a < desc.num_aggs; ++a) {
        h_aggs[a] = {desc.aggs[a].agg_op, desc.aggs[a].payload_col_slot, desc.aggs[a].dst_slot, desc.aggs[a].flags};
        if (desc.aggs[a].agg_op != TENZZA_GPUSCHED_AGG_COUNT_STAR) {
            const uint32_t cs = (desc.aggs[a].payload_col_slot == TENZZA_NO_COL) ? computed_col_slot : desc.aggs[a].payload_col_slot;
            if (all_views[cs].dtype == TENZZA_DTYPE_U64) h_aggs[a].flags |= kWaveAggFlagInputU64;
        }
    }

    // Build DeviceMorselSlot[] (TENZZA_MORSEL_WARM_STORE_REF) & VRAM ReadyMorselQueue (0 I/O!).
    const uint32_t num_morsels = static_cast<uint32_t>((row_count + kWarmMorselRows - 1ULL) / kWarmMorselRows);
    const uint32_t q_cap = NextPow2U32(std::max<uint32_t>(16u, num_morsels + 2u));
    const uint32_t ht_cap = (desc.num_group_keys == 0u)
                                ? 1u
                                : NextPow2U32(static_cast<uint32_t>(std::max<uint64_t>(16ULL, static_cast<uint64_t>(desc.max_groups) * 2ULL)));

    HostMappedProgressBuf progress_buf;
    if (!progress_buf.Init(device_id)) return fail(TENZZA_PRIM_ERR_DEVICE_ALLOC);

    const size_t arena_bytes =
        AlignUpBytes(sizeof(WarmAggKernelState), 256ULL) +
        AlignUpBytes(num_morsels * sizeof(DeviceMorselSlot), 256ULL) +
        AlignUpBytes(q_cap * sizeof(uint32_t), 256ULL) +
        AlignUpBytes(std::max<size_t>(1u, h_preds.size()) * sizeof(WarmPredSpec), 256ULL) +
        AlignUpBytes(std::max<size_t>(1u, h_in_set_pool.size()) * sizeof(int64_t), 256ULL) +
        AlignUpBytes(desc.num_aggs * sizeof(WaveAggSpec), 256ULL) +
        AlignUpBytes(std::max<size_t>(1u, h_e3_progs.size()) * sizeof(TenzzaExprProgramDesc), 256ULL) +
        AlignUpBytes(std::max<size_t>(1u, h_e3_metas.size()) * sizeof(tenzza::expr::ExprProgramMeta), 256ULL) +
        AlignUpBytes(static_cast<size_t>(ht_cap) * sizeof(GroupHashSlot), 256ULL) +
        AlignUpBytes(static_cast<size_t>(desc.num_aggs) * ht_cap * sizeof(uint64_t), 256ULL) +
        AlignUpBytes(static_cast<size_t>(desc.num_aggs) * ht_cap * sizeof(int64_t), 256ULL) +
        AlignUpBytes(static_cast<size_t>(desc.num_aggs) * ht_cap * sizeof(uint32_t), 256ULL) +
        2048ULL;

    StreamScopedDeviceBuf arena_buf;
    if (!arena_buf.Alloc(arena_bytes, device_id, s_comp)) return fail(TENZZA_PRIM_ERR_DEVICE_ALLOC);
    StreamSyncGuard comp_sync(s_comp, device_id);
    comp_sync.MarkDirty();

    tenzza::runtime::prim_core::BumpAlloc bump(arena_buf.As<uint8_t>(), arena_bytes);
    WarmAggKernelState *d_state = bump.Alloc<WarmAggKernelState>(1u);
    WarmAggKernelState h_state{};
    h_state.num_morsels = num_morsels;
    h_state.num_cols = total_cols;
    h_state.num_preds = desc.num_preds;
    h_state.num_group_keys = desc.num_group_keys;
    h_state.num_aggs = desc.num_aggs;
    h_state.max_groups = desc.max_groups;
    h_state.ht_cap = ht_cap;
    h_state.ht_mask = ht_cap - 1u;
    h_state.fd_stripped_mask = fd_stripped_mask;
    h_state.computed_col_slot = computed_col_slot;
    h_state.num_e3_progs = static_cast<uint32_t>(h_e3_progs.size());
    for (uint32_t k = 0u; k < desc.num_group_keys; ++k) h_state.group_key_col_slots[k] = desc.group_key_payload_slots[k];
    h_state.morsels = bump.Alloc<DeviceMorselSlot>(num_morsels);
    h_state.ready_morsel_q = {bump.Alloc<uint32_t>(q_cap), 0u, num_morsels, q_cap - 1u, 0u};
    h_state.preds = bump.Alloc<WarmPredSpec>(std::max<size_t>(1u, h_preds.size()));
    h_state.in_set_pool = bump.Alloc<int64_t>(std::max<size_t>(1u, h_in_set_pool.size()));
    h_state.aggs = bump.Alloc<WaveAggSpec>(desc.num_aggs);
    h_state.e3_progs = bump.Alloc<TenzzaExprProgramDesc>(std::max<size_t>(1u, h_e3_progs.size()));
    h_state.e3_metas = bump.Alloc<tenzza::expr::ExprProgramMeta>(std::max<size_t>(1u, h_e3_metas.size()));
    h_state.ht_slots = bump.Alloc<GroupHashSlot>(ht_cap);
    h_state.agg_lo = bump.Alloc<uint64_t>(static_cast<size_t>(desc.num_aggs) * ht_cap);
    h_state.agg_hi = bump.Alloc<int64_t>(static_cast<size_t>(desc.num_aggs) * ht_cap);
    h_state.agg_non_null = bump.Alloc<uint32_t>(static_cast<size_t>(desc.num_aggs) * ht_cap);

    std::vector<DeviceMorselSlot> h_morsels(num_morsels);
    std::vector<uint32_t> h_q_items(q_cap, kQueueEmptySentinel);
    for (uint32_t m = 0u; m < num_morsels; ++m) {
        h_q_items[m] = m;
        DeviceMorselSlot &ms = h_morsels[m];
        ms.morsel_kind = TENZZA_MORSEL_WARM_STORE_REF;
        ms.rg_index = m;
        ms.state = MORSEL_STATE_READY;
        ms.row_offset = static_cast<uint64_t>(m) * kWarmMorselRows;
        ms.row_count = static_cast<uint32_t>(std::min<uint64_t>(kWarmMorselRows, row_count - ms.row_offset));
        ms.num_cols = total_cols;
        ms.pool_slot_idx = kQueueEmptySentinel;
        ms.task_kind = MORSEL_TASK_STAGE_COMPUTE;
        for (uint32_t c = 0u; c < total_cols; ++c) {
            const TenzzaColumnView &v = all_views[c];
            const bool is_dict = (v.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_REF ||
                                  v.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT);
            ms.col_ptrs[c] = reinterpret_cast<uint64_t>(is_dict ? static_cast<const void *>(v.d_dict_codes) : v.d_data);
            ms.col_valid_ptrs[c] = reinterpret_cast<uint64_t>(v.d_valid_bits);
            ms.col_offs_ptrs[c] = reinterpret_cast<uint64_t>(v.d_offs);
            ms.col_lens_ptrs[c] = reinterpret_cast<uint64_t>(v.d_lens);
            ms.col_storage_kinds[c] = static_cast<uint8_t>(v.storage_kind);
            ms.col_dtypes[c] = static_cast<uint8_t>(v.dtype);
        }
    }

    std::vector<uint64_t> init_agg_lo(static_cast<size_t>(desc.num_aggs) * ht_cap, 0ULL);
    for (uint32_t a = 0u; a < desc.num_aggs; ++a) {
        const bool is_u64 = (h_aggs[a].flags & kWaveAggFlagInputU64) != 0u;
        uint64_t fill = 0ULL;
        if (desc.aggs[a].agg_op == TENZZA_GPUSCHED_AGG_MIN_I64)
            fill = is_u64 ? std::numeric_limits<uint64_t>::max() : static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
        else if (desc.aggs[a].agg_op == TENZZA_GPUSCHED_AGG_MAX_I64)
            fill = is_u64 ? 0ULL : static_cast<uint64_t>(std::numeric_limits<int64_t>::min());
        else if (desc.aggs[a].agg_op == TENZZA_GPUSCHED_AGG_MIN_F64 || desc.aggs[a].agg_op == TENZZA_GPUSCHED_AGG_MAX_F64)
            fill = kUnusedF64Sentinel;
        if (fill != 0ULL) std::fill_n(init_agg_lo.data() + static_cast<size_t>(a) * ht_cap, ht_cap, fill);
    }

    auto h2d = [&](void *dst, const void *src, size_t n) -> bool {
        if (n == 0u) return true;
        if (hipMemcpyAsync(dst, src, n, hipMemcpyHostToDevice, s_comp) != hipSuccess) { (void)hipGetLastError(); return false; }
        return true;
    };
    const bool up_ok =
        h2d(h_state.morsels, h_morsels.data(), h_morsels.size() * sizeof(DeviceMorselSlot)) &&
        h2d(h_state.ready_morsel_q.items, h_q_items.data(), q_cap * sizeof(uint32_t)) &&
        h2d(h_state.preds, h_preds.data(), h_preds.size() * sizeof(WarmPredSpec)) &&
        h2d(h_state.in_set_pool, h_in_set_pool.data(), h_in_set_pool.size() * sizeof(int64_t)) &&
        h2d(h_state.aggs, h_aggs.data(), h_aggs.size() * sizeof(WaveAggSpec)) &&
        h2d(h_state.e3_progs, h_e3_progs.data(), h_e3_progs.size() * sizeof(TenzzaExprProgramDesc)) &&
        h2d(h_state.e3_metas, h_e3_metas.data(), h_e3_metas.size() * sizeof(tenzza::expr::ExprProgramMeta)) &&
        h2d(h_state.agg_lo, init_agg_lo.data(), init_agg_lo.size() * sizeof(uint64_t)) &&
        (hipMemsetAsync(h_state.ht_slots, 0, static_cast<size_t>(ht_cap) * sizeof(GroupHashSlot), s_comp) == hipSuccess) &&
        (hipMemsetAsync(h_state.agg_hi, 0, static_cast<size_t>(desc.num_aggs) * ht_cap * sizeof(int64_t), s_comp) == hipSuccess) &&
        (hipMemsetAsync(h_state.agg_non_null, 0, static_cast<size_t>(desc.num_aggs) * ht_cap * sizeof(uint32_t), s_comp) == hipSuccess) &&
        h2d(d_state, &h_state, sizeof(WarmAggKernelState));
    if (!up_ok) return fail(TENZZA_PRIM_ERR_KERNEL_LAUNCH);

    static std::once_flag warm_carveout_once;
    std::call_once(warm_carveout_once, []() { tenzzaPreferMaxSharedCarveout(WarmMorselAggWaveKernel); });
    const uint32_t grid = std::min<uint32_t>(std::max<uint32_t>(1u, num_morsels),
                                             ResolveWarmWaveGridBlocks(device_id, 384u, 3u));
    WarmMorselAggWaveKernel<<<dim3(grid), dim3(kWarmStageBlockThreads), 0u, s_comp>>>(
        d_state, progress_buf.DevicePtr(), d_cancel_flag);
    if (hipGetLastError() != hipSuccess) return fail(TENZZA_PRIM_ERR_KERNEL_LAUNCH);
    SyncStreamOnDevice(device_id, s_comp);

    (void)__atomic_load_n(&progress_buf.HostPtr()->wave_seq, __ATOMIC_ACQUIRE);
    const MappedProgressTail progress = *progress_buf.HostPtr();
    out->stats.waves_executed = progress.waves_executed;
    out->stats.subpages_read = 0ULL;
    out->stats.subpages_skipped = 0ULL;
    out->stats.coalesced_ios = 0ULL;
    out->stats.spill_bytes = 0ULL;
    out->stats.unspill_bytes = 0ULL;
    out->stats.vram_pool_bytes = arena_bytes;
    out->stats.io_error_count = 0u;
    out->rows_processed = progress.rows_processed;

    if ((progress.error_flags & (kProgressErrGroupOverflow | kProgressErrExprOverflow)) != 0u) {
        comp_sync.MarkSynced(); return fail(TENZZA_PRIM_ERR_OVERFLOW);
    }
    if ((progress.error_flags & kProgressErrDeviceAbort) != 0u) {
        comp_sync.MarkSynced(); return fail(TENZZA_PRIM_ERR_CANCELLED);
    }

    // GPU-side HT compaction, optional GPU HAVING, & optional GPU TopN (LIMIT/OFFSET).
    GpuHtFinalizeParams fp{};
    fp.device_id = device_id; fp.stream = s_comp;
    fp.d_ht_slots = h_state.ht_slots; fp.d_agg_lo = h_state.agg_lo;
    fp.d_agg_hi = h_state.agg_hi; fp.d_agg_nn = h_state.agg_non_null;
    fp.ht_cap = ht_cap; fp.num_group_keys = desc.num_group_keys;
    fp.num_aggs = desc.num_aggs; fp.max_groups = desc.max_groups;
    fp.h_aggs = h_aggs.data(); fp.dst_is_device = (desc.dst_is_device != 0u);
    fp.limit_k = eff_limit_k; fp.offset_m = eff_offset_m; fp.apply_topn_sort = do_topn;
    fp.order_agg_idx = order_agg_idx; fp.order_desc = (desc.order_desc != 0u);
    fp.having_expr = having_expr;
    fp.out_group_keys = desc.out_group_keys; fp.out_group_key_valid = desc.out_group_key_valid;
    fp.out_agg_lo = desc.out_agg_lo; fp.out_agg_hi = desc.out_agg_hi; fp.out_agg_valid = desc.out_agg_valid;

    const uint32_t ord_op = desc.aggs[order_agg_idx].agg_op;
    if (ord_op != TENZZA_GPUSCHED_AGG_COUNT_STAR && ord_op != TENZZA_GPUSCHED_AGG_COUNT_COL) {
        const uint32_t cs = (desc.aggs[order_agg_idx].payload_col_slot == TENZZA_NO_COL)
                                ? computed_col_slot : desc.aggs[order_agg_idx].payload_col_slot;
        const auto kt = WarmViewKeyType(all_views[cs]);
        fp.ord_col_signed = (kt.is_signed != 0u);
        fp.ord_col_u64 = (h_aggs[order_agg_idx].flags & kWaveAggFlagInputU64) != 0u;
    }
    for (uint32_t k = 0u; k < desc.num_group_keys; ++k) {
        fp.key_types[k] = WarmViewKeyType(all_views[desc.group_key_payload_slots[k]]);
    }

    uint64_t out_n = 0ULL;
    const int32_t fin_rc = FinalizeGroupHtOnGpu(fp, out_n);
    comp_sync.MarkSynced();
    arena_buf.Reset();
    comp_expr_buf.Reset();
    if (fin_rc != TENZZA_PRIM_OK) return fail(fin_rc);
    out->out_num_groups = out_n;
    out->rows_emitted = out_n;
    return fail(TENZZA_PRIM_OK);
}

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
    std::memset(result_out, 0, sizeof(*result_out));

    auto inst = LookupScheduler(handle);
    if (!inst) {
        result_out->status = TENZZA_PRIM_ERR_INVALID_ARG;
        return TENZZA_PRIM_ERR_INVALID_ARG;
    }

    std::lock_guard<std::mutex> exec_lk(inst->exec_mu);
    const int32_t rc = RunSipProbeWaveSession(inst->device_id, inst->cfg, inst->proxy, inst->s_comp,
                                              inst->wave_ev, desc, result_out);
    if (result_out->stats.waves_executed > 0ULL || result_out->stats.io_error_count > 0u) {
        std::lock_guard<std::mutex> slk(inst->stats_mu);
        inst->last_stats = result_out->stats;
    }
    return rc;
}

TENZZA_INTERNAL_EXPORT int32_t tenzza_gpu_scheduler_exec_spill_agg(
    uint64_t handle,
    const TenzzaGpuSchedSpillAggDesc *desc,
    TenzzaGpuSchedSpillAggResult *result_out) {
    using namespace tenzza::pipeline::gpu_sched;
    if (desc == nullptr || result_out == nullptr) return TENZZA_PRIM_ERR_INVALID_ARG;
    std::memset(result_out, 0, sizeof(*result_out));

    auto inst = LookupScheduler(handle);
    if (!inst) {
        result_out->status = TENZZA_PRIM_ERR_INVALID_ARG;
        return TENZZA_PRIM_ERR_INVALID_ARG;
    }

    std::lock_guard<std::mutex> exec_lk(inst->exec_mu);
    const int32_t rc = RunSpillAggWaveSession(inst->device_id, inst->cfg, inst->proxy, inst->s_comp,
                                              inst->wave_ev, desc, result_out);
    if (result_out->stats.waves_executed > 0ULL || result_out->stats.io_error_count > 0u) {
        std::lock_guard<std::mutex> slk(inst->stats_mu);
        inst->last_stats = result_out->stats;
    }
    return rc;
}

TENZZA_INTERNAL_EXPORT int32_t tenzza_gpu_scheduler_exec_scan_agg(
    uint64_t handle,
    const TenzzaGpuSchedScanAggDesc *desc,
    TenzzaGpuSchedScanAggResult *result_out) {
    using namespace tenzza::pipeline::gpu_sched;
    if (desc == nullptr || result_out == nullptr) return TENZZA_PRIM_ERR_INVALID_ARG;
    std::memset(result_out, 0, sizeof(*result_out));

    auto inst = LookupScheduler(handle);
    if (!inst) {
        result_out->status = TENZZA_PRIM_ERR_INVALID_ARG;
        return TENZZA_PRIM_ERR_INVALID_ARG;
    }

    std::lock_guard<std::mutex> exec_lk(inst->exec_mu);
    const int32_t rc = RunScanAggWaveSession(inst->device_id, inst->cfg, inst->proxy, inst->s_comp,
                                             inst->wave_ev, desc, result_out);
    if (result_out->stats.waves_executed > 0ULL || result_out->stats.io_error_count > 0u) {
        std::lock_guard<std::mutex> slk(inst->stats_mu);
        inst->last_stats = result_out->stats;
    }
    return rc;
}

// ============================================================================
// GPU-Based Scheduler Stage Execution Entrypoint (8th scheduler symbol)
// ============================================================================

TENZZA_INTERNAL_EXPORT int32_t tenzza_gpu_scheduler_exec_stage(
    uint64_t handle,
    const TenzzaGpuSchedulerStageReq *req,
    TenzzaGpuSchedulerStageResult *out) {
    using namespace tenzza::pipeline::gpu_sched;
    if (out != nullptr) {
        std::memset(out, 0, sizeof(*out));
        out->struct_size = static_cast<uint32_t>(sizeof(*out));
    }
    if (req == nullptr || out == nullptr) {
        if (out != nullptr) out->status = TENZZA_PRIM_ERR_INVALID_ARG;
        return TENZZA_PRIM_ERR_INVALID_ARG;
    }
    auto fail = [&](int32_t code) -> int32_t { out->status = code; return code; };

    // Strict fail-closed validation of struct_size, handle, morsel_kind, stage_op_kind, & pointers.
    constexpr uint32_t kAllStageOpBits =
        TENZZA_SCHED_STAGE_OP_SCAN_FILTER_AGG | TENZZA_SCHED_STAGE_OP_SIP_PROBE_AGG |
        TENZZA_SCHED_STAGE_OP_SPILL_RADIX_AGG | TENZZA_SCHED_STAGE_OP_WARM_STORE_STAGE |
        TENZZA_SCHED_STAGE_OP_TOP_N | TENZZA_SCHED_STAGE_OP_POST_AGG_HAVING;
    if (req->struct_size != sizeof(TenzzaGpuSchedulerStageReq) ||
        req->morsel_kind > TENZZA_MORSEL_SPILL_SLAB ||
        req->stage_op_kind == TENZZA_SCHED_STAGE_OP_NONE ||
        (req->stage_op_kind & ~kAllStageOpBits) != 0u ||
        req->stage_plan_desc == nullptr || req->stage_plan_bytes == 0ULL ||
        (req->stage_ir_blob_bytes > 0ULL && req->stage_ir_blob == nullptr) ||
        (req->num_fd_stripped_groups > 0u && req->fd_stripped_group_indices == nullptr)) {
        return fail(TENZZA_PRIM_ERR_INVALID_ARG);
    }

    auto inst = LookupScheduler(handle);
    if (!inst) return fail(TENZZA_PRIM_ERR_INVALID_ARG);
    if (req->device_id >= 0 && req->device_id != inst->device_id) {
        return fail(TENZZA_PRIM_ERR_INVALID_ARG);
    }

    std::lock_guard<std::mutex> exec_lk(inst->exec_mu);
    hipStream_t eff_stream =
        (req->stream != nullptr) ? reinterpret_cast<hipStream_t>(req->stream) : inst->s_comp;
    const uint32_t op = req->stage_op_kind;
    const bool has_having_flag = (op & TENZZA_SCHED_STAGE_OP_POST_AGG_HAVING) != 0u;
    const bool has_topn_flag = (op & TENZZA_SCHED_STAGE_OP_TOP_N) != 0u;
    int32_t rc = TENZZA_PRIM_ERR_UNSUPPORTED;

    if (req->morsel_kind == TENZZA_MORSEL_WARM_STORE_REF &&
        (op & TENZZA_SCHED_STAGE_OP_SPILL_RADIX_AGG) == 0u &&
        ((op & TENZZA_SCHED_STAGE_OP_WARM_STORE_STAGE) != 0u ||
         (op & TENZZA_SCHED_STAGE_OP_SCAN_FILTER_AGG) != 0u)) {
        const TenzzaExprProgramDesc *comp_expr = nullptr;
        const TenzzaExprProgramDesc *having_expr = nullptr;
        const int32_t brc = ParseStageIrBlob(req->stage_ir_blob, req->stage_ir_blob_bytes, op,
                                             /*aux_is_having=*/false, comp_expr, having_expr);
        if (brc != TENZZA_PRIM_OK) return fail(brc);
        if (has_having_flag && having_expr == nullptr && req->stage_plan_bytes == sizeof(TenzzaGpuSchedSpillAggDesc) &&
            req->aux_desc != nullptr) {
            having_expr = static_cast<const TenzzaExprProgramDesc *>(req->aux_desc);
        }

        if (req->stage_plan_bytes == sizeof(TenzzaGpuSchedScanAggDesc)) {
            if (req->aux_desc == nullptr) return fail(TENZZA_PRIM_ERR_INVALID_ARG);
            const auto *sdesc = static_cast<const TenzzaGpuSchedScanAggDesc *>(req->stage_plan_desc);
            const auto *tdesc = static_cast<const TenzzaTableDesc *>(req->aux_desc);
            TenzzaGpuSchedScanAggDesc eff_desc = *sdesc;
            if (eff_desc.max_groups == 0u && req->max_groups_hint > 0u) eff_desc.max_groups = req->max_groups_hint;
            uint32_t fd_mask = 0u;
            const int32_t fdc = ValidateFdStrippedGroupIndices(
                req->fd_stripped_group_indices, req->num_fd_stripped_groups, eff_desc.num_group_keys, fd_mask);
            if (fdc != TENZZA_PRIM_OK) return fail(fdc);
            const uint64_t eff_lim = (req->limit_k > 0ULL) ? req->limit_k : static_cast<uint64_t>(eff_desc.limit_k);
            const bool apply_topn = has_topn_flag || (eff_lim > 0ULL);
            rc = RunWarmStoreStageWaveSession(inst->device_id, inst->proxy.TransportKind(), eff_stream,
                                              *tdesc, eff_desc, fd_mask, eff_lim, req->offset_m,
                                              apply_topn, comp_expr, has_having_flag ? having_expr : nullptr, out);
        } else if (req->stage_plan_bytes == sizeof(TenzzaGpuSchedSpillAggDesc)) {
            const auto *sp = static_cast<const TenzzaGpuSchedSpillAggDesc *>(req->stage_plan_desc);
            if (sp->resident_cols == nullptr || sp->num_input_cols == 0u) return fail(TENZZA_PRIM_ERR_INVALID_ARG);
            TenzzaTableDesc tdesc{sp->num_input_cols, 0u, sp->resident_cols[0].row_count, sp->resident_cols};
            TenzzaGpuSchedScanAggDesc sdesc{};
            sdesc.query_id = sp->query_id;
            sdesc.cancel_token_handle = sp->cancel_token_handle;
            sdesc.num_payload_cols = sp->num_input_cols;
            sdesc.num_group_keys = sp->num_group_keys;
            sdesc.num_aggs = sp->num_aggs;
            sdesc.max_groups = (sp->max_groups > 0u) ? sp->max_groups : req->max_groups_hint;
            sdesc.dst_is_device = sp->dst_is_device;
            sdesc.group_key_payload_slots = sp->group_key_col_slots;
            sdesc.aggs = sp->aggs;
            sdesc.out_group_keys = sp->out_group_keys;
            sdesc.out_group_key_valid = sp->out_group_key_valid;
            sdesc.out_agg_lo = sp->out_agg_lo;
            sdesc.out_agg_hi = sp->out_agg_hi;
            sdesc.out_agg_valid = sp->out_agg_valid;
            uint32_t fd_mask = 0u;
            const int32_t fdc = ValidateFdStrippedGroupIndices(
                req->fd_stripped_group_indices, req->num_fd_stripped_groups, sdesc.num_group_keys, fd_mask);
            if (fdc != TENZZA_PRIM_OK) return fail(fdc);
            const bool apply_topn = has_topn_flag || (req->limit_k > 0ULL);
            rc = RunWarmStoreStageWaveSession(inst->device_id, inst->proxy.TransportKind(), eff_stream,
                                              tdesc, sdesc, fd_mask, req->limit_k, req->offset_m,
                                              apply_topn, comp_expr, has_having_flag ? having_expr : nullptr, out);
        } else {
            return fail(TENZZA_PRIM_ERR_INVALID_ARG);
        }
    } else if ((op & TENZZA_SCHED_STAGE_OP_SCAN_FILTER_AGG) != 0u &&
               (op & TENZZA_SCHED_STAGE_OP_SPILL_RADIX_AGG) == 0u) {
        if (req->morsel_kind != TENZZA_MORSEL_COLD_SUBPAGE && req->morsel_kind != TENZZA_MORSEL_COLD_WHOLE_RG) {
            return fail(TENZZA_PRIM_ERR_INVALID_ARG);
        }
        if (req->stage_plan_bytes != sizeof(TenzzaGpuSchedScanAggDesc)) return fail(TENZZA_PRIM_ERR_INVALID_ARG);
        const auto *sdesc = static_cast<const TenzzaGpuSchedScanAggDesc *>(req->stage_plan_desc);
        TenzzaGpuSchedScanAggDesc eff_desc = *sdesc;
        if (eff_desc.max_groups == 0u && req->max_groups_hint > 0u) eff_desc.max_groups = req->max_groups_hint;

        ScanAggStageExtOpts ext{};
        const int32_t fdc = ValidateFdStrippedGroupIndices(
            req->fd_stripped_group_indices, req->num_fd_stripped_groups, eff_desc.num_group_keys, ext.fd_stripped_mask);
        if (fdc != TENZZA_PRIM_OK) return fail(fdc);
        ext.force_whole_rg = (req->morsel_kind == TENZZA_MORSEL_COLD_WHOLE_RG);
        if (req->limit_k > 0ULL) { ext.override_limit = true; ext.limit_k = req->limit_k; }
        ext.apply_topn_sort = has_topn_flag || (req->limit_k > 0ULL) || (eff_desc.limit_k > 0u);
        ext.offset_m = req->offset_m;

        const bool aux_having = (has_having_flag && req->aux_desc != nullptr);
        const TenzzaExprProgramDesc *blob_comp = nullptr;
        const TenzzaExprProgramDesc *blob_having = nullptr;
        const int32_t brc = ParseStageIrBlob(req->stage_ir_blob, req->stage_ir_blob_bytes, op,
                                             aux_having, blob_comp, blob_having);
        if (brc != TENZZA_PRIM_OK) return fail(brc);
        ext.computed_agg_expr = blob_comp;
        if (has_having_flag) {
            ext.having_expr = aux_having ? static_cast<const TenzzaExprProgramDesc *>(req->aux_desc) : blob_having;
        }

        TenzzaGpuSchedScanAggResult sres{};
        rc = RunScanAggWaveSessionEx(inst->device_id, inst->cfg, inst->proxy, eff_stream,
                                     inst->wave_ev, &eff_desc, &ext, &sres);
        out->rows_processed = sres.matched_rows;
        out->rows_emitted = sres.out_group_count;
        out->out_num_groups = sres.out_group_count;
        out->executed_morsel_kind = req->morsel_kind;
        out->stats = sres.stats;
        out->status = sres.status;
    } else if ((op & TENZZA_SCHED_STAGE_OP_SIP_PROBE_AGG) != 0u &&
               (op & TENZZA_SCHED_STAGE_OP_SPILL_RADIX_AGG) == 0u) {
        if (req->morsel_kind != TENZZA_MORSEL_COLD_SUBPAGE && req->morsel_kind != TENZZA_MORSEL_COLD_WHOLE_RG) {
            return fail(TENZZA_PRIM_ERR_INVALID_ARG);
        }
        if (req->stage_plan_bytes != sizeof(TenzzaGpuSchedSipProbeDesc)) return fail(TENZZA_PRIM_ERR_INVALID_ARG);
        const auto *pdesc = static_cast<const TenzzaGpuSchedSipProbeDesc *>(req->stage_plan_desc);
        TenzzaGpuSchedSipProbeDesc eff_desc = *pdesc;
        if (eff_desc.max_groups == 0u && req->max_groups_hint > 0u) eff_desc.max_groups = req->max_groups_hint;

        SipProbeStageExtOpts ext{};
        const int32_t fdc = ValidateFdStrippedGroupIndices(
            req->fd_stripped_group_indices, req->num_fd_stripped_groups, eff_desc.num_group_keys, ext.fd_stripped_mask);
        if (fdc != TENZZA_PRIM_OK) return fail(fdc);
        ext.force_whole_rg = (req->morsel_kind == TENZZA_MORSEL_COLD_WHOLE_RG);
        ext.apply_topn_sort = has_topn_flag || (req->limit_k > 0ULL);
        ext.limit_k = req->limit_k;
        ext.offset_m = req->offset_m;
        if (has_having_flag) {
            if (req->aux_desc != nullptr) {
                ext.having_expr = static_cast<const TenzzaExprProgramDesc *>(req->aux_desc);
            } else if (req->stage_ir_blob != nullptr && req->stage_ir_blob_bytes == sizeof(TenzzaExprProgramDesc)) {
                ext.having_expr = static_cast<const TenzzaExprProgramDesc *>(req->stage_ir_blob);
            }
        }

        TenzzaGpuSchedSipProbeResult pres{};
        rc = RunSipProbeWaveSessionEx(inst->device_id, inst->cfg, inst->proxy, eff_stream,
                                      inst->wave_ev, &eff_desc, &ext, &pres);
        out->rows_processed = pres.matched_rows;
        out->rows_emitted = pres.out_row_or_group_count;
        out->out_num_groups = pres.out_row_or_group_count;
        out->executed_morsel_kind = req->morsel_kind;
        out->stats = pres.stats;
        out->status = pres.status;
    } else if ((op & TENZZA_SCHED_STAGE_OP_SPILL_RADIX_AGG) != 0u) {
        if (req->morsel_kind != TENZZA_MORSEL_SPILL_SLAB ||
            req->stage_plan_bytes != sizeof(TenzzaGpuSchedSpillAggDesc) ||
            (op & (TENZZA_SCHED_STAGE_OP_SIP_PROBE_AGG | TENZZA_SCHED_STAGE_OP_WARM_STORE_STAGE)) != 0u) {
            return fail(TENZZA_PRIM_ERR_INVALID_ARG);
        }
        const auto *spdesc = static_cast<const TenzzaGpuSchedSpillAggDesc *>(req->stage_plan_desc);
        TenzzaGpuSchedSpillAggDesc eff_desc = *spdesc;
        if (eff_desc.max_groups == 0u && req->max_groups_hint > 0u) {
            eff_desc.max_groups = req->max_groups_hint;
        }

        SpillAggStageExtOpts ext{};
        const int32_t fdc = ValidateFdStrippedGroupIndices(
            req->fd_stripped_group_indices, req->num_fd_stripped_groups, eff_desc.num_group_keys,
            ext.fd_stripped_mask);
        if (fdc != TENZZA_PRIM_OK) return fail(fdc);
        ext.apply_topn_sort = has_topn_flag || (req->limit_k > 0ULL);
        ext.limit_k = req->limit_k;
        ext.offset_m = req->offset_m;
        if (has_having_flag && req->aux_desc != nullptr) {
            ext.having_expr = static_cast<const TenzzaExprProgramDesc *>(req->aux_desc);
        }
        if (req->stage_ir_blob != nullptr && req->stage_ir_blob_bytes > 0ULL) {
            bool is_wave_hdr = false;
            if (req->stage_ir_blob_bytes >= sizeof(WaveStageBlobHeader)) {
                WaveStageBlobHeader bhdr{};
                std::memcpy(&bhdr, req->stage_ir_blob, sizeof(bhdr));
                is_wave_hdr = (bhdr.magic == kWaveStageBlobMagic);
            }
            if (is_wave_hdr) {
                const TenzzaExprProgramDesc *blob_comp = nullptr;
                const TenzzaExprProgramDesc *blob_having = nullptr;
                const int32_t brc = ParseStageIrBlob(
                    req->stage_ir_blob, req->stage_ir_blob_bytes, op,
                    /*aux_is_having=*/(ext.having_expr != nullptr), blob_comp, blob_having);
                if (brc != TENZZA_PRIM_OK) return fail(brc);
                if (blob_comp != nullptr) return fail(TENZZA_PRIM_ERR_UNSUPPORTED);
                if (blob_having != nullptr) {
                    if (!has_having_flag || ext.having_expr != nullptr) {
                        return fail(TENZZA_PRIM_ERR_INVALID_ARG);
                    }
                    ext.having_expr = blob_having;
                }
            } else if (req->stage_ir_blob_bytes == sizeof(TenzzaExprProgramDesc)) {
                if (!has_having_flag || ext.having_expr != nullptr) {
                    return fail(TENZZA_PRIM_ERR_INVALID_ARG);
                }
                ext.having_expr = static_cast<const TenzzaExprProgramDesc *>(req->stage_ir_blob);
            } else if ((req->stage_ir_blob_bytes % sizeof(TenzzaGpuSchedPredSpec)) == 0ULL) {
                const uint64_t npreds = req->stage_ir_blob_bytes / sizeof(TenzzaGpuSchedPredSpec);
                if (npreds == 0ULL || npreds > kMaxPreds) {
                    return fail(TENZZA_PRIM_ERR_INVALID_ARG);
                }
                ext.preds = static_cast<const TenzzaGpuSchedPredSpec *>(req->stage_ir_blob);
                ext.num_preds = static_cast<uint32_t>(npreds);
            } else {
                return fail(TENZZA_PRIM_ERR_INVALID_ARG);
            }
        }

        TenzzaGpuSchedSpillAggResult spres{};
        rc = RunSpillAggWaveSessionEx(inst->device_id, inst->cfg, inst->proxy, eff_stream,
                                      inst->wave_ev, &eff_desc, &ext, &spres);
        out->rows_emitted = spres.out_group_count;
        out->out_num_groups = spres.out_group_count;
        out->executed_morsel_kind = req->morsel_kind;
        out->stats = spres.stats;
        out->status = spres.status;
    } else {
        return fail(TENZZA_PRIM_ERR_INVALID_ARG);
    }

    if (out->stats.waves_executed > 0ULL || out->stats.io_error_count > 0u) {
        std::lock_guard<std::mutex> slk(inst->stats_mu);
        inst->last_stats = out->stats;
    }
    return rc;
}

} // extern "C"
