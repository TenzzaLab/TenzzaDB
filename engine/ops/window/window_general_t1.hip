// SPDX-License-Identifier: Apache-2.0
// Tier-1 General Standard SQL Window Evaluator (`tenzza_window_eval_general`):
//   - All 24 TenzzaWindowFunc operations across FIXED, I128, Temporal, and VARCHAR columns
//   - All 6 frame modes: FULL_PARTITION, ROWS_UNBOUNDED_TO_CURRENT, RANGE_UNBOUNDED_TO_CURRENT,
//     ROWS_BOUNDED, RANGE_BOUNDED (O(log P) parallel binary search), GROUPS_BOUNDED (O(1) lookup)
//   - All 4 EXCLUDE clauses: NO_OTHERS, CURRENT_ROW, GROUP, TIES
//   - IGNORE NULLS (O(N) dense compaction + O(1) lookup) for LAG/LEAD/FIRST/LAST/NTH
//   - Window FILTER (WHERE ...) bitmask gating for all aggregates
//   - Level-by-level 1D binary Segment Tree (<= 2N + 34 nodes) for O(log N) MIN/MAX and
//     cancellation-free floating-point SUM/AVG; O(1) prefix sums for COUNT/I128/INTERVAL
// Portable across NVIDIA CUDA and AMD ROCm HIP (wave32/wave64 safe). Zero direct CUB/rocPRIM includes.

#include "ops/window/window_general_t1.hpp"
#include "ops/window/window_general_kernels.hpp"

#include <algorithm>
#include <limits>
#include <memory>
#include <new>
#include <vector>

namespace tenzza::window::general {
namespace {

using tenzza::window::ext::AddRegion;
using tenzza::window::ext::AlignUp;
using tenzza::window::ext::BumpAlloc;
using tenzza::window::ext::GridBlocksFor;
using tenzza::window::ext::HipFail;
using tenzza::window::ext::IsDiscreteAverage;
using tenzza::window::ext::IsIntegralSum;
using tenzza::window::ext::IsIntLikeDType;
using tenzza::window::ext::IsIntOutDType;
using tenzza::window::ext::IsNumericDType;
using tenzza::window::ext::IsRelativeRank;
using tenzza::window::ext::IsValidDType;
using tenzza::window::ext::kMaxU32;
using tenzza::window::ext::kMaxWindowSortKeys;
using tenzza::window::ext::kScratchAlign;
using tenzza::window::ext::kTempHeadroomBytes;
using tenzza::window::ext::kValidOrderMask;
using tenzza::window::ext::NeedsWindowValue;
using tenzza::window::ext::NumBitmaskWords;
using tenzza::window::ext::ResolveWinCol;
using tenzza::window::ext::ValidateDevice;
using tenzza::window::ext::WindowOrder;

struct MetaFlagsPair {
    uint32_t any_null;
    uint32_t err_status;
};
static_assert(sizeof(MetaFlagsPair) == 8u, "MetaFlagsPair layout");

struct StreamSyncOnExitGuard {
    hipStream_t stream = nullptr;
    bool armed = false;
    void Arm(hipStream_t s) {
        stream = s;
        armed = true;
    }
    void Disarm() { armed = false; }
    ~StreamSyncOnExitGuard() {
        if (armed && stream != nullptr) (void)hipStreamSynchronize(stream);
    }
};

inline bool IsRelativeOffsetBound(int32_t bound_kind) {
    return bound_kind == TENZZA_WIN_BOUND_PRECEDING ||
           bound_kind == TENZZA_WIN_BOUND_FOLLOWING;
}

inline int32_t SyncStreamCooperative(hipStream_t stream, uint64_t cancel_handle) {
    if (cancel_handle != 0ULL) {
        const int32_t wrc = tenzza::runtime::WaitStreamCooperative(stream, cancel_handle);
        if (wrc == TENZZA_PRIM_ERR_CANCELLED || wrc == TENZZA_ERR_CANCELLED) {
            return TENZZA_ERR_CANCELLED;
        }
        return (wrc == TENZZA_PRIM_OK) ? TENZZA_WIN_OK : TENZZA_WIN_ERR_KERNEL_LAUNCH;
    }
    return HipFail(hipStreamSynchronize(stream)) ? TENZZA_WIN_ERR_KERNEL_LAUNCH : TENZZA_WIN_OK;
}

template <typename T>
inline int32_t CopyScalarToHostCooperative(hipStream_t stream, const T *d_src, void *h_scratch,
                                           uint64_t cancel_handle, T &out) {
    auto *h_dst = reinterpret_cast<T *>(h_scratch);
    if (HipFail(hipMemcpyAsync(h_dst, d_src, sizeof(T), hipMemcpyDeviceToHost, stream))) {
        return TENZZA_WIN_ERR_KERNEL_LAUNCH;
    }
    const int32_t src = SyncStreamCooperative(stream, cancel_handle);
    if (src != TENZZA_WIN_OK) return src;
    out = *h_dst;
    return TENZZA_WIN_OK;
}

template <typename StateT, typename CombineOp>
int32_t BuildSegTree(StateT *d_nodes, const SegTreeMeta &meta, CombineOp combine,
                     hipStream_t stream, const volatile uint32_t *d_abort) {
    for (uint32_t lvl = 1u; lvl < meta.num_levels; ++lvl) {
        if (tenzza::runtime::IsActiveThreadCancelled()) return TENZZA_ERR_CANCELLED;
        const StateT *prev_lvl = d_nodes + meta.level_offs[lvl - 1u];
        const uint64_t prev_len = meta.level_lens[lvl - 1u];
        StateT *curr_lvl = d_nodes + meta.level_offs[lvl];
        const uint64_t curr_len = meta.level_lens[lvl];
        BuildSegTreeLevelKernel<StateT, CombineOp>
            <<<GridBlocksFor(curr_len), kBlockThreads, 0, stream>>>(
                prev_lvl, prev_len, curr_lvl, curr_len, combine, d_abort);
        if (HipFail(hipGetLastError())) return TENZZA_WIN_ERR_KERNEL_LAUNCH;
    }
    return TENZZA_WIN_OK;
}

int32_t BuildNonNullIndex(const uint32_t *d_rows, const WinDeviceCol &val_col,
                          const uint64_t *d_payload_valid_bits, bool use_payload_mask,
                          uint64_t n, uint32_t *d_nn_flag, uint32_t *d_nn_excl,
                          uint32_t *d_nn_pos, void *d_temp, size_t temp_alloc,
                          hipStream_t stream, const volatile uint32_t *d_abort) {
    const uint32_t grid = GridBlocksFor(n);
    PrepNonNullMaskKernel<<<grid, kBlockThreads, 0, stream>>>(
        d_rows, val_col, d_payload_valid_bits, use_payload_mask ? 1u : 0u, n, d_nn_flag, d_abort);
    if (HipFail(hipGetLastError())) return TENZZA_WIN_ERR_KERNEL_LAUNCH;
    size_t avail = temp_alloc;
    if (HipFail(tenzza::runtime::prim::ExclusiveSum(
            d_temp, avail, d_nn_flag, d_nn_excl, static_cast<size_t>(n) + 1u, stream))) {
        return TENZZA_WIN_ERR_KERNEL_LAUNCH;
    }
    ScatterNonNullPosKernel<<<grid, kBlockThreads, 0, stream>>>(
        d_nn_flag, d_nn_excl, n, d_nn_pos, d_abort);
    return HipFail(hipGetLastError()) ? TENZZA_WIN_ERR_KERNEL_LAUNCH : TENZZA_WIN_OK;
}

int32_t GatherVarcharGeneralToDstOut(const WinDeviceCol &val_col, const uint32_t *d_src_row_ids,
                                     uint8_t *d_out_valid_flags, uint64_t n, uint32_t *d_vlen,
                                     VarcharGatherMeta *d_vmeta, void *d_temp, size_t temp_alloc,
                                     void *h_scalar, TenzzaColumnView *dst_out,
                                     hipStream_t stream, uint64_t cancel_handle,
                                     const volatile uint32_t *d_abort,
                                     StreamSyncOnExitGuard &sync_guard) {
    if (HipFail(hipMemsetAsync(d_vmeta, 0, sizeof(VarcharGatherMeta), stream))) {
        return TENZZA_WIN_ERR_KERNEL_LAUNCH;
    }
    const uint32_t grid = GridBlocksFor(n);
    MeasureVarcharGeneralKernel<<<grid, kBlockThreads, 0, stream>>>(
        val_col, d_src_row_ids, d_out_valid_flags, n, d_vlen, dst_out->d_lens,
        &d_vmeta->total_bytes, d_abort);
    if (HipFail(hipGetLastError())) return TENZZA_WIN_ERR_KERNEL_LAUNCH;

    PackGeneralValidBitmaskKernel<<<GridBlocksFor(NumBitmaskWords(n)), kBlockThreads, 0, stream>>>(
        d_out_valid_flags, n, dst_out->d_valid_bits, &d_vmeta->any_null);
    if (HipFail(hipGetLastError())) return TENZZA_WIN_ERR_KERNEL_LAUNCH;

    const size_t scan_count = static_cast<size_t>(n) + 1u;
    size_t exec_temp = temp_alloc;
    if (HipFail(tenzza::runtime::prim::ExclusiveSum(
            d_temp, exec_temp, d_vlen, dst_out->d_offs, scan_count, stream))) {
        return TENZZA_WIN_ERR_KERNEL_LAUNCH;
    }

    VarcharGatherMeta h_meta{};
    const int32_t crc =
        CopyScalarToHostCooperative(stream, d_vmeta, h_scalar, cancel_handle, h_meta);
    if (crc != TENZZA_WIN_OK) return crc;

    const uint64_t total_bytes = static_cast<uint64_t>(h_meta.total_bytes);
    const uint8_t has_nulls = (h_meta.any_null != 0u) ? 1u : 0u;
    if (total_bytes > kMaxU32) {
        sync_guard.Disarm();
        dst_out->row_count = n;
        dst_out->byte_count = total_bytes;
        dst_out->has_nulls = has_nulls;
        return TENZZA_WIN_ERR_UNSUPPORTED_OP;
    }
    if (total_bytes > dst_out->byte_count ||
        (total_bytes > 0ULL && dst_out->d_data == nullptr)) {
        sync_guard.Disarm();
        dst_out->row_count = n;
        dst_out->byte_count = total_bytes;
        dst_out->has_nulls = has_nulls;
        return TENZZA_WIN_ERR_BUFFER_TOO_SMALL;
    }
    if (total_bytes > 0ULL) {
        CopyVarcharGeneralKernel<<<grid, kBlockThreads, 0, stream>>>(
            val_col, d_src_row_ids, d_out_valid_flags, d_vlen, dst_out->d_offs, n,
            static_cast<uint8_t *>(dst_out->d_data), d_abort);
        if (HipFail(hipGetLastError())) return TENZZA_WIN_ERR_KERNEL_LAUNCH;
        const int32_t src = SyncStreamCooperative(stream, cancel_handle);
        if (src != TENZZA_WIN_OK) return src;
    }
    sync_guard.Disarm();
    dst_out->row_count = n;
    dst_out->byte_count = total_bytes;
    dst_out->has_nulls = has_nulls;
    return TENZZA_WIN_OK;
}

int32_t ParseAndValidateConfig(const TenzzaWindowSpec *spec,
                               const TenzzaWindowExtFrameSpec *ext_frame,
                               GeneralFrameConfig &cfg_out) {
    cfg_out = GeneralFrameConfig{};
    const int32_t fk = spec->frame_kind;
    const bool valid_fk = (fk == TENZZA_WIN_FRAME_FULL_PARTITION ||
                           fk == TENZZA_WIN_FRAME_ROWS_UNBOUNDED_TO_CURRENT ||
                           fk == TENZZA_WIN_FRAME_RANGE_UNBOUNDED_TO_CURRENT ||
                           fk == TENZZA_WIN_FRAME_ROWS_BOUNDED ||
                           fk == TENZZA_WIN_FRAME_RANGE_BOUNDED ||
                           fk == TENZZA_WIN_FRAME_GROUPS_BOUNDED);
    if (!valid_fk) return TENZZA_WIN_ERR_UNSUPPORTED_FRAME;
    cfg_out.frame_kind = fk;

    const bool is_bounded = (fk == TENZZA_WIN_FRAME_ROWS_BOUNDED ||
                             fk == TENZZA_WIN_FRAME_RANGE_BOUNDED ||
                             fk == TENZZA_WIN_FRAME_GROUPS_BOUNDED);

    if (ext_frame == nullptr) {
        if (is_bounded || spec->has_exclude_clause != 0u || spec->has_filter_clause != 0u) {
            return TENZZA_WIN_ERR_INVALID_ARG;
        }
        cfg_out.exclude_kind = TENZZA_WIN_EXCLUDE_NO_OTHERS;
        cfg_out.ignore_nulls = (spec->ignore_nulls != 0u) ? 1u : 0u;
        return TENZZA_WIN_OK;
    }

    if (ext_frame->exclude_kind < TENZZA_WIN_EXCLUDE_NO_OTHERS ||
        ext_frame->exclude_kind > TENZZA_WIN_EXCLUDE_TIES) {
        return TENZZA_WIN_ERR_INVALID_ARG;
    }
    cfg_out.exclude_kind = ext_frame->exclude_kind;
    cfg_out.ignore_nulls = (spec->ignore_nulls != 0u || ext_frame->ignore_nulls != 0u) ? 1u : 0u;
    cfg_out.offset_is_float = (ext_frame->offset_is_float != 0u) ? 1u : 0u;
    cfg_out.d_filter_bits = ext_frame->d_filter_valid_bits_or_null;
    cfg_out.has_filter =
        (ext_frame->has_filter != 0u && ext_frame->d_filter_valid_bits_or_null != nullptr) ? 1u : 0u;

    if (is_bounded) {
        if (ext_frame->start_kind < TENZZA_WIN_BOUND_UNBOUNDED_PRECEDING ||
            ext_frame->start_kind > TENZZA_WIN_BOUND_UNBOUNDED_FOLLOWING ||
            ext_frame->end_kind < TENZZA_WIN_BOUND_UNBOUNDED_PRECEDING ||
            ext_frame->end_kind > TENZZA_WIN_BOUND_UNBOUNDED_FOLLOWING) {
            return TENZZA_WIN_ERR_INVALID_ARG;
        }
        cfg_out.start_kind = ext_frame->start_kind;
        cfg_out.end_kind = ext_frame->end_kind;
        cfg_out.start_offset_i64 = ext_frame->start_offset_i64;
        cfg_out.end_offset_i64 = ext_frame->end_offset_i64;
        cfg_out.start_offset_f64 = ext_frame->start_offset_f64;
        cfg_out.end_offset_f64 = ext_frame->end_offset_f64;

        const bool start_rel = IsRelativeOffsetBound(cfg_out.start_kind);
        const bool end_rel = IsRelativeOffsetBound(cfg_out.end_kind);
        if (fk == TENZZA_WIN_FRAME_RANGE_BOUNDED) {
            cfg_out.has_numeric_range_offset = (start_rel || end_rel) ? 1u : 0u;
            if (start_rel) {
                if (cfg_out.offset_is_float != 0u) {
                    if (!std::isfinite(cfg_out.start_offset_f64) ||
                        cfg_out.start_offset_f64 < 0.0) {
                        return TENZZA_WIN_ERR_INVALID_ARG;
                    }
                } else if (cfg_out.start_offset_i64 < 0LL) {
                    return TENZZA_WIN_ERR_INVALID_ARG;
                }
            }
            if (end_rel) {
                if (cfg_out.offset_is_float != 0u) {
                    if (!std::isfinite(cfg_out.end_offset_f64) ||
                        cfg_out.end_offset_f64 < 0.0) {
                        return TENZZA_WIN_ERR_INVALID_ARG;
                    }
                } else if (cfg_out.end_offset_i64 < 0LL) {
                    return TENZZA_WIN_ERR_INVALID_ARG;
                }
            }
        } else {
            if ((start_rel && cfg_out.start_offset_i64 < 0LL) ||
                (end_rel && cfg_out.end_offset_i64 < 0LL)) {
                return TENZZA_WIN_ERR_INVALID_ARG;
            }
        }
    }
    return TENZZA_WIN_OK;
}

int32_t ValidateFuncAndDTypes(int32_t fn, const TenzzaWindowSpec *spec,
                              const WinDeviceCol &val_col, const TenzzaColumnView *dst_out,
                              uint64_t n, bool extreme_rows) {
    switch (fn) {
    case TENZZA_WIN_PERCENT_RANK:
    case TENZZA_WIN_CUME_DIST:
        if (dst_out->dtype != TENZZA_DTYPE_F64) return TENZZA_WIN_ERR_UNSUPPORTED_OP;
        break;
    case TENZZA_WIN_NTILE:
    case TENZZA_WIN_AVG_TIME_TZ:
        if (val_col.dtype != TENZZA_DTYPE_I64 || dst_out->dtype != TENZZA_DTYPE_I64) {
            return TENZZA_WIN_ERR_UNSUPPORTED_OP;
        }
        break;
    case TENZZA_WIN_AVG_INTERVAL:
        if (val_col.dtype != TENZZA_DTYPE_I128 || dst_out->dtype != TENZZA_DTYPE_I128) {
            return TENZZA_WIN_ERR_UNSUPPORTED_OP;
        }
        break;
    case TENZZA_WIN_LAG_ROW_ID:
    case TENZZA_WIN_LEAD_ROW_ID:
    case TENZZA_WIN_NTH_ROW_ID:
    case TENZZA_WIN_MIN_ROW_ID:
    case TENZZA_WIN_MAX_ROW_ID:
        if (dst_out->dtype != TENZZA_DTYPE_I32 ||
            n > static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) ||
            (!extreme_rows && val_col.dtype != TENZZA_DTYPE_I64)) {
            return TENZZA_WIN_ERR_UNSUPPORTED_OP;
        }
        break;
    case TENZZA_WIN_ROW_NUMBER:
    case TENZZA_WIN_RANK:
    case TENZZA_WIN_DENSE_RANK:
    case TENZZA_WIN_COUNT:
    case TENZZA_WIN_COUNT_STAR:
        if (!IsIntOutDType(dst_out->dtype)) return TENZZA_WIN_ERR_UNSUPPORTED_OP;
        break;
    case TENZZA_WIN_LAG:
    case TENZZA_WIN_LEAD:
        if (dst_out->dtype != val_col.dtype) return TENZZA_WIN_ERR_UNSUPPORTED_OP;
        if (val_col.dtype == TENZZA_DTYPE_VARCHAR && spec->has_default_value != 0u) {
            return TENZZA_WIN_ERR_UNSUPPORTED_OP;
        }
        break;
    case TENZZA_WIN_FIRST_VALUE:
    case TENZZA_WIN_LAST_VALUE:
    case TENZZA_WIN_MIN:
    case TENZZA_WIN_MAX:
        if (dst_out->dtype != val_col.dtype) return TENZZA_WIN_ERR_UNSUPPORTED_OP;
        break;
    case TENZZA_WIN_SUM_I128:
        if (!IsIntLikeDType(val_col.dtype) || dst_out->dtype != TENZZA_DTYPE_I128) {
            return TENZZA_WIN_ERR_UNSUPPORTED_OP;
        }
        break;
    case TENZZA_WIN_SUM_F64:
    case TENZZA_WIN_AVG:
        if (IsDiscreteAverage(fn, val_col.dtype, dst_out->dtype)) break;
        if (!IsNumericDType(val_col.dtype) ||
            (dst_out->dtype != TENZZA_DTYPE_F64 && dst_out->dtype != TENZZA_DTYPE_F32)) {
            return TENZZA_WIN_ERR_UNSUPPORTED_OP;
        }
        break;
    default:
        return TENZZA_WIN_ERR_UNSUPPORTED_OP;
    }
    return TENZZA_WIN_OK;
}

} // namespace

int32_t EvalWindowGeneral(const TenzzaTableDesc *input_table,
                          const TenzzaWindowSpec *spec,
                          const TenzzaWindowExtFrameSpec *ext_frame,
                          TenzzaColumnView *dst_out,
                          int32_t device_id) {
    if (!input_table || !spec || !dst_out) return TENZZA_WIN_ERR_INVALID_ARG;
    if (tenzza::runtime::IsActiveThreadCancelled()) return TENZZA_ERR_CANCELLED;
    if (spec->collation_is_non_binary != 0u) return TENZZA_WIN_ERR_NON_BINARY_COLLATION;

    GeneralFrameConfig cfg{};
    const int32_t cfg_rc = ParseAndValidateConfig(spec, ext_frame, cfg);
    if (cfg_rc != TENZZA_WIN_OK) return cfg_rc;

    const int32_t fn = spec->func_kind;
    if (fn < TENZZA_WIN_ROW_NUMBER || fn > TENZZA_WIN_NTH_ROW_ID) {
        return TENZZA_WIN_ERR_UNSUPPORTED_OP;
    }
    if (spec->num_partition_keys > TENZZA_WINDOW_MAX_KEYS ||
        spec->num_order_keys > TENZZA_WINDOW_MAX_KEYS) {
        return TENZZA_WIN_ERR_INVALID_ARG;
    }
    if (input_table->num_cols > 0u && !input_table->cols) return TENZZA_WIN_ERR_INVALID_ARG;
    if (dst_out->storage_kind != TENZZA_STORAGE_FLAT || !IsValidDType(dst_out->dtype)) {
        return TENZZA_WIN_ERR_INVALID_ARG;
    }

    const int32_t dev_rc = ValidateDevice(device_id);
    if (dev_rc != TENZZA_WIN_OK) return dev_rc;

    const uint64_t n = input_table->row_count;
    // Keep pins alive strictly longer than WindowOrder (which holds the GPU stream/arena lease).
    std::vector<std::shared_ptr<void>> pins;
    WinDeviceCol h_key_cols[kMaxWindowSortKeys]{};
    WinDeviceCol val_col{};

    for (uint32_t k = 0u; k < spec->num_partition_keys; ++k) {
        const uint32_t ci = spec->partition_col_idxs[k];
        if (ci >= input_table->num_cols) return TENZZA_WIN_ERR_INVALID_ARG;
        const int32_t vrc = ResolveWinCol(input_table->cols[ci], n, device_id, pins, h_key_cols[k]);
        if (vrc != TENZZA_WIN_OK) return vrc;
    }
    for (uint32_t k = 0u; k < spec->num_order_keys; ++k) {
        const uint32_t ci = spec->order_col_idxs[k];
        if (ci >= input_table->num_cols || (spec->order_flags[k] & ~kValidOrderMask) != 0u) {
            return TENZZA_WIN_ERR_INVALID_ARG;
        }
        const int32_t vrc = ResolveWinCol(input_table->cols[ci], n, device_id, pins,
                                          h_key_cols[spec->num_partition_keys + k]);
        if (vrc != TENZZA_WIN_OK) return vrc;
    }

    if (NeedsWindowValue(fn)) {
        if (spec->value_col_idx >= input_table->num_cols) return TENZZA_WIN_ERR_INVALID_ARG;
        const int32_t vrc =
            ResolveWinCol(input_table->cols[spec->value_col_idx], n, device_id, pins, val_col);
        if (vrc != TENZZA_WIN_OK) return vrc;
    }

    const bool offset_rows = (fn == TENZZA_WIN_LAG_ROW_ID || fn == TENZZA_WIN_LEAD_ROW_ID);
    const bool extreme_rows = (fn == TENZZA_WIN_MIN_ROW_ID || fn == TENZZA_WIN_MAX_ROW_ID);
    const bool uses_frame_bounds =
        (fn == TENZZA_WIN_COUNT_STAR || fn == TENZZA_WIN_COUNT ||
         fn == TENZZA_WIN_SUM_I128 || fn == TENZZA_WIN_SUM_F64 ||
         fn == TENZZA_WIN_AVG || fn == TENZZA_WIN_AVG_TIME_TZ ||
         fn == TENZZA_WIN_AVG_INTERVAL ||
         fn == TENZZA_WIN_MIN || fn == TENZZA_WIN_MAX ||
         extreme_rows || fn == TENZZA_WIN_FIRST_VALUE ||
         fn == TENZZA_WIN_LAST_VALUE || fn == TENZZA_WIN_NTH_ROW_ID);

    if (uses_frame_bounds && cfg.frame_kind == TENZZA_WIN_FRAME_RANGE_BOUNDED &&
        cfg.has_numeric_range_offset != 0u) {
        if (spec->num_order_keys != 1u ||
            !IsNumericDType(h_key_cols[spec->num_partition_keys].dtype)) {
            return TENZZA_WIN_ERR_UNSUPPORTED_FRAME;
        }
    }

    const int32_t dt_rc = ValidateFuncAndDTypes(fn, spec, val_col, dst_out, n, extreme_rows);
    if (dt_rc != TENZZA_WIN_OK) return dt_rc;

    if (n == 0ULL) {
        if (dst_out->dtype == TENZZA_DTYPE_VARCHAR) {
            if (dst_out->d_offs != nullptr &&
                HipFail(hipMemset(dst_out->d_offs, 0, sizeof(uint32_t)))) {
                return TENZZA_WIN_ERR_KERNEL_LAUNCH;
            }
            dst_out->byte_count = 0ULL;
        }
        dst_out->row_count = 0ULL;
        dst_out->has_nulls = 0u;
        return TENZZA_WIN_OK;
    }

    if (n > kMaxU32) return TENZZA_WIN_ERR_INVALID_ARG;
    if (fn == TENZZA_WIN_LAG && spec->lag_lead_offset == kI64Min) {
        return TENZZA_WIN_ERR_OFFSET_OVERFLOW;
    }

    const bool out_is_varchar = (dst_out->dtype == TENZZA_DTYPE_VARCHAR);
    if (out_is_varchar) {
        if (!dst_out->d_offs) return TENZZA_WIN_ERR_INVALID_ARG;
    } else if (!dst_out->d_data) {
        return TENZZA_WIN_ERR_INVALID_ARG;
    }

    const uint64_t *d_agg_filter = (cfg.has_filter != 0u) ? cfg.d_filter_bits : nullptr;
    const bool supports_ignore_nulls =
        (fn == TENZZA_WIN_LAG || fn == TENZZA_WIN_LEAD ||
         offset_rows || fn == TENZZA_WIN_FIRST_VALUE ||
         fn == TENZZA_WIN_LAST_VALUE || fn == TENZZA_WIN_NTH_ROW_ID);
    const bool need_nonnull_index = (cfg.ignore_nulls != 0u) && supports_ignore_nulls;
    const bool use_payload_mask_for_nn = (offset_rows || fn == TENZZA_WIN_NTH_ROW_ID);

    const bool need_peer =
        (fn == TENZZA_WIN_RANK || fn == TENZZA_WIN_DENSE_RANK || IsRelativeRank(fn)) ||
        (uses_frame_bounds &&
         (cfg.frame_kind == TENZZA_WIN_FRAME_RANGE_UNBOUNDED_TO_CURRENT ||
          cfg.frame_kind == TENZZA_WIN_FRAME_RANGE_BOUNDED ||
          cfg.frame_kind == TENZZA_WIN_FRAME_GROUPS_BOUNDED ||
          cfg.exclude_kind == TENZZA_WIN_EXCLUDE_GROUP ||
          cfg.exclude_kind == TENZZA_WIN_EXCLUDE_TIES));

    const bool use_count_prefix =
        (fn == TENZZA_WIN_COUNT_STAR && d_agg_filter != nullptr) ||
        (fn == TENZZA_WIN_COUNT &&
         (d_agg_filter != nullptr || val_col.valid_bits != nullptr ||
          val_col.valid_u8 != nullptr || val_col.is_flex_str != 0u));
    const bool use_i128_prefix = IsIntegralSum(fn, val_col.dtype);
    const bool use_interval_prefix = (fn == TENZZA_WIN_AVG_INTERVAL);
    const bool use_float_segtree =
        (fn == TENZZA_WIN_SUM_F64 || fn == TENZZA_WIN_AVG) && !IsIntLikeDType(val_col.dtype);
    const bool is_minmax = (fn == TENZZA_WIN_MIN || fn == TENZZA_WIN_MAX || extreme_rows);
    const bool use_segtree = use_float_segtree || is_minmax;

    const bool all_valid_out =
        (fn == TENZZA_WIN_ROW_NUMBER || fn == TENZZA_WIN_RANK || fn == TENZZA_WIN_DENSE_RANK ||
         IsRelativeRank(fn) || fn == TENZZA_WIN_COUNT_STAR || fn == TENZZA_WIN_COUNT ||
         offset_rows || fn == TENZZA_WIN_NTH_ROW_ID);

    const SegTreeMeta seg_meta = use_segtree ? ComputeSegTreeMeta(n) : SegTreeMeta{};
    size_t seg_elem_sz = 0u;
    if (use_float_segtree) {
        seg_elem_sz = sizeof(FloatSumState);
    } else if (is_minmax) {
        if (out_is_varchar || extreme_rows) {
            seg_elem_sz = sizeof(uint32_t);
        } else if (val_col.dtype == TENZZA_DTYPE_I128) {
            seg_elem_sz = sizeof(ValidState<TenzzaI128>);
        } else {
            seg_elem_sz = sizeof(ValidState<uint64_t>);
        }
    }

    const size_t n_sz = static_cast<size_t>(n);
    size_t max_temp = kScratchAlign;
    size_t t = 0u;
    if (out_is_varchar || need_nonnull_index) {
        if (HipFail(tenzza::runtime::prim::ExclusiveSum(
                nullptr, t, static_cast<const uint32_t *>(nullptr),
                static_cast<uint32_t *>(nullptr), n_sz + 1u, nullptr))) {
            return TENZZA_WIN_ERR_KERNEL_LAUNCH;
        }
        max_temp = std::max(max_temp, t);
    }
    if (use_count_prefix) {
        t = 0u;
        if (HipFail(tenzza::runtime::prim::InclusiveScanByKey(
                nullptr, t, static_cast<const uint32_t *>(nullptr),
                static_cast<const uint64_t *>(nullptr), static_cast<uint64_t *>(nullptr),
                PlusU64Op{}, n_sz, nullptr))) {
            return TENZZA_WIN_ERR_KERNEL_LAUNCH;
        }
        max_temp = std::max(max_temp, t);
    } else if (use_i128_prefix) {
        t = 0u;
        if (HipFail(tenzza::runtime::prim::InclusiveScanByKey(
                nullptr, t, static_cast<const uint32_t *>(nullptr),
                static_cast<const I128SumState *>(nullptr), static_cast<I128SumState *>(nullptr),
                PlusI128SumOp{}, n_sz, nullptr))) {
            return TENZZA_WIN_ERR_KERNEL_LAUNCH;
        }
        max_temp = std::max(max_temp, t);
    } else if (use_interval_prefix) {
        t = 0u;
        if (HipFail(tenzza::runtime::prim::InclusiveScanByKey(
                nullptr, t, static_cast<const uint32_t *>(nullptr),
                static_cast<const IntervalPrefix *>(nullptr),
                static_cast<IntervalPrefix *>(nullptr), AddIntervalPrefix{}, n_sz, nullptr))) {
            return TENZZA_WIN_ERR_KERNEL_LAUNCH;
        }
        max_temp = std::max(max_temp, t);
    }

    const size_t temp_alloc = AlignUp(max_temp + kTempHeadroomBytes);
    size_t need_dev = 0u;
    if (!AddRegion(need_dev, 1u, sizeof(MetaFlagsPair)) ||
        (!all_valid_out && !AddRegion(need_dev, n_sz, sizeof(uint8_t))) ||
        !AddRegion(need_dev, temp_alloc, 1u) ||
        (uses_frame_bounds && (!AddRegion(need_dev, n_sz, sizeof(uint32_t)) ||
                               !AddRegion(need_dev, n_sz, sizeof(uint32_t)))) ||
        (need_nonnull_index && (!AddRegion(need_dev, n_sz + 1u, sizeof(uint32_t)) ||
                                !AddRegion(need_dev, n_sz + 1u, sizeof(uint32_t)) ||
                                !AddRegion(need_dev, n_sz, sizeof(uint32_t)))) ||
        (use_count_prefix && !AddRegion(need_dev, n_sz, sizeof(uint64_t))) ||
        (use_i128_prefix && !AddRegion(need_dev, n_sz, sizeof(I128SumState))) ||
        (use_interval_prefix && !AddRegion(need_dev, n_sz, sizeof(IntervalPrefix))) ||
        (use_segtree && !AddRegion(need_dev, static_cast<size_t>(seg_meta.total_nodes),
                                   seg_elem_sz)) ||
        (out_is_varchar && (!AddRegion(need_dev, n_sz, sizeof(uint32_t)) ||
                            !AddRegion(need_dev, n_sz + 1u, sizeof(uint32_t)) ||
                            !AddRegion(need_dev, 1u, sizeof(VarcharGatherMeta))))) {
        return TENZZA_WIN_ERR_DEVICE_ALLOC;
    }

    if (tenzza::runtime::IsActiveThreadCancelled()) return TENZZA_ERR_CANCELLED;

    WindowOrder order;
    const int32_t order_rc =
        order.Build(input_table, spec, h_key_cols, device_id, need_peer, false, need_dev);
    if (order_rc != TENZZA_WIN_OK) return order_rc;

    hipStream_t stream = order.lease.stream();
    StreamSyncOnExitGuard sync_guard;
    sync_guard.Arm(stream);

    if (tenzza::runtime::IsActiveThreadCancelled()) return TENZZA_ERR_CANCELLED;

    const uint64_t cancel_handle = tenzza::runtime::GetActiveThreadCancelTokenHandle();
    const volatile uint32_t *d_abort = tenzza::runtime::GetActiveThreadCancelFlag();

    BumpAlloc ba(order.workspace, need_dev);
    auto *d_meta_flags = ba.Alloc<MetaFlagsPair>(1u);
    auto *d_out_valid_flags = all_valid_out ? nullptr : ba.Alloc<uint8_t>(n_sz);
    void *d_temp = ba.AllocBytes(temp_alloc);
    auto *d_win_lo = uses_frame_bounds ? ba.Alloc<uint32_t>(n_sz) : nullptr;
    auto *d_win_hi = uses_frame_bounds ? ba.Alloc<uint32_t>(n_sz) : nullptr;
    auto *d_nn_flag = need_nonnull_index ? ba.Alloc<uint32_t>(n_sz + 1u) : nullptr;
    auto *d_nn_excl = need_nonnull_index ? ba.Alloc<uint32_t>(n_sz + 1u) : nullptr;
    auto *d_nn_pos = need_nonnull_index ? ba.Alloc<uint32_t>(n_sz) : nullptr;
    auto *d_cnt_inc = use_count_prefix ? ba.Alloc<uint64_t>(n_sz) : nullptr;
    auto *d_i128_inc = use_i128_prefix ? ba.Alloc<I128SumState>(n_sz) : nullptr;
    auto *d_interval_inc = use_interval_prefix ? ba.Alloc<IntervalPrefix>(n_sz) : nullptr;
    void *d_seg_nodes =
        use_segtree ? ba.AllocBytes(static_cast<size_t>(seg_meta.total_nodes) * seg_elem_sz)
                    : nullptr;
    auto *d_src_row_ids = out_is_varchar ? ba.Alloc<uint32_t>(n_sz) : nullptr;
    auto *d_vlen = out_is_varchar ? ba.Alloc<uint32_t>(n_sz + 1u) : nullptr;
    auto *d_vmeta = out_is_varchar ? ba.Alloc<VarcharGatherMeta>(1u) : nullptr;

    if (!d_meta_flags || (!all_valid_out && !d_out_valid_flags) || !d_temp ||
        (uses_frame_bounds && (!d_win_lo || !d_win_hi)) ||
        (need_nonnull_index && (!d_nn_flag || !d_nn_excl || !d_nn_pos)) ||
        (use_count_prefix && !d_cnt_inc) || (use_i128_prefix && !d_i128_inc) ||
        (use_interval_prefix && !d_interval_inc) || (use_segtree && !d_seg_nodes) ||
        (out_is_varchar && (!d_src_row_ids || !d_vlen || !d_vmeta))) {
        return TENZZA_WIN_ERR_DEVICE_ALLOC;
    }

    if (HipFail(hipMemsetAsync(d_meta_flags, 0, sizeof(MetaFlagsPair), stream))) {
        return TENZZA_WIN_ERR_KERNEL_LAUNCH;
    }

    const uint32_t grid = GridBlocksFor(n);

    // Phase 1: Precompute exact [win_lo, win_hi) bounds for frame-dependent window functions.
    if (uses_frame_bounds) {
        const WinDeviceCol ord_col =
            (spec->num_order_keys > 0u) ? h_key_cols[spec->num_partition_keys] : WinDeviceCol{};
        const uint8_t ord_desc =
            (spec->num_order_keys > 0u && (spec->order_flags[0] & TENZZA_ORDER_DESC) != 0u) ? 1u
                                                                                            : 0u;
        const uint8_t ord_nulls_last =
            (spec->num_order_keys > 0u && (spec->order_flags[0] & TENZZA_ORDER_NULLS_LAST) != 0u)
                ? 1u
                : 0u;
        ComputeGeneralFrameBoundsKernel<<<grid, kBlockThreads, 0, stream>>>(
            cfg, ord_col, ord_desc, ord_nulls_last, order.rows, order.parts, order.part_starts,
            order.peers, order.peer_starts, n, d_win_lo, d_win_hi, d_abort);
        if (HipFail(hipGetLastError())) return TENZZA_WIN_ERR_KERNEL_LAUNCH;
    }

    // Phase 2: Build O(N) dense non-null index when IGNORE NULLS is active.
    if (need_nonnull_index) {
        if (tenzza::runtime::IsActiveThreadCancelled()) return TENZZA_ERR_CANCELLED;
        const int32_t nrc = BuildNonNullIndex(
            order.rows, val_col, use_payload_mask_for_nn ? cfg.d_filter_bits : nullptr,
            use_payload_mask_for_nn, n, d_nn_flag, d_nn_excl, d_nn_pos, d_temp, temp_alloc, stream,
            d_abort);
        if (nrc != TENZZA_WIN_OK) return nrc;
    }

    if (tenzza::runtime::IsActiveThreadCancelled()) return TENZZA_ERR_CANCELLED;

    // Phase 3: Evaluate window function.
    if (fn == TENZZA_WIN_ROW_NUMBER || fn == TENZZA_WIN_RANK || fn == TENZZA_WIN_DENSE_RANK) {
        EvalRankGeneralKernel<<<grid, kBlockThreads, 0, stream>>>(
            fn, order.rows, order.parts, order.peers, order.part_starts, order.peer_starts, n,
            dst_out->dtype, dst_out->d_data, d_abort);
        if (HipFail(hipGetLastError())) return TENZZA_WIN_ERR_KERNEL_LAUNCH;
    } else if (IsRelativeRank(fn)) {
        EvalRelativeRankGeneralKernel<<<grid, kBlockThreads, 0, stream>>>(
            fn == TENZZA_WIN_CUME_DIST, n, order.rows, order.parts, order.part_starts, order.peers,
            order.peer_starts, static_cast<double *>(dst_out->d_data), d_abort);
        if (HipFail(hipGetLastError())) return TENZZA_WIN_ERR_KERNEL_LAUNCH;
    } else if (fn == TENZZA_WIN_NTILE) {
        EvalNtileGeneralKernel<<<grid, kBlockThreads, 0, stream>>>(
            val_col, n, order.rows, order.parts, order.part_starts,
            static_cast<int64_t *>(dst_out->d_data), d_out_valid_flags, &d_meta_flags->err_status,
            d_abort);
        if (HipFail(hipGetLastError())) return TENZZA_WIN_ERR_KERNEL_LAUNCH;
    } else if (offset_rows) {
        EvalOffsetRowsGeneralKernel<<<grid, kBlockThreads, 0, stream>>>(
            fn == TENZZA_WIN_LEAD_ROW_ID, need_nonnull_index, order.rows, order.parts,
            order.part_starts, d_nn_excl, d_nn_pos, val_col, n,
            static_cast<int32_t *>(dst_out->d_data), &d_meta_flags->err_status, d_abort);
        if (HipFail(hipGetLastError())) return TENZZA_WIN_ERR_KERNEL_LAUNCH;
    } else if (fn == TENZZA_WIN_LAG || fn == TENZZA_WIN_LEAD) {
        if (out_is_varchar) {
            EvalLagLeadVarcharIdsGeneralKernel<<<grid, kBlockThreads, 0, stream>>>(
                fn == TENZZA_WIN_LEAD, spec->lag_lead_offset, need_nonnull_index, order.rows,
                order.parts, order.part_starts, d_nn_excl, d_nn_pos, n, d_src_row_ids,
                d_out_valid_flags, d_abort);
            if (HipFail(hipGetLastError())) return TENZZA_WIN_ERR_KERNEL_LAUNCH;
            return GatherVarcharGeneralToDstOut(val_col, d_src_row_ids, d_out_valid_flags, n,
                                                d_vlen, d_vmeta, d_temp, temp_alloc,
                                                order.host_scalar, dst_out, stream, cancel_handle,
                                                d_abort, sync_guard);
        }
        EvalLagLeadFixedGeneralKernel<<<grid, kBlockThreads, 0, stream>>>(
            fn == TENZZA_WIN_LEAD, spec->lag_lead_offset, spec->has_default_value,
            spec->default_i64_or_bits, need_nonnull_index, order.rows, order.parts,
            order.part_starts, d_nn_excl, d_nn_pos, val_col, n, dst_out->d_data, d_out_valid_flags,
            d_abort);
        if (HipFail(hipGetLastError())) return TENZZA_WIN_ERR_KERNEL_LAUNCH;
    } else if (fn == TENZZA_WIN_FIRST_VALUE || fn == TENZZA_WIN_LAST_VALUE) {
        const bool is_last = (fn == TENZZA_WIN_LAST_VALUE);
        if (out_is_varchar) {
            EvalFirstLastVarcharIdsGeneralKernel<<<grid, kBlockThreads, 0, stream>>>(
                is_last, need_nonnull_index, cfg.exclude_kind, order.rows, order.parts,
                order.part_starts, order.peers, order.peer_starts, d_win_lo, d_win_hi, d_nn_excl,
                d_nn_pos, n, d_src_row_ids, d_out_valid_flags, d_abort);
            if (HipFail(hipGetLastError())) return TENZZA_WIN_ERR_KERNEL_LAUNCH;
            return GatherVarcharGeneralToDstOut(val_col, d_src_row_ids, d_out_valid_flags, n,
                                                d_vlen, d_vmeta, d_temp, temp_alloc,
                                                order.host_scalar, dst_out, stream, cancel_handle,
                                                d_abort, sync_guard);
        }
        EvalFirstLastFixedGeneralKernel<<<grid, kBlockThreads, 0, stream>>>(
            is_last, need_nonnull_index, cfg.exclude_kind, order.rows, order.parts,
            order.part_starts, order.peers, order.peer_starts, d_win_lo, d_win_hi, d_nn_excl,
            d_nn_pos, val_col, n, dst_out->d_data, d_out_valid_flags, d_abort);
        if (HipFail(hipGetLastError())) return TENZZA_WIN_ERR_KERNEL_LAUNCH;
    } else if (fn == TENZZA_WIN_NTH_ROW_ID) {
        EvalNthRowGeneralKernel<<<grid, kBlockThreads, 0, stream>>>(
            need_nonnull_index, cfg.exclude_kind, order.rows, order.parts, order.part_starts,
            order.peers, order.peer_starts, d_win_lo, d_win_hi, d_nn_excl, d_nn_pos, val_col, n,
            static_cast<int32_t *>(dst_out->d_data), d_abort);
        if (HipFail(hipGetLastError())) return TENZZA_WIN_ERR_KERNEL_LAUNCH;
    } else if ((fn == TENZZA_WIN_COUNT_STAR || fn == TENZZA_WIN_COUNT) && !use_count_prefix) {
        EvalCountStarGeneralKernel<<<grid, kBlockThreads, 0, stream>>>(
            cfg.exclude_kind, order.rows, order.parts, order.part_starts, order.peers,
            order.peer_starts, d_win_lo, d_win_hi, n, dst_out->dtype, dst_out->d_data, d_abort);
        if (HipFail(hipGetLastError())) return TENZZA_WIN_ERR_KERNEL_LAUNCH;
    } else if (use_count_prefix) {
        PrepCountGeneralKernel<<<grid, kBlockThreads, 0, stream>>>(
            order.rows, val_col, fn == TENZZA_WIN_COUNT, d_agg_filter, n, d_cnt_inc, d_abort);
        if (HipFail(hipGetLastError())) return TENZZA_WIN_ERR_KERNEL_LAUNCH;
        size_t avail = temp_alloc;
        if (HipFail(tenzza::runtime::prim::InclusiveScanByKey(
                d_temp, avail, order.parts, d_cnt_inc, d_cnt_inc, PlusU64Op{}, n_sz, stream))) {
            return TENZZA_WIN_ERR_KERNEL_LAUNCH;
        }
        EvalCountPrefixGeneralKernel<<<grid, kBlockThreads, 0, stream>>>(
            cfg.exclude_kind, order.rows, order.parts, order.part_starts, order.peers,
            order.peer_starts, d_win_lo, d_win_hi, d_cnt_inc, n, dst_out->dtype, dst_out->d_data,
            d_abort);
        if (HipFail(hipGetLastError())) return TENZZA_WIN_ERR_KERNEL_LAUNCH;
    } else if (use_i128_prefix) {
        PrepI128GeneralKernel<<<grid, kBlockThreads, 0, stream>>>(
            order.rows, val_col, d_agg_filter, n, static_cast<uint64_t>(kI64Max) / n,
            fn == TENZZA_WIN_AVG_TIME_TZ, d_i128_inc, d_abort);
        if (HipFail(hipGetLastError())) return TENZZA_WIN_ERR_KERNEL_LAUNCH;
        size_t avail = temp_alloc;
        if (HipFail(tenzza::runtime::prim::InclusiveScanByKey(
                d_temp, avail, order.parts, d_i128_inc, d_i128_inc, PlusI128SumOp{}, n_sz,
                stream))) {
            return TENZZA_WIN_ERR_KERNEL_LAUNCH;
        }
        if (val_col.dtype == TENZZA_DTYPE_I128) {
            EvalI128GeneralKernel<true><<<grid, kBlockThreads, 0, stream>>>(
                fn, cfg.exclude_kind, order.rows, order.parts, order.part_starts, order.peers,
                order.peer_starts, d_win_lo, d_win_hi, d_i128_inc, n, dst_out->dtype,
                dst_out->d_data, d_out_valid_flags, &d_meta_flags->err_status, d_abort);
        } else {
            EvalI128GeneralKernel<false><<<grid, kBlockThreads, 0, stream>>>(
                fn, cfg.exclude_kind, order.rows, order.parts, order.part_starts, order.peers,
                order.peer_starts, d_win_lo, d_win_hi, d_i128_inc, n, dst_out->dtype,
                dst_out->d_data, d_out_valid_flags, &d_meta_flags->err_status, d_abort);
        }
        if (HipFail(hipGetLastError())) return TENZZA_WIN_ERR_KERNEL_LAUNCH;
    } else if (use_interval_prefix) {
        PrepIntervalGeneralKernel<<<grid, kBlockThreads, 0, stream>>>(
            order.rows, val_col, d_agg_filter, n, INT32_MAX / static_cast<int64_t>(n),
            kI64Max / static_cast<int64_t>(n), d_interval_inc, d_abort);
        if (HipFail(hipGetLastError())) return TENZZA_WIN_ERR_KERNEL_LAUNCH;
        size_t avail = temp_alloc;
        if (HipFail(tenzza::runtime::prim::InclusiveScanByKey(
                d_temp, avail, order.parts, d_interval_inc, d_interval_inc, AddIntervalPrefix{},
                n_sz, stream))) {
            return TENZZA_WIN_ERR_KERNEL_LAUNCH;
        }
        EvalIntervalGeneralKernel<<<grid, kBlockThreads, 0, stream>>>(
            cfg.exclude_kind, order.rows, order.parts, order.part_starts, order.peers,
            order.peer_starts, d_win_lo, d_win_hi, d_interval_inc, n,
            static_cast<TenzzaI128 *>(dst_out->d_data), d_out_valid_flags,
            &d_meta_flags->err_status, d_abort);
        if (HipFail(hipGetLastError())) return TENZZA_WIN_ERR_KERNEL_LAUNCH;
    } else if (use_float_segtree) {
        auto *nodes = static_cast<FloatSumState *>(d_seg_nodes);
        PrepFloatSegTreeKernel<<<grid, kBlockThreads, 0, stream>>>(
            order.rows, val_col, d_agg_filter, n, nodes, d_abort);
        if (HipFail(hipGetLastError())) return TENZZA_WIN_ERR_KERNEL_LAUNCH;
        const int32_t brc = BuildSegTree(nodes, seg_meta, SafePlusFloatSumOp{}, stream, d_abort);
        if (brc != TENZZA_WIN_OK) return brc;
        EvalFloatSegTreeKernel<<<grid, kBlockThreads, 0, stream>>>(
            fn == TENZZA_WIN_AVG, cfg.exclude_kind, order.rows, order.parts, order.part_starts,
            order.peers, order.peer_starts, d_win_lo, d_win_hi, nodes, seg_meta, n, dst_out->dtype,
            dst_out->d_data, d_out_valid_flags, d_abort);
        if (HipFail(hipGetLastError())) return TENZZA_WIN_ERR_KERNEL_LAUNCH;
    } else if (is_minmax && (out_is_varchar || extreme_rows)) {
        const bool is_max = (fn == TENZZA_WIN_MAX || fn == TENZZA_WIN_MAX_ROW_ID);
        RowExtremumOp op{val_col, static_cast<uint8_t>(is_max), {0u, 0u, 0u}};
        auto *nodes = static_cast<uint32_t *>(d_seg_nodes);
        auto *ids = extreme_rows ? static_cast<uint32_t *>(dst_out->d_data) : d_src_row_ids;
        PrepMinMaxRowsSegTreeKernel<<<grid, kBlockThreads, 0, stream>>>(
            order.rows, val_col, d_agg_filter, n, nodes, d_abort);
        if (HipFail(hipGetLastError())) return TENZZA_WIN_ERR_KERNEL_LAUNCH;
        const int32_t brc = BuildSegTree(nodes, seg_meta, op, stream, d_abort);
        if (brc != TENZZA_WIN_OK) return brc;
        EvalMinMaxRowsSegTreeKernel<<<grid, kBlockThreads, 0, stream>>>(
            cfg.exclude_kind, order.rows, order.parts, order.part_starts, order.peers,
            order.peer_starts, d_win_lo, d_win_hi, nodes, seg_meta, n, ids, d_out_valid_flags, op,
            d_abort);
        if (HipFail(hipGetLastError())) return TENZZA_WIN_ERR_KERNEL_LAUNCH;
        if (out_is_varchar) {
            return GatherVarcharGeneralToDstOut(val_col, ids, d_out_valid_flags, n, d_vlen, d_vmeta,
                                                d_temp, temp_alloc, order.host_scalar, dst_out,
                                                stream, cancel_handle, d_abort, sync_guard);
        }
    } else if (is_minmax && val_col.dtype == TENZZA_DTYPE_I128) {
        const bool is_max = (fn == TENZZA_WIN_MAX);
        auto *nodes = static_cast<ValidState<TenzzaI128> *>(d_seg_nodes);
        PrepMinMaxI128SegTreeKernel<<<grid, kBlockThreads, 0, stream>>>(
            order.rows, val_col, d_agg_filter, n, nodes, d_abort);
        if (HipFail(hipGetLastError())) return TENZZA_WIN_ERR_KERNEL_LAUNCH;
        if (is_max) {
            const int32_t brc = BuildSegTree(nodes, seg_meta, MaxI128ValidOp{}, stream, d_abort);
            if (brc != TENZZA_WIN_OK) return brc;
            EvalMinMaxI128SegTreeKernel<<<grid, kBlockThreads, 0, stream>>>(
                cfg.exclude_kind, order.rows, order.parts, order.part_starts, order.peers,
                order.peer_starts, d_win_lo, d_win_hi, nodes, seg_meta, n, dst_out->d_data,
                d_out_valid_flags, MaxI128ValidOp{}, d_abort);
        } else {
            const int32_t brc = BuildSegTree(nodes, seg_meta, MinI128ValidOp{}, stream, d_abort);
            if (brc != TENZZA_WIN_OK) return brc;
            EvalMinMaxI128SegTreeKernel<<<grid, kBlockThreads, 0, stream>>>(
                cfg.exclude_kind, order.rows, order.parts, order.part_starts, order.peers,
                order.peer_starts, d_win_lo, d_win_hi, nodes, seg_meta, n, dst_out->d_data,
                d_out_valid_flags, MinI128ValidOp{}, d_abort);
        }
        if (HipFail(hipGetLastError())) return TENZZA_WIN_ERR_KERNEL_LAUNCH;
    } else if (is_minmax) {
        const bool is_max = (fn == TENZZA_WIN_MAX);
        auto *nodes = static_cast<ValidState<uint64_t> *>(d_seg_nodes);
        PrepMinMaxU64SegTreeKernel<<<grid, kBlockThreads, 0, stream>>>(
            order.rows, val_col, d_agg_filter, n, nodes, d_abort);
        if (HipFail(hipGetLastError())) return TENZZA_WIN_ERR_KERNEL_LAUNCH;
        tenzza::runtime::StreamScopedDeviceBuf tree_offs;
        if (order.num_part_keys > 0u &&
            (dst_out->dtype == TENZZA_DTYPE_F32 || dst_out->dtype == TENZZA_DTYPE_F64)) {
            const int32_t trc = tenzza::window::ext::ComputeDuckDbPartTreeOffsetsHost(
                order.d_keys, order.num_part_keys, order.rows, order.parts, order.part_starts, n,
                tree_offs, stream, device_id);
            if (trc != TENZZA_WIN_OK) return trc;
        }
        if (is_max) {
            const int32_t brc = BuildSegTree(nodes, seg_meta, MaxU64ValidOp{}, stream, d_abort);
            if (brc != TENZZA_WIN_OK) return brc;
            EvalMinMaxU64SegTreeKernel<<<grid, kBlockThreads, 0, stream>>>(
                cfg.exclude_kind, order.rows, order.parts, order.part_starts, order.peers,
                order.peer_starts, tree_offs.As<uint32_t>(), d_win_lo, d_win_hi, nodes, seg_meta, n,
                dst_out->dtype, dst_out->d_data, d_out_valid_flags, MaxU64ValidOp{}, d_abort);
        } else {
            const int32_t brc = BuildSegTree(nodes, seg_meta, MinU64ValidOp{}, stream, d_abort);
            if (brc != TENZZA_WIN_OK) return brc;
            EvalMinMaxU64SegTreeKernel<<<grid, kBlockThreads, 0, stream>>>(
                cfg.exclude_kind, order.rows, order.parts, order.part_starts, order.peers,
                order.peer_starts, tree_offs.As<uint32_t>(), d_win_lo, d_win_hi, nodes, seg_meta, n,
                dst_out->dtype, dst_out->d_data, d_out_valid_flags, MinU64ValidOp{}, d_abort);
        }
        if (HipFail(hipGetLastError())) return TENZZA_WIN_ERR_KERNEL_LAUNCH;
    } else {
        return TENZZA_WIN_ERR_UNSUPPORTED_OP;
    }

    // Phase 4: Pack validity bitmask, check error flags, and cooperatively synchronize.
    if (all_valid_out) {
        if (dst_out->d_valid_bits != nullptr) {
            FillAllValidGeneralKernel<<<GridBlocksFor(NumBitmaskWords(n)), kBlockThreads, 0,
                                        stream>>>(dst_out->d_valid_bits, n);
            if (HipFail(hipGetLastError())) return TENZZA_WIN_ERR_KERNEL_LAUNCH;
        }
        if (offset_rows) {
            MetaFlagsPair h_flags{};
            const int32_t crc = CopyScalarToHostCooperative(stream, d_meta_flags, order.host_scalar,
                                                            cancel_handle, h_flags);
            if (crc != TENZZA_WIN_OK) return crc;
            sync_guard.Disarm();
            if ((h_flags.err_status & kGenErrOffsetOverflow) != 0u) {
                return TENZZA_WIN_ERR_OFFSET_OVERFLOW;
            }
        } else {
            const int32_t src = SyncStreamCooperative(stream, cancel_handle);
            if (src != TENZZA_WIN_OK) return src;
            sync_guard.Disarm();
        }
        dst_out->row_count = n;
        dst_out->has_nulls = 0u;
        return TENZZA_WIN_OK;
    }

    PackGeneralValidBitmaskKernel<<<GridBlocksFor(NumBitmaskWords(n)), kBlockThreads, 0, stream>>>(
        d_out_valid_flags, n, dst_out->d_valid_bits, &d_meta_flags->any_null);
    if (HipFail(hipGetLastError())) return TENZZA_WIN_ERR_KERNEL_LAUNCH;

    MetaFlagsPair h_flags{};
    const int32_t crc = CopyScalarToHostCooperative(stream, d_meta_flags, order.host_scalar,
                                                    cancel_handle, h_flags);
    if (crc != TENZZA_WIN_OK) return crc;
    sync_guard.Disarm();

    if ((h_flags.err_status & kGenErrBucketCount) != 0u) return TENZZA_WIN_ERR_BUCKET_COUNT;
    if ((h_flags.err_status & kGenErrOverflow) != 0u) {
        return use_interval_prefix ? TENZZA_WIN_ERR_INTERVAL_OVERFLOW : TENZZA_WIN_ERR_OVERFLOW;
    }
    if ((h_flags.err_status & kGenErrOffsetOverflow) != 0u) return TENZZA_WIN_ERR_OFFSET_OVERFLOW;

    dst_out->row_count = n;
    dst_out->has_nulls = (h_flags.any_null != 0u) ? 1u : 0u;
    return TENZZA_WIN_OK;
}

} // namespace tenzza::window::general

extern "C" int32_t tenzza_window_eval_general(
    const TenzzaTableDesc *input_table, const TenzzaWindowSpec *spec,
    const TenzzaWindowExtFrameSpec *ext_frame, TenzzaColumnView *dst_out, int32_t device_id) {
    try {
        return tenzza::window::general::EvalWindowGeneral(input_table, spec, ext_frame, dst_out,
                                                          device_id);
    } catch (const std::bad_alloc &) {
        return TENZZA_WIN_ERR_DEVICE_ALLOC;
    }
}
