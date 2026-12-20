// SPDX-License-Identifier: Apache-2.0
// Included by the bounded window TU after its kernel definitions. Resolve and
// pin every input before acquiring the common sort/evaluation arena.
#pragma once

namespace tqex_tcr_win_ext {
namespace {

struct FramePrefix {
    enum Kind { NONE, COUNT, INTEGER, TIMETZ, FLOATING, INTERVAL };
    Kind kind = NONE;
    uint32_t column = 0;
    const void *data = nullptr;

    bool Reuse(Kind next, uint32_t index, const void *ptr) {
        const bool same = kind == next && column == index && data == ptr;
        *this = FramePrefix{next, index, ptr};
        return same;
    }
};

struct PreparedFrame {
    TqexTcrWindowBoundedFrameSpec bounds{};
    WinDeviceCol val_col{};
    int32_t fn = 0;
    bool offset_rows = false, extreme_rows = false, out_is_varchar = false;
    bool need_peer = false, use_i128_prefix = false, use_i64_fast_sum = false;
    bool use_i64_valid_fast_sum = false, use_interval_prefix = false;
    bool use_float_prefix = false, is_minmax = false, use_rmq = false, count_values = false;
    uint64_t rmq_blocks = 0;
    uint32_t rmq_levels = 0;
    size_t rmq_elem_sz = 0, rmq_st_count = 0, temp_alloc = 0, need_dev = 0;

    int32_t Prepare(const TqexTcrTableDesc *input_table, const TqexTcrWindowSpec *spec,
                    const TqexTcrWindowBoundedFrameSpec *bounds_or_null, TqexTcrColumnView *dst_out,
                    int32_t device_id, WinDeviceCol *h_key_cols, std::vector<std::shared_ptr<void>> &pins);
    int32_t Evaluate(const TqexTcrWindowSpec *spec, uint64_t n, TqexTcrColumnView *dst_out,
                     const WindowOrder &order, FramePrefix &prefix) const;
};

int32_t PreparedFrame::Prepare(const TqexTcrTableDesc *input_table, const TqexTcrWindowSpec *spec,
                               const TqexTcrWindowBoundedFrameSpec *bounds_or_null, TqexTcrColumnView *dst_out,
                               int32_t device_id, WinDeviceCol *h_key_cols, std::vector<std::shared_ptr<void>> &pins) {
    // 1. Mandatory fail-closed checks FIRST.
    if (spec->collation_is_non_binary != 0u) return TQEX_TCR_RA_ERR_NON_BINARY_COLLATION;
    if (spec->has_exclude_clause != 0u || spec->ignore_nulls != 0u ||
        spec->has_filter_clause != 0u || spec->frame_kind == TQEX_WIN_FRAME_UNSUPPORTED ||
        spec->frame_kind < TQEX_WIN_FRAME_FULL_PARTITION ||
        spec->frame_kind > TQEX_WIN_FRAME_ROWS_BOUNDED) {
        return TQEX_TCR_RA_ERR_UNSUPPORTED_FRAME;
    }

    if (spec->frame_kind == TQEX_WIN_FRAME_ROWS_BOUNDED) {
        if (!bounds_or_null) return TQEX_TCR_RA_ERR_INVALID_ARG;
        if (bounds_or_null->start_kind < TQEX_WIN_BOUND_UNBOUNDED_PRECEDING ||
            bounds_or_null->start_kind > TQEX_WIN_BOUND_UNBOUNDED_FOLLOWING ||
            bounds_or_null->end_kind < TQEX_WIN_BOUND_UNBOUNDED_PRECEDING ||
            bounds_or_null->end_kind > TQEX_WIN_BOUND_UNBOUNDED_FOLLOWING ||
            bounds_or_null->start_offset < 0LL || bounds_or_null->end_offset < 0LL) {
            return TQEX_TCR_RA_ERR_INVALID_ARG;
        }
        bounds = *bounds_or_null;
    }

    fn = spec->func_kind;
    offset_rows = fn == TQEX_WIN_LAG_ROW_ID || fn == TQEX_WIN_LEAD_ROW_ID;
    extreme_rows = fn == TQEX_WIN_MIN_ROW_ID || fn == TQEX_WIN_MAX_ROW_ID;
    if (fn < TQEX_WIN_ROW_NUMBER || fn > TQEX_WIN_NTH_ROW_ID) {
        return TQEX_TCR_RA_ERR_UNSUPPORTED_OP;
    }
    if (spec->num_partition_keys > TQEX_TCR_RA_MAX_KEYS ||
        spec->num_order_keys > TQEX_TCR_RA_MAX_KEYS) {
        return TQEX_TCR_RA_ERR_INVALID_ARG;
    }
    if (input_table->num_cols > 0u && !input_table->cols) return TQEX_TCR_RA_ERR_INVALID_ARG;
    if (dst_out->storage_kind != TQEX_TCR_STORAGE_FLAT || !IsValidDType(dst_out->dtype)) {
        return TQEX_TCR_RA_ERR_INVALID_ARG;
    }

    const uint64_t n = input_table->row_count;
    if (h_key_cols) {
        const int32_t dev_rc = ValidateDevice(device_id);
        if (dev_rc != TQEX_TCR_RA_OK) return dev_rc;

        for (uint32_t k = 0u; k < spec->num_partition_keys; ++k) {
            const uint32_t ci = spec->partition_col_idxs[k];
            if (ci >= input_table->num_cols) return TQEX_TCR_RA_ERR_INVALID_ARG;
            const int32_t vrc = ResolveWinCol(input_table->cols[ci], n, device_id, pins, h_key_cols[k]);
            if (vrc != TQEX_TCR_RA_OK) return vrc;
        }
        for (uint32_t k = 0u; k < spec->num_order_keys; ++k) {
            const uint32_t ci = spec->order_col_idxs[k];
            if (ci >= input_table->num_cols || (spec->order_flags[k] & ~kValidOrderMask) != 0u) {
                return TQEX_TCR_RA_ERR_INVALID_ARG;
            }
            const int32_t vrc = ResolveWinCol(input_table->cols[ci], n, device_id, pins,
                                              h_key_cols[spec->num_partition_keys + k]);
            if (vrc != TQEX_TCR_RA_OK) return vrc;
        }
    }

    const bool needs_val = NeedsWindowValue(fn);
    if (needs_val) {
        if (spec->value_col_idx >= input_table->num_cols) return TQEX_TCR_RA_ERR_INVALID_ARG;
        const int32_t vrc =
            ResolveWinCol(input_table->cols[spec->value_col_idx], n, device_id, pins, val_col);
        if (vrc != TQEX_TCR_RA_OK) return vrc;
    }

    switch (fn) {
    case TQEX_WIN_PERCENT_RANK:
    case TQEX_WIN_CUME_DIST:
        if (dst_out->dtype != TQEX_TCR_F64) return TQEX_TCR_RA_ERR_UNSUPPORTED_OP;
        break;
    case TQEX_WIN_NTILE:
    case TQEX_WIN_AVG_TIME_TZ:
        if (val_col.dtype != TQEX_TCR_I64 || dst_out->dtype != TQEX_TCR_I64)
            return TQEX_TCR_RA_ERR_UNSUPPORTED_OP;
        break;
    case TQEX_WIN_AVG_INTERVAL:
        if (val_col.dtype != TQEX_TCR_I128 || dst_out->dtype != TQEX_TCR_I128)
            return TQEX_TCR_RA_ERR_UNSUPPORTED_OP;
        break;
    case TQEX_WIN_LAG_ROW_ID:
    case TQEX_WIN_LEAD_ROW_ID:
    case TQEX_WIN_NTH_ROW_ID:
    case TQEX_WIN_MIN_ROW_ID:
    case TQEX_WIN_MAX_ROW_ID:
        if (dst_out->dtype != TQEX_TCR_I32 || n > static_cast<uint64_t>(INT32_MAX) ||
            (!extreme_rows && val_col.dtype != TQEX_TCR_I64))
            return TQEX_TCR_RA_ERR_UNSUPPORTED_OP;
        break;
    case TQEX_WIN_ROW_NUMBER:
    case TQEX_WIN_RANK:
    case TQEX_WIN_DENSE_RANK:
    case TQEX_WIN_COUNT:
    case TQEX_WIN_COUNT_STAR:
        if (!IsIntOutDType(dst_out->dtype)) return TQEX_TCR_RA_ERR_UNSUPPORTED_OP;
        break;
    case TQEX_WIN_LAG:
    case TQEX_WIN_LEAD:
        if (dst_out->dtype != val_col.dtype) return TQEX_TCR_RA_ERR_UNSUPPORTED_OP;
        if (val_col.dtype == TQEX_TCR_VARCHAR && spec->has_default_value != 0u) {
            return TQEX_TCR_RA_ERR_UNSUPPORTED_OP;
        }
        break;
    case TQEX_WIN_FIRST_VALUE:
    case TQEX_WIN_LAST_VALUE:
    case TQEX_WIN_MIN:
    case TQEX_WIN_MAX:
        if (dst_out->dtype != val_col.dtype) return TQEX_TCR_RA_ERR_UNSUPPORTED_OP;
        break;
    case TQEX_WIN_SUM_I128:
        if (!IsIntLikeDType(val_col.dtype) || dst_out->dtype != TQEX_TCR_I128) {
            return TQEX_TCR_RA_ERR_UNSUPPORTED_OP;
        }
        break;
    case TQEX_WIN_SUM_F64:
    case TQEX_WIN_AVG:
        if (IsDiscreteAverage(fn, val_col.dtype, dst_out->dtype)) break;
        if (!IsNumericDType(val_col.dtype) ||
            (dst_out->dtype != TQEX_TCR_F64 && dst_out->dtype != TQEX_TCR_F32)) {
            return TQEX_TCR_RA_ERR_UNSUPPORTED_OP;
        }
        break;
    default:
        return TQEX_TCR_RA_ERR_UNSUPPORTED_OP;
    }

    if (n == 0ULL) {
        if (dst_out->dtype == TQEX_TCR_VARCHAR) {
            if (dst_out->offsets != nullptr) {
                if (HipFail(hipMemset(dst_out->offsets, 0, sizeof(uint32_t)))) {
                    return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
                }
            }
            dst_out->byte_count = 0ULL;
        }
        dst_out->row_count = 0ULL;
        dst_out->has_nulls = 0u;
        return TQEX_TCR_RA_OK;
    }

    if (n > kMaxU32) return TQEX_TCR_RA_ERR_INVALID_ARG;
    if (fn == TQEX_WIN_LAG && spec->lag_lead_offset == INT64_MIN)
        return TQEX_TCR_RA_ERR_OFFSET_OVERFLOW;
    out_is_varchar = (dst_out->dtype == TQEX_TCR_VARCHAR);
    if (out_is_varchar) {
        if (!dst_out->offsets) return TQEX_TCR_RA_ERR_INVALID_ARG;
    } else if (!dst_out->data) {
        return TQEX_TCR_RA_ERR_INVALID_ARG;
    }

    // Size only the requested frame evaluator. Its scratch aliases sort storage.
    const size_t n_sz = static_cast<size_t>(n);
    need_peer = fn == TQEX_WIN_RANK || fn == TQEX_WIN_DENSE_RANK || IsRelativeRank(fn) ||
                           (fn >= TQEX_WIN_SUM_I128 && !offset_rows && fn != TQEX_WIN_NTILE &&
                            spec->frame_kind == TQEX_WIN_FRAME_RANGE_UNBOUNDED_TO_CURRENT);
    const bool fast_i64_sum =
        IsFastRunningSumI64Eligible(*spec, bounds, val_col, dst_out->dtype, n);
    const bool col_has_null_buf =
        (val_col.valid_bits != nullptr) || (val_col.valid_u8 != nullptr);
    use_i64_fast_sum = fast_i64_sum && !col_has_null_buf;
    use_i64_valid_fast_sum = fast_i64_sum && col_has_null_buf;
    use_i128_prefix = IsIntegralSum(fn, val_col.dtype) && !fast_i64_sum;
    use_interval_prefix = fn == TQEX_WIN_AVG_INTERVAL;
    use_float_prefix =
        (fn == TQEX_WIN_SUM_F64 || fn == TQEX_WIN_AVG) && !IsIntLikeDType(val_col.dtype);
    is_minmax = fn == TQEX_WIN_MIN || fn == TQEX_WIN_MAX || extreme_rows;
    use_rmq = is_minmax && !IsSmallStaticBoundedWindow(spec->frame_kind, bounds);
    rmq_blocks = use_rmq ? ((n + kRmqBlockSize - 1ULL) >> kRmqBlockShift) : 0ULL;
    rmq_levels = use_rmq ? ComputeRmqLevels(rmq_blocks) : 0u;
    if (use_rmq) {
        if (out_is_varchar || extreme_rows) rmq_elem_sz = sizeof(uint32_t);
        else if (val_col.dtype == TQEX_TCR_I128) rmq_elem_sz = sizeof(ValidState<TqexTcrI128>);
        else rmq_elem_sz = sizeof(ValidState<uint64_t>);
    }

    size_t max_temp = kScratchAlign;
    size_t t = 0u;
    if (out_is_varchar) {
        const size_t ex_cnt = n_sz + 1u;
        if (HipFail(tqex_tcr_prim::ExclusiveSum(nullptr, t, static_cast<const uint32_t *>(nullptr),
                                                static_cast<uint32_t *>(nullptr), ex_cnt,
                                                nullptr))) {
            return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
        }
        max_temp = std::max(max_temp, t);
    }
    count_values = fn == TQEX_WIN_COUNT &&
                   (val_col.valid_bits || val_col.valid_u8 || val_col.is_flex_str);
    if (count_values) {
        t = 0u;
        if (HipFail(tqex_tcr_prim::InclusiveScanByKey(
                nullptr, t, static_cast<const uint32_t *>(nullptr),
                static_cast<const uint64_t *>(nullptr), static_cast<uint64_t *>(nullptr),
                PlusU64Op{}, n_sz, nullptr))) {
            return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
        }
        max_temp = std::max(max_temp, t);
    } else if (use_interval_prefix) {
        t = 0;
        if (HipFail(tqex_tcr_prim::InclusiveScanByKey(
                nullptr, t, static_cast<const uint32_t *>(nullptr),
                static_cast<const IntervalPrefix *>(nullptr), static_cast<IntervalPrefix *>(nullptr),
                AddIntervalPrefix{}, n_sz, nullptr)))
            return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
        max_temp = std::max(max_temp, t);
    } else if (use_i64_fast_sum) {
        t = 0u;
        if (HipFail(tqex_tcr_prim::InclusiveScanByKey(
                nullptr, t, static_cast<const uint32_t *>(nullptr),
                static_cast<const int64_t *>(nullptr), static_cast<int64_t *>(nullptr),
                PlusI64Op{}, n_sz, nullptr))) {
            return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
        }
        max_temp = std::max(max_temp, t);
    } else if (use_i64_valid_fast_sum) {
        t = 0u;
        if (HipFail(tqex_tcr_prim::InclusiveScanByKey(
                nullptr, t, static_cast<const uint32_t *>(nullptr),
                static_cast<const I64SumValidState *>(nullptr),
                static_cast<I64SumValidState *>(nullptr), PlusI64SumValidOp{}, n_sz, nullptr))) {
            return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
        }
        max_temp = std::max(max_temp, t);
    } else if (use_i128_prefix) {
        t = 0u;
        if (HipFail(tqex_tcr_prim::InclusiveScanByKey(
                nullptr, t, static_cast<const uint32_t *>(nullptr),
                static_cast<const I128SumState *>(nullptr), static_cast<I128SumState *>(nullptr),
                PlusI128SumOp{}, n_sz, nullptr))) {
            return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
        }
        max_temp = std::max(max_temp, t);
    } else if (use_float_prefix) {
        t = 0u;
        if (HipFail(tqex_tcr_prim::InclusiveScanByKey(
                nullptr, t, static_cast<const uint32_t *>(nullptr),
                static_cast<const FloatSumState *>(nullptr), static_cast<FloatSumState *>(nullptr),
                PlusFloatSumOp{}, n_sz, nullptr))) {
            return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
        }
        max_temp = std::max(max_temp, t);
    }

    temp_alloc = AlignUp(max_temp + kTempHeadroomBytes);
    rmq_st_count =
        use_rmq ? (static_cast<size_t>(rmq_levels) * static_cast<size_t>(rmq_blocks)) : 0u;
    if ((!use_i64_fast_sum && !AddRegion(need_dev, n_sz, sizeof(uint8_t))) ||
        !AddRegion(need_dev, 1u, sizeof(uint32_t)) ||
        !AddRegion(need_dev, temp_alloc, 1u) ||
        (count_values && !AddRegion(need_dev, n_sz, sizeof(uint64_t))) ||
        (use_interval_prefix && !AddRegion(need_dev, n_sz, sizeof(IntervalPrefix))) ||
        (use_i64_fast_sum && !AddRegion(need_dev, n_sz, sizeof(int64_t))) ||
        (use_i64_valid_fast_sum && !AddRegion(need_dev, n_sz, sizeof(I64SumValidState))) ||
        (use_i128_prefix && !AddRegion(need_dev, n_sz, sizeof(I128SumState))) ||
        (use_float_prefix && !AddRegion(need_dev, n_sz, sizeof(FloatSumState))) ||
        (use_rmq && (!AddRegion(need_dev, n_sz, rmq_elem_sz) ||
                     !AddRegion(need_dev, n_sz, rmq_elem_sz) ||
                     !AddRegion(need_dev, n_sz, rmq_elem_sz) ||
                     !AddRegion(need_dev, rmq_st_count, rmq_elem_sz))) ||
        (out_is_varchar && (!AddRegion(need_dev, n_sz, sizeof(uint32_t)) ||
                            !AddRegion(need_dev, n_sz + 1u, sizeof(uint32_t)) ||
                            !AddRegion(need_dev, 1u, sizeof(VarcharGatherMeta))))) {
        return TQEX_TCR_RA_ERR_DEVICE_ALLOC;
    }

    return TQEX_TCR_RA_OK;
}

int32_t PreparedFrame::Evaluate(const TqexTcrWindowSpec *spec, uint64_t n, TqexTcrColumnView *dst_out,
                                const WindowOrder &order, FramePrefix &prefix) const {
    const size_t n_sz = static_cast<size_t>(n);
    hipStream_t stream = order.lease.stream();
    BumpAlloc ba(order.workspace, need_dev);
    auto *d_sorted_rows = order.rows;
    auto *d_part_id = order.parts;
    auto *d_part_starts = order.part_starts;
    auto *d_peer_id = order.peers;
    auto *d_peer_starts = order.peer_starts;
    auto *d_out_valid_flags = use_i64_fast_sum ? nullptr : ba.Alloc<uint8_t>(n_sz);
    auto *d_any_null = ba.Alloc<uint32_t>(1u);
    void *d_temp = ba.AllocBytes(temp_alloc);
    // Inclusive scans overwrite their prepared values; the original input
    // column remains available for exact non-finite and overflow handling.
    auto *d_cnt_inc = count_values ? ba.Alloc<uint64_t>(n_sz) : nullptr;
    auto *d_interval = use_interval_prefix ? ba.Alloc<IntervalPrefix>(n_sz) : nullptr;
    auto *d_i64_inc = use_i64_fast_sum ? ba.Alloc<int64_t>(n_sz) : nullptr;
    auto *d_i64_valid_inc = use_i64_valid_fast_sum ? ba.Alloc<I64SumValidState>(n_sz) : nullptr;
    auto *d_i128_inc = use_i128_prefix ? ba.Alloc<I128SumState>(n_sz) : nullptr;
    auto *d_f64_inc = use_float_prefix ? ba.Alloc<FloatSumState>(n_sz) : nullptr;
    void *d_rmq_vals = use_rmq ? ba.AllocBytes(n_sz * rmq_elem_sz) : nullptr;
    void *d_rmq_pref = use_rmq ? ba.AllocBytes(n_sz * rmq_elem_sz) : nullptr;
    void *d_rmq_suff = use_rmq ? ba.AllocBytes(n_sz * rmq_elem_sz) : nullptr;
    void *d_rmq_st = use_rmq ? ba.AllocBytes(rmq_st_count * rmq_elem_sz) : nullptr;
    auto *d_src_row_ids = out_is_varchar ? ba.Alloc<uint32_t>(n_sz) : nullptr;
    auto *d_vlen = out_is_varchar ? ba.Alloc<uint32_t>(n_sz + 1u) : nullptr;
    auto *d_vmeta = out_is_varchar ? ba.Alloc<VarcharGatherMeta>(1u) : nullptr;

    if ((!use_i64_fast_sum && !d_out_valid_flags) || !d_any_null || !d_temp ||
        (count_values && !d_cnt_inc) || (use_interval_prefix && !d_interval) ||
        (use_i64_fast_sum && !d_i64_inc) || (use_i64_valid_fast_sum && !d_i64_valid_inc) ||
        (use_i128_prefix && !d_i128_inc) || (use_float_prefix && !d_f64_inc) ||
        (use_rmq && (!d_rmq_vals || !d_rmq_pref || !d_rmq_suff || !d_rmq_st)) ||
        (out_is_varchar && (!d_src_row_ids || !d_vlen || !d_vmeta))) {
        return TQEX_TCR_RA_ERR_DEVICE_ALLOC;
    }

    const uint32_t grid = GridBlocksFor(n);
    void *h_scalar = order.host_scalar;

    // RMQ and variable-width gathers reuse the prefix region. Other
    // read-only operators leave a previously computed prefix intact.
    if (use_rmq || out_is_varchar || use_i64_fast_sum || use_i64_valid_fast_sum) {
        prefix.kind = FramePrefix::NONE;
    }
    bool all_valid_out = false;
    if (IsRelativeRank(fn) || fn == TQEX_WIN_NTILE) {
        const auto rc = EvalDistributionWindow(order, fn, val_col, n, *dst_out, d_out_valid_flags, d_any_null);
        if (rc != TQEX_TCR_RA_OK) return rc;
        all_valid_out = IsRelativeRank(fn);
    } else if (fn == TQEX_WIN_NTH_ROW_ID) {
        NthRowKernel<<<grid, kBlockThreads, 0, stream>>>(
            spec->frame_kind, bounds, d_sorted_rows, d_part_id, d_part_starts, d_peer_id,
            d_peer_starts, val_col, n, static_cast<int32_t *>(dst_out->data));
        if (HipFail(hipGetLastError())) return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
        all_valid_out = true;
    } else if (offset_rows) {
        if (HipFail(hipMemsetAsync(d_any_null, 0, sizeof(uint32_t), stream)))
            return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
        SelectOffsetRowsKernel<<<grid, kBlockThreads, 0, stream>>>(
            fn == TQEX_WIN_LEAD_ROW_ID, d_sorted_rows, d_part_id, d_part_starts, val_col,
            n, static_cast<int32_t *>(dst_out->data), d_any_null);
        if (HipFail(hipGetLastError())) return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
        all_valid_out = true;
    } else if (fn == TQEX_WIN_ROW_NUMBER || fn == TQEX_WIN_RANK || fn == TQEX_WIN_DENSE_RANK) {
        EvalRankWindowKernel<<<grid, kBlockThreads, 0, stream>>>(
            fn, d_sorted_rows, d_part_id, d_peer_id, d_part_starts, d_peer_starts, n,
            dst_out->dtype, dst_out->data);
        if (HipFail(hipGetLastError())) return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
        all_valid_out = true;
    } else if (fn == TQEX_WIN_LAG || fn == TQEX_WIN_LEAD) {
        if (out_is_varchar) {
            EvalLagLeadVarcharIdsKernel<<<grid, kBlockThreads, 0, stream>>>(
                fn == TQEX_WIN_LEAD, spec->lag_lead_offset, d_sorted_rows, d_part_id, d_part_starts,
                n, d_src_row_ids, d_out_valid_flags);
            if (HipFail(hipGetLastError())) return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
            return GatherVarcharToDstOut(val_col, d_src_row_ids, d_out_valid_flags, n, d_vlen,
                                         d_vmeta, d_temp, temp_alloc, h_scalar, dst_out, stream);
        }
        EvalLagLeadFixedKernel<<<grid, kBlockThreads, 0, stream>>>(
            fn == TQEX_WIN_LEAD, spec->lag_lead_offset, spec->has_default_value,
            spec->default_i64_or_bits, d_sorted_rows, d_part_id, d_part_starts,
            val_col, n, dst_out->data, d_out_valid_flags);
        if (HipFail(hipGetLastError())) return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
    } else if (fn == TQEX_WIN_COUNT_STAR || (fn == TQEX_WIN_COUNT && !count_values)) {
        EvalCountStarBoundedKernel<<<grid, kBlockThreads, 0, stream>>>(
            spec->frame_kind, bounds, d_sorted_rows, d_part_id, d_part_starts,
            d_peer_id, d_peer_starts, n, dst_out->dtype, dst_out->data);
        if (HipFail(hipGetLastError())) return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
        all_valid_out = true;
    } else if (count_values) {
        if (prefix.kind == FramePrefix::NONE || prefix.column != spec->value_col_idx) {
            PrepCountValidKernel<<<grid, kBlockThreads, 0, stream>>>(d_sorted_rows, val_col, n, d_cnt_inc);
            size_t available = temp_alloc;
            if (HipFail(hipGetLastError()) ||
                HipFail(tqex_tcr_prim::InclusiveScanByKey(d_temp, available, d_part_id,
                                                          d_cnt_inc, d_cnt_inc, PlusU64Op{}, n_sz,
                                                          stream))) return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
            prefix = FramePrefix{FramePrefix::COUNT, spec->value_col_idx, d_cnt_inc};
        }
        auto emit_count = [&](const auto *values) {
            EvalCountPrefixBoundedKernel<<<grid, kBlockThreads, 0, stream>>>(
                spec->frame_kind, bounds, d_sorted_rows, d_part_id, d_part_starts,
                d_peer_id, d_peer_starts, values, n, dst_out->dtype, dst_out->data);
        };
        switch (prefix.kind) {
        case FramePrefix::COUNT: emit_count(static_cast<const uint64_t *>(prefix.data)); break;
        case FramePrefix::FLOATING: emit_count(static_cast<const FloatSumState *>(prefix.data)); break;
        case FramePrefix::INTERVAL: emit_count(static_cast<const IntervalPrefix *>(prefix.data)); break;
        case FramePrefix::TIMETZ:
        case FramePrefix::INTEGER: emit_count(static_cast<const I128SumState *>(prefix.data)); break;
        default: return TQEX_TCR_RA_ERR_INVALID_ARG;
        }
        if (HipFail(hipGetLastError())) return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
        all_valid_out = true;
    } else if (fn == TQEX_WIN_FIRST_VALUE || fn == TQEX_WIN_LAST_VALUE) {
        const bool is_last = (fn == TQEX_WIN_LAST_VALUE);
        if (out_is_varchar) {
            EvalFirstLastVarcharIdsKernel<<<grid, kBlockThreads, 0, stream>>>(
                is_last, spec->frame_kind, bounds, d_sorted_rows, d_part_id, d_part_starts,
                d_peer_id, d_peer_starts, n, d_src_row_ids,
                d_out_valid_flags);
            if (HipFail(hipGetLastError())) return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
            return GatherVarcharToDstOut(val_col, d_src_row_ids, d_out_valid_flags, n, d_vlen,
                                         d_vmeta, d_temp, temp_alloc, h_scalar, dst_out, stream);
        }
        EvalFirstLastFixedKernel<<<grid, kBlockThreads, 0, stream>>>(
            is_last, spec->frame_kind, bounds, d_sorted_rows, d_part_id, d_part_starts,
            d_peer_id, d_peer_starts, val_col, n, dst_out->data, d_out_valid_flags);
        if (HipFail(hipGetLastError())) return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
    } else if (use_interval_prefix) {
        if (HipFail(hipMemsetAsync(d_any_null, 0, sizeof(uint32_t), stream)))
            return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
        if (!prefix.Reuse(FramePrefix::INTERVAL, spec->value_col_idx, d_interval)) {
            PrepareIntervalPrefixKernel<<<grid, kBlockThreads, 0, stream>>>(
                d_sorted_rows, val_col, n, INT32_MAX / static_cast<int64_t>(n),
                INT64_MAX / static_cast<int64_t>(n), d_interval);
            size_t available = temp_alloc;
            if (HipFail(hipGetLastError()) ||
                HipFail(tqex_tcr_prim::InclusiveScanByKey(d_temp, available, d_part_id, d_interval,
                                                          d_interval, AddIntervalPrefix{}, n_sz, stream)))
                return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
        }
        AverageIntervalWindowKernel<<<grid, kBlockThreads, 0, stream>>>(
            spec->frame_kind, bounds, d_sorted_rows, d_part_id, d_part_starts, d_peer_id,
            d_peer_starts, d_interval, n, static_cast<TqexTcrI128 *>(dst_out->data),
            d_out_valid_flags, d_any_null);
        if (HipFail(hipGetLastError())) return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
    } else if (use_i64_fast_sum) {
        const auto rc = EvalRunningSumI64Window(order, val_col, n, d_i64_inc, d_temp, temp_alloc,
                                                *dst_out);
        if (rc != TQEX_TCR_RA_OK) return rc;
        all_valid_out = true;
    } else if (use_i64_valid_fast_sum) {
        const auto rc = EvalRunningSumI64ValidWindow(order, val_col, n, d_i64_valid_inc, d_temp,
                                                     temp_alloc, *dst_out, d_out_valid_flags);
        if (rc != TQEX_TCR_RA_OK) return rc;
    } else if (use_i128_prefix) {
        const auto kind = fn == TQEX_WIN_AVG_TIME_TZ ? FramePrefix::TIMETZ : FramePrefix::INTEGER;
        const bool reuse = prefix.Reuse(kind, spec->value_col_idx, d_i128_inc);
        const auto rc = EvalIntegralWindow(order, *spec, bounds, val_col, n, d_i128_inc, d_temp,
                                           temp_alloc, *dst_out, d_out_valid_flags, d_any_null, reuse);
        if (rc != TQEX_TCR_RA_OK) return rc;
    } else if (use_float_prefix) {
        if (!prefix.Reuse(FramePrefix::FLOATING, spec->value_col_idx, d_f64_inc)) {
            PrepFloatSumKernel<<<grid, kBlockThreads, 0, stream>>>(d_sorted_rows, val_col, n, d_f64_inc);
            if (HipFail(hipGetLastError())) return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
            size_t exec_temp = temp_alloc;
            if (HipFail(tqex_tcr_prim::InclusiveScanByKey(d_temp, exec_temp, d_part_id, d_f64_inc,
                                                          d_f64_inc, PlusFloatSumOp{}, n_sz, stream))) {
                return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
            }
        }
        EvalFloatPrefixBoundedKernel<<<grid, kBlockThreads, 0, stream>>>(
            fn == TQEX_WIN_AVG, spec->frame_kind, bounds, d_sorted_rows, d_part_id, d_part_starts,
            d_peer_id, d_peer_starts, val_col, d_f64_inc, n,
            dst_out->dtype, dst_out->data, d_out_valid_flags);
        if (HipFail(hipGetLastError())) return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
    } else if (is_minmax && (out_is_varchar || extreme_rows)) {
        // RMQ stores row IDs, so a non-reversible comparison key need never
        // replace the original payload. Equal keys keep the first visited row.
        const bool is_max = fn == TQEX_WIN_MAX || fn == TQEX_WIN_MAX_ROW_ID;
        RowExtremumOp op{val_col, static_cast<uint8_t>(is_max), {0u, 0u, 0u}};
        auto *ids = extreme_rows ? static_cast<uint32_t *>(dst_out->data) : d_src_row_ids;
        if (!use_rmq) {
            EvalMinMaxSmallRowsKernel<<<grid, kBlockThreads, 0, stream>>>(
                bounds, d_sorted_rows, d_part_id, d_part_starts, n, ids, d_out_valid_flags, op);
        } else {
            auto *vals = static_cast<uint32_t *>(d_rmq_vals);
            auto *pref = static_cast<uint32_t *>(d_rmq_pref);
            auto *suff = static_cast<uint32_t *>(d_rmq_suff);
            auto *st = static_cast<uint32_t *>(d_rmq_st);
            PrepRmqRowsKernel<<<grid, kBlockThreads, 0, stream>>>(d_sorted_rows, val_col, n, vals);
            if (HipFail(hipGetLastError())) return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
            const auto rc = BuildRmqTable(vals, n, rmq_blocks, rmq_levels, pref, suff, st, op, stream);
            if (rc != TQEX_TCR_RA_OK) return rc;
            EvalMinMaxRowsRmqKernel<<<grid, kBlockThreads, 0, stream>>>(
                spec->frame_kind, bounds, d_sorted_rows, d_part_id, d_part_starts,
                d_peer_id, d_peer_starts, vals, pref, suff, st, rmq_blocks, n,
                ids, d_out_valid_flags, op, extreme_rows);
        }
        if (HipFail(hipGetLastError())) return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
        if (out_is_varchar) {
            return GatherVarcharToDstOut(val_col, ids, d_out_valid_flags, n, d_vlen,
                                         d_vmeta, d_temp, temp_alloc, h_scalar, dst_out, stream);
        }
    } else if (is_minmax) {
        const bool is_max = (fn == TQEX_WIN_MAX);
        if (!use_rmq) {
            EvalMinMaxSmallFixedKernel<<<grid, kBlockThreads, 0, stream>>>(
                is_max, bounds, d_sorted_rows, d_part_id, d_part_starts, val_col, n,
                dst_out->data, d_out_valid_flags);
            if (HipFail(hipGetLastError())) return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
        } else if (val_col.dtype == TQEX_TCR_I128) {
            auto *vals = static_cast<ValidState<TqexTcrI128> *>(d_rmq_vals);
            auto *pref = static_cast<ValidState<TqexTcrI128> *>(d_rmq_pref);
            auto *suff = static_cast<ValidState<TqexTcrI128> *>(d_rmq_suff);
            auto *st = static_cast<ValidState<TqexTcrI128> *>(d_rmq_st);
            PrepRmqI128Kernel<<<grid, kBlockThreads, 0, stream>>>(d_sorted_rows, val_col, n, vals);
            if (HipFail(hipGetLastError())) return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
            if (is_max) {
                const int32_t brc = BuildRmqTable(vals, n, rmq_blocks, rmq_levels, pref, suff, st,
                                                  MaxI128ValidOp{}, stream);
                if (brc != TQEX_TCR_RA_OK) return brc;
                EvalMinMaxI128RmqKernel<<<grid, kBlockThreads, 0, stream>>>(
                    spec->frame_kind, bounds, d_sorted_rows, d_part_id, d_part_starts,
                    d_peer_id, d_peer_starts, vals, pref, suff, st, rmq_blocks, n,
                    dst_out->data, d_out_valid_flags, MaxI128ValidOp{});
            } else {
                const int32_t brc = BuildRmqTable(vals, n, rmq_blocks, rmq_levels, pref, suff, st,
                                                  MinI128ValidOp{}, stream);
                if (brc != TQEX_TCR_RA_OK) return brc;
                EvalMinMaxI128RmqKernel<<<grid, kBlockThreads, 0, stream>>>(
                    spec->frame_kind, bounds, d_sorted_rows, d_part_id, d_part_starts,
                    d_peer_id, d_peer_starts, vals, pref, suff, st, rmq_blocks, n,
                    dst_out->data, d_out_valid_flags, MinI128ValidOp{});
            }
            if (HipFail(hipGetLastError())) return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
        } else {
            auto *vals = static_cast<ValidState<uint64_t> *>(d_rmq_vals);
            auto *pref = static_cast<ValidState<uint64_t> *>(d_rmq_pref);
            auto *suff = static_cast<ValidState<uint64_t> *>(d_rmq_suff);
            auto *st = static_cast<ValidState<uint64_t> *>(d_rmq_st);
            PrepRmqU64Kernel<<<grid, kBlockThreads, 0, stream>>>(d_sorted_rows, val_col, n, vals);
            if (HipFail(hipGetLastError())) return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
            if (is_max) {
                const int32_t brc = BuildRmqTable(vals, n, rmq_blocks, rmq_levels, pref, suff, st,
                                                  MaxU64ValidOp{}, stream);
                if (brc != TQEX_TCR_RA_OK) return brc;
                EvalMinMaxU64RmqKernel<<<grid, kBlockThreads, 0, stream>>>(
                    spec->frame_kind, bounds, d_sorted_rows, d_part_id, d_part_starts,
                    d_peer_id, d_peer_starts, vals, pref, suff, st, rmq_blocks, n,
                    dst_out->dtype, dst_out->data, d_out_valid_flags, MaxU64ValidOp{});
            } else {
                const int32_t brc = BuildRmqTable(vals, n, rmq_blocks, rmq_levels, pref, suff, st,
                                                  MinU64ValidOp{}, stream);
                if (brc != TQEX_TCR_RA_OK) return brc;
                EvalMinMaxU64RmqKernel<<<grid, kBlockThreads, 0, stream>>>(
                    spec->frame_kind, bounds, d_sorted_rows, d_part_id, d_part_starts,
                    d_peer_id, d_peer_starts, vals, pref, suff, st, rmq_blocks, n,
                    dst_out->dtype, dst_out->data, d_out_valid_flags, MinU64ValidOp{});
            }
            if (HipFail(hipGetLastError())) return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
        }
    } else {
        return TQEX_TCR_RA_ERR_UNSUPPORTED_OP;
    }

    // Pack validity bitmask (zero tail bits) & synchronize.
    uint32_t any_null = 0u;
    if (all_valid_out) {
        if (dst_out->valid_bits != nullptr) {
            FillAllValidBitmaskKernel<<<GridBlocksFor(NumBitmaskWords(n)), kBlockThreads, 0,
                                        stream>>>(dst_out->valid_bits, n);
            if (HipFail(hipGetLastError())) return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
        }
        if (offset_rows) {
            uint32_t overflow = 0;
            const auto rc = CopyScalarToHostSync(stream, d_any_null, h_scalar, overflow);
            if (rc != TQEX_TCR_RA_OK) return rc;
            if (overflow) return TQEX_TCR_RA_ERR_OFFSET_OVERFLOW;
        } else if (HipFail(hipStreamSynchronize(stream))) return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
    } else {
        if (!use_i128_prefix && !use_interval_prefix && fn != TQEX_WIN_NTILE &&
            HipFail(hipMemsetAsync(d_any_null, 0, sizeof(uint32_t), stream))) {
            return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
        }
        PackFlagsToBitmaskKernel<<<GridBlocksFor(NumBitmaskWords(n)), kBlockThreads, 0, stream>>>(
            d_out_valid_flags, n, dst_out->valid_bits, d_any_null);
        if (HipFail(hipGetLastError())) return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
        const int32_t crc = CopyScalarToHostSync(stream, d_any_null, h_scalar, any_null);
        if (crc != TQEX_TCR_RA_OK) return crc;
        if (any_null & kBadBucketCount) return TQEX_TCR_RA_ERR_BUCKET_COUNT;
        if (any_null & kWindowOverflow)
            return use_interval_prefix ? TQEX_TCR_RA_ERR_INTERVAL_OVERFLOW : TQEX_TCR_RA_ERR_OVERFLOW;
    }

    dst_out->row_count = n;
    dst_out->has_nulls = (any_null != 0u) ? 1u : 0u;
    return TQEX_TCR_RA_OK;
}

int32_t EvalFrames(const TqexTcrTableDesc *input, const TqexTcrWindowSpec *specs,
                   const TqexTcrWindowBoundedFrameSpec *bounds, uint32_t count,
                   TqexTcrColumnView *outputs, int32_t device_id) {
    if (!input || !specs || !outputs || !count) return TQEX_TCR_RA_ERR_INVALID_ARG;
    PreparedFrame single;
    std::vector<PreparedFrame> frames;
    if (count > 1u) frames.resize(count);
    auto *plans = count == 1u ? &single : frames.data();
    std::vector<std::shared_ptr<void>> pins;
    WinDeviceCol keys[kMaxWindowSortKeys]{};
    size_t bytes = 0;
    bool peers = false;
    for (uint32_t i = 0; i < count; ++i) {
        if (i && !SameWindowOrder(specs[0], specs[i])) return TQEX_TCR_RA_ERR_INVALID_ARG;
        if (count > 1u && outputs[i].dtype == TQEX_TCR_VARCHAR)
            return TQEX_TCR_RA_ERR_UNSUPPORTED_OP;
        const auto rc = plans[i].Prepare(input, specs + i, bounds ? bounds + i : nullptr,
                                         outputs + i, device_id, i ? nullptr : keys, pins);
        if (rc != TQEX_TCR_RA_OK) return rc;
        bytes = std::max(bytes, plans[i].need_dev);
        peers = peers || plans[i].need_peer;
    }
    if (!input->row_count) return TQEX_TCR_RA_OK;
    if (specs[0].num_order_keys == 0u && count <= kWinHashMaxBatch) {
        WinDeviceCol val_cols[kWinHashMaxBatch]{};
        for (uint32_t i = 0u; i < count; ++i) val_cols[i] = plans[i].val_col;
        bool used_fast = false;
        const int32_t frc = TryEvalUnorderedFullPartitionFast(
            specs, keys, val_cols, count, input->row_count, outputs, device_id, used_fast);
        if (used_fast || frc != TQEX_TCR_RA_OK) return frc;
    }
    WindowOrder order;
    const auto rc = order.Build(input, specs, keys, device_id, peers, false, bytes);
    if (rc != TQEX_TCR_RA_OK) return rc;
    FramePrefix prefix;
    for (uint32_t i = 0; i < count; ++i) {
        const auto result = plans[i].Evaluate(specs + i, input->row_count, outputs + i, order, prefix);
        if (result != TQEX_TCR_RA_OK) return result;
    }
    return TQEX_TCR_RA_OK;
}

} // namespace
} // namespace tqex_tcr_win_ext

extern "C" int32_t tqex_tcr_window_eval_frames_v1(
    const TqexTcrTableDesc *input_table, const TqexTcrWindowSpec *specs,
    const TqexTcrWindowBoundedFrameSpec *bounds, uint32_t count, TqexTcrColumnView *dst_out,
    int32_t device_id) {
    try {
        return tqex_tcr_win_ext::EvalFrames(input_table, specs, bounds, count, dst_out, device_id);
    } catch (const std::bad_alloc &) {
        return TQEX_TCR_RA_ERR_DEVICE_ALLOC;
    }
}

extern "C" int32_t tqex_tcr_window_eval_bounded_v1(
    const TqexTcrTableDesc *input_table, const TqexTcrWindowSpec *spec,
    const TqexTcrWindowBoundedFrameSpec *bounds_or_null, TqexTcrColumnView *dst_out,
    int32_t device_id) {
    return tqex_tcr_window_eval_frames_v1(input_table, spec, bounds_or_null, 1u, dst_out, device_id);
}
