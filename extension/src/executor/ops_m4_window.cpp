// SPDX-License-Identifier: Apache-2.0
// M4 Tier-1 General Standard SQL Window GPU Executor (strict -std=c++11).
// Implements bounded RANGE/GROUPS, EXCLUDE {CURRENT ROW, GROUP, TIES},
// IGNORE NULLS, and Window FILTER (WHERE ...) over tenzza_window_eval_general.
// SC-08 compliant (uses CanonicalFuncName; zero raw function.name checks).

#include "executor/ops_m4_general.hpp"
#include "executor/ops_m4_internal.hpp"

#include "abi/column_bridge.hpp"
#include "abi/nested_column_bridge.hpp"
#include "abi/ops_dispatch.hpp"
#include "executor/cancel_bridge.hpp"
#include "executor/composite_keys.hpp"
#include "executor/ops_m4_temporal_helpers.hpp"
#include "planner/column_type.hpp"
#include "planner/extended_op_classifiers.hpp"
#include "planner/fragment_pushdown.hpp"
#include "planner/fragment_tpch_ops.hpp"

#include "duckdb/common/exception.hpp"
#include "duckdb/common/types/value.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_window_expression.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace duckdb {
namespace tenzza {

// ============================================================================
// 3. 100% Standard SQL Window (Bounded RANGE / GROUPS / EXCLUDE / IGNORE NULLS / FILTER)
// ============================================================================

DeviceColumn ExecuteM4GeneralWindowExprOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                             const BoundWindowExpression &wexpr,
                                             TenzzaWindowFunc func_kind,
                                             TenzzaWindowFrameKind frame_kind,
                                             const TenzzaWindowExtFrameSpec &ext_frame_in) {
    CheckQueryCancelled(state.exec_ctx.client);
    CheckNonBinaryCollationOrThrow(wexpr);

    if (input.row_count == 0ULL) {
        state.RecordVariant("window.general_t1", "window_general_t1");
        return m4_detail::MakeEmptyColumnForType(wexpr.return_type, state.device_id);
    }

    DeviceTable work;
    work.row_count = input.row_count;
    work.device_id = state.device_id;

    TenzzaWindowSpec spec;
    std::memset(&spec, 0, sizeof(spec));
    spec.func_kind = static_cast<int32_t>(func_kind);
    spec.frame_kind = static_cast<int32_t>(frame_kind);
    spec.has_exclude_clause = (ext_frame_in.exclude_kind != TENZZA_WIN_EXCLUDE_NO_OTHERS) ? 1u : 0u;
    spec.ignore_nulls = ext_frame_in.ignore_nulls;
    spec.has_filter_clause = (wexpr.filter_expr != nullptr) ? 1u : 0u;

    auto ensure_m4_col_ready = [&](DeviceColumn &c) {
        if (c.IsTransientDict()) { EnsureFlatOnGpu(c, state.device_id); return; }
        if (!c.IsStoreRef()) return;
        if (state.device_id != 0 || (c.IsIndexedStoreRef() && !c.CanUseIndexedFlexStr()) ||
            (c.storage_kind == TENZZA_STORAGE_FIXED_COMP_REF &&
             (c.dtype == TENZZA_DTYPE_I128 || c.dtype == TENZZA_DTYPE_VARCHAR))) {
            EnsureFlatOnGpu(c, state.device_id);
        }
    };
    auto bind_m4_keys = [&](bool ordered) -> uint32_t {
        const CompositeKeyLayout layout(ordered ? wexpr.orders.size() : wexpr.partitions.size());
        uint32_t *slots = ordered ? spec.order_col_idxs : spec.partition_col_idxs;
        auto column_at = [&](size_t i) -> DeviceColumn {
            const Expression &expr = ordered ? *wexpr.orders[i].expression : *wexpr.partitions[i];
            DeviceColumn col = EvaluateExprOnGpu(
                state, input, expr,
                ordered ? ExprLoweringSite::PROJECTION : ExprLoweringSite::GROUP_BY_KEY);
            if (col.IsNativeNested()) {
                col = EncodeNativeNestedSortKeyOnGpu(col, state.device_id);
            } else if (col.logical_type.id() == LogicalTypeId::INTERVAL ||
                       col.logical_type.id() == LogicalTypeId::TIME_TZ) {
                col = MakeTemporalComparisonKey(state, col);
            } else {
                ensure_m4_col_ready(col);
            }
            return col;
        };
        auto flags_at = [&](size_t i) -> uint32_t {
            return ordered ? m4_detail::EncodeOrderFlagsM4(wexpr.orders[i].type, wexpr.orders[i].null_order)
                           : 0u;
        };
        for (size_t i = 0u; i < layout.Size(); ++i) {
            slots[i] = static_cast<uint32_t>(work.columns.size());
            if (ordered) {
                spec.order_flags[i] = layout.Flags(i, flags_at(layout.Begin(i)));
            }
            DeviceColumn projected =
                ProjectCompositeKey(state, input.row_count, layout, i, column_at, flags_at);
            ensure_m4_col_ready(projected);
            work.columns.push_back(std::move(projected));
        }
        return static_cast<uint32_t>(layout.Size());
    };
    spec.num_partition_keys = bind_m4_keys(false);
    spec.num_order_keys = bind_m4_keys(true);

    const bool needs_val = M4WindowFuncNeedsValueArg(func_kind);

    uint8_t decimal_post_scale = 0u;
    TenzzaDType val_dtype = TENZZA_DTYPE_I64;
    uint64_t init_varchar_cap = 0ULL;
    DeviceColumn indirect_payload;
    bool gather_indirect_payload = false;

    if (needs_val) {
        if (wexpr.children.empty() || !wexpr.children[0]) {
            throw InternalException("M4 general window missing required argument expression");
        }
        DeviceColumn vcol =
            EvaluateExprOnGpu(state, input, *wexpr.children[0], ExprLoweringSite::AGG_INPUT);
        LogicalType val_ltype = wexpr.children[0]->return_type;
        if (val_ltype.id() == LogicalTypeId::SQLNULL &&
            M4WindowReturnsAllNullOnSqlNullArg(func_kind)) {
            state.RecordVariant("window.general_t1", "window_general_t1");
            return MakeAllNullColumnOnGpu(wexpr.return_type, input.row_count, state.device_id);
        }
        if (val_ltype.id() == LogicalTypeId::DECIMAL) {
            const uint8_t dec_s = DecimalType::GetScale(val_ltype);
            if (func_kind == TENZZA_WIN_AVG && dec_s > 0u) {
                decimal_post_scale = dec_s;
            } else if (func_kind == TENZZA_WIN_SUM_F64 && dec_s > 0u) {
                vcol = CastColumnOnGpu(state, vcol, LogicalType::DOUBLE);
                val_ltype = LogicalType::DOUBLE;
            }
        }
        ensure_m4_col_ready(vcol);
        val_dtype = vcol.dtype;
        if (val_dtype == TENZZA_DTYPE_VARCHAR) {
            init_varchar_cap = vcol.IsFlat() ? std::max<uint64_t>(256ULL, vcol.byte_count * 2ULL)
                                             : std::max<uint64_t>(256ULL, input.row_count * 16ULL);
        }

        if (func_kind == TENZZA_WIN_LAG || func_kind == TENZZA_WIN_LEAD) {
            spec.lag_lead_offset = 1LL;
            bool use_row_id_lag_lead = false;
            DeviceColumn dyn_off_col;
            if (wexpr.offset_expr) {
                bool off_null = false;
                int64_t off_val = 1LL;
                if (!m4_detail::TryExtractConstInt64Local(state.exec_ctx.client, *wexpr.offset_expr, off_null,
                                               off_val)) {
                    dyn_off_col = EvaluateExprOnGpu(state, input, *wexpr.offset_expr,
                                                    ExprLoweringSite::PROJECTION);
                    if (dyn_off_col.logical_type != LogicalType::BIGINT) {
                        dyn_off_col = CastColumnOnGpu(state, dyn_off_col, LogicalType::BIGINT);
                    }
                    EnsureFlatOnGpu(dyn_off_col, state.device_id);
                    use_row_id_lag_lead = true;
                } else if (off_null) {
                    state.RecordVariant("window.general_t1", "window_general_t1");
                    return MakeAllNullColumnOnGpu(wexpr.return_type, input.row_count,
                                                  state.device_id);
                } else {
                    spec.lag_lead_offset = off_val;
                }
            }
            if (!use_row_id_lag_lead && wexpr.default_expr) {
                int64_t def_bits = 0LL;
                const bool def_is_null =
                    wexpr.default_expr->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT &&
                    wexpr.default_expr->Cast<BoundConstantExpression>().value.IsNull();
                if (!def_is_null) {
                    if (val_dtype != TENZZA_DTYPE_VARCHAR && !vcol.IsNativeNested() &&
                        TryExtractWindowDefaultBitsM4(*wexpr.default_expr, val_ltype, val_dtype,
                                                      def_bits)) {
                        spec.has_default_value = 1u;
                        spec.default_i64_or_bits = def_bits;
                    } else {
                        dyn_off_col = MakeConstantColumnOnGpu(
                            Value::BIGINT(spec.lag_lead_offset), LogicalType::BIGINT,
                            input.row_count, state.device_id);
                        use_row_id_lag_lead = true;
                    }
                }
            }
            if (use_row_id_lag_lead) {
                func_kind = (func_kind == TENZZA_WIN_LAG) ? TENZZA_WIN_LAG_ROW_ID
                                                          : TENZZA_WIN_LEAD_ROW_ID;
                spec.func_kind = static_cast<int32_t>(func_kind);
                gather_indirect_payload = true;
                indirect_payload = std::move(vcol);
                vcol = std::move(dyn_off_col);
                val_dtype = TENZZA_DTYPE_I64;
            }
        } else if ((func_kind == TENZZA_WIN_MIN || func_kind == TENZZA_WIN_MAX) &&
                   (val_ltype.id() == LogicalTypeId::INTERVAL || vcol.IsNativeNested())) {
            // Calendar INTERVAL compares normalized key while returning original components.
            // DuckDB 1.3.0 dispatches MIN/MAX(TIME_TZ) via PhysicalType::UINT64 raw bits.
            func_kind =
                (func_kind == TENZZA_WIN_MIN) ? TENZZA_WIN_MIN_ROW_ID : TENZZA_WIN_MAX_ROW_ID;
            spec.func_kind = static_cast<int32_t>(func_kind);
            gather_indirect_payload = true;
            indirect_payload = std::move(vcol);
            vcol = indirect_payload.IsNativeNested()
                       ? EncodeNativeNestedSortKeyOnGpu(indirect_payload, state.device_id)
                       : MakeTemporalComparisonKey(state, indirect_payload);
            EnsureFlatOnGpu(vcol, state.device_id);
            val_dtype = vcol.dtype;
        } else if (func_kind == TENZZA_WIN_NTH_ROW_ID && wexpr.children.size() >= 2u &&
                   wexpr.children[1]) {
            gather_indirect_payload = true;
            indirect_payload = std::move(vcol);
            vcol = EvaluateExprOnGpu(state, input, *wexpr.children[1],
                                     ExprLoweringSite::PROJECTION);
            if (vcol.logical_type != LogicalType::BIGINT) {
                vcol = CastColumnOnGpu(state, vcol, LogicalType::BIGINT);
            }
            if (vcol.IsStoreRef() || vcol.IsTransientDict()) {
                EnsureFlatOnGpu(vcol, state.device_id);
            }
            val_dtype = TENZZA_DTYPE_I64;
        }

        spec.value_col_idx = static_cast<uint32_t>(work.columns.size());
        work.columns.push_back(std::move(vcol));
    }

    if (work.columns.empty()) {
        work.columns.push_back(MakeConstantColumnOnGpu(
            Value::TINYINT(0), LogicalType::TINYINT, input.row_count, state.device_id));
    }

    TenzzaWindowExtFrameSpec ext_frame = ext_frame_in;
    DeviceBuffer filter_bits;
    const bool indirect_ignore_nulls =
        (func_kind == TENZZA_WIN_NTH_ROW_ID || func_kind == TENZZA_WIN_LAG_ROW_ID ||
         func_kind == TENZZA_WIN_LEAD_ROW_ID) &&
        ext_frame.ignore_nulls != 0u;
    if (indirect_ignore_nulls) {
        if (indirect_payload.has_nulls && indirect_payload.IsStoreRef()) {
            EnsureFlatOnGpu(indirect_payload, state.device_id);
        }
        if (indirect_payload.has_nulls && !indirect_payload.valid_bits.Empty()) {
            ext_frame.d_filter_valid_bits_or_null = indirect_payload.valid_bits.As<uint64_t>();
        } else {
            ext_frame.d_filter_valid_bits_or_null = nullptr;
        }
        ext_frame.has_filter = 0u;
    } else if (wexpr.filter_expr != nullptr) {
        filter_bits =
            m4_detail::PackFilterExprToBitmaskOnGpu(state, input, *wexpr.filter_expr,
                                         ExprLoweringSite::AGG_FILTER);
        ext_frame.has_filter = 1u;
        ext_frame.d_filter_valid_bits_or_null = filter_bits.As<uint64_t>();
    } else {
        ext_frame.has_filter = 0u;
        ext_frame.d_filter_valid_bits_or_null = nullptr;
    }

    TenzzaDType kernel_out_dtype = TENZZA_DTYPE_I64;
    if (!TryResolveM4WindowKernelOutDType(func_kind, wexpr.return_type.id(), val_dtype,
                                          kernel_out_dtype)) {
        throw NotImplementedException("Unsupported window function in tenzza_window_eval_general");
    }

    std::vector<TenzzaColumnView> work_views;
    work_views.reserve(work.columns.size());
    for (size_t c = 0u; c < work.columns.size(); ++c) {
        work_views.push_back(work.columns[c].MakeViewAllowIndexed());
    }
    TenzzaTableDesc work_desc{};
    work_desc.num_cols = static_cast<uint32_t>(work_views.size());
    work_desc.row_count = work.row_count;
    work_desc.cols = work_views.empty() ? nullptr : work_views.data();

    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    if (!api.HasWindowGeneral()) {
        throw NotImplementedException(
            "tenzza_window_eval_general unavailable in libtenzza_engine");
    }

    uint64_t vcap = (kernel_out_dtype == TENZZA_DTYPE_VARCHAR)
                        ? std::max<uint64_t>(256ULL, init_varchar_cap)
                        : 0ULL;
    const uint64_t kMaxFlatVarcharCap = 0xF0000000ULL;
    const LogicalType alloc_ltype =
        gather_indirect_payload ? LogicalType::INTEGER : wexpr.return_type;
    for (int attempt = 0; attempt < 4; ++attempt) {
        DeviceColumn dst = AllocateDeviceColumn(alloc_ltype, kernel_out_dtype,
                                                input.row_count, vcap, true, state.device_id);
        TenzzaColumnView dst_view = dst.MakeMutableView();
        const int32_t rc =
            api.window_eval_general(&work_desc, &spec, &ext_frame, &dst_view, state.device_id);
        if (rc == TENZZA_WIN_ERR_BUFFER_TOO_SMALL && kernel_out_dtype == TENZZA_DTYPE_VARCHAR &&
            attempt < 3) {
            uint64_t next_cap = std::max<uint64_t>(dst_view.byte_count, vcap * 2ULL);
            if (next_cap > kMaxFlatVarcharCap) {
                next_cap = (dst_view.byte_count > vcap) ? dst_view.byte_count : kMaxFlatVarcharCap;
            }
            if (next_cap > vcap) {
                vcap = next_cap;
                continue;
            }
        }
        ThrowOnWindowStatus(rc);
        dst.row_count = dst_view.row_count;
        dst.byte_count = dst_view.byte_count;
        dst.has_nulls = (dst_view.has_nulls != 0u);
        if (kernel_out_dtype == TENZZA_DTYPE_VARCHAR) {
            EnsureVarcharLengthsOnGpu(dst, state.device_id);
        }
        state.RecordVariant("window.general_t1", "window_general_t1");
        state.RecordKernelLaunch(1ULL);

        if (gather_indirect_payload) {
            DeviceColumn eff_rids = m4_temporal_detail::CoalesceNullI32ToNegOne(state, dst);
            dst = GatherColumn(indirect_payload, eff_rids.data.As<int32_t>(), input.row_count, true,
                               state.device_id);
            state.RecordKernelLaunch(1ULL);
            if (func_kind == TENZZA_WIN_LAG_ROW_ID || func_kind == TENZZA_WIN_LEAD_ROW_ID) {
                dst = m4_temporal_detail::MuxLagLeadDefault(state, input, wexpr, eff_rids,
                                                            std::move(dst));
            }
        }
        if (decimal_post_scale > 0u) {
            dst = ScaleDecimalF64OnGpu(state, dst, decimal_post_scale);
        }
        TenzzaDType target_dt = dst.dtype;
        if (TryMapLogicalTypeToBridgeDType(wexpr.return_type, target_dt) &&
            dst.dtype != target_dt) {
            dst = CastColumnOnGpu(state, dst, wexpr.return_type);
        } else {
            dst.logical_type = wexpr.return_type;
        }
        return dst;
    }
    throw InternalException("tenzza_window_eval_general exceeded VARCHAR buffer resize attempts");
}

} // namespace tenzza
} // namespace duckdb
