// SPDX-License-Identifier: Apache-2.0
// Zero-LibTorch GPU Extended Window Execution (F9):
//   - Bounded ROWS frames via `tqex_tcr_window_eval_bounded_v1`
//   - Native GPU FIRST_VALUE / LAST_VALUE across numeric, DECIMAL, float w/ NaN, and VARCHAR
//   - Fused QUALIFY Top-K (`FILTER -> WINDOW`) via `tqex_tcr_window_qualify_topk_v1`
// Strict -std=c++11.

#include "runtime/tcr_fragment_ops_window_ext.hpp"

#include "planner/fragment_tpch_ops.hpp"
#include "runtime/exec_agg_join_sort_tcr.hpp"
#include "runtime/tcr_primitives_api.hpp"

#include "duckdb/common/exception.hpp"
#include "duckdb/common/types/decimal.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_comparison_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"
#include "duckdb/planner/expression/bound_window_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <string>
#include <unordered_set>
#include <vector>

namespace duckdb {
namespace tqex {

// Defined in tcr_fragment_executor.cpp.
void EnsureHostTableUploadedToGpu(TcrExecRuntimeState &state, TcrDeviceTable &tbl);

namespace {

inline uint64_t PackWindowBindingKey(const ColumnBinding &b) {
    return (static_cast<uint64_t>(b.table_index) << 32u) |
           static_cast<uint64_t>(static_cast<uint32_t>(b.column_index));
}

void SetWinExprInstr(TqexExprInstr &ins, uint8_t opcode, uint8_t dst, uint8_t s0, uint8_t s1,
                     uint8_t s2, uint8_t rtype, int64_t imm_i64 = 0LL) {
    std::memset(&ins, 0, sizeof(ins));
    ins.opcode = opcode;
    ins.dst_reg = dst;
    ins.src0_reg = s0;
    ins.src1_reg = s1;
    ins.src2_reg = s2;
    ins.result_type = rtype;
    ins.imm_i64 = imm_i64;
}

TcrDeviceTable MakeEmptyWindowSchemaTable(const vector<LogicalType> &types,
                                          const vector<ColumnBinding> &bindings,
                                          int32_t device_id) {
    TcrDeviceTable tbl;
    tbl.row_count = 0ULL;
    tbl.device_id = device_id;
    tbl.bindings = bindings;
    tbl.columns.reserve(types.size());
    for (size_t i = 0u; i < types.size(); ++i) {
        TqexTcrDType dt = TQEX_TCR_I64;
        if (!TryMapLogicalTypeToBridgeDType(types[i], dt)) {
            throw NotImplementedException("Unsupported column type in empty GPU window table: " +
                                          types[i].ToString());
        }
        tbl.columns.push_back(AllocateDeviceColumn(types[i], dt, 0ULL, 0ULL, true, device_id));
    }
    return tbl;
}

bool TryExtractConstInt64Win(const Expression &expr, int64_t &out_val) {
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) {
        return false;
    }
    const BoundConstantExpression &c = expr.Cast<BoundConstantExpression>();
    if (c.value.IsNull()) {
        return false;
    }
    switch (c.return_type.id()) {
    case LogicalTypeId::TINYINT:
        out_val = TinyIntValue::Get(c.value);
        return true;
    case LogicalTypeId::SMALLINT:
        out_val = SmallIntValue::Get(c.value);
        return true;
    case LogicalTypeId::INTEGER:
        out_val = IntegerValue::Get(c.value);
        return true;
    case LogicalTypeId::BIGINT:
        out_val = BigIntValue::Get(c.value);
        return true;
    case LogicalTypeId::UTINYINT:
        out_val = static_cast<int64_t>(UTinyIntValue::Get(c.value));
        return true;
    case LogicalTypeId::USMALLINT:
        out_val = static_cast<int64_t>(USmallIntValue::Get(c.value));
        return true;
    case LogicalTypeId::UINTEGER:
        out_val = static_cast<int64_t>(UIntegerValue::Get(c.value));
        return true;
    case LogicalTypeId::UBIGINT: {
        const uint64_t u = UBigIntValue::Get(c.value);
        if (u > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
            return false;
        }
        out_val = static_cast<int64_t>(u);
        return true;
    }
    default:
        return false;
    }
}

bool TryExtractWindowDefaultBitsExt(const Expression &expr, const LogicalType &val_type,
                                    TqexTcrDType val_dtype, int64_t &out_bits) {
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) {
        return false;
    }
    const BoundConstantExpression &c = expr.Cast<BoundConstantExpression>();
    if (c.value.IsNull()) {
        return false;
    }
    Value v = c.value;
    if (v.type() != val_type) {
        v = v.DefaultCastAs(val_type);
    }
    switch (val_dtype) {
    case TQEX_TCR_BOOL:
        out_bits = BooleanValue::Get(v) ? 1LL : 0LL;
        return true;
    case TQEX_TCR_I8:
        out_bits = static_cast<int64_t>(TinyIntValue::Get(v));
        return true;
    case TQEX_TCR_I16:
        out_bits = static_cast<int64_t>(SmallIntValue::Get(v));
        return true;
    case TQEX_TCR_I32:
        out_bits = (val_type.id() == LogicalTypeId::DATE)
                       ? static_cast<int64_t>(DateValue::Get(v).days)
                       : static_cast<int64_t>(IntegerValue::Get(v));
        return true;
    case TQEX_TCR_I64:
        if (val_type.id() == LogicalTypeId::DECIMAL) {
            if (val_type.InternalType() == PhysicalType::INT16) {
                out_bits = static_cast<int64_t>(SmallIntValue::Get(v));
            } else if (val_type.InternalType() == PhysicalType::INT32) {
                out_bits = static_cast<int64_t>(IntegerValue::Get(v));
            } else {
                out_bits = BigIntValue::Get(v);
            }
            return true;
        }
        out_bits = BigIntValue::Get(v);
        return true;
    case TQEX_TCR_F32: {
        const float f = FloatValue::Get(v);
        uint32_t b = 0u;
        std::memcpy(&b, &f, sizeof(b));
        out_bits = static_cast<int64_t>(b);
        return true;
    }
    case TQEX_TCR_F64: {
        const double d = DoubleValue::Get(v);
        std::memcpy(&out_bits, &d, sizeof(d));
        return true;
    }
    default:
        return false;
    }
}

uint32_t EncodeWindowOrderFlag(const BoundOrderByNode &ord) {
    uint32_t fl = (ord.type == OrderType::DESCENDING) ? TQEX_TCR_ORDER_DESC : TQEX_TCR_ORDER_ASC;
    if (ord.null_order == OrderByNullType::NULLS_LAST ||
        ord.null_order == OrderByNullType::ORDER_DEFAULT) {
        fl |= TQEX_TCR_ORDER_NULLS_LAST;
    } else {
        fl |= TQEX_TCR_ORDER_NULLS_FIRST;
    }
    return fl;
}

void PopulateWindowKeyColumns(TcrExecRuntimeState &state, const TcrDeviceTable &input,
                              const BoundWindowExpression &wexpr, TcrDeviceTable &work,
                              TqexTcrWindowSpec &spec) {
    spec.num_partition_keys = static_cast<uint32_t>(wexpr.partitions.size());
    spec.num_order_keys = static_cast<uint32_t>(wexpr.orders.size());
    for (size_t p = 0u; p < wexpr.partitions.size(); ++p) {
        spec.partition_col_idxs[p] = static_cast<uint32_t>(work.columns.size());
        work.columns.push_back(
            EvaluateExprOnGpu(state, input, *wexpr.partitions[p], ExprLoweringSite::PROJECTION));
    }
    for (size_t o = 0u; o < wexpr.orders.size(); ++o) {
        spec.order_col_idxs[o] = static_cast<uint32_t>(work.columns.size());
        spec.order_flags[o] = EncodeWindowOrderFlag(wexpr.orders[o]);
        work.columns.push_back(EvaluateExprOnGpu(state, input, *wexpr.orders[o].expression,
                                                 ExprLoweringSite::PROJECTION));
    }
}

// Ensures any column unsupported as a compressed store-ref by `tcr_window_bounded.hip` is
// flattened while preserving zero-copy compressed refs on device 0 when supported.
void EnsureWindowWorkTableReady(TcrDeviceTable &work, int32_t device_id,
                                bool require_all_flat) {
    if (require_all_flat || device_id != 0) {
        EnsureTableFlatOnGpu(work, device_id);
        return;
    }
    for (size_t c = 0u; c < work.columns.size(); ++c) {
        TcrDeviceColumn &col = work.columns[c];
        if (!col.IsStoreRef()) {
            continue;
        }
        if (col.storage_kind == TQEX_TCR_STORAGE_FIXED_COMP_REF &&
            (col.dtype == TQEX_TCR_I128 || col.dtype == TQEX_TCR_VARCHAR)) {
            EnsureFlatOnGpu(col, device_id);
        }
    }
}

// Executes `tqex_tcr_window_eval_bounded_v1` with automatic 2-pass VARCHAR buffer sizing on
// `TQEX_TCR_RA_ERR_BUFFER_TOO_SMALL`.
TcrDeviceColumn RunBoundedWindowEvalOnGpu(TcrExecRuntimeState &state,
                                          const TcrDeviceTable &work,
                                          const TqexTcrWindowSpec &spec,
                                          const TqexTcrWindowBoundedFrameSpec *bounds_or_null,
                                          const LogicalType &return_type,
                                          TqexTcrDType kernel_out_dtype,
                                          uint64_t initial_varchar_cap) {
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    if (!api.HasTcrWindowBounded()) {
        throw NotImplementedException(
            "Native GPU bounded window symbol (tqex_tcr_window_eval_bounded_v1) is unavailable");
    }

    std::vector<TqexTcrColumnView> work_views;
    const TqexTcrTableDesc work_desc = work.BuildTableDesc(work_views);

    if (kernel_out_dtype != TQEX_TCR_VARCHAR) {
        TcrDeviceColumn dst = AllocateDeviceColumn(return_type, kernel_out_dtype, work.row_count,
                                                   0ULL, true, state.device_id);
        TqexTcrColumnView dst_view = dst.MakeMutableView();
        DispatchTcrWindowBounded(work_desc, spec, bounds_or_null, dst_view, state.device_id);
        state.RecordVariant("window.tcr_native_gpu", "tcr_window");
        state.RecordKernelLaunch(1ULL);
        dst.row_count = dst_view.row_count;
        dst.has_nulls = (dst_view.has_nulls != 0u);
        return dst;
    }

    uint64_t byte_cap = std::max<uint64_t>(64ULL, initial_varchar_cap);
    TcrDeviceColumn dst = AllocateDeviceColumn(return_type, TQEX_TCR_VARCHAR, work.row_count,
                                               byte_cap, true, state.device_id);
    for (int attempt = 0; attempt < 2; ++attempt) {
        TqexTcrColumnView dst_view = dst.MakeMutableView();
        dst_view.byte_count = byte_cap;
        const int32_t rc = api.tcr_window_eval_bounded(&work_desc, &spec, bounds_or_null,
                                                       &dst_view, state.device_id);
        if (rc == TQEX_TCR_RA_ERR_BUFFER_TOO_SMALL && attempt == 0) {
            const uint64_t needed = dst_view.byte_count;
            if (needed > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
                ThrowOnTcrRaStatus(rc);
            }
            byte_cap = std::max<uint64_t>(64ULL, needed);
            dst.data.Allocate(byte_cap, state.device_id);
            dst.byte_count = byte_cap;
            continue;
        }
        ThrowOnTcrRaStatus(rc);
        state.RecordVariant("window.tcr_native_gpu", "tcr_window");
        state.RecordKernelLaunch(1ULL);
        dst.row_count = dst_view.row_count;
        dst.byte_count = dst_view.byte_count;
        dst.has_nulls = (dst_view.has_nulls != 0u);
        return dst;
    }
    throw InternalException("Bounded VARCHAR window evaluation exhausted buffer retry attempts");
}

void CollectExprBindingsWin(const Expression &expr, std::unordered_set<uint64_t> &out_binds,
                            std::unordered_set<idx_t> &out_refs) {
    const ExpressionClass cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COLUMN_REF) {
        const BoundColumnRefExpression &cr = expr.Cast<BoundColumnRefExpression>();
        if (cr.depth == 0) {
            out_binds.insert(PackWindowBindingKey(cr.binding));
        }
        return;
    }
    if (cls == ExpressionClass::BOUND_REF) {
        out_refs.insert(expr.Cast<BoundReferenceExpression>().index);
        return;
    }
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) {
        CollectExprBindingsWin(child, out_binds, out_refs);
    });
}

bool TryDetectVacuousQualifyTopK(const TcrExecNode &filter_node, const TcrExecNode &win_node,
                                 idx_t &widx_out, idx_t &fidx_out, TqexTcrWindowFunc &func_out,
                                 int64_t &k_out, bool &strict_lt_out) {
    for (size_t fi = 0u; fi < filter_node.expressions.size(); ++fi) {
        if (!filter_node.expressions[fi] ||
            filter_node.expressions[fi]->GetExpressionClass() !=
                ExpressionClass::BOUND_COMPARISON) {
            continue;
        }
        const BoundComparisonExpression &cmp =
            filter_node.expressions[fi]->Cast<BoundComparisonExpression>();
        if (!cmp.left || !cmp.right) {
            continue;
        }
        const Expression *col_side = nullptr;
        const Expression *const_side = nullptr;
        ExpressionType norm_cmp = cmp.type;
        if (cmp.left->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
            col_side = cmp.left.get();
            const_side = cmp.right.get();
        } else if (cmp.right->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
            col_side = cmp.right.get();
            const_side = cmp.left.get();
            if (norm_cmp == ExpressionType::COMPARE_GREATERTHANOREQUALTO) {
                norm_cmp = ExpressionType::COMPARE_LESSTHANOREQUALTO;
            } else if (norm_cmp == ExpressionType::COMPARE_GREATERTHAN) {
                norm_cmp = ExpressionType::COMPARE_LESSTHAN;
            } else if (norm_cmp != ExpressionType::COMPARE_EQUAL) {
                continue;
            }
        } else {
            continue;
        }

        if (norm_cmp != ExpressionType::COMPARE_LESSTHANOREQUALTO &&
            norm_cmp != ExpressionType::COMPARE_LESSTHAN &&
            norm_cmp != ExpressionType::COMPARE_EQUAL) {
            continue;
        }
        const BoundColumnRefExpression &cr = col_side->Cast<BoundColumnRefExpression>();
        if (cr.binding.table_index != win_node.window_index ||
            cr.binding.column_index >= win_node.expressions.size()) {
            continue;
        }
        const idx_t widx = cr.binding.column_index;
        if (!win_node.expressions[widx] ||
            win_node.expressions[widx]->GetExpressionClass() != ExpressionClass::BOUND_WINDOW) {
            continue;
        }
        const BoundWindowExpression &wexpr =
            win_node.expressions[widx]->Cast<BoundWindowExpression>();
        TqexTcrWindowFunc fk = TQEX_WIN_ROW_NUMBER;
        std::string fail_reason;
        if (!TryMapWindowFunctionKind(wexpr, fk, fail_reason)) {
            continue;
        }
        if (fk != TQEX_WIN_ROW_NUMBER && fk != TQEX_WIN_RANK && fk != TQEX_WIN_DENSE_RANK) {
            continue;
        }
        if (ClassifyWindowFrame(wexpr, fail_reason) == TQEX_WIN_FRAME_UNSUPPORTED) {
            continue;
        }
        int64_t kv = 0LL;
        if (!TryExtractConstInt64Win(*const_side, kv)) {
            continue;
        }
        if (kv <= 0LL || (norm_cmp == ExpressionType::COMPARE_LESSTHAN && kv <= 1LL)) {
            widx_out = widx;
            fidx_out = static_cast<idx_t>(fi);
            func_out = fk;
            k_out = kv;
            strict_lt_out = (norm_cmp == ExpressionType::COMPARE_LESSTHAN);
            return true;
        }
    }
    return false;
}

} // namespace

TcrDeviceTable ExecuteWindowExtNode(TcrExecRuntimeState &state, const TcrExecNode &node) {
    TcrDeviceTable input = ExecuteTcrExecNode(state, *node.children[0]);
    EnsureHostTableUploadedToGpu(state, input);
    EnsureCompactedOnGpu(input, state.device_id);

    TcrDeviceTable out;
    out.row_count = input.row_count;
    out.device_id = state.device_id;
    out.bindings = node.output_bindings;
    out.columns.reserve(input.columns.size() + node.expressions.size());
    for (size_t c = 0u; c < input.columns.size(); ++c) {
        out.columns.push_back(ShareTcrColumn(input.columns[c]));
    }

    const bool has_prelowered =
        (node.window_lowering.frame_kinds.size() == node.expressions.size() &&
         node.window_lowering.bounded_frame_specs.size() == node.expressions.size() &&
         node.window_lowering.has_bounded_frames.size() == node.expressions.size());
    const bool has_bounded_api = GetNativeAnalyticalApi().HasTcrWindowBounded();

    for (size_t w = 0u; w < node.expressions.size(); ++w) {
        if (!node.expressions[w] ||
            node.expressions[w]->GetExpressionClass() != ExpressionClass::BOUND_WINDOW) {
            throw InternalException("Non-window expression inside WINDOW node");
        }
        const BoundWindowExpression &wexpr =
            node.expressions[w]->Cast<BoundWindowExpression>();
        CheckNonBinaryCollationOrThrow(wexpr);

        std::string fail_reason;
        TqexTcrWindowBoundedFrameSpec bounds_spec;
        std::memset(&bounds_spec, 0, sizeof(bounds_spec));
        bool has_bounded = false;
        TqexTcrWindowFrameKind frame_kind = TQEX_WIN_FRAME_UNSUPPORTED;
        if (has_prelowered) {
            frame_kind = node.window_lowering.frame_kinds[w];
            bounds_spec = node.window_lowering.bounded_frame_specs[w];
            has_bounded = (node.window_lowering.has_bounded_frames[w] != 0u);
        } else {
            frame_kind = ClassifyWindowFrame(wexpr, bounds_spec, has_bounded, fail_reason);
        }
        if (frame_kind == TQEX_WIN_FRAME_UNSUPPORTED) {
            throw NotImplementedException("Unsupported GPU window frame: " + fail_reason);
        }

        TqexTcrWindowFunc func_kind = TQEX_WIN_ROW_NUMBER;
        if (!TryMapWindowFunctionKind(wexpr, func_kind, fail_reason)) {
            throw NotImplementedException("Unsupported GPU window function: " + fail_reason);
        }
        if (wexpr.partitions.size() > TQEX_TCR_RA_MAX_KEYS ||
            wexpr.orders.size() > TQEX_TCR_RA_MAX_KEYS) {
            throw NotImplementedException("GPU window exceeds 16 partition/order keys");
        }

        if (input.row_count == 0ULL) {
            TqexTcrDType out_dt = TQEX_TCR_I64;
            if (!TryMapLogicalTypeToBridgeDType(wexpr.return_type, out_dt)) {
                throw NotImplementedException("Unsupported window output type: " +
                                              wexpr.return_type.ToString());
            }
            out.columns.push_back(
                AllocateDeviceColumn(wexpr.return_type, out_dt, 0ULL, 0ULL, true, state.device_id));
            continue;
        }

        TcrDeviceTable work;
        work.row_count = input.row_count;
        work.device_id = state.device_id;

        TqexTcrWindowSpec spec;
        std::memset(&spec, 0, sizeof(spec));
        spec.func_kind = static_cast<int32_t>(func_kind);
        spec.frame_kind = static_cast<int32_t>(frame_kind);
        PopulateWindowKeyColumns(state, input, wexpr, work, spec);

        const bool needs_val =
            (func_kind != TQEX_WIN_ROW_NUMBER && func_kind != TQEX_WIN_RANK &&
             func_kind != TQEX_WIN_DENSE_RANK && func_kind != TQEX_WIN_COUNT_STAR);
        uint8_t decimal_post_scale = 0u;
        TqexTcrDType val_dtype = TQEX_TCR_I64;
        LogicalType val_ltype = LogicalType::BIGINT;
        uint64_t init_varchar_cap = 0ULL;
        TcrDeviceColumn indirect_lag_val_col;
        bool use_indirect_lag_lead = false;

        if (needs_val) {
            if (wexpr.children.empty() || !wexpr.children[0]) {
                throw InternalException("Window function missing required input child");
            }
            TcrDeviceColumn vcol =
                EvaluateExprOnGpu(state, input, *wexpr.children[0], ExprLoweringSite::AGG_INPUT);
            val_ltype = wexpr.children[0]->return_type;
            if (val_ltype.id() == LogicalTypeId::SQLNULL &&
                (func_kind == TQEX_WIN_FIRST_VALUE || func_kind == TQEX_WIN_LAST_VALUE ||
                 func_kind == TQEX_WIN_MIN || func_kind == TQEX_WIN_MAX ||
                 func_kind == TQEX_WIN_SUM_I128 || func_kind == TQEX_WIN_SUM_F64 ||
                 func_kind == TQEX_WIN_AVG)) {
                state.RecordVariant("window.tcr_native_gpu", "tcr_window");
                out.columns.push_back(
                    MakeAllNullColumnOnGpu(wexpr.return_type, input.row_count, state.device_id));
                continue;
            }
            if (val_ltype.id() == LogicalTypeId::DECIMAL) {
                const uint8_t dec_s = DecimalType::GetScale(val_ltype);
                if (func_kind == TQEX_WIN_AVG && dec_s > 0u) {
                    decimal_post_scale = dec_s;
                } else if (func_kind == TQEX_WIN_SUM_F64 && dec_s > 0u) {
                    vcol = CastColumnOnGpu(state, vcol, LogicalType::DOUBLE);
                    val_ltype = LogicalType::DOUBLE;
                }
            }
            val_dtype = vcol.dtype;
            if (val_dtype == TQEX_TCR_VARCHAR) {
                init_varchar_cap =
                    vcol.IsFlat() ? std::max<uint64_t>(256ULL, vcol.byte_count * 2ULL)
                                  : std::max<uint64_t>(256ULL, input.row_count * 16ULL);
            }

            if (func_kind == TQEX_WIN_LAG || func_kind == TQEX_WIN_LEAD) {
                spec.lag_lead_offset = 1LL;
                if (wexpr.offset_expr) {
                    if (wexpr.offset_expr->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT &&
                        wexpr.offset_expr->Cast<BoundConstantExpression>().value.IsNull()) {
                        state.RecordVariant("window.tcr_native_gpu", "tcr_window");
                        out.columns.push_back(MakeAllNullColumnOnGpu(
                            wexpr.return_type, input.row_count, state.device_id));
                        continue;
                    }
                    int64_t off_v = 1LL;
                    if (!TryExtractConstInt64Win(*wexpr.offset_expr, off_v)) {
                        throw NotImplementedException("Non-constant LAG/LEAD offset unsupported");
                    }
                    spec.lag_lead_offset = off_v;
                }
                const bool def_is_const_null =
                    !wexpr.default_expr ||
                    (wexpr.default_expr->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT &&
                     wexpr.default_expr->Cast<BoundConstantExpression>().value.IsNull());
                int64_t def_bits = 0LL;
                const bool direct_fixed_ok =
                    (val_dtype != TQEX_TCR_VARCHAR) &&
                    (def_is_const_null ||
                     (val_dtype != TQEX_TCR_I128 &&
                      TryExtractWindowDefaultBitsExt(*wexpr.default_expr, val_ltype, val_dtype,
                                                     def_bits)));
                if (direct_fixed_ok) {
                    if (!def_is_const_null) {
                        spec.has_default_value = 1u;
                        spec.default_i64_or_bits = def_bits;
                    }
                    spec.value_col_idx = static_cast<uint32_t>(work.columns.size());
                    work.columns.push_back(std::move(vcol));
                } else {
                    use_indirect_lag_lead = true;
                    indirect_lag_val_col = std::move(vcol);
                    TcrDeviceColumn orig_rid_col;
                    orig_rid_col.logical_type = LogicalType::INTEGER;
                    orig_rid_col.dtype = TQEX_TCR_I32;
                    orig_rid_col.row_count = input.row_count;
                    orig_rid_col.has_nulls = false;
                    orig_rid_col.device_id = state.device_id;
                    orig_rid_col.data = MakeArangeI32OnGpu(0LL, input.row_count, state.device_id);
                    state.RecordKernelLaunch(1ULL);
                    spec.has_default_value = 1u;
                    spec.default_i64_or_bits = -1LL;
                    spec.value_col_idx = static_cast<uint32_t>(work.columns.size());
                    work.columns.push_back(std::move(orig_rid_col));
                }
            } else {
                spec.value_col_idx = static_cast<uint32_t>(work.columns.size());
                work.columns.push_back(std::move(vcol));
            }
        }

        if (work.columns.empty()) {
            work.columns.push_back(MakeConstantColumnOnGpu(
                Value::TINYINT(0), LogicalType::TINYINT, input.row_count, state.device_id));
        }

        if (use_indirect_lag_lead) {
            EnsureTableFlatOnGpu(work, state.device_id);
            TcrDeviceColumn src_rids = AllocateDeviceColumn(
                LogicalType::INTEGER, TQEX_TCR_I32, input.row_count, 0ULL, true, state.device_id);
            std::vector<TqexTcrColumnView> work_views;
            const TqexTcrTableDesc work_desc = work.BuildTableDesc(work_views);
            TqexTcrColumnView rids_view = src_rids.MakeMutableView();
            if (frame_kind == TQEX_WIN_FRAME_ROWS_BOUNDED && has_bounded_api) {
                DispatchTcrWindowBounded(work_desc, spec, &bounds_spec, rids_view,
                                         state.device_id);
            } else {
                DispatchTcrWindow(work_desc, spec, rids_view, state.device_id);
            }
            state.RecordVariant("window.tcr_native_gpu", "tcr_window");
            state.RecordKernelLaunch(1ULL);
            src_rids.row_count = rids_view.row_count;
            src_rids.has_nulls = (rids_view.has_nulls != 0u);

            TcrDeviceColumn gathered = GatherTcrColumn(
                indirect_lag_val_col, src_rids.data.As<int32_t>(), input.row_count, true,
                state.device_id);
            state.RecordKernelLaunch(1ULL);

            TcrDeviceColumn dst;
            const bool def_is_const_null =
                !wexpr.default_expr ||
                (wexpr.default_expr->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT &&
                 wexpr.default_expr->Cast<BoundConstantExpression>().value.IsNull());
            if (def_is_const_null) {
                dst = std::move(gathered);
            } else {
                TcrDeviceColumn def_col = EvaluateExprOnGpu(
                    state, input, *wexpr.default_expr, ExprLoweringSite::PROJECTION);
                if (def_col.logical_type != gathered.logical_type) {
                    def_col = CastColumnOnGpu(state, def_col, gathered.logical_type);
                }
                if (def_col.IsStoreRef()) {
                    EnsureFlatOnGpu(def_col, state.device_id);
                }
                if (gathered.IsStoreRef()) {
                    EnsureFlatOnGpu(gathered, state.device_id);
                }

                TqexExprProgramDesc inb_prog;
                std::memset(&inb_prog, 0, sizeof(inb_prog));
                inb_prog.num_instructions = 3u;
                inb_prog.output_reg = 2u;
                inb_prog.output_dtype = TQEX_TCR_BOOL;
                inb_prog.num_inputs = 1u;
                inb_prog.max_live_regs = 3u;
                SetWinExprInstr(inb_prog.instructions[0], TQEX_EOP_COLUMN, 0, 0, 0, 0,
                                TQEX_TCR_I32);
                SetWinExprInstr(inb_prog.instructions[1], TQEX_EOP_CONSTANT, 1, 0, 0, 0,
                                TQEX_TCR_I32, 0LL);
                SetWinExprInstr(inb_prog.instructions[2], TQEX_EOP_GREATER_THAN_OR_EQUAL, 2, 0, 1,
                                0, TQEX_TCR_BOOL);
                std::vector<const TcrDeviceColumn *> inb_ins(1u, &src_rids);
                TcrDeviceColumn in_bounds =
                    RunCompiledProgramOnGpu(state, inb_prog, inb_ins, LogicalType::BOOLEAN);

                TqexExprProgramDesc mux_prog;
                std::memset(&mux_prog, 0, sizeof(mux_prog));
                mux_prog.num_instructions = 4u;
                mux_prog.output_reg = 3u;
                mux_prog.output_dtype = static_cast<uint8_t>(gathered.dtype);
                mux_prog.num_inputs = 3u;
                mux_prog.max_live_regs = 4u;
                if (gathered.dtype == TQEX_TCR_I128) {
                    mux_prog.flags |= TQEX_EXPR_PROG_FLAG_USES_INT128;
                }
                if (gathered.dtype == TQEX_TCR_VARCHAR) {
                    mux_prog.flags |= TQEX_EXPR_PROG_FLAG_PRODUCES_VARCHAR;
                }
                SetWinExprInstr(mux_prog.instructions[0], TQEX_EOP_COLUMN, 0, 0, 0, 0,
                                TQEX_TCR_BOOL);
                SetWinExprInstr(mux_prog.instructions[1], TQEX_EOP_COLUMN, 1, 1, 0, 0,
                                static_cast<uint8_t>(gathered.dtype));
                SetWinExprInstr(mux_prog.instructions[2], TQEX_EOP_COLUMN, 2, 2, 0, 0,
                                static_cast<uint8_t>(def_col.dtype));
                SetWinExprInstr(mux_prog.instructions[3], TQEX_EOP_CASE_WHEN, 3, 0, 1, 2,
                                static_cast<uint8_t>(gathered.dtype));
                std::vector<const TcrDeviceColumn *> mux_ins;
                mux_ins.push_back(&in_bounds);
                mux_ins.push_back(&gathered);
                mux_ins.push_back(&def_col);
                dst = RunCompiledProgramOnGpu(state, mux_prog, mux_ins, gathered.logical_type);
            }

            TqexTcrDType expected_dt = dst.dtype;
            TryMapLogicalTypeToBridgeDType(wexpr.return_type, expected_dt);
            if (dst.dtype != expected_dt) {
                dst = CastColumnOnGpu(state, dst, wexpr.return_type);
            } else {
                dst.logical_type = wexpr.return_type;
            }
            out.columns.push_back(std::move(dst));
            continue;
        }

        TqexTcrDType kernel_out_dtype = TQEX_TCR_I64;
        switch (func_kind) {
        case TQEX_WIN_ROW_NUMBER:
        case TQEX_WIN_RANK:
        case TQEX_WIN_DENSE_RANK:
        case TQEX_WIN_COUNT:
        case TQEX_WIN_COUNT_STAR:
            kernel_out_dtype = TQEX_TCR_I64;
            break;
        case TQEX_WIN_SUM_I128:
            kernel_out_dtype = TQEX_TCR_I128;
            break;
        case TQEX_WIN_SUM_F64:
        case TQEX_WIN_AVG:
            kernel_out_dtype = TQEX_TCR_F64;
            break;
        case TQEX_WIN_LAG:
        case TQEX_WIN_LEAD:
        case TQEX_WIN_MIN:
        case TQEX_WIN_MAX:
        case TQEX_WIN_FIRST_VALUE:
        case TQEX_WIN_LAST_VALUE:
            kernel_out_dtype = val_dtype;
            break;
        default:
            throw NotImplementedException("Unsupported window function kind");
        }

        // Route bounded ROWS frames, FIRST_VALUE/LAST_VALUE, and VARCHAR MIN/MAX/COUNT through
        // `tqex_tcr_window_eval_bounded_v1` (which handles all 14 functions & all 4 frame modes,
        // including exact peer-tie RANGE framing and 2-pass VARCHAR gather).
        const bool use_bounded_kernel =
            has_bounded_api &&
            (frame_kind == TQEX_WIN_FRAME_ROWS_BOUNDED || has_bounded ||
             func_kind == TQEX_WIN_FIRST_VALUE || func_kind == TQEX_WIN_LAST_VALUE ||
             ((func_kind == TQEX_WIN_MIN || func_kind == TQEX_WIN_MAX ||
               func_kind == TQEX_WIN_COUNT) &&
              val_dtype == TQEX_TCR_VARCHAR));

        TcrDeviceColumn dst;
        if (use_bounded_kernel) {
            EnsureWindowWorkTableReady(work, state.device_id, /*require_all_flat=*/false);
            const TqexTcrWindowBoundedFrameSpec *bounds_ptr =
                (frame_kind == TQEX_WIN_FRAME_ROWS_BOUNDED) ? &bounds_spec : nullptr;
            dst = RunBoundedWindowEvalOnGpu(state, work, spec, bounds_ptr, wexpr.return_type,
                                            kernel_out_dtype, init_varchar_cap);
        } else {
            if (frame_kind == TQEX_WIN_FRAME_ROWS_BOUNDED ||
                func_kind == TQEX_WIN_FIRST_VALUE || func_kind == TQEX_WIN_LAST_VALUE) {
                throw NotImplementedException(
                    "Native GPU bounded window symbol unavailable for bounded frame / FIRST_VALUE / LAST_VALUE");
            }
            EnsureWindowWorkTableReady(work, state.device_id, /*require_all_flat=*/true);
            dst = AllocateDeviceColumn(wexpr.return_type, kernel_out_dtype, input.row_count, 0ULL,
                                       true, state.device_id);
            std::vector<TqexTcrColumnView> work_views;
            const TqexTcrTableDesc work_desc = work.BuildTableDesc(work_views);
            TqexTcrColumnView dst_view = dst.MakeMutableView();
            DispatchTcrWindow(work_desc, spec, dst_view, state.device_id);
            state.RecordVariant("window.tcr_native_gpu", "tcr_window");
            state.RecordKernelLaunch(1ULL);
            dst.row_count = dst_view.row_count;
            dst.has_nulls = (dst_view.has_nulls != 0u);
        }

        if (decimal_post_scale > 0u) {
            dst = ScaleDecimalF64OnGpu(state, dst, decimal_post_scale);
        }
        TqexTcrDType expected_dt = dst.dtype;
        TryMapLogicalTypeToBridgeDType(wexpr.return_type, expected_dt);
        if (dst.dtype != expected_dt) {
            dst = CastColumnOnGpu(state, dst, wexpr.return_type);
        } else {
            dst.logical_type = wexpr.return_type;
        }
        out.columns.push_back(std::move(dst));
    }

    return out;
}

bool TryExecuteQualifyTopKFilter(TcrExecRuntimeState &state, const TcrExecNode &filter_node,
                                 TcrDeviceTable &out_table) {
    if (filter_node.kind != TcrExecNodeKind::FILTER || filter_node.children.size() != 1u ||
        !filter_node.children[0] ||
        filter_node.children[0]->kind != TcrExecNodeKind::WINDOW) {
        return false;
    }
    if (!GetNativeAnalyticalApi().HasTcrWindowQualifyTopK()) {
        return false;
    }
    // Honor unrelated forced variants honestly by letting standard execution handle them if
    // a specific non-window variant (e.g. expression VM) is forced on the filter itself.
    if (!state.forced_variant.empty() && state.forced_variant != "window.tcr_native_gpu") {
        return false;
    }

    const TcrExecNode &win_node = *filter_node.children[0];
    if (win_node.children.size() != 1u || !win_node.children[0] || win_node.expressions.empty()) {
        return false;
    }

    idx_t qualify_widx = filter_node.qualify_window_expr_idx;
    idx_t qualify_fidx = filter_node.qualify_filter_expr_idx;
    TqexTcrWindowFunc qualify_fn = filter_node.qualify_func_kind;
    int64_t qualify_k = filter_node.qualify_k;
    bool qualify_strict_lt = filter_node.qualify_strict_lt;

    if (!filter_node.has_qualify_topk) {
        if (!TryDetectVacuousQualifyTopK(filter_node, win_node, qualify_widx, qualify_fidx,
                                         qualify_fn, qualify_k, qualify_strict_lt)) {
            return false;
        }
    }

    if (qualify_widx >= win_node.expressions.size() ||
        qualify_fidx >= filter_node.expressions.size() || !win_node.expressions[qualify_widx] ||
        win_node.expressions[qualify_widx]->GetExpressionClass() !=
            ExpressionClass::BOUND_WINDOW) {
        return false;
    }

    const BoundWindowExpression &wexpr =
        win_node.expressions[qualify_widx]->Cast<BoundWindowExpression>();
    if (wexpr.partitions.size() > TQEX_TCR_RA_MAX_KEYS ||
        wexpr.orders.size() > TQEX_TCR_RA_MAX_KEYS) {
        return false;
    }
    if (qualify_fn != TQEX_WIN_ROW_NUMBER && qualify_fn != TQEX_WIN_RANK &&
        qualify_fn != TQEX_WIN_DENSE_RANK) {
        return false;
    }
    CheckNonBinaryCollationOrThrow(wexpr);
    std::string fail_reason;
    const TqexTcrWindowFrameKind fkind = ClassifyWindowFrame(wexpr, fail_reason);
    if (fkind == TQEX_WIN_FRAME_UNSUPPORTED) {
        throw NotImplementedException("Unsupported GPU window frame: " + fail_reason);
    }

    // Check which columns of `win_node` are actually needed by residual predicates or output.
    const size_t n_win_exprs = win_node.expressions.size();
    if (win_node.output_bindings.size() < n_win_exprs) {
        return false;
    }
    const size_t base_col_count = win_node.output_bindings.size() - n_win_exprs;
    const ColumnBinding expected_rank_bind(win_node.window_index, qualify_widx);
    if (win_node.output_bindings[base_col_count + qualify_widx] != expected_rank_bind) {
        return false;
    }

    std::unordered_set<uint64_t> residual_binds;
    std::unordered_set<idx_t> residual_refs;
    bool has_residual_preds = false;
    for (size_t fi = 0u; fi < filter_node.expressions.size(); ++fi) {
        if (fi == static_cast<size_t>(qualify_fidx)) {
            continue;
        }
        if (filter_node.expressions[fi]) {
            has_residual_preds = true;
            if (ExprContainsErrorFunction(*filter_node.expressions[fi])) {
                return false;
            }
            CollectExprBindingsWin(*filter_node.expressions[fi], residual_binds, residual_refs);
        }
    }

    // If any sibling window expression in `win_node` is referenced or might throw, decline so
    // standard ExecuteWindowNode computes full-partition window outputs accurately.
    std::vector<uint8_t> win_col_needed(n_win_exprs, 0u);
    if (filter_node.projection_map.empty()) {
        for (size_t w = 0u; w < n_win_exprs; ++w) {
            win_col_needed[w] = 1u;
        }
    } else {
        for (size_t i = 0u; i < filter_node.projection_map.size(); ++i) {
            const idx_t slot = filter_node.projection_map[i];
            if (slot >= base_col_count && (slot - base_col_count) < n_win_exprs) {
                win_col_needed[slot - base_col_count] = 1u;
            }
        }
    }
    for (size_t w = 0u; w < n_win_exprs; ++w) {
        const size_t slot = base_col_count + w;
        if (residual_refs.find(static_cast<idx_t>(slot)) != residual_refs.end() ||
            residual_binds.find(PackWindowBindingKey(win_node.output_bindings[slot])) !=
                residual_binds.end()) {
            win_col_needed[w] = 1u;
        }
        if (w != static_cast<size_t>(qualify_widx)) {
            if (win_col_needed[w] != 0u) {
                return false;
            }
            if (win_node.expressions[w] && ExprContainsErrorFunction(*win_node.expressions[w])) {
                return false;
            }
        }
    }
    const bool need_rank_col = (win_col_needed[qualify_widx] != 0u);

    // Execute the window's input child on GPU.
    TcrDeviceTable base_in = ExecuteTcrExecNode(state, *win_node.children[0]);
    EnsureHostTableUploadedToGpu(state, base_in);
    EnsureCompactedOnGpu(base_in, state.device_id);

    if (base_in.columns.size() != base_col_count) {
        return false;
    }

    if (base_in.row_count == 0ULL) {
        state.RecordVariant("window.tcr_native_gpu", "tcr_window");
        out_table = MakeEmptyWindowSchemaTable(filter_node.output_types,
                                               filter_node.output_bindings, state.device_id);
        return true;
    }

    // Build key-only work table (zero wide payload materialization before Top-K pruning).
    TcrDeviceTable work;
    work.row_count = base_in.row_count;
    work.device_id = state.device_id;
    TqexTcrWindowSpec spec;
    std::memset(&spec, 0, sizeof(spec));
    spec.func_kind = static_cast<int32_t>(qualify_fn);
    spec.frame_kind = static_cast<int32_t>(fkind);
    PopulateWindowKeyColumns(state, base_in, wexpr, work, spec);
    if (work.columns.empty()) {
        work.columns.push_back(MakeConstantColumnOnGpu(
            Value::TINYINT(0), LogicalType::TINYINT, base_in.row_count, state.device_id));
    }
    EnsureWindowWorkTableReady(work, state.device_id, /*require_all_flat=*/false);

    std::vector<TqexTcrColumnView> work_views;
    const TqexTcrTableDesc work_desc = work.BuildTableDesc(work_views);

    TcrDeviceBuffer d_out_row_ids(base_in.row_count * sizeof(uint32_t), state.device_id);
    uint64_t surviving = 0ULL;

    TcrDeviceColumn rank_col;
    TqexTcrColumnView rank_view;
    std::memset(&rank_view, 0, sizeof(rank_view));
    TqexTcrDType rank_dt = TQEX_TCR_I64;
    if (need_rank_col) {
        TqexTcrDType mapped = TQEX_TCR_I64;
        if (TryMapLogicalTypeToBridgeDType(wexpr.return_type, mapped) &&
            (mapped == TQEX_TCR_I64 || mapped == TQEX_TCR_U64 || mapped == TQEX_TCR_I32 ||
             mapped == TQEX_TCR_U32)) {
            rank_dt = mapped;
        }
        rank_col = AllocateDeviceColumn(wexpr.return_type, rank_dt, base_in.row_count, 0ULL, false,
                                        state.device_id);
        rank_view = rank_col.MakeMutableView();
    }

    DispatchTcrWindowQualifyTopK(work_desc, spec, qualify_k, qualify_strict_lt ? 1u : 0u,
                                 d_out_row_ids.As<uint32_t>(), &surviving,
                                 need_rank_col ? &rank_view : nullptr, state.device_id);
    state.RecordVariant("window.tcr_native_gpu", "tcr_window");
    state.RecordKernelLaunch(1ULL);

    if (surviving == 0ULL) {
        out_table = MakeEmptyWindowSchemaTable(filter_node.output_types,
                                               filter_node.output_bindings, state.device_id);
        return true;
    }

    if (need_rank_col) {
        rank_col.row_count = surviving;
        rank_col.has_nulls = false;
        TqexTcrDType expected_dt = rank_col.dtype;
        TryMapLogicalTypeToBridgeDType(wexpr.return_type, expected_dt);
        if (rank_col.dtype != expected_dt) {
            rank_col = CastColumnOnGpu(state, rank_col, wexpr.return_type);
        } else {
            rank_col.logical_type = wexpr.return_type;
        }
    }

    // Fast path when there are NO residual predicates: gather ONLY the columns projected out
    // by `filter_node.projection_map`!
    if (!has_residual_preds) {
        TcrDeviceTable res;
        res.row_count = surviving;
        res.device_id = state.device_id;
        res.bindings = filter_node.output_bindings;
        if (filter_node.projection_map.empty()) {
            res.columns.reserve(win_node.output_bindings.size());
            for (size_t c = 0u; c < base_col_count; ++c) {
                res.columns.push_back(GatherTcrColumn(
                    base_in.columns[c], d_out_row_ids.As<int32_t>(), surviving, false,
                    state.device_id));
            }
            // Only 1 window col can be present when projection_map is empty & no sibling needed.
            res.columns.push_back(std::move(rank_col));
        } else {
            res.columns.reserve(filter_node.projection_map.size());
            for (size_t i = 0u; i < filter_node.projection_map.size(); ++i) {
                const idx_t slot = filter_node.projection_map[i];
                if (slot < base_col_count) {
                    res.columns.push_back(GatherTcrColumn(
                        base_in.columns[slot], d_out_row_ids.As<int32_t>(), surviving, false,
                        state.device_id));
                } else if (slot == base_col_count + qualify_widx) {
                    res.columns.push_back(ShareTcrColumn(rank_col));
                } else {
                    throw InternalException(
                        "TryExecuteQualifyTopKFilter encountered unexpected sibling window slot");
                }
            }
        }
        out_table = std::move(res);
        return true;
    }

    // Residual predicates present: materialize surviving rows of `base_in` + `rank_col`, evaluate
    // the remaining predicates on the small surviving table, compact, and apply `projection_map`.
    TcrDeviceTable win_surv;
    win_surv.row_count = surviving;
    win_surv.device_id = state.device_id;
    win_surv.bindings = win_node.output_bindings;
    win_surv.columns.reserve(win_node.output_bindings.size());
    for (size_t c = 0u; c < base_col_count; ++c) {
        win_surv.columns.push_back(GatherTcrColumn(base_in.columns[c], d_out_row_ids.As<int32_t>(),
                                                   surviving, false, state.device_id));
    }
    for (size_t w = 0u; w < n_win_exprs; ++w) {
        if (w == static_cast<size_t>(qualify_widx) && need_rank_col) {
            win_surv.columns.push_back(std::move(rank_col));
        } else {
            win_surv.columns.push_back(
                MakeAllNullColumnOnGpu(win_node.output_types[base_col_count + w], surviving,
                                       state.device_id));
        }
    }

    vector<unique_ptr<Expression>> residual_exprs;
    for (size_t fi = 0u; fi < filter_node.expressions.size(); ++fi) {
        if (fi != static_cast<size_t>(qualify_fidx) && filter_node.expressions[fi]) {
            residual_exprs.push_back(filter_node.expressions[fi]->Copy());
        }
    }

    TcrDeviceColumn pred =
        EvaluateConjunctionOnGpu(state, win_surv, residual_exprs, ExprLoweringSite::WHERE_FILTER);
    if (pred.dtype != TQEX_TCR_BOOL) {
        pred = CastColumnOnGpu(state, pred, LogicalType::BOOLEAN);
    }
    if (pred.IsStoreRef()) {
        EnsureFlatOnGpu(pred, state.device_id);
    }

    TcrDeviceBuffer d_final_ids(surviving * sizeof(uint32_t), state.device_id);
    uint64_t final_n = 0ULL;
    const TcrPrimitivesApiTable &papi = GetTcrPrimitivesApi();
    CheckTcrStatus(
        papi.select_nonzero(pred.data.As<uint8_t>(),
                            pred.has_nulls ? pred.valid_bits.As<uint64_t>() : nullptr, surviving,
                            d_final_ids.As<uint32_t>(), &final_n, state.device_id),
        "TryExecuteQualifyTopKFilter:residual_select_nonzero");
    state.RecordKernelLaunch(1ULL);

    if (final_n == 0ULL) {
        out_table = MakeEmptyWindowSchemaTable(filter_node.output_types,
                                               filter_node.output_bindings, state.device_id);
        return true;
    }

    TcrDeviceTable final_tbl;
    final_tbl.row_count = final_n;
    final_tbl.device_id = state.device_id;
    final_tbl.bindings = filter_node.output_bindings;
    if (filter_node.projection_map.empty()) {
        final_tbl.columns.reserve(win_surv.columns.size());
        for (size_t c = 0u; c < win_surv.columns.size(); ++c) {
            final_tbl.columns.push_back(GatherTcrColumn(
                win_surv.columns[c], d_final_ids.As<int32_t>(), final_n, false, state.device_id));
        }
    } else {
        final_tbl.columns.reserve(filter_node.projection_map.size());
        for (size_t i = 0u; i < filter_node.projection_map.size(); ++i) {
            const idx_t slot = filter_node.projection_map[i];
            final_tbl.columns.push_back(GatherTcrColumn(
                win_surv.columns[slot], d_final_ids.As<int32_t>(), final_n, false,
                state.device_id));
        }
    }
    out_table = std::move(final_tbl);
    return true;
}

} // namespace tqex
} // namespace duckdb
