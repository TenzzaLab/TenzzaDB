// SPDX-License-Identifier: Apache-2.0
// Native GPU Extended Window Execution (F9):
//   - Bounded ROWS frames via `tenzza_window_eval_bounded`
//   - Native GPU FIRST_VALUE / LAST_VALUE across numeric, DECIMAL, float w/ NaN, and VARCHAR
//   - Fused QUALIFY Top-K (`FILTER -> WINDOW`) via `tenzza_window_qualify_topk`
// Strict -std=c++11.

#include "executor/ops_window_ext.hpp"
#include "executor/ops_window_distinct.hpp"
#include "executor/ops_window_framed_distinct.hpp"
#include "executor/ops_window_partitioned.hpp"
#include "executor/ops_m4_general.hpp"

#include "plan/memory_bounded_policy.hpp"
#include "planner/fragment_tpch_ops.hpp"
#include "planner/scalar_value.hpp"
#include "abi/ops_dispatch.hpp"
#include "abi/nested_column_bridge.hpp"
#include "executor/composite_keys.hpp"
#include "executor/dag_cte_cache.hpp"
#include "executor/ops_pruner_helpers.hpp"
#include "abi/primitives_loader.hpp"

#include "duckdb/common/exception.hpp"
#include "duckdb/common/types/decimal.hpp"
#include "duckdb/planner/expression/bound_between_expression.hpp"
#include "duckdb/planner/expression/bound_cast_expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_comparison_expression.hpp"
#include "duckdb/planner/expression/bound_conjunction_expression.hpp"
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
namespace tenzza {

// Defined in fragment_executor.cpp.
void EnsureHostTableUploadedToGpu(ExecRuntimeState &state, DeviceTable &tbl);

namespace {

inline uint64_t PackWindowBindingKey(const ColumnBinding &b) {
    return (static_cast<uint64_t>(b.table_index) << 32u) |
           static_cast<uint64_t>(static_cast<uint32_t>(b.column_index));
}

void SetWinExprInstr(TenzzaExprInstr &ins, uint8_t opcode, uint8_t dst, uint8_t s0, uint8_t s1,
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

DeviceTable MakeEmptyWindowSchemaTable(const vector<LogicalType> &types,
                                          const vector<ColumnBinding> &bindings,
                                          int32_t device_id) {
    DeviceTable tbl;
    tbl.row_count = 0ULL;
    tbl.device_id = device_id;
    tbl.bindings = bindings;
    tbl.columns.reserve(types.size());
    for (size_t i = 0u; i < types.size(); ++i) {
        TenzzaDType dt = TENZZA_DTYPE_I64;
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
                                    TenzzaDType val_dtype, int64_t &out_bits) {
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
    uint64_t hi = 0;
    return val_dtype != TENZZA_DTYPE_I128 && val_dtype != TENZZA_DTYPE_VARCHAR &&
           ExtractFixedConstant(v, out_bits, hi);
}

uint32_t EncodeWindowOrderFlag(const BoundOrderByNode &ord) {
    uint32_t fl = (ord.type == OrderType::DESCENDING) ? TENZZA_ORDER_DESC : TENZZA_ORDER_ASC;
    if (ord.null_order == OrderByNullType::NULLS_LAST ||
        ord.null_order == OrderByNullType::ORDER_DEFAULT) {
        fl |= TENZZA_ORDER_NULLS_LAST;
    } else {
        fl |= TENZZA_ORDER_NULLS_FIRST;
    }
    return fl;
}

void PopulateWindowKeyColumns(ExecRuntimeState &state, const DeviceTable &input,
                              const BoundWindowExpression &wexpr, DeviceTable &work,
                              TenzzaWindowSpec &spec) {
    // Rank only the runs wider than one column. Native window sorting is
    // the final lexicographic pass over the projected keys.
    auto bind_keys = [&](bool ordered) -> uint32_t {
        const CompositeKeyLayout layout(ordered ? wexpr.orders.size() : wexpr.partitions.size());
        auto *slots = ordered ? spec.order_col_idxs : spec.partition_col_idxs;
        auto column_at = [&](size_t i) -> DeviceColumn {
            const auto &expr = ordered ? *wexpr.orders[i].expression : *wexpr.partitions[i];
            DeviceColumn col = EvaluateExprOnGpu(state, input, expr, ExprLoweringSite::PROJECTION);
            if (col.logical_type.id() == LogicalTypeId::INTERVAL ||
                col.logical_type.id() == LogicalTypeId::TIME_TZ) {
                return MakeTemporalComparisonKey(state, col);
            }
            return col;
        };
        auto flags_at = [&](size_t i) -> uint32_t {
            return ordered ? EncodeWindowOrderFlag(wexpr.orders[i]) : 0u;
        };
        for (size_t i = 0; i < layout.Size(); ++i) {
            slots[i] = static_cast<uint32_t>(work.columns.size());
            if (ordered) spec.order_flags[i] = layout.Flags(i, flags_at(layout.Begin(i)));
            work.columns.push_back(ProjectCompositeKey(state, input.row_count, layout, i, column_at, flags_at));
        }
        return static_cast<uint32_t>(layout.Size());
    };
    spec.num_partition_keys = bind_keys(false);
    spec.num_order_keys = bind_keys(true);
}

// Ensures any column unsupported as a compressed store-ref by `window_bounded.hip` is
// flattened while preserving zero-copy compressed refs on device 0 when supported.
void EnsureWindowWorkTableReady(DeviceTable &work, int32_t device_id,
                                bool require_all_flat) {
    for (size_t c = 0u; c < work.columns.size(); ++c) {
        if (work.columns[c].IsNativeNested()) {
            work.columns[c] = EncodeNativeNestedSortKeyOnGpu(work.columns[c], device_id);
        } else if (work.columns[c].IsTransientDict()) {
            EnsureFlatOnGpu(work.columns[c], device_id);
        }
    }
    if (require_all_flat || device_id != 0) {
        EnsureTableFlatOnGpu(work, device_id);
        return;
    }
    for (size_t c = 0u; c < work.columns.size(); ++c) {
        DeviceColumn &col = work.columns[c];
        if (!col.IsStoreRef()) {
            continue;
        }
        if (col.IsIndexedStoreRef()) {
            if (!col.CanUseIndexedFlexStr()) {
                EnsureFlatOnGpu(col, device_id);
            }
            continue;
        }
        if (col.storage_kind == TENZZA_STORAGE_FIXED_COMP_REF &&
            (col.dtype == TENZZA_DTYPE_I128 || col.dtype == TENZZA_DTYPE_VARCHAR)) {
            EnsureFlatOnGpu(col, device_id);
        }
    }
}

TenzzaTableDesc BuildWindowTableDescAllowIndexed(const DeviceTable &work,
                                                  std::vector<TenzzaColumnView> &views_out) {
    views_out.clear();
    views_out.reserve(work.columns.size());
    for (size_t c = 0u; c < work.columns.size(); ++c) {
        views_out.push_back(work.columns[c].MakeViewAllowIndexed());
    }
    TenzzaTableDesc desc;
    std::memset(&desc, 0, sizeof(desc));
    desc.num_cols = static_cast<uint32_t>(views_out.size());
    desc.row_count = work.row_count;
    desc.cols = views_out.empty() ? nullptr : &views_out[0];
    return desc;
}

// Executes `tenzza_window_eval_bounded` with automatic 2-pass VARCHAR buffer sizing on
// `TENZZA_WIN_ERR_BUFFER_TOO_SMALL`.
DeviceColumn RunBoundedWindowEvalOnGpu(ExecRuntimeState &state,
                                          const DeviceTable &work,
                                          const TenzzaWindowSpec &spec,
                                          const TenzzaWindowBoundedFrameSpec *bounds_or_null,
                                          const LogicalType &return_type,
                                          TenzzaDType kernel_out_dtype,
                                          uint64_t initial_varchar_cap) {
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    if (!api.HasWindowBounded()) {
        throw NotImplementedException(
            "Native GPU bounded window symbol (tenzza_window_eval_bounded) is unavailable");
    }

    std::vector<TenzzaColumnView> work_views;
    const TenzzaTableDesc work_desc = BuildWindowTableDescAllowIndexed(work, work_views);

    if (kernel_out_dtype != TENZZA_DTYPE_VARCHAR) {
        DeviceColumn dst = AllocateDeviceColumn(return_type, kernel_out_dtype, work.row_count,
                                                   0ULL, true, state.device_id);
        TenzzaColumnView dst_view = dst.MakeMutableView();
        DispatchWindowBounded(work_desc, spec, bounds_or_null, dst_view, state.device_id);
        state.RecordVariant("window.native_gpu", "native_window");
        state.RecordKernelLaunch(1ULL);
        dst.row_count = dst_view.row_count;
        dst.has_nulls = (dst_view.has_nulls != 0u);
        return dst;
    }

    uint64_t byte_cap = std::max<uint64_t>(64ULL, initial_varchar_cap);
    DeviceColumn dst = AllocateDeviceColumn(return_type, TENZZA_DTYPE_VARCHAR, work.row_count,
                                               byte_cap, true, state.device_id);
    for (int attempt = 0; attempt < 2; ++attempt) {
        TenzzaColumnView dst_view = dst.MakeMutableView();
        dst_view.byte_count = byte_cap;
        const int32_t rc = api.window_eval_bounded(&work_desc, &spec, bounds_or_null,
                                                       &dst_view, state.device_id);
        if (rc == TENZZA_WIN_ERR_BUFFER_TOO_SMALL && attempt == 0) {
            const uint64_t needed = dst_view.byte_count;
            if (needed > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
                ThrowOnWindowStatus(rc);
            }
            byte_cap = std::max<uint64_t>(64ULL, needed);
            dst.data.Allocate(byte_cap, state.device_id);
            dst.byte_count = byte_cap;
            continue;
        }
        ThrowOnWindowStatus(rc);
        state.RecordVariant("window.native_gpu", "native_window");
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

void FlattenQualifyAndConjuncts(const Expression &expr, std::vector<const Expression *> &out) {
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_CONJUNCTION) {
        const BoundConjunctionExpression &conj = expr.Cast<BoundConjunctionExpression>();
        if (conj.type == ExpressionType::CONJUNCTION_AND) {
            for (size_t i = 0u; i < conj.children.size(); ++i) {
                if (conj.children[i]) {
                    FlattenQualifyAndConjuncts(*conj.children[i], out);
                }
            }
            return;
        }
    }
    out.push_back(&expr);
}

bool ResolveWindowColThroughProjs(const Expression &col_expr,
                                  const std::vector<const ExecNode *> &peeled_projs,
                                  const ExecNode &win_node, idx_t &widx_out) {
    const Expression *cur = &col_expr;
    for (size_t p = 0u; p < peeled_projs.size(); ++p) {
        const ExecNode *proj = peeled_projs[p];
        const Expression *next = nullptr;
        if (cur && cur->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
            const BoundColumnRefExpression &cr = cur->Cast<BoundColumnRefExpression>();
            for (size_t pi = 0u; pi < proj->output_bindings.size() && pi < proj->expressions.size();
                 ++pi) {
                if (proj->output_bindings[pi] == cr.binding) {
                    next = proj->expressions[pi].get();
                    break;
                }
            }
        } else if (cur && cur->GetExpressionClass() == ExpressionClass::BOUND_REF) {
            const idx_t idx = cur->Cast<BoundReferenceExpression>().index;
            if (idx < proj->expressions.size()) {
                next = proj->expressions[idx].get();
            }
        }
        if (!next) {
            return false;
        }
        cur = next;
    }
    if (!cur) {
        return false;
    }
    const size_t n_win = win_node.expressions.size();
    const size_t base_cnt =
        (win_node.output_bindings.size() >= n_win) ? (win_node.output_bindings.size() - n_win) : 0u;
    if (cur->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
        const BoundColumnRefExpression &inner = cur->Cast<BoundColumnRefExpression>();
        if (inner.binding.table_index == win_node.window_index &&
            inner.binding.column_index < n_win) {
            widx_out = inner.binding.column_index;
            return true;
        }
    } else if (cur->GetExpressionClass() == ExpressionClass::BOUND_REF) {
        const idx_t idx = cur->Cast<BoundReferenceExpression>().index;
        if (idx >= base_cnt && (idx - base_cnt) < n_win) {
            widx_out = idx - base_cnt;
            return true;
        }
    }
    return false;
}

bool ExtractPeelableIntConstWin(const Expression &expr, int64_t &val_out) {
    const Expression *e = &expr;
    while (e && e->GetExpressionClass() == ExpressionClass::BOUND_CAST) {
        const BoundCastExpression &cast = e->Cast<BoundCastExpression>();
        if (cast.try_cast || !cast.child || !e->return_type.IsIntegral() ||
            !cast.child->return_type.IsIntegral()) {
            return false;
        }
        e = cast.child.get();
    }
    return e != nullptr && e->return_type.IsIntegral() && TryExtractConstInt64Win(*e, val_out);
}

// Returns true iff a single flattened conjunct is strictly guaranteed true for every row emitted
// by `tenzza_window_qualify_topk` (i.e. all rank values `r` in `[1, eff_hi]`).
bool QualifyConjunctSatisfiedByTopK(const Expression &expr,
                                    const std::vector<const ExecNode *> &peeled_projs,
                                    const ExecNode &win_node, idx_t qualify_widx,
                                    int64_t qualify_k, bool strict_lt) {
    if (qualify_k <= 0LL || (strict_lt && qualify_k <= 1LL)) {
        return true; // Vacuous Top-K produces 0 rows; every conjunct is vacuously satisfied.
    }
    const int64_t eff_hi = strict_lt ? (qualify_k - 1LL) : qualify_k;
    const ExpressionClass cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COMPARISON) {
        const BoundComparisonExpression &cmp = expr.Cast<BoundComparisonExpression>();
        if (!cmp.left || !cmp.right) {
            return false;
        }
        const Expression *col_side = nullptr;
        const Expression *const_side = nullptr;
        ExpressionType norm_cmp = cmp.type;
        idx_t widx = 0;
        if (ResolveWindowColThroughProjs(*cmp.left, peeled_projs, win_node, widx) &&
            widx == qualify_widx) {
            col_side = cmp.left.get();
            const_side = cmp.right.get();
        } else if (ResolveWindowColThroughProjs(*cmp.right, peeled_projs, win_node, widx) &&
                   widx == qualify_widx) {
            col_side = cmp.right.get();
            const_side = cmp.left.get();
            switch (norm_cmp) {
            case ExpressionType::COMPARE_LESSTHAN:
                norm_cmp = ExpressionType::COMPARE_GREATERTHAN;
                break;
            case ExpressionType::COMPARE_LESSTHANOREQUALTO:
                norm_cmp = ExpressionType::COMPARE_GREATERTHANOREQUALTO;
                break;
            case ExpressionType::COMPARE_GREATERTHAN:
                norm_cmp = ExpressionType::COMPARE_LESSTHAN;
                break;
            case ExpressionType::COMPARE_GREATERTHANOREQUALTO:
                norm_cmp = ExpressionType::COMPARE_LESSTHANOREQUALTO;
                break;
            default:
                break;
            }
        } else {
            return false;
        }
        (void)col_side;
        int64_t kv = 0LL;
        if (!ExtractPeelableIntConstWin(*const_side, kv)) {
            return false;
        }
        if (norm_cmp == ExpressionType::COMPARE_LESSTHANOREQUALTO) {
            return kv >= eff_hi;
        }
        if (norm_cmp == ExpressionType::COMPARE_LESSTHAN) {
            return kv > eff_hi;
        }
        if (norm_cmp == ExpressionType::COMPARE_GREATERTHANOREQUALTO) {
            return kv <= 1LL;
        }
        if (norm_cmp == ExpressionType::COMPARE_GREATERTHAN) {
            return kv <= 0LL;
        }
        if (norm_cmp == ExpressionType::COMPARE_EQUAL) {
            return (eff_hi == 1LL && kv == 1LL);
        }
        return false;
    }
    if (cls == ExpressionClass::BOUND_BETWEEN) {
        const BoundBetweenExpression &bet = expr.Cast<BoundBetweenExpression>();
        if (!bet.input || !bet.lower || !bet.upper) {
            return false;
        }
        idx_t widx = 0;
        if (!ResolveWindowColThroughProjs(*bet.input, peeled_projs, win_node, widx) ||
            widx != qualify_widx) {
            return false;
        }
        int64_t lo_val = 0LL;
        int64_t hi_val = 0LL;
        if (!ExtractPeelableIntConstWin(*bet.lower, lo_val) ||
            !ExtractPeelableIntConstWin(*bet.upper, hi_val)) {
            return false;
        }
        const bool lo_ok =
            (bet.lower_inclusive && lo_val <= 1LL) || (!bet.lower_inclusive && lo_val <= 0LL);
        const bool hi_ok =
            (bet.upper_inclusive && hi_val >= eff_hi) || (!bet.upper_inclusive && hi_val > eff_hi);
        return lo_ok && hi_ok;
    }
    return false;
}

bool TryDetectVacuousQualifyTopK(const ExecNode &filter_node,
                                 const std::vector<const ExecNode *> &peeled_projs,
                                 const ExecNode &win_node, idx_t &widx_out, idx_t &fidx_out,
                                 TenzzaWindowFunc &func_out, int64_t &k_out, bool &strict_lt_out) {
    for (size_t fi = 0u; fi < filter_node.expressions.size(); ++fi) {
        if (!filter_node.expressions[fi]) {
            continue;
        }
        std::vector<const Expression *> flat;
        FlattenQualifyAndConjuncts(*filter_node.expressions[fi], flat);
        for (size_t ci = 0u; ci < flat.size(); ++ci) {
            if (!flat[ci] || flat[ci]->GetExpressionClass() != ExpressionClass::BOUND_COMPARISON) {
                continue;
            }
            const BoundComparisonExpression &cmp = flat[ci]->Cast<BoundComparisonExpression>();
            if (!cmp.left || !cmp.right) {
                continue;
            }
            const Expression *const_side = nullptr;
            ExpressionType norm_cmp = cmp.type;
            idx_t widx = 0;
            if (ResolveWindowColThroughProjs(*cmp.left, peeled_projs, win_node, widx)) {
                const_side = cmp.right.get();
            } else if (ResolveWindowColThroughProjs(*cmp.right, peeled_projs, win_node, widx)) {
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
            if (!win_node.expressions[widx] ||
                win_node.expressions[widx]->GetExpressionClass() != ExpressionClass::BOUND_WINDOW) {
                continue;
            }
            const BoundWindowExpression &wexpr =
                win_node.expressions[widx]->Cast<BoundWindowExpression>();
            TenzzaWindowFunc fk = TENZZA_WIN_ROW_NUMBER;
            std::string fail_reason;
            if (!TryMapWindowFunctionKind(wexpr, fk, fail_reason)) {
                continue;
            }
            if (fk != TENZZA_WIN_ROW_NUMBER && fk != TENZZA_WIN_RANK &&
                fk != TENZZA_WIN_DENSE_RANK) {
                continue;
            }
            if (ClassifyWindowFrame(wexpr, fail_reason) == TENZZA_WIN_FRAME_UNSUPPORTED) {
                continue;
            }
            int64_t kv = 0LL;
            if (!ExtractPeelableIntConstWin(*const_side, kv)) {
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
    }
    return false;
}

void CollectWindowExprRefsWin(const BoundWindowExpression &wexpr,
                              std::unordered_set<uint64_t> &binds_out,
                              std::unordered_set<idx_t> &refs_out) {
    for (size_t i = 0u; i < wexpr.children.size(); ++i) {
        if (wexpr.children[i]) CollectExprBindingsWin(*wexpr.children[i], binds_out, refs_out);
    }
    for (size_t i = 0u; i < wexpr.partitions.size(); ++i) {
        if (wexpr.partitions[i]) CollectExprBindingsWin(*wexpr.partitions[i], binds_out, refs_out);
    }
    for (size_t i = 0u; i < wexpr.orders.size(); ++i) {
        if (wexpr.orders[i].expression) {
            CollectExprBindingsWin(*wexpr.orders[i].expression, binds_out, refs_out);
        }
    }
    for (size_t i = 0u; i < wexpr.arg_orders.size(); ++i) {
        if (wexpr.arg_orders[i].expression) {
            CollectExprBindingsWin(*wexpr.arg_orders[i].expression, binds_out, refs_out);
        }
    }
    if (wexpr.filter_expr) CollectExprBindingsWin(*wexpr.filter_expr, binds_out, refs_out);
    if (wexpr.start_expr) CollectExprBindingsWin(*wexpr.start_expr, binds_out, refs_out);
    if (wexpr.end_expr) CollectExprBindingsWin(*wexpr.end_expr, binds_out, refs_out);
    if (wexpr.offset_expr) CollectExprBindingsWin(*wexpr.offset_expr, binds_out, refs_out);
    if (wexpr.default_expr) CollectExprBindingsWin(*wexpr.default_expr, binds_out, refs_out);
}

// Reuse is local to consecutive outputs over one already compacted child.
// Require equality of every ordered field, including NULL placement. The frame
// belongs to each evaluator and need not match the other frames.
bool SameWindowInput(const Expression &a, const Expression &b) {
    return a.return_type == b.return_type && !a.IsVolatile() && !b.IsVolatile() &&
           !a.HasParameter() && !b.HasParameter() && !a.HasSubquery() && !b.HasSubquery() &&
           !ExprContainsErrorFunction(a) && !ExprContainsErrorFunction(b) && a.Equals(b);
}

bool SameWindowKeys(const BoundWindowExpression &a, const BoundWindowExpression &b) {
    if (a.partitions.size() != b.partitions.size() || a.orders.size() != b.orders.size())
        return false;
    for (size_t i = 0; i < a.partitions.size(); ++i) {
        if (!SameWindowInput(*a.partitions[i], *b.partitions[i])) return false;
    }
    for (size_t i = 0; i < a.orders.size(); ++i) {
        if (EncodeWindowOrderFlag(a.orders[i]) != EncodeWindowOrderFlag(b.orders[i]) ||
            !SameWindowInput(*a.orders[i].expression, *b.orders[i].expression)) return false;
    }
    return true;
}

void AppendWindowOutput(ExecRuntimeState &state, DeviceTable &out, DeviceColumn dst,
                        const LogicalType &result_type, uint8_t decimal_post_scale) {
    if (decimal_post_scale > 0u) {
        dst = ScaleDecimalF64OnGpu(state, dst, decimal_post_scale);
    }
    TenzzaDType expected_dt = dst.dtype;
    if (!TryMapLogicalTypeToBridgeDType(result_type, expected_dt))
        throw NotImplementedException("Unsupported GPU window result type: " + result_type.ToString());
    if (dst.dtype != expected_dt) {
        dst = CastColumnOnGpu(state, dst, result_type);
        if (dst.dtype != expected_dt)
            throw InternalException("GPU window output has incompatible storage for " + result_type.ToString());
    }
    dst.logical_type = result_type;
    out.columns.push_back(std::move(dst));
}

bool WindowUsesValueColumn(int32_t fn) {
    return fn != TENZZA_WIN_ROW_NUMBER && fn != TENZZA_WIN_RANK && fn != TENZZA_WIN_DENSE_RANK &&
           fn != TENZZA_WIN_PERCENT_RANK && fn != TENZZA_WIN_CUME_DIST && fn != TENZZA_WIN_COUNT_STAR;
}

struct WindowBatch {
    DeviceTable work;
    std::vector<TenzzaWindowSpec> specs;
    std::vector<TenzzaWindowBoundedFrameSpec> bounds;
    std::vector<DeviceColumn> outputs;
    std::vector<const BoundWindowExpression *> exprs;
    std::vector<uint8_t> scales;
    uint64_t value_bytes_per_row = 0;
    bool use_frames = false;

    const DeviceColumn *SharedValue(const Expression &expr) const {
        for (size_t i = 0; i < specs.size(); ++i) {
            if (!WindowUsesValueColumn(specs[i].func_kind)) continue;
            const auto &col = work.columns[specs[i].value_col_idx];
            if (col.logical_type == expr.return_type && SameWindowInput(expr, *exprs[i]->children[0]))
                return &col;
        }
        return nullptr;
    }

    bool CanAppend(const BoundWindowExpression &expr) const {
        // Limit retained value columns to the width of one pair of 64-bit
        // sort buffers. Subsequent batches use the identical scalar evaluator.
        if (exprs.empty() || !GetNativeAnalyticalApi().window_eval_batch) return false;
        std::string wp_ignored;
        if (expr.distinct || exprs.front()->distinct ||
            IsWholePartitionAggViaGroupedExec(expr, wp_ignored) ||
            IsWholePartitionAggViaGroupedExec(*exprs.front(), wp_ignored) ||
            ShouldExecuteViaFramedWindowOnGpu(expr, wp_ignored) ||
            ShouldExecuteViaFramedWindowOnGpu(*exprs.front(), wp_ignored)) {
            return false;
        }
        if (!expr.children.empty()) {
            TenzzaDType dt = TENZZA_DTYPE_I64;
            if (!expr.children[0] ||
                !TryMapLogicalTypeToBridgeDType(expr.children[0]->return_type, dt) ||
                (value_bytes_per_row + DTypeElementBytes(dt) > 2u * sizeof(uint64_t) &&
                 !SharedValue(*expr.children[0])))
                return false;
        }
        return SameWindowKeys(*exprs.front(), expr);
    }

    void ShareKeys(DeviceTable &target, TenzzaWindowSpec &spec) const {
        const auto &src = specs.front();
        spec.num_partition_keys = src.num_partition_keys;
        spec.num_order_keys = src.num_order_keys;
        for (uint32_t i = 0; i < src.num_partition_keys; ++i)
            spec.partition_col_idxs[i] = src.partition_col_idxs[i];
        for (uint32_t i = 0; i < src.num_order_keys; ++i) {
            spec.order_col_idxs[i] = src.order_col_idxs[i];
            spec.order_flags[i] = src.order_flags[i];
        }
        for (uint32_t i = 0; i < src.num_partition_keys + src.num_order_keys; ++i)
            target.columns.push_back(ShareColumn(work.columns[i]));
    }

    void Append(DeviceTable &source, TenzzaWindowSpec spec, bool needs_val,
                DeviceColumn output, const BoundWindowExpression &expr, uint8_t scale,
                const TenzzaWindowBoundedFrameSpec &frame, bool extended) {
        if (specs.empty()) {
            work = std::move(source);
            if (needs_val)
                value_bytes_per_row = DTypeElementBytes(work.columns[spec.value_col_idx].dtype);
        } else if (needs_val) {
            auto &val = source.columns[spec.value_col_idx];
            size_t idx = work.columns.size();
            for (size_t i = 0; i < specs.size(); ++i) {
                const int32_t fn = specs[i].func_kind;
                if (!WindowUsesValueColumn(fn)) continue;
                const auto &prior = work.columns[specs[i].value_col_idx];
                if (prior.dtype == val.dtype && prior.logical_type == val.logical_type &&
                    SameWindowInput(*expr.children[0], *exprs[i]->children[0])) {
                    idx = specs[i].value_col_idx;
                    break;
                }
            }
            if (idx == work.columns.size()) {
                value_bytes_per_row += DTypeElementBytes(val.dtype);
                work.columns.push_back(std::move(val));
            }
            spec.value_col_idx = static_cast<uint32_t>(idx);
        }
        specs.push_back(spec);
        bounds.push_back(frame);
        use_frames = use_frames || extended;
        outputs.push_back(std::move(output));
        exprs.push_back(&expr);
        scales.push_back(scale);
    }

    void Flush(ExecRuntimeState &state, DeviceTable &out) {
        if (specs.empty()) return;
        EnsureWindowWorkTableReady(work, state.device_id, /*require_all_flat=*/!use_frames);
        std::vector<TenzzaColumnView> inputs;
        const auto desc = use_frames ? BuildWindowTableDescAllowIndexed(work, inputs)
                                     : work.BuildTableDesc(inputs);
        std::vector<TenzzaColumnView> dest;
        dest.reserve(outputs.size());
        for (auto &col : outputs) dest.push_back(col.MakeMutableView());
        if (use_frames) {
            const auto api = GetNativeAnalyticalApi().window_eval_frames;
            const int32_t rc = api(&desc, specs.data(), bounds.data(), static_cast<uint32_t>(specs.size()),
                                   dest.data(), state.device_id);
            ThrowOnWindowStatus(rc);
        } else if (specs.size() == 1u) {
            DispatchWindow(desc, specs[0], dest[0], state.device_id);
        } else {
            const int32_t rc = GetNativeAnalyticalApi().window_eval_batch(
                &desc, specs.data(), static_cast<uint32_t>(specs.size()), dest.data(), state.device_id);
            ThrowOnWindowStatus(rc);
        }
        state.RecordVariant("window.native_gpu", "native_window");
        state.RecordKernelLaunch(1ULL);
        for (size_t i = 0; i < outputs.size(); ++i) {
            outputs[i].row_count = dest[i].row_count;
            outputs[i].has_nulls = dest[i].has_nulls != 0;
            AppendWindowOutput(state, out, std::move(outputs[i]), exprs[i]->return_type, scales[i]);
        }
        work = DeviceTable();
        specs.clear();
        bounds.clear();
        outputs.clear();
        exprs.clear();
        scales.clear();
        value_bytes_per_row = 0;
        use_frames = false;
    }
};

} // namespace

namespace {

DeviceTable ExecuteWindowExtOnPreparedInput(ExecRuntimeState &state, const ExecNode &node,
                                            DeviceTable &input,
                                            const std::vector<uint8_t> *win_needed_or_null,
                                            bool share_input_cols) {
    {
        DeviceTable part_out;
        auto run_slice = [&](DeviceTable &slice_in) -> DeviceTable {
            return ExecuteWindowExtOnPreparedInput(state, node, slice_in, win_needed_or_null,
                                                   false);
        };
        if (ops_detail::TryExecutePartitionedWindowOnPreparedInput(
                state, node, input, win_needed_or_null, share_input_cols, run_slice, part_out)) {
            return part_out;
        }
    }
    DeviceTable out;
    out.row_count = input.row_count;
    out.device_id = state.device_id;
    if (share_input_cols) {
        out.bindings = node.output_bindings;
        out.columns.reserve(input.columns.size() + node.expressions.size());
        for (size_t c = 0u; c < input.columns.size(); ++c) {
            out.columns.push_back(ShareColumn(input.columns[c]));
        }
    } else {
        out.columns.reserve(node.expressions.size());
    }

    const bool has_prelowered =
        (node.window_lowering.frame_kinds.size() == node.expressions.size() &&
         node.window_lowering.bounded_frame_specs.size() == node.expressions.size() &&
         node.window_lowering.has_bounded_frames.size() == node.expressions.size());
    const bool has_prelowered_ext =
        (node.window_lowering.ext_frame_specs.size() == node.expressions.size() &&
         node.window_lowering.has_ext_frames.size() == node.expressions.size());
    const bool has_bounded_api = GetNativeAnalyticalApi().HasWindowBounded();
    const bool has_frame_batch = GetNativeAnalyticalApi().window_eval_frames != nullptr;

    WindowBatch batch;
    for (size_t w = 0u; w < node.expressions.size(); ++w) {
        if (win_needed_or_null != nullptr && w < win_needed_or_null->size() &&
            (*win_needed_or_null)[w] == 0u) {
            batch.Flush(state, out);
            out.columns.push_back(DeviceColumn());
            continue;
        }
        if (!node.expressions[w] ||
            node.expressions[w]->GetExpressionClass() != ExpressionClass::BOUND_WINDOW) {
            throw InternalException("Non-window expression inside WINDOW node");
        }
        const BoundWindowExpression &wexpr =
            node.expressions[w]->Cast<BoundWindowExpression>();
        CheckNonBinaryCollationOrThrow(wexpr);
        if (wexpr.filter_expr) {
            CheckNonBinaryCollationOrThrow(*wexpr.filter_expr);
        }

        std::string wp_fail;
        if (IsWholePartitionAggViaGroupedExec(wexpr, wp_fail)) {
            batch.Flush(state, out);
            out.columns.push_back(ExecuteWholePartitionDistinctWindowOnGpu(state, input, wexpr));
            continue;
        }
        if (ShouldExecuteViaFramedWindowOnGpu(wexpr, wp_fail)) {
            batch.Flush(state, out);
            out.columns.push_back(ExecuteFramedWindowOnGpu(state, input, wexpr));
            continue;
        }

        const bool use_m4_general =
            NeedsM4GeneralWindow(wexpr) ||
            (has_prelowered_ext && node.window_lowering.has_ext_frames[w] != 0u) ||
            (state.forced_variant == "window.general_t1" && !wexpr.distinct);
        if (use_m4_general) {
            std::string fail_reason;
            TenzzaWindowFrameKind frame_kind = TENZZA_WIN_FRAME_UNSUPPORTED;
            TenzzaWindowExtFrameSpec ext_frame;
            std::memset(&ext_frame, 0, sizeof(ext_frame));
            if (has_prelowered && has_prelowered_ext &&
                node.window_lowering.has_ext_frames[w] != 0u) {
                frame_kind = node.window_lowering.frame_kinds[w];
                ext_frame = node.window_lowering.ext_frame_specs[w];
            } else if (!ClassifyM4GeneralWindowFrame(wexpr, frame_kind, ext_frame, fail_reason)) {
                throw NotImplementedException("Unsupported M4 GPU window frame: " + fail_reason);
            }
            TenzzaWindowFunc func_kind = TENZZA_WIN_ROW_NUMBER;
            if (!TryMapWindowFunctionKind(wexpr, func_kind, fail_reason)) {
                throw NotImplementedException("Unsupported GPU window function: " + fail_reason);
            }
            batch.Flush(state, out);
            out.columns.push_back(ExecuteM4GeneralWindowExprOnGpu(
                state, input, wexpr, func_kind, frame_kind, ext_frame));
            continue;
        }

        std::string fail_reason;
        TenzzaWindowBoundedFrameSpec bounds_spec;
        std::memset(&bounds_spec, 0, sizeof(bounds_spec));
        bool has_bounded = false;
        TenzzaWindowFrameKind frame_kind = TENZZA_WIN_FRAME_UNSUPPORTED;
        if (has_prelowered) {
            frame_kind = node.window_lowering.frame_kinds[w];
            bounds_spec = node.window_lowering.bounded_frame_specs[w];
            has_bounded = (node.window_lowering.has_bounded_frames[w] != 0u);
        } else {
            frame_kind = ClassifyWindowFrame(wexpr, bounds_spec, has_bounded, fail_reason);
        }
        if (frame_kind == TENZZA_WIN_FRAME_UNSUPPORTED) {
            throw NotImplementedException("Unsupported GPU window frame: " + fail_reason);
        }

        TenzzaWindowFunc func_kind = TENZZA_WIN_ROW_NUMBER;
        if (!TryMapWindowFunctionKind(wexpr, func_kind, fail_reason)) {
            throw NotImplementedException("Unsupported GPU window function: " + fail_reason);
        }
        if (input.row_count == 0ULL) {
            TenzzaDType out_dt = TENZZA_DTYPE_I64;
            if (!TryMapLogicalTypeToBridgeDType(wexpr.return_type, out_dt)) {
                throw NotImplementedException("Unsupported window output type: " +
                                              wexpr.return_type.ToString());
            }
            out.columns.push_back(
                AllocateDeviceColumn(wexpr.return_type, out_dt, 0ULL, 0ULL, true, state.device_id));
            continue;
        }
        if (wexpr.distinct && func_kind != TENZZA_WIN_MIN && func_kind != TENZZA_WIN_MAX) {
            batch.Flush(state, out);
            out.columns.push_back(ExecuteWholePartitionDistinctWindowOnGpu(state, input, wexpr));
            continue;
        }

        DeviceTable work;
        work.row_count = input.row_count;
        work.device_id = state.device_id;

        TenzzaWindowSpec spec;
        std::memset(&spec, 0, sizeof(spec));
        spec.func_kind = static_cast<int32_t>(func_kind);
        spec.frame_kind = static_cast<int32_t>(frame_kind);
        if (batch.CanAppend(wexpr)) {
            batch.ShareKeys(work, spec);
        } else {
            batch.Flush(state, out);
            PopulateWindowKeyColumns(state, input, wexpr, work, spec);
        }

        const bool needs_val = WindowUsesValueColumn(func_kind);
        uint8_t decimal_post_scale = 0u;
        TenzzaDType val_dtype = TENZZA_DTYPE_I64;
        LogicalType val_ltype = LogicalType::BIGINT;
        uint64_t init_varchar_cap = 0ULL;
        DeviceColumn indirect_payload;
        bool select_source_rows = false;

        if (needs_val) {
            if (wexpr.children.empty() || !wexpr.children[0]) {
                throw InternalException("Window function missing required input child");
            }
            const auto *shared = batch.SharedValue(*wexpr.children[0]);
            DeviceColumn vcol = shared ? ShareColumn(*shared)
                : EvaluateExprOnGpu(state, input, *wexpr.children[0], ExprLoweringSite::AGG_INPUT);
            val_ltype = wexpr.children[0]->return_type;
            if (val_ltype.id() == LogicalTypeId::SQLNULL &&
                (func_kind == TENZZA_WIN_FIRST_VALUE || func_kind == TENZZA_WIN_LAST_VALUE ||
                 func_kind == TENZZA_WIN_MIN || func_kind == TENZZA_WIN_MAX ||
                 func_kind == TENZZA_WIN_SUM_I128 || func_kind == TENZZA_WIN_SUM_F64 ||
                 func_kind == TENZZA_WIN_AVG)) {
                batch.Flush(state, out);
                state.RecordVariant("window.native_gpu", "native_window");
                out.columns.push_back(
                    MakeAllNullColumnOnGpu(wexpr.return_type, input.row_count, state.device_id));
                continue;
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
            val_dtype = vcol.dtype;
            if (val_dtype == TENZZA_DTYPE_VARCHAR) {
                init_varchar_cap =
                    vcol.IsFlat() ? std::max<uint64_t>(256ULL, vcol.byte_count * 2ULL)
                                  : std::max<uint64_t>(256ULL, input.row_count * 16ULL);
            }

            if (func_kind == TENZZA_WIN_NTH_ROW_ID) {
                select_source_rows = true;
                indirect_payload = std::move(vcol);
                vcol = EvaluateExprOnGpu(state, input, *wexpr.children[1], ExprLoweringSite::PROJECTION);
            } else if (func_kind == TENZZA_WIN_LAG || func_kind == TENZZA_WIN_LEAD) {
                spec.lag_lead_offset = 1LL;
                if (wexpr.offset_expr &&
                    wexpr.offset_expr->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT &&
                    wexpr.offset_expr->Cast<BoundConstantExpression>().value.IsNull()) {
                    batch.Flush(state, out);
                    state.RecordVariant("window.native_gpu", "native_window");
                    out.columns.push_back(MakeAllNullColumnOnGpu(
                        wexpr.return_type, input.row_count, state.device_id));
                    continue;
                }
                const bool dynamic = wexpr.offset_expr &&
                                     !TryExtractConstInt64Win(*wexpr.offset_expr, spec.lag_lead_offset);
                const bool null_default = !wexpr.default_expr ||
                    (wexpr.default_expr->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT &&
                     wexpr.default_expr->Cast<BoundConstantExpression>().value.IsNull());
                int64_t bits = 0;
                if (dynamic) {
                    auto offsets = EvaluateExprOnGpu(state, input, *wexpr.offset_expr,
                                                     ExprLoweringSite::PROJECTION);
                    if (offsets.logical_type != LogicalType::BIGINT)
                        offsets = CastColumnOnGpu(state, offsets, LogicalType::BIGINT);
                    spec.func_kind = func_kind == TENZZA_WIN_LAG ? TENZZA_WIN_LAG_ROW_ID : TENZZA_WIN_LEAD_ROW_ID;
                    select_source_rows = true;
                    indirect_payload = std::move(vcol);
                    vcol = std::move(offsets);
                } else if (val_dtype != TENZZA_DTYPE_VARCHAR && !vcol.IsNativeNested() &&
                           (null_default || TryExtractWindowDefaultBitsExt(*wexpr.default_expr,
                                                                           val_ltype, val_dtype, bits))) {
                    spec.has_default_value = null_default ? 0u : 1u;
                    spec.default_i64_or_bits = bits;
                } else {
                    select_source_rows = true;
                    indirect_payload = std::move(vcol);
                    vcol = DeviceColumn();
                    vcol.logical_type = LogicalType::INTEGER;
                    vcol.dtype = TENZZA_DTYPE_I32;
                    vcol.row_count = input.row_count;
                    vcol.device_id = state.device_id;
                    vcol.data = MakeArangeI32OnGpu(0LL, input.row_count, state.device_id);
                    state.RecordKernelLaunch(1ULL);
                    spec.has_default_value = 1u;
                    spec.default_i64_or_bits = -1LL;
                }
            } else if ((func_kind == TENZZA_WIN_MIN || func_kind == TENZZA_WIN_MAX) &&
                       val_ltype.id() == LogicalTypeId::INTERVAL) {
                // Calendar intervals compare by normalized key while returning original components.
                // (DuckDB 1.3.0 dispatches MIN/MAX(TIME_TZ) via PhysicalType::UINT64 raw bits.)
                select_source_rows = true;
                indirect_payload = std::move(vcol);
                vcol = MakeTemporalComparisonKey(state, indirect_payload);
                spec.func_kind = func_kind == TENZZA_WIN_MIN ? TENZZA_WIN_MIN_ROW_ID : TENZZA_WIN_MAX_ROW_ID;
            } else if ((func_kind == TENZZA_WIN_MIN || func_kind == TENZZA_WIN_MAX) &&
                       vcol.IsNativeNested()) {
                select_source_rows = true;
                indirect_payload = std::move(vcol);
                vcol = EncodeNativeNestedSortKeyOnGpu(indirect_payload, state.device_id);
                spec.func_kind = func_kind == TENZZA_WIN_MIN ? TENZZA_WIN_MIN_ROW_ID : TENZZA_WIN_MAX_ROW_ID;
            } else if ((func_kind == TENZZA_WIN_FIRST_VALUE || func_kind == TENZZA_WIN_LAST_VALUE) &&
                       (vcol.IsNativeNested() ||
                        (vcol.dtype == TENZZA_DTYPE_VARCHAR && vcol.IsGpuColumnStoreRef() &&
                         !wexpr.ignore_nulls &&
                         input.row_count <= static_cast<uint64_t>(std::numeric_limits<int32_t>::max())))) {
                select_source_rows = true;
                indirect_payload = std::move(vcol);
                vcol = DeviceColumn();
                vcol.logical_type = LogicalType::INTEGER;
                vcol.dtype = TENZZA_DTYPE_I32;
                vcol.row_count = input.row_count;
                vcol.device_id = state.device_id;
                vcol.data = MakeArangeI32OnGpu(0LL, input.row_count, state.device_id);
                state.RecordKernelLaunch(1ULL);
                spec.has_default_value = 1u;
                spec.default_i64_or_bits = -1LL;
            }
            spec.value_col_idx = static_cast<uint32_t>(work.columns.size());
            work.columns.push_back(std::move(vcol));
        }

        if (work.columns.empty()) {
            work.columns.push_back(MakeConstantColumnOnGpu(
                Value::TINYINT(0), LogicalType::TINYINT, input.row_count, state.device_id));
        }

        if (select_source_rows) {
            batch.Flush(state, out);
            EnsureWindowWorkTableReady(work, state.device_id, true);
            DeviceColumn src_rids = AllocateDeviceColumn(
                LogicalType::INTEGER, TENZZA_DTYPE_I32, input.row_count, 0ULL, true, state.device_id);
            std::vector<TenzzaColumnView> work_views;
            const TenzzaTableDesc work_desc = work.BuildTableDesc(work_views);
            TenzzaColumnView rids_view = src_rids.MakeMutableView();
            if (has_bounded_api &&
                (frame_kind == TENZZA_WIN_FRAME_ROWS_BOUNDED || spec.func_kind != func_kind ||
                 func_kind == TENZZA_WIN_NTH_ROW_ID ||
                 func_kind == TENZZA_WIN_FIRST_VALUE || func_kind == TENZZA_WIN_LAST_VALUE)) {
                const auto *bounds = frame_kind == TENZZA_WIN_FRAME_ROWS_BOUNDED ? &bounds_spec : nullptr;
                DispatchWindowBounded(work_desc, spec, bounds, rids_view, state.device_id);
            } else {
                DispatchWindow(work_desc, spec, rids_view, state.device_id);
            }
            state.RecordVariant("window.native_gpu", "native_window");
            state.RecordKernelLaunch(1ULL);
            src_rids.row_count = rids_view.row_count;
            src_rids.has_nulls = (rids_view.has_nulls != 0u);

            DeviceColumn eff_rids;
            const int32_t *d_gather_rids = src_rids.data.As<int32_t>();
            if (src_rids.has_nulls && !src_rids.valid_bits.Empty()) {
                DeviceColumn neg1 = MakeConstantColumnOnGpu(
                    Value::INTEGER(-1), LogicalType::INTEGER, input.row_count, state.device_id);
                TenzzaExprProgramDesc cprog;
                std::memset(&cprog, 0, sizeof(cprog));
                cprog.num_instructions = 3u;
                cprog.output_reg = 2u;
                cprog.output_dtype = TENZZA_DTYPE_I32;
                cprog.num_inputs = 2u;
                cprog.max_live_regs = 3u;
                SetWinExprInstr(cprog.instructions[0], TENZZA_EOP_COLUMN, 0, 0, 0, 0,
                                TENZZA_DTYPE_I32);
                SetWinExprInstr(cprog.instructions[1], TENZZA_EOP_COLUMN, 1, 1, 0, 0,
                                TENZZA_DTYPE_I32);
                SetWinExprInstr(cprog.instructions[2], TENZZA_EOP_COALESCE, 2, 0, 1, 0,
                                TENZZA_DTYPE_I32);
                std::vector<const DeviceColumn *> cins;
                cins.push_back(&src_rids);
                cins.push_back(&neg1);
                eff_rids = RunCompiledProgramOnGpu(state, cprog, cins, LogicalType::INTEGER);
                d_gather_rids = eff_rids.data.As<int32_t>();
            }
            DeviceColumn gathered = GatherColumn(
                indirect_payload, d_gather_rids, input.row_count, true, state.device_id);
            state.RecordKernelLaunch(1ULL);

            DeviceColumn dst;
            const bool def_is_const_null =
                !wexpr.default_expr ||
                (wexpr.default_expr->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT &&
                 wexpr.default_expr->Cast<BoundConstantExpression>().value.IsNull());
            if (def_is_const_null) {
                dst = std::move(gathered);
            } else {
                DeviceColumn def_col = EvaluateExprOnGpu(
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

                TenzzaExprProgramDesc inb_prog;
                std::memset(&inb_prog, 0, sizeof(inb_prog));
                inb_prog.num_instructions = 3u;
                inb_prog.output_reg = 2u;
                inb_prog.output_dtype = TENZZA_DTYPE_BOOL;
                inb_prog.num_inputs = 1u;
                inb_prog.max_live_regs = 3u;
                SetWinExprInstr(inb_prog.instructions[0], TENZZA_EOP_COLUMN, 0, 0, 0, 0,
                                TENZZA_DTYPE_I32);
                // Only -1 means out of bounds. A NULL offset (-2) or a selected
                // NULL payload must remain NULL even if a default was supplied.
                SetWinExprInstr(inb_prog.instructions[1], TENZZA_EOP_CONSTANT, 1, 0, 0, 0,
                                TENZZA_DTYPE_I32, -1LL);
                SetWinExprInstr(inb_prog.instructions[2], TENZZA_EOP_NOT_EQUAL, 2, 0, 1,
                                0, TENZZA_DTYPE_BOOL);
                std::vector<const DeviceColumn *> inb_ins(1u, &src_rids);
                DeviceColumn in_bounds =
                    RunCompiledProgramOnGpu(state, inb_prog, inb_ins, LogicalType::BOOLEAN);

                if (gathered.IsNativeNested()) {
                    dst = MuxNativeNestedColumnsOnGpu(in_bounds, gathered, def_col,
                                                      state.device_id);
                } else {
                    TenzzaExprProgramDesc mux_prog;
                    std::memset(&mux_prog, 0, sizeof(mux_prog));
                    mux_prog.num_instructions = 4u;
                    mux_prog.output_reg = 3u;
                    mux_prog.output_dtype = static_cast<uint8_t>(gathered.dtype);
                    mux_prog.num_inputs = 3u;
                    mux_prog.max_live_regs = 4u;
                    if (gathered.dtype == TENZZA_DTYPE_I128) {
                        mux_prog.flags |= TENZZA_EXPR_PROG_FLAG_USES_INT128;
                    }
                    if (gathered.dtype == TENZZA_DTYPE_VARCHAR) {
                        mux_prog.flags |= TENZZA_EXPR_PROG_FLAG_PRODUCES_VARCHAR;
                    }
                    SetWinExprInstr(mux_prog.instructions[0], TENZZA_EOP_COLUMN, 0, 0, 0, 0,
                                    TENZZA_DTYPE_BOOL);
                    SetWinExprInstr(mux_prog.instructions[1], TENZZA_EOP_COLUMN, 1, 1, 0, 0,
                                    static_cast<uint8_t>(gathered.dtype));
                    SetWinExprInstr(mux_prog.instructions[2], TENZZA_EOP_COLUMN, 2, 2, 0, 0,
                                    static_cast<uint8_t>(def_col.dtype));
                    SetWinExprInstr(mux_prog.instructions[3], TENZZA_EOP_CASE_WHEN, 3, 0, 1, 2,
                                    static_cast<uint8_t>(gathered.dtype));
                    std::vector<const DeviceColumn *> mux_ins;
                    mux_ins.push_back(&in_bounds);
                    mux_ins.push_back(&gathered);
                    mux_ins.push_back(&def_col);
                    dst = RunCompiledProgramOnGpu(state, mux_prog, mux_ins, gathered.logical_type);
                }
            }

            AppendWindowOutput(state, out, std::move(dst), wexpr.return_type, 0u);
            continue;
        }

        TenzzaDType kernel_out_dtype = TENZZA_DTYPE_I64;
        switch (func_kind) {
        case TENZZA_WIN_ROW_NUMBER:
        case TENZZA_WIN_RANK:
        case TENZZA_WIN_DENSE_RANK:
        case TENZZA_WIN_NTILE:
        case TENZZA_WIN_COUNT:
        case TENZZA_WIN_COUNT_STAR:
            kernel_out_dtype = TENZZA_DTYPE_I64;
            break;
        case TENZZA_WIN_SUM_I128:
            kernel_out_dtype = TENZZA_DTYPE_I128;
            break;
        case TENZZA_WIN_PERCENT_RANK:
        case TENZZA_WIN_CUME_DIST:
            kernel_out_dtype = TENZZA_DTYPE_F64;
            break;
        case TENZZA_WIN_SUM_F64:
        case TENZZA_WIN_AVG:
            kernel_out_dtype = (wexpr.return_type.id() == LogicalTypeId::TIME ||
                                wexpr.return_type.id() == LogicalTypeId::TIMESTAMP ||
                                wexpr.return_type.id() == LogicalTypeId::TIMESTAMP_TZ)
                                   ? TENZZA_DTYPE_I64 : TENZZA_DTYPE_F64;
            break;
        case TENZZA_WIN_LAG:
        case TENZZA_WIN_LEAD:
        case TENZZA_WIN_AVG_TIME_TZ:
        case TENZZA_WIN_AVG_INTERVAL:
        case TENZZA_WIN_MIN:
        case TENZZA_WIN_MAX:
        case TENZZA_WIN_FIRST_VALUE:
        case TENZZA_WIN_LAST_VALUE:
            kernel_out_dtype = val_dtype;
            break;
        default:
            throw NotImplementedException("Unsupported window function kind");
        }

        // Route bounded ROWS frames, FIRST_VALUE/LAST_VALUE, and VARCHAR MIN/MAX/COUNT through
        // `tenzza_window_eval_bounded` (which handles all 14 functions & all 4 frame modes,
        // including exact peer-tie RANGE framing and 2-pass VARCHAR gather).
        const bool needs_extended_kernel =
            frame_kind == TENZZA_WIN_FRAME_ROWS_BOUNDED || has_bounded ||
            func_kind == TENZZA_WIN_FIRST_VALUE || func_kind == TENZZA_WIN_LAST_VALUE ||
            func_kind == TENZZA_WIN_AVG_TIME_TZ || func_kind == TENZZA_WIN_AVG_INTERVAL;
        const bool is_unordered_full_part_agg =
            has_frame_batch && spec.num_order_keys == 0u &&
            frame_kind == TENZZA_WIN_FRAME_FULL_PARTITION &&
            (func_kind == TENZZA_WIN_COUNT_STAR || func_kind == TENZZA_WIN_COUNT ||
             func_kind == TENZZA_WIN_SUM_I128 || func_kind == TENZZA_WIN_SUM_F64 ||
             func_kind == TENZZA_WIN_AVG || func_kind == TENZZA_WIN_MIN || func_kind == TENZZA_WIN_MAX);
        const bool use_bounded_kernel =
            has_bounded_api && (needs_extended_kernel || is_unordered_full_part_agg ||
                ((func_kind == TENZZA_WIN_MIN || func_kind == TENZZA_WIN_MAX ||
                  func_kind == TENZZA_WIN_COUNT) && val_dtype == TENZZA_DTYPE_VARCHAR));

        DeviceColumn dst;
        if (use_bounded_kernel && (!has_frame_batch || kernel_out_dtype == TENZZA_DTYPE_VARCHAR)) {
            batch.Flush(state, out);
            EnsureWindowWorkTableReady(work, state.device_id, /*require_all_flat=*/false);
            const TenzzaWindowBoundedFrameSpec *bounds_ptr =
                (frame_kind == TENZZA_WIN_FRAME_ROWS_BOUNDED) ? &bounds_spec : nullptr;
            dst = RunBoundedWindowEvalOnGpu(state, work, spec, bounds_ptr, wexpr.return_type,
                                            kernel_out_dtype, init_varchar_cap);
            AppendWindowOutput(state, out, std::move(dst), wexpr.return_type, decimal_post_scale);
        } else {
            if (needs_extended_kernel && !has_frame_batch)
                throw NotImplementedException("Extended native GPU window evaluator is unavailable");
            dst = AllocateDeviceColumn(wexpr.return_type, kernel_out_dtype, input.row_count, 0ULL,
                                       true, state.device_id);
            const bool route_rank_to_frames =
                has_frame_batch &&
                (func_kind == TENZZA_WIN_ROW_NUMBER || func_kind == TENZZA_WIN_RANK ||
                 func_kind == TENZZA_WIN_DENSE_RANK);
            batch.Append(work, spec, needs_val, std::move(dst), wexpr, decimal_post_scale,
                         bounds_spec,
                         use_bounded_kernel || needs_extended_kernel || route_rank_to_frames);
        }
    }
    batch.Flush(state, out);

    return out;
}

// General non-rank QUALIFY lazy-payload filter: executes window functions over ONLY
// partition/order/window-input columns (deferring wide untouched payload columns & avoiding
// eager full-table compaction on lazy bitmasks!), evaluates QUALIFY predicates into a compact
// surviving `row_ids` vector, and late-gathers wide payload columns ONLY for surviving rows!
bool TryExecuteQualifyLazyPayloadFilter(ExecRuntimeState &state, const ExecNode &filter_node,
                                        const std::vector<const ExecNode *> &peeled_projs,
                                        const ExecNode &win_node, DeviceTable &out_table,
                                        DeviceTable *pre_exec_base_in = nullptr) {
    if (filter_node.expressions.empty()) {
        return false;
    }
    const size_t n_win_exprs = win_node.expressions.size();
    if (win_node.output_bindings.size() < n_win_exprs) {
        return false;
    }
    const size_t base_col_count = win_node.output_bindings.size() - n_win_exprs;

    std::unordered_set<uint64_t> filter_binds;
    std::unordered_set<idx_t> filter_refs;
    for (size_t fi = 0u; fi < filter_node.expressions.size(); ++fi) {
        if (!filter_node.expressions[fi]) {
            continue;
        }
        if (ExprContainsErrorFunction(*filter_node.expressions[fi])) {
            return false;
        }
        CheckNonBinaryCollationOrThrow(*filter_node.expressions[fi]);
        CollectExprBindingsWin(*filter_node.expressions[fi], filter_binds, filter_refs);
    }

    // Track per-layer needed slots separately for:
    //   (a) filter evaluation (must be evaluated BEFORE QUALIFY row pruning), and
    //   (b) final output (evaluated AFTER QUALIFY row pruning on surviving rows only).
    const size_t n_projs = peeled_projs.size();
    std::vector<std::vector<uint8_t>> proj_need_flt(n_projs);
    std::vector<std::vector<uint8_t>> proj_need_out(n_projs);
    std::vector<uint8_t> base_need_flt(base_col_count, 0u);
    std::vector<uint8_t> base_need_out(base_col_count, 0u);
    std::vector<uint8_t> win_need_flt(n_win_exprs, 0u);
    std::vector<uint8_t> win_need_out(n_win_exprs, 0u);

    auto propagate_needs = [&](const std::unordered_set<uint64_t> &top_binds,
                               const std::unordered_set<idx_t> &top_refs, bool use_proj_map,
                               std::vector<std::vector<uint8_t>> &p_need,
                               std::vector<uint8_t> &b_need, std::vector<uint8_t> &w_need) -> bool {
        if (n_projs > 0u) {
            for (size_t p = 0u; p < n_projs; ++p) {
                p_need[p].assign(peeled_projs[p]->expressions.size(), 0u);
            }
            const size_t n0 = peeled_projs[0]->expressions.size();
            if (use_proj_map) {
                if (filter_node.projection_map.empty()) {
                    for (size_t i = 0u; i < n0; ++i) p_need[0][i] = 1u;
                } else {
                    for (size_t i = 0u; i < filter_node.projection_map.size(); ++i) {
                        if (filter_node.projection_map[i] >= n0) return false;
                        p_need[0][filter_node.projection_map[i]] = 1u;
                    }
                }
            }
            for (size_t i = 0u; i < n0; ++i) {
                if (top_refs.find(static_cast<idx_t>(i)) != top_refs.end() ||
                    top_binds.find(PackWindowBindingKey(peeled_projs[0]->output_bindings[i])) !=
                        top_binds.end()) {
                    p_need[0][i] = 1u;
                }
            }
            for (size_t p = 0u; p < n_projs; ++p) {
                std::unordered_set<uint64_t> lb;
                std::unordered_set<idx_t> lr;
                for (size_t i = 0u; i < peeled_projs[p]->expressions.size(); ++i) {
                    if (p_need[p][i] != 0u) {
                        CollectExprBindingsWin(*peeled_projs[p]->expressions[i], lb, lr);
                    }
                }
                if (p + 1u < n_projs) {
                    const ExecNode *next_p = peeled_projs[p + 1u];
                    for (size_t i = 0u; i < next_p->expressions.size(); ++i) {
                        if (lr.find(static_cast<idx_t>(i)) != lr.end() ||
                            lb.find(PackWindowBindingKey(next_p->output_bindings[i])) != lb.end()) {
                            p_need[p + 1u][i] = 1u;
                        }
                    }
                } else {
                    for (size_t c = 0u; c < base_col_count; ++c) {
                        if (lr.find(static_cast<idx_t>(c)) != lr.end() ||
                            lb.find(PackWindowBindingKey(win_node.output_bindings[c])) !=
                                lb.end()) {
                            b_need[c] = 1u;
                        }
                    }
                    for (size_t w = 0u; w < n_win_exprs; ++w) {
                        const size_t slot = base_col_count + w;
                        if (lr.find(static_cast<idx_t>(slot)) != lr.end() ||
                            lb.find(PackWindowBindingKey(win_node.output_bindings[slot])) !=
                                lb.end()) {
                            w_need[w] = 1u;
                        }
                    }
                }
            }
            return true;
        }
        if (use_proj_map) {
            if (filter_node.projection_map.empty()) {
                for (size_t c = 0u; c < base_col_count; ++c) b_need[c] = 1u;
                for (size_t w = 0u; w < n_win_exprs; ++w) w_need[w] = 1u;
            } else {
                for (size_t i = 0u; i < filter_node.projection_map.size(); ++i) {
                    const idx_t slot = filter_node.projection_map[i];
                    if (slot < base_col_count) {
                        b_need[slot] = 1u;
                    } else if ((slot - base_col_count) < n_win_exprs) {
                        w_need[slot - base_col_count] = 1u;
                    } else {
                        return false;
                    }
                }
            }
        }
        for (size_t c = 0u; c < base_col_count; ++c) {
            if (top_refs.find(static_cast<idx_t>(c)) != top_refs.end() ||
                top_binds.find(PackWindowBindingKey(win_node.output_bindings[c])) !=
                    top_binds.end()) {
                b_need[c] = 1u;
            }
        }
        for (size_t w = 0u; w < n_win_exprs; ++w) {
            const size_t slot = base_col_count + w;
            if (top_refs.find(static_cast<idx_t>(slot)) != top_refs.end() ||
                top_binds.find(PackWindowBindingKey(win_node.output_bindings[slot])) !=
                    top_binds.end()) {
                w_need[w] = 1u;
            }
        }
        return true;
    };

    std::unordered_set<uint64_t> empty_binds;
    std::unordered_set<idx_t> empty_refs;
    if (!propagate_needs(filter_binds, filter_refs, false, proj_need_flt, base_need_flt,
                         win_need_flt) ||
        !propagate_needs(empty_binds, empty_refs, true, proj_need_out, base_need_out,
                         win_need_out)) {
        return false;
    }

    // Preserve exact SQL exception semantics: any deferred output-only `peeled_projs` expression
    // not evaluated before QUALIFY must be non-throwing.
    for (size_t p = 0u; p < n_projs; ++p) {
        for (size_t i = 0u; i < peeled_projs[p]->expressions.size(); ++i) {
            if (proj_need_out[p][i] != 0u && proj_need_flt[p][i] == 0u &&
                !pruner_helpers::IsNonThrowingPayloadExpr(*peeled_projs[p]->expressions[i])) {
                return false;
            }
        }
    }

    // Every window expression needed by QUALIFY OR output must run on the full pre-QUALIFY
    // partitions so sibling partition aggregates remain 100% exact.
    std::vector<uint8_t> win_needed(n_win_exprs, 0u);
    std::unordered_set<uint64_t> win_in_binds;
    std::unordered_set<idx_t> win_in_refs;
    for (size_t w = 0u; w < n_win_exprs; ++w) {
        if (win_need_flt[w] != 0u || win_need_out[w] != 0u) {
            win_needed[w] = 1u;
            if (!win_node.expressions[w] ||
                win_node.expressions[w]->GetExpressionClass() != ExpressionClass::BOUND_WINDOW) {
                return false;
            }
            CollectWindowExprRefsWin(win_node.expressions[w]->Cast<BoundWindowExpression>(),
                                     win_in_binds, win_in_refs);
        }
    }

    // Early base columns = ONLY columns needed by active window expressions OR QUALIFY predicates.
    // All remaining untouched payload columns are deferred until AFTER QUALIFY row pruning!
    std::vector<uint8_t> early_base_col(base_col_count, 0u);
    for (size_t c = 0u; c < base_col_count; ++c) {
        if (base_need_flt[c] != 0u ||
            win_in_refs.find(static_cast<idx_t>(c)) != win_in_refs.end() ||
            win_in_binds.find(PackWindowBindingKey(win_node.output_bindings[c])) !=
                win_in_binds.end()) {
            early_base_col[c] = 1u;
        }
    }

    DeviceTable base_in = (pre_exec_base_in != nullptr)
                              ? std::move(*pre_exec_base_in)
                              : ExecuteExecNode(state, *win_node.children[0]);
    EnsureHostTableUploadedToGpu(state, base_in);
    if (base_in.columns.size() != base_col_count) {
        return false;
    }
    if (base_in.row_count == 0ULL) {
        out_table = MakeEmptyWindowSchemaTable(filter_node.output_types,
                                               filter_node.output_bindings, state.device_id);
        return true;
    }

    // Build `slim_in` with ONLY `early_base_col` populated (zero compaction/decode of deferred
    // wide payload columns when `base_in` carries a lazy filter bitmask or store-refs!).
    DeviceBuffer d_active_ids_owned;
    const uint32_t *d_active_ids_ptr = nullptr;
    uint64_t active_rows = base_in.row_count;
    bool used_lazy_mask = false;
    DeviceTable slim_in;
    slim_in.device_id = state.device_id;
    slim_in.bindings = base_in.bindings;
    slim_in.columns.resize(base_col_count);

    if (base_in.has_filter_bitmask) {
        if (base_in.has_filter_surviving_count && base_in.filter_surviving_count == 0ULL) {
            out_table = MakeEmptyWindowSchemaTable(filter_node.output_types,
                                                   filter_node.output_bindings, state.device_id);
            return true;
        }
        const bool reuse_cached_ids =
            base_in.device_id == state.device_id && base_in.has_filter_surviving_count &&
            !base_in.filter_surviving_row_ids.Empty() &&
            base_in.filter_surviving_count <= base_in.row_count &&
            base_in.filter_surviving_count * sizeof(uint32_t) <=
                base_in.filter_surviving_row_ids.SizeBytes();
        if (reuse_cached_ids) {
            d_active_ids_ptr = base_in.filter_surviving_row_ids.As<uint32_t>();
            active_rows = base_in.filter_surviving_count;
        } else {
            const uint64_t cap =
                (base_in.has_filter_surviving_count &&
                 base_in.filter_surviving_count <= base_in.row_count)
                    ? base_in.filter_surviving_count
                    : base_in.row_count;
            d_active_ids_owned.Allocate(std::max<uint64_t>(1ULL, cap) * sizeof(uint32_t),
                                        state.device_id);
            const PrimitivesApiTable &papi = GetPrimitivesApi();
            CheckPrimStatus(
                papi.select_nonzero(nullptr, base_in.filter_bitmask.As<uint64_t>(),
                                    base_in.row_count, d_active_ids_owned.As<uint32_t>(),
                                    &active_rows, state.device_id),
                "TryExecuteQualifyLazyPayloadFilter:lazy_mask_select_nonzero");
            state.RecordKernelLaunch(1ULL);
            d_active_ids_ptr = d_active_ids_owned.As<uint32_t>();
        }
        if (active_rows == 0ULL) {
            out_table = MakeEmptyWindowSchemaTable(filter_node.output_types,
                                                   filter_node.output_bindings, state.device_id);
            return true;
        }
        slim_in.row_count = active_rows;
        if (active_rows < base_in.row_count) {
            used_lazy_mask = true;
            for (size_t c = 0u; c < base_col_count; ++c) {
                if (early_base_col[c] != 0u) {
                    slim_in.columns[c] = GatherColumn(
                        base_in.columns[c], reinterpret_cast<const int32_t *>(d_active_ids_ptr),
                        active_rows, false, state.device_id);
                }
            }
        } else {
            base_in.has_filter_bitmask = false;
            base_in.filter_bitmask.Reset();
            for (size_t c = 0u; c < base_col_count; ++c) {
                if (early_base_col[c] != 0u) {
                    slim_in.columns[c] = ShareColumn(base_in.columns[c]);
                }
            }
        }
    } else {
        slim_in.row_count = active_rows;
        for (size_t c = 0u; c < base_col_count; ++c) {
            if (early_base_col[c] != 0u) {
                slim_in.columns[c] = ShareColumn(base_in.columns[c]);
            }
        }
    }

    // Execute ONLY needed window expressions over `slim_in` (zero wide payload touch!).
    DeviceTable win_only =
        ExecuteWindowExtOnPreparedInput(state, win_node, slim_in, &win_needed, false);

    // Build slim QUALIFY evaluation table (only early base cols + needed window outputs).
    DeviceTable eval_stage;
    eval_stage.row_count = active_rows;
    eval_stage.device_id = state.device_id;
    eval_stage.bindings = win_node.output_bindings;
    eval_stage.columns.resize(base_col_count + n_win_exprs);
    for (size_t c = 0u; c < base_col_count; ++c) {
        if (early_base_col[c] != 0u) {
            eval_stage.columns[c] = ShareColumn(slim_in.columns[c]);
        }
    }
    for (size_t w = 0u; w < n_win_exprs; ++w) {
        if (win_needed[w] != 0u) {
            eval_stage.columns[base_col_count + w] = ShareColumn(win_only.columns[w]);
        }
    }

    // Evaluate ONLY the `peeled_projs` slots referenced by `filter_node.expressions`.
    for (size_t p = n_projs; p > 0u; --p) {
        const size_t pidx = p - 1u;
        const ExecNode *proj = peeled_projs[pidx];
        DeviceTable next_stage;
        next_stage.row_count = active_rows;
        next_stage.device_id = state.device_id;
        next_stage.bindings = proj->output_bindings;
        next_stage.columns.resize(proj->expressions.size());
        for (size_t i = 0u; i < proj->expressions.size(); ++i) {
            if (proj_need_flt[pidx][i] == 0u) {
                continue;
            }
            CheckNonBinaryCollationOrThrow(*proj->expressions[i]);
            DeviceColumn ec = EvaluateExprOnGpu(state, eval_stage, *proj->expressions[i],
                                                ExprLoweringSite::PROJECTION);
            if (i < proj->output_types.size() && ec.logical_type != proj->output_types[i]) {
                ec = CastColumnOnGpu(state, ec, proj->output_types[i]);
            }
            next_stage.columns[i] = std::move(ec);
        }
        eval_stage = std::move(next_stage);
    }

    DeviceColumn pred = EvaluateConjunctionOnGpu(state, eval_stage, filter_node.expressions,
                                                 ExprLoweringSite::WHERE_FILTER);
    if (pred.IsStoreRef()) {
        EnsureFlatOnGpu(pred, state.device_id);
    }
    if (pred.dtype != TENZZA_DTYPE_BOOL) {
        pred = CastColumnOnGpu(state, pred, LogicalType::BOOLEAN);
    }

    DeviceBuffer d_qualify_ids(active_rows * sizeof(uint32_t), state.device_id);
    uint64_t final_n = 0ULL;
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    CheckPrimStatus(
        papi.select_nonzero(pred.data.As<uint8_t>(),
                            pred.has_nulls ? pred.valid_bits.As<uint64_t>() : nullptr, active_rows,
                            d_qualify_ids.As<uint32_t>(), &final_n, state.device_id),
        "TryExecuteQualifyLazyPayloadFilter:qualify_select_nonzero");
    state.RecordKernelLaunch(1ULL);

    if (final_n == 0ULL) {
        out_table = MakeEmptyWindowSchemaTable(filter_node.output_types,
                                               filter_node.output_bindings, state.device_id);
        return true;
    }

    // Map `d_qualify_ids` back to `base_in` row IDs when `base_in` had a lazy filter bitmask.
    DeviceBuffer d_base_surv_ids;
    const int32_t *base_surv_ptr = d_qualify_ids.As<int32_t>();
    if (used_lazy_mask) {
        DeviceColumn active_col;
        active_col.logical_type = LogicalType::UINTEGER;
        active_col.dtype = TENZZA_DTYPE_U32;
        active_col.row_count = active_rows;
        active_col.has_nulls = false;
        active_col.device_id = state.device_id;
        active_col.data = !d_active_ids_owned.Empty() ? d_active_ids_owned.Share()
                                                      : base_in.filter_surviving_row_ids.Share();
        DeviceColumn mapped = GatherColumn(active_col, d_qualify_ids.As<int32_t>(), final_n, false,
                                           state.device_id);
        state.RecordKernelLaunch(1ULL);
        d_base_surv_ids = std::move(mapped.data);
        base_surv_ptr = d_base_surv_ids.As<int32_t>();
    }

    // Late-gather wide payload columns & output columns ONLY for the `final_n` surviving rows!
    if (n_projs == 0u) {
        DeviceTable res;
        res.row_count = final_n;
        res.device_id = state.device_id;
        res.bindings = filter_node.output_bindings;
        auto gather_win_slot = [&](idx_t slot) -> DeviceColumn {
            if (slot < base_col_count) {
                if (early_base_col[slot] != 0u) {
                    return GatherColumn(slim_in.columns[slot], d_qualify_ids.As<int32_t>(), final_n,
                                        false, state.device_id);
                }
                return GatherColumn(base_in.columns[slot], base_surv_ptr, final_n, false,
                                    state.device_id);
            }
            return GatherColumn(win_only.columns[slot - base_col_count],
                                d_qualify_ids.As<int32_t>(), final_n, false, state.device_id);
        };
        if (filter_node.projection_map.empty()) {
            res.columns.reserve(base_col_count + n_win_exprs);
            for (idx_t s = 0; s < base_col_count + n_win_exprs; ++s) {
                res.columns.push_back(gather_win_slot(s));
            }
        } else {
            res.columns.reserve(filter_node.projection_map.size());
            for (size_t i = 0u; i < filter_node.projection_map.size(); ++i) {
                res.columns.push_back(gather_win_slot(filter_node.projection_map[i]));
            }
        }
        out_table = std::move(res);
        return true;
    }

    DeviceTable surv_stage;
    surv_stage.row_count = final_n;
    surv_stage.device_id = state.device_id;
    surv_stage.bindings = win_node.output_bindings;
    surv_stage.columns.resize(base_col_count + n_win_exprs);
    for (size_t c = 0u; c < base_col_count; ++c) {
        if (base_need_out[c] == 0u) continue;
        if (early_base_col[c] != 0u) {
            surv_stage.columns[c] = GatherColumn(slim_in.columns[c], d_qualify_ids.As<int32_t>(),
                                                 final_n, false, state.device_id);
        } else {
            surv_stage.columns[c] =
                GatherColumn(base_in.columns[c], base_surv_ptr, final_n, false, state.device_id);
        }
    }
    for (size_t w = 0u; w < n_win_exprs; ++w) {
        if (win_need_out[w] == 0u) continue;
        surv_stage.columns[base_col_count + w] = GatherColumn(
            win_only.columns[w], d_qualify_ids.As<int32_t>(), final_n, false, state.device_id);
    }

    for (size_t p = n_projs; p > 0u; --p) {
        const size_t pidx = p - 1u;
        const ExecNode *proj = peeled_projs[pidx];
        DeviceTable next_stage;
        next_stage.row_count = final_n;
        next_stage.device_id = state.device_id;
        next_stage.bindings = proj->output_bindings;
        next_stage.columns.resize(proj->expressions.size());
        for (size_t i = 0u; i < proj->expressions.size(); ++i) {
            if (proj_need_out[pidx][i] == 0u) continue;
            CheckNonBinaryCollationOrThrow(*proj->expressions[i]);
            DeviceColumn ec = EvaluateExprOnGpu(state, surv_stage, *proj->expressions[i],
                                                ExprLoweringSite::PROJECTION);
            if (i < proj->output_types.size() && ec.logical_type != proj->output_types[i]) {
                ec = CastColumnOnGpu(state, ec, proj->output_types[i]);
            }
            next_stage.columns[i] = std::move(ec);
        }
        surv_stage = std::move(next_stage);
    }

    if (filter_node.projection_map.empty()) {
        surv_stage.bindings = filter_node.output_bindings;
        out_table = std::move(surv_stage);
    } else {
        DeviceTable res;
        res.row_count = final_n;
        res.device_id = state.device_id;
        res.bindings = filter_node.output_bindings;
        res.columns.reserve(filter_node.projection_map.size());
        for (size_t i = 0u; i < filter_node.projection_map.size(); ++i) {
            res.columns.push_back(ShareColumn(surv_stage.columns[filter_node.projection_map[i]]));
        }
        out_table = std::move(res);
    }
    return true;
}

} // namespace

DeviceTable ExecuteWindowExtNode(ExecRuntimeState &state, const ExecNode &node) {
    DeviceTable input = ExecuteExecNode(state, *node.children[0]);
    EnsureHostTableUploadedToGpu(state, input);
    EnsureCompactedOnGpu(input, state.device_id);
    return ExecuteWindowExtOnPreparedInput(state, node, input, nullptr, true);
}

bool TryExecuteQualifyTopKFilter(ExecRuntimeState &state, const ExecNode &filter_node,
                                 DeviceTable &out_table) {
    if (filter_node.kind != ExecNodeKind::FILTER || filter_node.children.size() != 1u ||
        !filter_node.children[0]) {
        return false;
    }
    // Peel 0..4 PROJECTION layers between QUALIFY FILTER and WINDOW, checking CTE cache safety.
    std::vector<const ExecNode *> peeled_projs;
    const ExecNode *cur_child = filter_node.children[0].get();
    while (cur_child != nullptr && cur_child->kind == ExecNodeKind::PROJECTION &&
           peeled_projs.size() < 4u) {
        if (state.dag_cte_cache != nullptr && state.dag_cte_cache->FindBinding(*cur_child) != nullptr) {
            return false;
        }
        if (cur_child->children.size() != 1u || !cur_child->children[0] ||
            cur_child->expressions.size() != cur_child->output_bindings.size()) {
            return false;
        }
        for (size_t pi = 0u; pi < cur_child->expressions.size(); ++pi) {
            if (!cur_child->expressions[pi] || cur_child->expressions[pi]->IsVolatile() ||
                cur_child->expressions[pi]->HasSubquery() ||
                ExprContainsErrorFunction(*cur_child->expressions[pi])) {
                return false;
            }
        }
        peeled_projs.push_back(cur_child);
        cur_child = cur_child->children[0].get();
    }
    if (!cur_child || cur_child->kind != ExecNodeKind::WINDOW) {
        return false;
    }
    if (state.dag_cte_cache != nullptr && state.dag_cte_cache->FindBinding(*cur_child) != nullptr) {
        return false;
    }

    // Under DS=1 (Tier-2 QualifyTopK disallowed), pre-check memory-bounded hash-partitioned
    // QUALIFY up front. Under DS=0, allow Tier-2 QualifyTopK to resolve active_rows and only
    // spill to lazy-payload partitioned QUALIFY when active window scratch exceeds live headroom.
    const bool tier2_qualify_allowed = !state.disable_specializations;
    if (!tier2_qualify_allowed && state.forced_variant.empty()) {
        const uint64_t qualify_hr = QueryLiveArbitratorHeadroomBytes(state.device_id);
        if (plan::MemoryBoundedPolicy::ShouldPrecheckPartitionedQualify(qualify_hr,
                                                                        tier2_qualify_allowed)) {
            const ExecNode &part_win = *cur_child;
            auto run_part_win = [&](DeviceTable &slice_in) -> DeviceTable {
                return ExecuteWindowExtOnPreparedInput(state, part_win, slice_in, nullptr, true);
            };
            if (ops_detail::TryExecutePartitionedQualifyFilter(state, filter_node, peeled_projs,
                                                               part_win, run_part_win, out_table)) {
                return true;
            }
        }
        return false;
    }

    // Honor unrelated forced variants honestly by letting standard execution handle them if
    // a specific non-window variant (e.g. expression VM) is forced on the filter itself.
    if (state.disable_specializations ||
        (!state.forced_variant.empty() && state.forced_variant != "window.native_gpu" &&
         state.forced_variant != "window.general_t1")) {
        return false;
    }

    const ExecNode &win_node = *cur_child;
    if (win_node.children.size() != 1u || !win_node.children[0] || win_node.expressions.empty()) {
        return false;
    }

    auto try_lazy_qualify_fallback = [&]() -> bool {
        return TryExecuteQualifyLazyPayloadFilter(state, filter_node, peeled_projs, win_node,
                                                  out_table);
    };

    if (!GetNativeAnalyticalApi().HasWindowQualifyTopK() ||
        state.forced_variant == "window.general_t1") {
        return try_lazy_qualify_fallback();
    }

    idx_t qualify_widx = filter_node.qualify_window_expr_idx;
    idx_t qualify_fidx = filter_node.qualify_filter_expr_idx;
    TenzzaWindowFunc qualify_fn = filter_node.qualify_func_kind;
    int64_t qualify_k = filter_node.qualify_k;
    bool qualify_strict_lt = filter_node.qualify_strict_lt;

    if (!filter_node.has_qualify_topk) {
        if (!TryDetectVacuousQualifyTopK(filter_node, peeled_projs, win_node, qualify_widx,
                                         qualify_fidx, qualify_fn, qualify_k, qualify_strict_lt)) {
            return try_lazy_qualify_fallback();
        }
    }

    if (qualify_widx >= win_node.expressions.size() ||
        qualify_fidx >= filter_node.expressions.size() || !win_node.expressions[qualify_widx] ||
        win_node.expressions[qualify_widx]->GetExpressionClass() !=
            ExpressionClass::BOUND_WINDOW) {
        return try_lazy_qualify_fallback();
    }

    const BoundWindowExpression &wexpr =
        win_node.expressions[qualify_widx]->Cast<BoundWindowExpression>();
    if (NeedsM4GeneralWindow(wexpr)) {
        return try_lazy_qualify_fallback();
    }
    if (qualify_fn != TENZZA_WIN_ROW_NUMBER && qualify_fn != TENZZA_WIN_RANK &&
        qualify_fn != TENZZA_WIN_DENSE_RANK) {
        return try_lazy_qualify_fallback();
    }
    CheckNonBinaryCollationOrThrow(wexpr);
    std::string fail_reason;
    const TenzzaWindowFrameKind fkind = ClassifyWindowFrame(wexpr, fail_reason);
    if (fkind == TENZZA_WIN_FRAME_UNSUPPORTED) {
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
        return try_lazy_qualify_fallback();
    }

    // Flatten BOUND_CONJUNCTION_AND across all filter expressions, stripping only conjuncts
    // strictly satisfied by Top-K (`[1, eff_hi]`) and preserving every residual conjunct!
    vector<unique_ptr<Expression>> residual_conjuncts;
    std::unordered_set<uint64_t> residual_binds;
    std::unordered_set<idx_t> residual_refs;
    for (size_t fi = 0u; fi < filter_node.expressions.size(); ++fi) {
        if (!filter_node.expressions[fi]) {
            continue;
        }
        std::vector<const Expression *> flat;
        FlattenQualifyAndConjuncts(*filter_node.expressions[fi], flat);
        for (size_t ci = 0u; ci < flat.size(); ++ci) {
            if (!flat[ci]) {
                continue;
            }
            if (ExprContainsErrorFunction(*flat[ci])) {
                return false;
            }
            if (QualifyConjunctSatisfiedByTopK(*flat[ci], peeled_projs, win_node, qualify_widx,
                                               qualify_k, qualify_strict_lt)) {
                continue;
            }
            CollectExprBindingsWin(*flat[ci], residual_binds, residual_refs);
            residual_conjuncts.push_back(flat[ci]->Copy());
        }
    }
    const bool has_residual_preds = !residual_conjuncts.empty();

    // Propagate column demand backwards through 0..4 `peeled_projs` to `win_node`.
    std::vector<std::vector<uint8_t>> proj_col_needed(peeled_projs.size());
    std::vector<uint8_t> base_col_needed(base_col_count, 1u);
    std::vector<uint8_t> win_col_needed(n_win_exprs, 0u);
    if (!peeled_projs.empty()) {
        for (size_t p = 0u; p < peeled_projs.size(); ++p) {
            proj_col_needed[p].assign(peeled_projs[p]->expressions.size(), 0u);
        }
        const size_t n0 = peeled_projs[0]->expressions.size();
        if (filter_node.projection_map.empty()) {
            for (size_t pi = 0u; pi < n0; ++pi) {
                proj_col_needed[0][pi] = 1u;
            }
        } else {
            for (size_t i = 0u; i < filter_node.projection_map.size(); ++i) {
                const idx_t slot = filter_node.projection_map[i];
                if (slot >= n0) {
                    return false;
                }
                proj_col_needed[0][slot] = 1u;
            }
        }
        for (size_t pi = 0u; pi < n0; ++pi) {
            if (residual_refs.find(static_cast<idx_t>(pi)) != residual_refs.end() ||
                residual_binds.find(PackWindowBindingKey(peeled_projs[0]->output_bindings[pi])) !=
                    residual_binds.end()) {
                proj_col_needed[0][pi] = 1u;
            }
        }
        for (size_t p = 0u; p < peeled_projs.size(); ++p) {
            std::unordered_set<uint64_t> lb;
            std::unordered_set<idx_t> lr;
            for (size_t pi = 0u; pi < peeled_projs[p]->expressions.size(); ++pi) {
                if (proj_col_needed[p][pi] != 0u) {
                    CollectExprBindingsWin(*peeled_projs[p]->expressions[pi], lb, lr);
                }
            }
            if (p + 1u < peeled_projs.size()) {
                const ExecNode *next_p = peeled_projs[p + 1u];
                for (size_t pi = 0u; pi < next_p->expressions.size(); ++pi) {
                    if (lr.find(static_cast<idx_t>(pi)) != lr.end() ||
                        lb.find(PackWindowBindingKey(next_p->output_bindings[pi])) != lb.end()) {
                        proj_col_needed[p + 1u][pi] = 1u;
                    }
                }
            } else {
                base_col_needed.assign(base_col_count, 0u);
                for (size_t c = 0u; c < base_col_count; ++c) {
                    if (lr.find(static_cast<idx_t>(c)) != lr.end() ||
                        lb.find(PackWindowBindingKey(win_node.output_bindings[c])) != lb.end()) {
                        base_col_needed[c] = 1u;
                    }
                }
                for (size_t w = 0u; w < n_win_exprs; ++w) {
                    const size_t slot = base_col_count + w;
                    if (lr.find(static_cast<idx_t>(slot)) != lr.end() ||
                        lb.find(PackWindowBindingKey(win_node.output_bindings[slot])) != lb.end()) {
                        win_col_needed[w] = 1u;
                    }
                }
            }
        }
    } else {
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
        }
    }
    bool need_rank_col = false;
    for (size_t w = 0u; w < n_win_exprs; ++w) {
        if (w != static_cast<size_t>(qualify_widx)) {
            const auto &sibling = win_node.expressions[w];
            if (!sibling || sibling->IsVolatile() || ExprContainsErrorFunction(*sibling))
                return false;
            if (win_col_needed[w] &&
                (sibling->GetExpressionClass() != ExpressionClass::BOUND_WINDOW ||
                 !SameWindowInput(*sibling, wexpr) ||
                 !SameWindowKeys(sibling->Cast<BoundWindowExpression>(), wexpr))) {
                return try_lazy_qualify_fallback();
            }
        }
        need_rank_col = need_rank_col || win_col_needed[w] != 0u;
    }

    // Execute the window's input child on GPU WITHOUT eagerly compacting wide payload columns
    // when a lazy filter bitmask is active: prune QUALIFY over key columns only, then late-gather
    // surviving payload columns directly from `base_in`.
    DeviceTable base_in = ExecuteExecNode(state, *win_node.children[0]);
    EnsureHostTableUploadedToGpu(state, base_in);

    if (base_in.columns.size() != base_col_count) {
        return false;
    }

    if (base_in.row_count == 0ULL) {
        state.RecordVariant("window.native_gpu", "native_window");
        out_table = MakeEmptyWindowSchemaTable(filter_node.output_types,
                                               filter_node.output_bindings, state.device_id);
        return true;
    }

    DeviceBuffer d_active_ids_owned;
    const uint32_t *d_active_ids_ptr = nullptr;
    uint64_t active_rows = base_in.row_count;
    bool used_lazy_mask = false;
    DeviceTable key_source_storage;
    const DeviceTable *key_source = &base_in;

    if (base_in.has_filter_bitmask) {
        if (base_in.has_filter_surviving_count && base_in.filter_surviving_count == 0ULL) {
            state.RecordVariant("window.native_gpu", "native_window");
            out_table = MakeEmptyWindowSchemaTable(filter_node.output_types,
                                                   filter_node.output_bindings, state.device_id);
            return true;
        }
        const bool reuse_cached_ids =
            base_in.device_id == state.device_id && base_in.has_filter_surviving_count &&
            !base_in.filter_surviving_row_ids.Empty() &&
            base_in.filter_surviving_count <= base_in.row_count &&
            base_in.filter_surviving_count * sizeof(uint32_t) <=
                base_in.filter_surviving_row_ids.SizeBytes();
        if (reuse_cached_ids) {
            d_active_ids_ptr = base_in.filter_surviving_row_ids.As<uint32_t>();
            active_rows = base_in.filter_surviving_count;
        } else {
            const uint64_t cap =
                (base_in.has_filter_surviving_count &&
                 base_in.filter_surviving_count <= base_in.row_count)
                    ? base_in.filter_surviving_count
                    : base_in.row_count;
            d_active_ids_owned.Allocate(std::max<uint64_t>(1ULL, cap) * sizeof(uint32_t),
                                        state.device_id);
            const PrimitivesApiTable &papi = GetPrimitivesApi();
            CheckPrimStatus(
                papi.select_nonzero(nullptr, base_in.filter_bitmask.As<uint64_t>(),
                                    base_in.row_count, d_active_ids_owned.As<uint32_t>(),
                                    &active_rows, state.device_id),
                "TryExecuteQualifyTopKFilter:lazy_mask_select_nonzero");
            state.RecordKernelLaunch(1ULL);
            d_active_ids_ptr = d_active_ids_owned.As<uint32_t>();
        }
        if (active_rows == 0ULL) {
            state.RecordVariant("window.native_gpu", "native_window");
            out_table = MakeEmptyWindowSchemaTable(filter_node.output_types,
                                                   filter_node.output_bindings, state.device_id);
            return true;
        }
        if (active_rows < base_in.row_count) {
            if (state.forced_variant.empty() &&
                plan::MemoryBoundedPolicy::ShouldPartitionWindowScratch(
                    QueryLiveArbitratorHeadroomBytes(state.device_id), active_rows,
                    active_rows * 48ULL)) {
                if (TryExecuteQualifyLazyPayloadFilter(state, filter_node, peeled_projs, win_node,
                                                       out_table, &base_in)) {
                    return true;
                }
            }
            std::unordered_set<uint64_t> key_binds;
            std::unordered_set<idx_t> key_refs;
            for (size_t p = 0u; p < wexpr.partitions.size(); ++p) {
                if (wexpr.partitions[p]) {
                    CollectExprBindingsWin(*wexpr.partitions[p], key_binds, key_refs);
                }
            }
            for (size_t o = 0u; o < wexpr.orders.size(); ++o) {
                if (wexpr.orders[o].expression) {
                    CollectExprBindingsWin(*wexpr.orders[o].expression, key_binds, key_refs);
                }
            }
            key_source_storage.row_count = active_rows;
            key_source_storage.device_id = state.device_id;
            key_source_storage.bindings = base_in.bindings;
            key_source_storage.columns.resize(base_in.columns.size());
            for (size_t c = 0u; c < base_in.columns.size(); ++c) {
                const bool needed =
                    key_refs.find(static_cast<idx_t>(c)) != key_refs.end() ||
                    (c < base_in.bindings.size() &&
                     key_binds.find(PackWindowBindingKey(base_in.bindings[c])) != key_binds.end());
                if (needed) {
                    key_source_storage.columns[c] = GatherColumn(
                        base_in.columns[c], reinterpret_cast<const int32_t *>(d_active_ids_ptr),
                        active_rows, false, state.device_id);
                    state.RecordKernelLaunch(1ULL);
                }
            }
            key_source = &key_source_storage;
            used_lazy_mask = true;
        } else {
            base_in.has_filter_bitmask = false;
            base_in.filter_bitmask.Reset();
        }
    }

    // When unmasked (or all-rows-surviving) QUALIFY scratch exceeds live VRAM headroom,
    // delegate to lazy-payload QUALIFY using the already-evaluated base_in (zero double scan)
    // so ExecuteWindowExtOnPreparedInput partitions slim keys and late-gathers survivors.
    if (!used_lazy_mask && state.forced_variant.empty() &&
        plan::MemoryBoundedPolicy::ShouldPartitionWindowScratch(
            QueryLiveArbitratorHeadroomBytes(state.device_id), active_rows, active_rows * 48ULL)) {
        if (TryExecuteQualifyLazyPayloadFilter(state, filter_node, peeled_projs, win_node,
                                               out_table, &base_in)) {
            return true;
        }
    }

    // Build key-only work table (zero wide payload materialization before Top-K pruning).
    DeviceTable work;
    work.row_count = active_rows;
    work.device_id = state.device_id;
    TenzzaWindowSpec spec;
    std::memset(&spec, 0, sizeof(spec));
    spec.func_kind = static_cast<int32_t>(qualify_fn);
    spec.frame_kind = static_cast<int32_t>(fkind);
    PopulateWindowKeyColumns(state, *key_source, wexpr, work, spec);
    if (work.columns.empty()) {
        work.columns.push_back(MakeConstantColumnOnGpu(
            Value::TINYINT(0), LogicalType::TINYINT, active_rows, state.device_id));
    }
    EnsureWindowWorkTableReady(work, state.device_id, /*require_all_flat=*/false);

    std::vector<TenzzaColumnView> work_views;
    const TenzzaTableDesc work_desc = BuildWindowTableDescAllowIndexed(work, work_views);

    DeviceBuffer d_out_row_ids(active_rows * sizeof(uint32_t), state.device_id);
    uint64_t surviving = 0ULL;

    // When max_rank_incl == 1 (e.g., = 1 / <= 1 / < 2), every survivor has exact rank 1:
    // skip allocating an N-row rank column and materialize a tiny `surviving`-row constant after.
    const bool const_rank_one =
        need_rank_col && ((qualify_k == 1LL && !qualify_strict_lt) ||
                          (qualify_k == 2LL && qualify_strict_lt));
    const bool kernel_emit_rank = need_rank_col && !const_rank_one;

    DeviceColumn rank_col;
    TenzzaColumnView rank_view;
    std::memset(&rank_view, 0, sizeof(rank_view));
    TenzzaDType rank_dt = TENZZA_DTYPE_I64;
    if (kernel_emit_rank) {
        TenzzaDType mapped = TENZZA_DTYPE_I64;
        if (TryMapLogicalTypeToBridgeDType(wexpr.return_type, mapped) &&
            (mapped == TENZZA_DTYPE_I64 || mapped == TENZZA_DTYPE_U64 || mapped == TENZZA_DTYPE_I32 ||
             mapped == TENZZA_DTYPE_U32)) {
            rank_dt = mapped;
        }
        rank_col = AllocateDeviceColumn(wexpr.return_type, rank_dt, active_rows, 0ULL, false,
                                        state.device_id);
        rank_view = rank_col.MakeMutableView();
    }

    DispatchWindowQualifyTopK(work_desc, spec, qualify_k, qualify_strict_lt ? 1u : 0u,
                                 d_out_row_ids.As<uint32_t>(), &surviving,
                                 kernel_emit_rank ? &rank_view : nullptr, state.device_id);
    state.RecordVariant("window.native_gpu", "native_window");
    state.RecordKernelLaunch(1ULL);

    if (surviving == 0ULL) {
        out_table = MakeEmptyWindowSchemaTable(filter_node.output_types,
                                               filter_node.output_bindings, state.device_id);
        return true;
    }

    // Map local surviving row IDs [0..active_rows-1] back to original `base_in` row IDs.
    if (used_lazy_mask) {
        DeviceColumn active_col;
        active_col.logical_type = LogicalType::UINTEGER;
        active_col.dtype = TENZZA_DTYPE_U32;
        active_col.row_count = active_rows;
        active_col.has_nulls = false;
        active_col.device_id = state.device_id;
        active_col.data =
            d_active_ids_owned.Empty() ? base_in.filter_surviving_row_ids.Share()
                                       : d_active_ids_owned.Share();
        DeviceColumn mapped_ids = GatherColumn(
            active_col, d_out_row_ids.As<int32_t>(), surviving, false, state.device_id);
        state.RecordKernelLaunch(1ULL);
        d_out_row_ids = std::move(mapped_ids.data);
    }

    if (const_rank_one) {
        rank_col =
            MakeConstantColumnOnGpu(Value::BIGINT(1), wexpr.return_type, surviving, state.device_id);
    } else if (kernel_emit_rank) {
        rank_col.row_count = surviving;
        rank_col.has_nulls = false;
        TenzzaDType expected_dt = rank_col.dtype;
        TryMapLogicalTypeToBridgeDType(wexpr.return_type, expected_dt);
        if (rank_col.dtype != expected_dt) {
            rank_col = CastColumnOnGpu(state, rank_col, wexpr.return_type);
        } else {
            rank_col.logical_type = wexpr.return_type;
        }
    }

    // When 1..4 intermediate PROJECTIONs were peeled above WINDOW, materialize ONLY the referenced
    // columns of `win_node` on the `surviving` Top-K rows, evaluate `peeled_projs` bottom-up ONLY
    // on those rows, then apply `filter_node` (residual conjuncts + projection_map).
    if (!peeled_projs.empty()) {
        DeviceTable cur_surv;
        cur_surv.row_count = surviving;
        cur_surv.device_id = state.device_id;
        cur_surv.bindings = win_node.output_bindings;
        cur_surv.columns.reserve(win_node.output_bindings.size());
        for (size_t c = 0u; c < base_col_count; ++c) {
            if (base_col_needed[c] != 0u) {
                cur_surv.columns.push_back(GatherColumn(
                    base_in.columns[c], d_out_row_ids.As<int32_t>(), surviving, false,
                    state.device_id));
            } else {
                cur_surv.columns.push_back(MakeAllNullColumnOnGpu(
                    base_in.columns[c].logical_type, surviving, state.device_id));
            }
        }
        for (size_t w = 0u; w < n_win_exprs; ++w) {
            if (win_col_needed[w] != 0u) {
                cur_surv.columns.push_back(ShareColumn(rank_col));
            } else {
                const LogicalType &wt = (base_col_count + w < win_node.output_types.size())
                                            ? win_node.output_types[base_col_count + w]
                                            : win_node.expressions[w]->return_type;
                cur_surv.columns.push_back(
                    MakeAllNullColumnOnGpu(wt, surviving, state.device_id));
            }
        }

        for (size_t p = peeled_projs.size(); p > 0u; --p) {
            const size_t pidx = p - 1u;
            const ExecNode *proj = peeled_projs[pidx];
            DeviceTable next_surv;
            next_surv.row_count = surviving;
            next_surv.device_id = state.device_id;
            next_surv.bindings = proj->output_bindings;
            next_surv.columns.reserve(proj->expressions.size());
            for (size_t pi = 0u; pi < proj->expressions.size(); ++pi) {
                if (proj_col_needed[pidx][pi] == 0u) {
                    const LogicalType &pt = (pi < proj->output_types.size())
                                                ? proj->output_types[pi]
                                                : proj->expressions[pi]->return_type;
                    next_surv.columns.push_back(
                        MakeAllNullColumnOnGpu(pt, surviving, state.device_id));
                    continue;
                }
                CheckNonBinaryCollationOrThrow(*proj->expressions[pi]);
                DeviceColumn ec = EvaluateExprOnGpu(
                    state, cur_surv, *proj->expressions[pi], ExprLoweringSite::PROJECTION);
                if (pi < proj->output_types.size() &&
                    ec.logical_type != proj->output_types[pi]) {
                    ec = CastColumnOnGpu(state, ec, proj->output_types[pi]);
                }
                next_surv.columns.push_back(std::move(ec));
            }
            cur_surv = std::move(next_surv);
        }
        DeviceTable &proj_surv = cur_surv;

        if (!has_residual_preds) {
            DeviceTable res;
            res.row_count = surviving;
            res.device_id = state.device_id;
            res.bindings = filter_node.output_bindings;
            if (filter_node.projection_map.empty()) {
                res.columns = std::move(proj_surv.columns);
            } else {
                res.columns.reserve(filter_node.projection_map.size());
                for (size_t i = 0u; i < filter_node.projection_map.size(); ++i) {
                    res.columns.push_back(
                        ShareColumn(proj_surv.columns[filter_node.projection_map[i]]));
                }
            }
            out_table = std::move(res);
            return true;
        }

        DeviceColumn pred = EvaluateConjunctionOnGpu(state, proj_surv, residual_conjuncts,
                                                     ExprLoweringSite::WHERE_FILTER);
        if (pred.dtype != TENZZA_DTYPE_BOOL) {
            pred = CastColumnOnGpu(state, pred, LogicalType::BOOLEAN);
        }
        if (pred.IsStoreRef()) {
            EnsureFlatOnGpu(pred, state.device_id);
        }
        DeviceBuffer d_final_ids(surviving * sizeof(uint32_t), state.device_id);
        uint64_t final_n = 0ULL;
        const PrimitivesApiTable &papi = GetPrimitivesApi();
        CheckPrimStatus(
            papi.select_nonzero(pred.data.As<uint8_t>(),
                                pred.has_nulls ? pred.valid_bits.As<uint64_t>() : nullptr,
                                surviving, d_final_ids.As<uint32_t>(), &final_n, state.device_id),
            "TryExecuteQualifyTopKFilter:peeled_proj_residual_select");
        state.RecordKernelLaunch(1ULL);
        if (final_n == 0ULL) {
            out_table = MakeEmptyWindowSchemaTable(filter_node.output_types,
                                                   filter_node.output_bindings, state.device_id);
            return true;
        }
        DeviceTable final_tbl;
        final_tbl.row_count = final_n;
        final_tbl.device_id = state.device_id;
        final_tbl.bindings = filter_node.output_bindings;
        if (filter_node.projection_map.empty()) {
            final_tbl.columns.reserve(proj_surv.columns.size());
            for (size_t c = 0u; c < proj_surv.columns.size(); ++c) {
                final_tbl.columns.push_back(GatherColumn(
                    proj_surv.columns[c], d_final_ids.As<int32_t>(), final_n, false,
                    state.device_id));
            }
        } else {
            final_tbl.columns.reserve(filter_node.projection_map.size());
            for (size_t i = 0u; i < filter_node.projection_map.size(); ++i) {
                const idx_t slot = filter_node.projection_map[i];
                final_tbl.columns.push_back(GatherColumn(
                    proj_surv.columns[slot], d_final_ids.As<int32_t>(), final_n, false,
                    state.device_id));
            }
        }
        out_table = std::move(final_tbl);
        return true;
    }

    // Fast path when there are NO residual predicates: gather ONLY the columns projected out
    // by `filter_node.projection_map`!
    if (!has_residual_preds) {
        DeviceTable res;
        res.row_count = surviving;
        res.device_id = state.device_id;
        res.bindings = filter_node.output_bindings;
        if (filter_node.projection_map.empty()) {
            res.columns.reserve(win_node.output_bindings.size());
            for (size_t c = 0u; c < base_col_count; ++c) {
                res.columns.push_back(GatherColumn(
                    base_in.columns[c], d_out_row_ids.As<int32_t>(), surviving, false,
                    state.device_id));
            }
            for (size_t w = 0; w < n_win_exprs; ++w)
                res.columns.push_back(ShareColumn(rank_col));
        } else {
            res.columns.reserve(filter_node.projection_map.size());
            for (size_t i = 0u; i < filter_node.projection_map.size(); ++i) {
                const idx_t slot = filter_node.projection_map[i];
                if (slot < base_col_count) {
                    res.columns.push_back(GatherColumn(
                        base_in.columns[slot], d_out_row_ids.As<int32_t>(), surviving, false,
                        state.device_id));
                } else if (slot - base_col_count < n_win_exprs &&
                           win_col_needed[slot - base_col_count]) {
                    res.columns.push_back(ShareColumn(rank_col));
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
    DeviceTable win_surv;
    win_surv.row_count = surviving;
    win_surv.device_id = state.device_id;
    win_surv.bindings = win_node.output_bindings;
    win_surv.columns.reserve(win_node.output_bindings.size());
    for (size_t c = 0u; c < base_col_count; ++c) {
        win_surv.columns.push_back(GatherColumn(base_in.columns[c], d_out_row_ids.As<int32_t>(),
                                                   surviving, false, state.device_id));
    }
    for (size_t w = 0u; w < n_win_exprs; ++w) {
        if (win_col_needed[w]) {
            win_surv.columns.push_back(ShareColumn(rank_col));
        } else {
            win_surv.columns.push_back(
                MakeAllNullColumnOnGpu(win_node.output_types[base_col_count + w], surviving,
                                       state.device_id));
        }
    }

    DeviceColumn pred = EvaluateConjunctionOnGpu(state, win_surv, residual_conjuncts,
                                                 ExprLoweringSite::WHERE_FILTER);
    if (pred.dtype != TENZZA_DTYPE_BOOL) {
        pred = CastColumnOnGpu(state, pred, LogicalType::BOOLEAN);
    }
    if (pred.IsStoreRef()) {
        EnsureFlatOnGpu(pred, state.device_id);
    }

    DeviceBuffer d_final_ids(surviving * sizeof(uint32_t), state.device_id);
    uint64_t final_n = 0ULL;
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    CheckPrimStatus(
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

    DeviceTable final_tbl;
    final_tbl.row_count = final_n;
    final_tbl.device_id = state.device_id;
    final_tbl.bindings = filter_node.output_bindings;
    if (filter_node.projection_map.empty()) {
        final_tbl.columns.reserve(win_surv.columns.size());
        for (size_t c = 0u; c < win_surv.columns.size(); ++c) {
            final_tbl.columns.push_back(GatherColumn(
                win_surv.columns[c], d_final_ids.As<int32_t>(), final_n, false, state.device_id));
        }
    } else {
        final_tbl.columns.reserve(filter_node.projection_map.size());
        for (size_t i = 0u; i < filter_node.projection_map.size(); ++i) {
            const idx_t slot = filter_node.projection_map[i];
            final_tbl.columns.push_back(GatherColumn(
                win_surv.columns[slot], d_final_ids.As<int32_t>(), final_n, false,
                state.device_id));
        }
    }
    out_table = std::move(final_tbl);
    return true;
}

} // namespace tenzza
} // namespace duckdb
