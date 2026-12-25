// SPDX-License-Identifier: Apache-2.0
// Unified Push-Based GPU Sort/TopN, Limit, Distinct, Window, and SetOp Sinks +
// Shared Store-Scan Late-Materialization Utilities (Slice S-4F1).
// Strict -std=c++11; ZERO optimizer/ includes; ZERO stream-0 syncs; ZERO TLS;
// ZERO mutable statics; ZERO SC-07 tier-flag tokens; ZERO SC-08 violations.

#include "executor/operators/window_sort_setop_sink.hpp"

#include "abi/nested_column_bridge.hpp"
#include "executor/chunked_varchar_ops.hpp"
#include "executor/composite_keys.hpp"
#include "executor/dag_cte_cache.hpp"
#include "executor/dict_propagation.hpp"
#include "executor/fragment_executor.hpp"
#include "executor/ops_agg_ext.hpp"
#include "executor/ops_agg_partitioned_distinct.hpp"
#include "executor/ops_distinct_limit_stream.hpp"
#include "executor/ops_join_sip.hpp"
#include "executor/ops_pruner_helpers.hpp"
#include "executor/ops_relational_ext.hpp"
#include "executor/ops_scan_limit.hpp"
#include "executor/ops_window_ext.hpp"
#include "planner/expr_program_lowerer.hpp"
#include "planner/fragment_tpch_ops.hpp"
#include "planner/gpu_cost_model.hpp"

#include "duckdb/common/allocator.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/common/exception/conversion_exception.hpp"
#include "duckdb/common/types/data_chunk.hpp"
#include "duckdb/execution/expression_executor.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/planner/expression/bound_operator_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <unordered_set>

namespace duckdb {
namespace tenzza {

using namespace ops_detail;
using namespace window_sort_setop_detail;

namespace ops_detail {
bool TryPackShortStringKey128OnGpu(ExecRuntimeState &state, const DeviceColumn &str_col,
                                   const uint64_t *d_filter_bits_or_null,
                                   DeviceColumn &out_hi_col, DeviceColumn &out_lo_col);
#ifdef TENZZA_PACKED_VARCHAR_130
bool TryExecuteOrderedDistinctOnOverStoreScan(ExecRuntimeState &state, const ExecNode &node, DeviceTable &out_table);
#endif
bool TryExecuteOrderedDistinctOnAsArgMinMax(ExecRuntimeState &state, const ExecNode &node,
                                            DeviceTable &input, DeviceTable &out_table);
} // namespace ops_detail

DeviceTable ExecuteWindowExtNodeWithInput(ExecRuntimeState &state, const ExecNode &node, DeviceTable &input);

namespace window_sort_setop_detail {

DeviceTable GatherProjectedTable(const DeviceTable &input, const int32_t *gather_ids, uint64_t count,
                                 const vector<idx_t> &proj_map, const vector<ColumnBinding> &out_bindings,
                                 int32_t device_id) {
    DeviceTable out; out.row_count = count; out.device_id = device_id; out.bindings = out_bindings;
    const size_t n = proj_map.empty() ? input.columns.size() : proj_map.size();
    out.columns.reserve(n);
    for (size_t i = 0u; i < n; ++i)
        out.columns.push_back(GatherColumn(input.columns[proj_map.empty() ? static_cast<idx_t>(i) : proj_map[i]], gather_ids, count, false, device_id));
    return out;
}

uint64_t SelectNonZeroRowIds(ExecRuntimeState &state, DeviceColumn &pred_col, uint64_t row_count,
                             DeviceBuffer &d_ids_out, const char *tag) {
    if (pred_col.IsStoreRef()) EnsureFlatOnGpu(pred_col, state.device_id);
    if (pred_col.dtype != TENZZA_DTYPE_BOOL) pred_col = CastColumnOnGpu(state, pred_col, LogicalType::BOOLEAN);
    d_ids_out.Allocate(std::max<uint64_t>(1ULL, row_count) * sizeof(uint32_t), state.device_id);
    uint64_t cnt = 0ULL;
    CheckPrimStatus(GetPrimitivesApi().select_nonzero(
                        pred_col.data.As<uint8_t>(),
                        pred_col.has_nulls ? pred_col.valid_bits.As<uint64_t>() : nullptr,
                        row_count, d_ids_out.As<uint32_t>(), &cnt, state.device_id), tag);
    state.RecordKernelLaunch(1ULL);
    return cnt;
}

DeviceColumn MuxColumnsOnBoolOnGpu(ExecRuntimeState &state, const DeviceColumn &cond,
                                   const DeviceColumn &t_col, const DeviceColumn &f_col,
                                   const LogicalType &out_type) {
    if (t_col.IsNativeNested()) return MuxNativeNestedColumnsOnGpu(cond, t_col, f_col, state.device_id);
    TenzzaExprProgramDesc mp{};
    mp.num_instructions = 4u; mp.output_reg = 3u; mp.output_dtype = static_cast<uint8_t>(t_col.dtype);
    mp.num_inputs = 3u; mp.max_live_regs = 4u;
    if (t_col.dtype == TENZZA_DTYPE_I128) mp.flags |= TENZZA_EXPR_PROG_FLAG_USES_INT128;
    if (t_col.dtype == TENZZA_DTYPE_VARCHAR) mp.flags |= TENZZA_EXPR_PROG_FLAG_PRODUCES_VARCHAR;
    SetJoinInstr(mp.instructions[0], TENZZA_EOP_COLUMN, 0u, 0u, 0u, 0u, TENZZA_DTYPE_BOOL);
    SetJoinInstr(mp.instructions[1], TENZZA_EOP_COLUMN, 1u, 1u, 0u, 0u, static_cast<uint8_t>(t_col.dtype));
    SetJoinInstr(mp.instructions[2], TENZZA_EOP_COLUMN, 2u, 2u, 0u, 0u, static_cast<uint8_t>(f_col.dtype));
    SetJoinInstr(mp.instructions[3], TENZZA_EOP_CASE_WHEN, 3u, 0u, 1u, 2u, static_cast<uint8_t>(t_col.dtype));
    std::vector<const DeviceColumn *> mi(3u); mi[0] = &cond; mi[1] = &t_col; mi[2] = &f_col;
    return RunCompiledProgramOnGpu(state, mp, mi, out_type);
}

void MarkUncondProjRefs(const Expression &expr, const std::unordered_map<uint64_t, size_t> &layer_bmap,
                        std::vector<uint8_t> &strict_used_out) {
    const ExpressionClass cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COLUMN_REF) {
        const auto &cr = expr.Cast<BoundColumnRefExpression>();
        if (cr.depth == 0) {
            auto it = layer_bmap.find(PackBindingKey(cr.binding));
            if (it != layer_bmap.end() && it->second < strict_used_out.size()) strict_used_out[it->second] = 1u;
        }
        return;
    }
    if (cls == ExpressionClass::BOUND_REF) {
        const idx_t idx = expr.Cast<BoundReferenceExpression>().index;
        if (idx < strict_used_out.size()) strict_used_out[static_cast<size_t>(idx)] = 1u;
        return;
    }
    if (cls == ExpressionClass::BOUND_CASE || cls == ExpressionClass::BOUND_CONJUNCTION ||
        (cls == ExpressionClass::BOUND_OPERATOR && expr.Cast<BoundOperatorExpression>().GetExpressionType() == ExpressionType::OPERATOR_COALESCE) ||
        (cls == ExpressionClass::BOUND_FUNCTION && CanonicalFuncName(expr.Cast<BoundFunctionExpression>()) == "nullif")) return;
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &ch) { MarkUncondProjRefs(ch, layer_bmap, strict_used_out); });
}

bool InlineSingleProjLayer(unique_ptr<Expression> &expr_ptr, const ExecNode &proj_node,
                           const std::unordered_map<uint64_t, size_t> &proj_bmap, size_t &budget) {
    if (!expr_ptr || budget == 0u) return false;
    --budget;
    const ExpressionClass cls = expr_ptr->GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COLUMN_REF || cls == ExpressionClass::BOUND_REF) {
        size_t idx = proj_node.expressions.size();
        if (cls == ExpressionClass::BOUND_REF) idx = static_cast<size_t>(expr_ptr->Cast<BoundReferenceExpression>().index);
        else {
            const auto &cr = expr_ptr->Cast<BoundColumnRefExpression>();
            if (cr.depth != 0) return false;
            auto it = proj_bmap.find(PackBindingKey(cr.binding));
            if (it != proj_bmap.end()) idx = it->second;
        }
        if (idx >= proj_node.expressions.size() || !proj_node.expressions[idx]) return false;
        expr_ptr = proj_node.expressions[idx]->Copy(); return true;
    }
    bool ok = true;
    ExpressionIterator::EnumerateChildren(*expr_ptr, [&](unique_ptr<Expression> &ch) {
        if (ok && !InlineSingleProjLayer(ch, proj_node, proj_bmap, budget)) ok = false;
    });
    return ok;
}

bool NormalizeBaseBoundRefs(unique_ptr<Expression> &expr_ptr, const std::vector<StoreColSpec> &base_specs,
                            const vector<ColumnBinding> &base_bindings) {
    if (!expr_ptr) return false;
    if (expr_ptr->GetExpressionClass() == ExpressionClass::BOUND_REF) {
        const idx_t idx = expr_ptr->Cast<BoundReferenceExpression>().index;
        if (idx >= base_specs.size() || idx >= base_bindings.size()) return false;
        expr_ptr = make_uniq<BoundColumnRefExpression>(base_specs[static_cast<size_t>(idx)].logical_type, base_bindings[static_cast<size_t>(idx)]);
        return true;
    }
    bool ok = true;
    ExpressionIterator::EnumerateChildren(*expr_ptr, [&](unique_ptr<Expression> &ch) {
        if (ok && !NormalizeBaseBoundRefs(ch, base_specs, base_bindings)) ok = false;
    });
    return ok;
}

#ifdef TENZZA_PACKED_VARCHAR_130
bool PeelStoreScanProjFilterStack(ExecRuntimeState &state, const ExecNode *root_child,
                                  bool reject_cte_cached, StoreScanProjFilterStack &out) {
    out = StoreScanProjFilterStack();
    auto is_cached = [&](const ExecNode &n) {
        return reject_cte_cached && state.dag_cte_cache != nullptr && state.dag_cte_cache->FindBinding(n) != nullptr;
    };
    const ExecNode *cur = root_child;
    while (cur != nullptr && cur->kind == ExecNodeKind::PROJECTION && out.mid_projs.size() < 4u) {
        if (cur->children.size() != 1u || !cur->children[0] || cur->expressions.size() != cur->output_bindings.size() || is_cached(*cur)) return false;
        out.mid_projs.push_back(cur); cur = cur->children[0].get();
    }
    if (cur != nullptr && cur->kind == ExecNodeKind::FILTER) {
        if (cur->children.size() != 1u || !cur->children[0] || is_cached(*cur)) return false;
        out.mid_filter = cur; cur = cur->children[0].get();
    }
    if (!cur || cur->kind != ExecNodeKind::SEQ_SCAN || is_cached(*cur)) return false;
    out.scan_node = cur;
    if (!TryResolveStoreScanSource(state, *out.scan_node, out.src) ||
        !ResolveScanOutputSpecs(out.src, *out.scan_node, out.scan_out_specs)) return false;

    const vector<ColumnBinding> *binds = out.mid_filter ? &out.mid_filter->output_bindings : &out.scan_node->output_bindings;
    if (out.mid_filter && !out.mid_filter->projection_map.empty()) {
        for (size_t i = 0u; i < out.mid_filter->projection_map.size(); ++i) {
            if (out.mid_filter->projection_map[i] >= out.scan_out_specs.size()) return false;
            out.base_specs.push_back(out.scan_out_specs[out.mid_filter->projection_map[i]]);
        }
    } else out.base_specs = out.scan_out_specs;
    if (out.base_specs.size() != binds->size()) return false;
    out.base_bindings = *binds;
    out.mid_bmaps.resize(out.mid_projs.size());
    for (size_t p = 0u; p < out.mid_projs.size(); ++p)
        for (size_t i = 0u; i < out.mid_projs[p]->output_bindings.size(); ++i)
            out.mid_bmaps[p][PackBindingKey(out.mid_projs[p]->output_bindings[i])] = i;
    for (size_t i = 0u; i < out.base_bindings.size(); ++i) out.base_bind_to_slot[PackBindingKey(out.base_bindings[i])] = i;
    return true;
}

bool ValidateMidProjsStrict(const StoreScanProjFilterStack &stack, const std::vector<const Expression *> &top_exprs) {
    if (stack.mid_projs.empty()) return true;
    std::vector<std::vector<uint8_t>> strict(stack.mid_projs.size());
    for (size_t p = 0u; p < stack.mid_projs.size(); ++p) strict[p].assign(stack.mid_projs[p]->expressions.size(), 0u);
    for (size_t k = 0u; k < top_exprs.size(); ++k) { if (!top_exprs[k]) return false; MarkUncondProjRefs(*top_exprs[k], stack.mid_bmaps[0], strict[0]); }
    for (size_t p = 0u; p + 1u < stack.mid_projs.size(); ++p)
        for (size_t i = 0u; i < stack.mid_projs[p]->expressions.size(); ++i)
            if (strict[p][i] && stack.mid_projs[p]->expressions[i]) MarkUncondProjRefs(*stack.mid_projs[p]->expressions[i], stack.mid_bmaps[p + 1u], strict[p + 1u]);
    for (size_t p = 0u; p < stack.mid_projs.size(); ++p) {
        for (size_t i = 0u; i < stack.mid_projs[p]->expressions.size(); ++i) {
            if (!stack.mid_projs[p]->expressions[i]) return false;
            const Expression &pe = *stack.mid_projs[p]->expressions[i];
            CheckNonBinaryCollationOrThrow(pe);
            if (pe.IsVolatile() || pe.HasSubquery() || ExprContainsErrorFunction(pe) ||
                (!pruner_helpers::IsNonThrowingPayloadExpr(pe) && !strict[p][i])) return false;
        }
    }
    return true;
}

bool InlineNormalizeStoreExpr(const StoreScanProjFilterStack &stack, const Expression &expr,
                              size_t max_budget, unique_ptr<Expression> &out_expr) {
    unique_ptr<Expression> cp = expr.Copy(); size_t budget = max_budget;
    for (size_t p = 0u; p < stack.mid_projs.size(); ++p)
        if (!InlineSingleProjLayer(cp, *stack.mid_projs[p], stack.mid_bmaps[p], budget)) return false;
    if (!NormalizeBaseBoundRefs(cp, stack.base_specs, stack.base_bindings) || cp->IsVolatile() || cp->HasSubquery()) return false;
    CheckNonBinaryCollationOrThrow(*cp);
    out_expr = std::move(cp);
    return true;
}

bool EvalStoreScanFilterToLazyMaskOrIds(ExecRuntimeState &state, const StoreScanProjFilterStack &stack, StoreScanFilterState &out) {
    out = StoreScanFilterState();
    out.surviving = stack.src.total_rows; out.eff_rows = stack.src.total_rows;
    if (stack.src.total_rows == 0ULL) { out.empty_result = true; return true; }
    DeviceColumn pred_col; DeviceBuffer direct_bm;
    const bool has_flt = (stack.scan_node->table_filters && !stack.scan_node->table_filters->filters.empty()) ||
                         !stack.scan_node->expressions.empty() || (stack.mid_filter && !stack.mid_filter->expressions.empty());
    if (!TryEvalStoreScanFiltersToSelection(state, stack.src, *stack.scan_node, stack.mid_filter, stack.scan_out_specs,
                                            out.resident_refs, out.has_sel, out.d_surv_ids, out.surviving, &pred_col,
                                            has_flt, true, false, &direct_bm)) return false;
    out.eff_rows = out.surviving;
    if (out.has_sel) {
        if (!direct_bm.Empty()) { out.d_filter_bits = std::move(direct_bm); out.use_lazy_filter_mask = true; }
        else if (pred_col.row_count == stack.src.total_rows && pred_col.dtype == TENZZA_DTYPE_BOOL && out.d_surv_ids.Empty()) {
            out.d_filter_bits = PackBoolColumnToBitmaskOnGpu(pred_col, state.device_id);
            state.RecordKernelLaunch(1ULL); out.use_lazy_filter_mask = true;
        }
        if (out.use_lazy_filter_mask) {
            uint64_t pop = 0ULL;
            if (TryCountBitmaskSetBitsOnGpu(state, out.d_filter_bits, stack.src.total_rows, pop)) {
                out.eff_rows = pop; if (pop == 0ULL) out.empty_result = true;
            } else out.eff_rows = stack.src.total_rows;
        } else if (out.surviving == 0ULL) out.empty_result = true;
    }
    return true;
}

bool CompactStoreScanLazyMask(ExecRuntimeState &state, const StoreScanProjFilterStack &stack,
                              StoreScanFilterState &fs, const char *tag) {
    if (!fs.use_lazy_filter_mask) return true;
    fs.d_surv_ids.Allocate(std::max<uint64_t>(1ULL, fs.eff_rows) * sizeof(uint32_t), state.device_id);
    CheckPrimStatus(GetPrimitivesApi().select_nonzero(nullptr, fs.d_filter_bits.As<uint64_t>(), stack.src.total_rows,
                                                      fs.d_surv_ids.As<uint32_t>(), &fs.surviving, state.device_id), tag);
    state.RecordKernelLaunch(1ULL);
    fs.use_lazy_filter_mask = false; fs.eff_rows = fs.surviving;
    if (fs.surviving == 0ULL) fs.empty_result = true;
    return true;
}

bool MaterializeStoreWorkBase(ExecRuntimeState &state, const StoreScanProjFilterStack &stack,
                              StoreScanFilterState &fs, const std::vector<StoreColSpec> &col_specs,
                              const vector<ColumnBinding> &col_binds, bool compact_now,
                              const char *compact_tag, DeviceTable &base_out) {
    if (compact_now && fs.use_lazy_filter_mask) { CompactStoreScanLazyMask(state, stack, fs, compact_tag); if (fs.empty_result) return true; }
    const bool use_rids = fs.has_sel && !fs.use_lazy_filter_mask;
    std::vector<DeviceColumn> cols;
    if (!col_specs.empty() &&
        !MaterializeSelectedStoreColsOnGpu(state, stack.src, col_specs, use_rids ? fs.d_surv_ids.As<int32_t>() : nullptr,
                                           use_rids ? fs.surviving : stack.src.total_rows, fs.resident_refs, cols,
                                           use_rids ? &fs.d_surv_ids : nullptr)) return false;
    base_out = DeviceTable(); base_out.row_count = use_rids ? fs.surviving : stack.src.total_rows;
    base_out.device_id = state.device_id; base_out.bindings = col_binds; base_out.columns = std::move(cols);
    if (fs.use_lazy_filter_mask) {
        base_out.has_filter_bitmask = true; base_out.filter_bitmask = fs.d_filter_bits.Share();
        base_out.has_filter_surviving_count = (fs.eff_rows <= stack.src.total_rows); base_out.filter_surviving_count = fs.eff_rows;
    }
    return true;
}

void MapLocalRowIdsThroughSelection(ExecRuntimeState &state, const DeviceBuffer &d_surv_ids,
                                    uint64_t surviving, const DeviceBuffer &d_local_ids,
                                    uint64_t out_count, DeviceBuffer &d_base_rids_out, const char *tag) {
    d_base_rids_out.Allocate(out_count * sizeof(uint32_t), state.device_id);
    TenzzaColumnView sv{}, mv{};
    sv.d_data = d_surv_ids.Data(); sv.row_count = surviving; sv.dtype = TENZZA_DTYPE_U32; sv.storage_kind = TENZZA_STORAGE_FLAT;
    mv.d_data = d_base_rids_out.Data(); mv.row_count = out_count; mv.dtype = TENZZA_DTYPE_U32; mv.storage_kind = TENZZA_STORAGE_FLAT;
    CheckPrimStatus(GetPrimitivesApi().gather(&sv, d_local_ids.As<int32_t>(), out_count, 0u, &mv, state.device_id), tag);
    state.RecordKernelLaunch(1ULL);
}

bool LateMaterializeStoreRowsAndReplayProjs(ExecRuntimeState &state, const StoreScanProjFilterStack &stack,
                                            StoreScanFilterState &fs, const int32_t *base_rid_ptr,
                                            const DeviceBuffer *base_rid_buf, uint64_t out_count,
                                            const vector<LogicalType> &out_types, const vector<ColumnBinding> &out_bindings,
                                            const char *d2h_tag, DeviceTable &out_table) {
    if (stack.mid_projs.empty() &&
        TryMaterializeTinyTzdbRowsToHostTable(state, stack.src, stack.base_specs, out_types, out_bindings,
                                              base_rid_ptr, out_count, d2h_tag, out_table)) return true;
    std::vector<DeviceColumn> bcols;
    if (!MaterializeSelectedStoreColsOnGpu(state, stack.src, stack.base_specs, base_rid_ptr, out_count,
                                           fs.resident_refs, bcols, base_rid_buf)) return false;
    DeviceTable stage; stage.row_count = out_count; stage.device_id = state.device_id;
    stage.bindings = stack.base_bindings; stage.columns = std::move(bcols);
    for (size_t p = stack.mid_projs.size(); p > 0u; --p) stage = ExecuteWssProjWithInput(state, *stack.mid_projs[p - 1u], std::move(stage));
    stage.bindings = out_bindings; out_table = std::move(stage);
    return true;
}
#endif

void GpuMorselSinkBase::ConsumeMorsel(DeviceId device_id, TenzzaStream, uint32_t slot, GpuMorsel &&m) {
    last_stream_slot_ = slot;
    const int32_t dev = static_cast<int32_t>(device_id);
    DeviceTable t; t.device_id = dev;
    t.bindings = m.bindings.empty() ? node_.output_bindings : std::move(m.bindings);
    t.columns.reserve(m.columns.size());
    if ((m.has_filter_bitmask || m.has_row_ids) && m.surviving_rows == 0ULL) {
        t.row_count = 0ULL;
        for (size_t i = 0u; i < m.columns.size(); ++i)
            t.columns.push_back(AllocateDeviceColumn(m.columns[i].column.logical_type, m.columns[i].column.dtype, 0ULL, 0ULL, true, dev));
        morsels_.push_back(std::move(t)); return;
    }
    t.row_count = m.row_count;
    for (size_t i = 0u; i < m.columns.size(); ++i) t.columns.push_back(std::move(m.columns[i].column));
    if (m.has_filter_bitmask && !m.filter_bitmask.Empty()) {
        t.has_filter_bitmask = true; t.filter_bitmask = m.filter_bitmask.Buffer().Share();
        if (m.surviving_rows <= m.row_count) { t.has_filter_surviving_count = true; t.filter_surviving_count = m.surviving_rows; }
        if (m.has_row_ids && !m.row_ids.Empty()) t.filter_surviving_row_ids = m.row_ids.Buffer().Share();
    } else if (m.has_row_ids && !m.row_ids.Empty()) {
        DeviceTable c; c.row_count = m.surviving_rows; c.device_id = dev; c.bindings = std::move(t.bindings); c.columns.reserve(t.columns.size());
        for (size_t i = 0u; i < t.columns.size(); ++i) c.columns.push_back(GatherColumn(t.columns[i], m.row_ids.As<int32_t>(), m.surviving_rows, false, dev));
        morsels_.push_back(std::move(c)); return;
    }
    morsels_.push_back(std::move(t));
}
DeviceTable GpuMorselSinkBase::DrainMorselsToTable() {
    if (morsels_.empty()) return MakeEmptyTableFromSchema(node_.output_types, node_.output_bindings, state_.device_id);
    if (morsels_.size() == 1u) { DeviceTable t = std::move(morsels_[0]); morsels_.clear(); return t; }
    vector<LogicalType> types;
    for (size_t c = 0u; c < morsels_[0].columns.size(); ++c) types.push_back(morsels_[0].columns[c].logical_type);
    DeviceTable cat = ConcatDeviceTablesOnGpu(state_, morsels_, types, morsels_[0].bindings);
    morsels_.clear(); return cat;
}
void GpuMorselSinkBase::PublishIfNeeded(DeviceId dev, DeviceTable &&out, PipelineBufferRegistry &reg) {
    if (consumer_ref_count_ == 0u) return;
    std::vector<StreamScopedDeviceBuf> eb;
    reg.Publish(buffer_id_, std::move(out), std::move(eb), consumer_ref_count_, dev, last_stream_slot_, 0ULL, stream_ctx_opt_);
}

} // namespace window_sort_setop_detail

namespace {

uint64_t ObserveEffectiveRows(ExecRuntimeState &state, const DeviceTable &input) {
    if (!input.has_filter_bitmask) return input.row_count;
    if (input.has_filter_surviving_count && input.filter_surviving_count <= input.row_count) return input.filter_surviving_count;
    uint64_t cnt = 0ULL;
    if (input.row_count >= 65536ULL && !input.filter_bitmask.Empty() &&
        TryCountBitmaskSetBitsOnGpu(state, input.filter_bitmask, input.row_count, cnt)) return std::min<uint64_t>(cnt, input.row_count);
    return input.row_count;
}

bool ShouldUseTopKModeAqe(ExecRuntimeState &state, const ExecNode &node, uint64_t eff_rows, uint64_t lim, uint64_t off) {
    if (node.kind != ExecNodeKind::TOP_N || state.forced_variant == "sort.v2_multi_key_gpu") return false;
    if (state.forced_variant == "sort.v2_topn_gpu" || IsWssTier1Base(state, &node.phys_plan)) return true;
    if (eff_rows <= 4096ULL) return false;
    const uint64_t tk = (off <= std::numeric_limits<uint64_t>::max() - lim) ? (off + lim) : std::numeric_limits<uint64_t>::max();
    return tk > 0ULL && tk < eff_rows && tk <= std::min<uint64_t>(65536ULL, eff_rows / 4ULL);
}

int32_t SelectDistinctVariantAqe(ExecRuntimeState &state, const ExecNode &node, const DeviceTable &ktbl, uint64_t eff_rows) {
    int32_t fh = TENZZA_AGG_VARIANT_AUTO;
    if (!state.forced_variant.empty()) return TryParseForcedAggVariant(state.forced_variant, fh) ? fh : TENZZA_AGG_VARIANT_AUTO;
    if (IsWssTier1Base(state, &node.phys_plan)) return TENZZA_AGG_VARIANT_AUTO;
    bool any_vc = false; uint64_t bpr = 24ULL;
    for (size_t c = 0u; c < ktbl.columns.size(); ++c) {
        const DeviceColumn &col = ktbl.columns[c];
        if (col.dtype == TENZZA_DTYPE_VARCHAR) {
            any_vc = true;
            bpr += ((col.IsFlat() && col.row_count > 0ULL && col.byte_count > 0ULL) ? std::max<uint64_t>(16ULL, col.byte_count / col.row_count) : 64ULL) + 16ULL;
        } else bpr += (col.dtype == TENZZA_DTYPE_I128) ? 16ULL : 8ULL;
    }
    const GpuHardwareCostProfile hw = QueryGpuHardwareCostProfile(state.device_id);
    const uint64_t budget = std::max<uint64_t>(256ULL << 20, ((hw.total_vram_bytes > 0ULL) ? hw.total_vram_bytes : (4ULL << 30)) / 4ULL);
    const uint64_t est = (eff_rows <= std::numeric_limits<uint64_t>::max() / (bpr * 2ULL)) ? (eff_rows * bpr * 2ULL) : std::numeric_limits<uint64_t>::max();
    if (!any_vc && eff_rows <= 16000000ULL && est <= budget) return TENZZA_AGG_VARIANT_AUTO;
    if (est > budget || (any_vc && eff_rows > 16000000ULL))
        return (!any_vc && ktbl.columns.size() <= 4u) ? TENZZA_AGG_VARIANT_L2_RADIX : TENZZA_AGG_VARIANT_A5_RADIX_PARTITIONED;
    return TENZZA_AGG_VARIANT_AUTO;
}

void RunDistinctAggWithAqeFallback(ExecRuntimeState &state, const ExecNode &node, DeviceTable &ktbl,
                                   const std::vector<TenzzaAggKeySpec> &kspecs, const std::vector<TenzzaAggSpec> &as,
                                   const std::vector<LogicalType> &at, const std::vector<TenzzaDType> &ad,
                                   const std::vector<uint64_t> &av, uint64_t eff_rows, DeviceBuffer &d_rep,
                                   std::vector<DeviceColumn> &ok, std::vector<DeviceColumn> &oa, TenzzaAggResultDesc &rdesc) {
    const int32_t h = SelectDistinctVariantAqe(state, node, ktbl, eff_rows);
    bool unsup = false;
    RunGroupedAggWithRetry(state, ktbl, kspecs, as, at, ad, av, h, false, nullptr, d_rep, ok, oa, rdesc, nullptr, nullptr, nullptr,
                           (h != TENZZA_AGG_VARIANT_AUTO && state.forced_variant.empty()) ? &unsup : nullptr);
    if (unsup) RunGroupedAggWithRetry(state, ktbl, kspecs, as, at, ad, av, TENZZA_AGG_VARIANT_AUTO, false, nullptr, d_rep, ok, oa, rdesc);
}

template <typename T> inline int CmpScalarHost(const Vector &v, idx_t a, idx_t b) { const T *d = FlatVector::GetData<T>(v); return (d[a] == d[b]) ? 0 : (d[a] < d[b] ? -1 : 1); }
template <typename F> inline int CmpFloatHost(const Vector &v, idx_t a, idx_t b) {
    const F fa = FlatVector::GetData<F>(v)[a], fb = FlatVector::GetData<F>(v)[b];
    const bool an = std::isnan(fa), bn = std::isnan(fb);
    return (an || bn) ? ((an && bn) ? 0 : (an ? 1 : -1)) : ((fa < fb) ? -1 : ((fa > fb) ? 1 : 0));
}
template <typename H> inline int CmpHugeHost(const Vector &v, idx_t a, idx_t b) {
    const H *d = FlatVector::GetData<H>(v);
    return (d[a].upper != d[b].upper) ? (d[a].upper < d[b].upper ? -1 : 1) : ((d[a].lower == d[b].lower) ? 0 : (d[a].lower < d[b].lower ? -1 : 1));
}
int CompareHostFlatVectorElem(const Vector &v, idx_t a, idx_t b, bool &sup) {
    switch (v.GetType().InternalType()) {
    case PhysicalType::BOOL: return CmpScalarHost<bool>(v, a, b);
    case PhysicalType::INT8: return CmpScalarHost<int8_t>(v, a, b);
    case PhysicalType::INT16: return CmpScalarHost<int16_t>(v, a, b);
    case PhysicalType::INT32: return CmpScalarHost<int32_t>(v, a, b);
    case PhysicalType::INT64: return CmpScalarHost<int64_t>(v, a, b);
    case PhysicalType::INT128: return CmpHugeHost<hugeint_t>(v, a, b);
    case PhysicalType::UINT8: return CmpScalarHost<uint8_t>(v, a, b);
    case PhysicalType::UINT16: return CmpScalarHost<uint16_t>(v, a, b);
    case PhysicalType::UINT32: return CmpScalarHost<uint32_t>(v, a, b);
    case PhysicalType::UINT64: return CmpScalarHost<uint64_t>(v, a, b);
    case PhysicalType::UINT128: return CmpHugeHost<uhugeint_t>(v, a, b);
    case PhysicalType::FLOAT: return CmpFloatHost<float>(v, a, b);
    case PhysicalType::DOUBLE: return CmpFloatHost<double>(v, a, b);
    case PhysicalType::VARCHAR: {
        const string_t *d = FlatVector::GetData<string_t>(v);
        const idx_t la = d[a].GetSize(), lb = d[b].GetSize(), lm = std::min(la, lb);
        const int cmp = (lm > 0) ? std::memcmp(d[a].GetData(), d[b].GetData(), static_cast<size_t>(lm)) : 0;
        return (cmp != 0) ? (cmp < 0 ? -1 : 1) : ((la == lb) ? 0 : (la < lb ? -1 : 1));
    }
    default: sup = false; return 0;
    }
}

bool TryExecuteTinyHostSortOrTopN(ExecRuntimeState &state, const ExecNode &node, const DeviceTable &input, DeviceTable &out_table) {
    if (!IsHostBackedTable(input) || state.forced_variant == "sort.v2_multi_key_gpu" ||
        state.forced_variant == "sort.v2_topn_gpu" || state.forced_variant == "sort.tiny_alu_topn") return false;
    shared_ptr<ColumnDataCollection> ic = GetHostBackedCollection(state, input);
    if (!ic || ic->ColumnCount() != input.bindings.size()) return false;
    const bool is_topn = (node.kind == ExecNodeKind::TOP_N);
    const uint64_t nrows = input.row_count;
    const uint64_t off = (is_topn && node.has_offset && node.offset_val > 0LL) ? static_cast<uint64_t>(node.offset_val) : 0ULL;
    const uint64_t lim = (is_topn && node.has_limit && node.limit_val >= 0LL) ? static_cast<uint64_t>(node.limit_val) : nrows;
    if (nrows == 0ULL || (is_topn && (off >= nrows || lim == 0ULL))) {
        out_table = MakeHostBackedTable(state, make_shared_ptr<ColumnDataCollection>(state.exec_ctx.client, node.output_types), node.output_bindings);
        return true;
    }
    if (nrows > static_cast<uint64_t>(STANDARD_VECTOR_SIZE) || ic->ChunkCount() != 1u) return false;
    const vector<LogicalType> &in_t = ic->Types(); vector<LogicalType> pt;
    if (node.projection_map.empty()) pt = in_t;
    else for (size_t i = 0u; i < node.projection_map.size(); ++i) { if (node.projection_map[i] >= in_t.size()) return false; pt.push_back(in_t[node.projection_map[i]]); }
    if (pt != node.output_types) return false;
    ColumnDataScanState ss; ic->InitializeScan(ss); DataChunk flat_in; ic->InitializeScanChunk(flat_in);
    if (!ic->Scan(ss, flat_in) || static_cast<uint64_t>(flat_in.size()) != nrows) return false;
    flat_in.Flatten();

    std::vector<uint32_t> oidx(static_cast<size_t>(nrows));
    for (uint64_t i = 0ULL; i < nrows; ++i) oidx[static_cast<size_t>(i)] = static_cast<uint32_t>(i);
    if (!node.orders.empty()) {
        std::unordered_map<idx_t, idx_t> c2s; std::vector<idx_t> used;
        vector<unique_ptr<Expression>> rew; vector<LogicalType> kt;
        for (size_t i = 0u; i < node.orders.size(); ++i) {
            if (!node.orders[i].expression) return false;
            CheckNonBinaryCollationOrThrow(*node.orders[i].expression);
            const PhysicalType phy = node.orders[i].expression->return_type.InternalType();
            if (phy == PhysicalType::STRUCT || phy == PhysicalType::LIST || phy == PhysicalType::ARRAY ||
                phy == PhysicalType::INTERVAL || phy == PhysicalType::INVALID || phy == PhysicalType::BIT) return false;
            unique_ptr<Expression> cp = node.orders[i].expression->Copy();
            if (!RewriteExprForHostBatchSchema(cp, input.bindings, in_t, c2s, used)) return false;
            kt.push_back(node.orders[i].expression->return_type); rew.push_back(std::move(cp));
        }
        vector<LogicalType> ut; for (size_t i = 0u; i < used.size(); ++i) ut.push_back(in_t[used[i]]);
        DataChunk kin; if (!ut.empty()) { kin.InitializeEmpty(ut); for (size_t i = 0u; i < used.size(); ++i) kin.data[i].Reference(flat_in.data[used[i]]); }
        kin.SetCardinality(static_cast<idx_t>(nrows));
        ExpressionExecutor ex(state.exec_ctx.client); for (size_t i = 0u; i < rew.size(); ++i) ex.AddExpression(*rew[i]);
        DataChunk kc; kc.Initialize(Allocator::Get(state.exec_ctx.client), kt); ex.Execute(kin, kc); kc.Flatten();
        bool sup = true;
        std::stable_sort(oidx.begin(), oidx.end(), [&](uint32_t a, uint32_t b) -> bool {
            for (size_t k = 0u; k < node.orders.size(); ++k) {
                const Vector &kv = kc.data[k]; const ValidityMask &vm = FlatVector::Validity(kv);
                const bool an = !vm.RowIsValid(static_cast<idx_t>(a)), bn = !vm.RowIsValid(static_cast<idx_t>(b));
                if (an || bn) { if (an && bn) continue; return (node.orders[k].null_order == OrderByNullType::NULLS_FIRST) ? an : bn; }
                const int c = CompareHostFlatVectorElem(kv, static_cast<idx_t>(a), static_cast<idx_t>(b), sup);
                if (c != 0) return (node.orders[k].type == OrderType::DESCENDING) ? (c > 0) : (c < 0);
            }
            return false;
        });
        if (!sup) return false;
    }
    const uint64_t out_n = is_topn ? std::min<uint64_t>(lim, nrows - off) : nrows;
    SelectionVector sel(static_cast<idx_t>(out_n));
    for (uint64_t i = 0ULL; i < out_n; ++i) sel.set_index(static_cast<idx_t>(i), static_cast<sel_t>(oidx[static_cast<size_t>(off + i)]));
    DataChunk oc; oc.InitializeEmpty(pt);
    for (size_t i = 0u; i < pt.size(); ++i) oc.data[i].Reference(flat_in.data[node.projection_map.empty() ? i : node.projection_map[i]]);
    oc.SetCardinality(static_cast<idx_t>(nrows)); oc.Slice(sel, static_cast<idx_t>(out_n)); oc.Flatten();
    shared_ptr<ColumnDataCollection> coll = make_shared_ptr<ColumnDataCollection>(state.exec_ctx.client, pt);
    coll->Append(oc); state.stats.host_sort_rows += nrows;
    out_table = MakeHostBackedTable(state, coll, node.output_bindings);
    return true;
}

bool TryExecuteTinyAluTopNOnTable(ExecRuntimeState &state, const ExecNode &node, const DeviceTable &input, DeviceTable &out_table) {
    if (IsWssTier1Base(state, &node.phys_plan) || node.kind != ExecNodeKind::TOP_N || !node.has_limit ||
        node.limit_val <= 0LL || node.orders.empty() || node.orders.size() > TENZZA_SORT_MAX_KEYS || input.row_count == 0ULL) return false;
    if ((!state.forced_variant.empty() && state.forced_variant != "sort.tiny_alu_topn") || !GetNativeAnalyticalApi().HasSortTinyAluTopN()) return false;
    const uint64_t off = (node.has_offset && node.offset_val > 0LL) ? static_cast<uint64_t>(node.offset_val) : 0ULL;
    const uint64_t lim = static_cast<uint64_t>(node.limit_val);
    if (off >= input.row_count) {
        state.RecordVariant("sort.tiny_alu_topn", "sort_tiny_alu_topn");
        out_table = MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id); return true;
    }

    std::vector<idx_t> cslots; std::unordered_map<idx_t, uint32_t> s2c;
    auto add_col = [&](idx_t sc, uint32_t &oi) -> bool {
        if (sc >= input.columns.size()) return false;
        const DeviceColumn &col = input.columns[sc];
        if (col.IsNativeNested() || col.IsTransientDict() || col.IsIndexedStoreRef() || col.dtype > TENZZA_DTYPE_BOOL) return false;
        auto it = s2c.find(sc); if (it != s2c.end()) { oi = it->second; return true; }
        oi = static_cast<uint32_t>(cslots.size()); s2c[sc] = oi; cslots.push_back(sc); return true;
    };

    const size_t nkeys = node.orders.size();
    std::vector<TenzzaSortKeySpec> kspecs(nkeys); std::vector<LoweredExprProgram> progs(nkeys);
    std::vector<uint8_t> is_ek(nkeys, 0u); bool any_ek = false;
    for (size_t k = 0u; k < nkeys; ++k) {
        const ExecOrderSpec &ord = node.orders[k];
        if (!ord.expression || ExprContainsErrorFunction(*ord.expression)) return false;
        CheckNonBinaryCollationOrThrow(*ord.expression);
        std::memset(&kspecs[k], 0, sizeof(TenzzaSortKeySpec));
        kspecs[k].order_flags = EncodeSortOrderFlags(ord.type, ord.null_order);
        const Expression &oe = *ord.expression;
        if (oe.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF || oe.GetExpressionClass() == ExpressionClass::BOUND_REF) {
            idx_t fc = (oe.GetExpressionClass() == ExpressionClass::BOUND_REF) ? oe.Cast<BoundReferenceExpression>().index : 0;
            if (oe.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF && !input.FindColumnByBinding(oe.Cast<BoundColumnRefExpression>().binding, fc)) return false;
            if (!add_col(fc, kspecs[k].col_idx)) return false;
        } else {
            ExprLoweringOptions lopts; lopts.site = ExprLoweringSite::PROJECTION;
            LoweredExprProgram lp = ExprProgramLowerer::LowerExpression(oe, lopts);
            if (!lp.ok || lp.uses_int128 || lp.produces_varchar || !lp.string_ops.empty() || lp.program.collation_is_non_binary != 0u ||
                lp.program.num_instructions == 0u || lp.program.num_instructions > 48u || lp.program.max_live_regs > 8u ||
                lp.program.output_reg >= 8u || lp.program.output_dtype > TENZZA_DTYPE_BOOL || lp.inputs.size() > 8u) return false;
            std::vector<uint8_t> remap(lp.inputs.size(), 0u);
            for (size_t i = 0u; i < lp.inputs.size(); ++i) {
                idx_t sc = lp.inputs[i].is_bound_ref ? lp.inputs[i].ref_index : 0;
                if (!lp.inputs[i].is_bound_ref && !input.FindColumnByBinding(lp.inputs[i].binding, sc)) return false;
                uint32_t ci = 0u; if (!add_col(sc, ci)) return false;
                remap[i] = static_cast<uint8_t>(ci);
            }
            for (uint16_t pc = 0u; pc < lp.program.num_instructions; ++pc) {
                TenzzaExprInstr &ins = lp.program.instructions[pc];
                if (ins.opcode == TENZZA_EOP_STRING_PRED_REF) return false;
                if (ins.opcode == TENZZA_EOP_COLUMN) { if (ins.src0_reg >= remap.size()) return false; ins.src0_reg = remap[ins.src0_reg]; }
            }
            progs[k] = std::move(lp); is_ek[k] = 1u; any_ek = true;
        }
    }
    if (cslots.empty() || cslots.size() > 16u) return false;

    std::vector<TenzzaColumnView> cv; cv.reserve(cslots.size());
    for (size_t i = 0u; i < cslots.size(); ++i) cv.push_back(input.columns[cslots[i]].MakeView());
    std::vector<const TenzzaExprProgramDesc *> pptrs(nkeys, nullptr);
    for (size_t k = 0u; k < nkeys; ++k) if (is_ek[k]) { progs[k].program.num_inputs = static_cast<uint8_t>(cv.size()); pptrs[k] = &progs[k].program; }
    TenzzaTableDesc cdesc{}; cdesc.num_cols = static_cast<uint32_t>(cv.size()); cdesc.row_count = input.row_count; cdesc.cols = &cv[0];
    const uint64_t ocap = std::min<uint64_t>(lim, input.row_count - off);
    TenzzaSortPlanDesc plan{}; plan.num_keys = static_cast<uint32_t>(nkeys); plan.stable_tiebreak = 1u;
    plan.has_limit = 1u; plan.limit_k = ocap; plan.offset_m = off; plan.keys = &kspecs[0];
    DeviceBuffer d_ids(std::max<uint64_t>(1ULL, ocap) * sizeof(uint32_t), state.device_id); uint64_t ocnt = 0ULL;
    const int32_t rc = TryDispatchSortTinyAluTopN(cdesc, plan, any_ek ? &pptrs[0] : nullptr,
                                                  input.has_filter_bitmask ? input.filter_bitmask.As<uint64_t>() : nullptr,
                                                  d_ids.As<uint32_t>(), &ocnt, state.device_id);
    if (rc == TENZZA_SORT_ERR_UNSUPPORTED) return false;
    ThrowOnSortStatus(rc);
    state.RecordVariant("sort.tiny_alu_topn", "sort_tiny_alu_topn"); state.RecordKernelLaunch(1ULL);
    out_table = (ocnt == 0ULL) ? MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id)
                               : GatherProjectedTable(input, d_ids.As<int32_t>(), ocnt, node.projection_map, node.output_bindings, state.device_id);
    return true;
}

bool EvalSortKeysIntoTable(ExecRuntimeState &state, const ExecNode &node, const DeviceTable &input,
                           DeviceTable &ktbl, std::vector<TenzzaSortKeySpec> &kspecs) {
    ScopedWssActivePlanGuard kp_guard(state, nullptr);
    ktbl = DeviceTable(); ktbl.row_count = input.row_count; ktbl.device_id = state.device_id; kspecs.clear();
    for (size_t i = 0u; i < node.orders.size(); ++i) {
        CheckNonBinaryCollationOrThrow(*node.orders[i].expression);
        TenzzaSortKeySpec ks{}; ks.col_idx = static_cast<uint32_t>(ktbl.columns.size());
        ks.order_flags = EncodeSortOrderFlags(node.orders[i].type, node.orders[i].null_order);
        ktbl.columns.push_back(EvaluateExprOnGpu(state, input, *node.orders[i].expression, ExprLoweringSite::PROJECTION));
        kspecs.push_back(ks);
    }
    return true;
}

DeviceTable FinishSortGatherOutput(ExecRuntimeState &state, const ExecNode &node, const DeviceTable &input,
                                   const DeviceBuffer &d_ids, uint64_t ocnt, bool is_topn, bool use_topn,
                                   uint64_t off, uint64_t lim) {
    state.RecordVariant(use_topn ? "sort.v2_topn_gpu" : "sort.v2_multi_key_gpu", use_topn ? "sort_v2_topn" : "sort_multi_key");
    state.RecordKernelLaunch(1ULL);
    const uint64_t goff = (is_topn && !use_topn) ? off : 0ULL;
    if (ocnt == 0ULL || goff >= ocnt) return MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id);
    const uint64_t gcnt = (is_topn && !use_topn) ? std::min<uint64_t>(lim, ocnt - goff) : ocnt;
    return (gcnt == 0ULL) ? MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id)
                          : GatherProjectedTable(input, d_ids.As<int32_t>() + goff, gcnt, node.projection_map, node.output_bindings, state.device_id);
}

bool TryExecuteLimitOverAggregate(ExecRuntimeState &state, const ExecNode &limit_node, DeviceTable &out_table) {
    if (IsWssTier1Base(state, &limit_node.phys_plan) || limit_node.kind != ExecNodeKind::LIMIT ||
        !limit_node.has_limit || limit_node.limit_val < 0LL || limit_node.children.size() != 1u || !limit_node.children[0]) return false;
    if (!state.forced_variant.empty() && state.forced_variant != "agg.a8_unordered_limit") return false;
    std::vector<const ExecNode *> pchain; const ExecNode *agg = limit_node.children[0].get();
    while (agg != nullptr && agg->kind == ExecNodeKind::PROJECTION) {
        if (agg->children.size() != 1u || !agg->children[0]) return false;
        pchain.push_back(agg); agg = agg->children[0].get();
    }
    if (!agg || agg->kind != ExecNodeKind::AGGREGATE || agg->groups.empty() || agg->has_extended_aggs ||
        agg->has_grouping_sets || agg->expressions.empty() || agg->expressions.size() > TENZZA_AGG_MAX_AGGS) return false;
    GroupedAggExecOptions a8{};
    a8.has_limit = true; a8.limit_k = static_cast<uint64_t>(limit_node.limit_val);
    a8.offset_m = (limit_node.has_offset && limit_node.offset_val > 0LL) ? static_cast<uint64_t>(limit_node.offset_val) : 0ULL;
    a8.order_by_agg_idx = std::numeric_limits<uint32_t>::max();
    if (a8.limit_k == 0ULL) {
        RecordEmptyGroupedAggVariant(state, &a8);
        out_table = MakeEmptyTableFromSchema(limit_node.output_types, limit_node.output_bindings, state.device_id); return true;
    }
    DeviceTable stage; { ScopedWssActivePlanGuard rp(state, nullptr); stage = ExecuteAggregateNodeImpl(state, *agg, &a8); }
    for (size_t p = pchain.size(); p > 0u; --p) {
        ScopedWssActivePlanGuard pg(state, pchain[p - 1u]->phys_plan.cost_selected ? &pchain[p - 1u]->phys_plan : nullptr);
        stage = ApplyProjectionOnTable(state, *pchain[p - 1u], stage);
    }
    out_table = std::move(stage); out_table.bindings = limit_node.output_bindings; return true;
}

bool TryExecuteLimitOverOrderBy(ExecRuntimeState &state, const ExecNode &limit_node,
                                const PipelineNodeExecCallback *child_cb_opt, DeviceTable &out_table) {
    if (limit_node.kind != ExecNodeKind::LIMIT || !limit_node.has_limit || limit_node.limit_val < 0LL ||
        (limit_node.has_offset && limit_node.offset_val < 0LL) || limit_node.children.size() != 1u || !limit_node.children[0]) return false;
    if (!state.forced_variant.empty() && state.forced_variant != "sort.v2_topn_gpu" && state.forced_variant != "sort.tiny_alu_topn") return false;
    std::vector<const ExecNode *> pchain; const ExecNode *cur = limit_node.children[0].get();
    while (cur != nullptr && cur->kind == ExecNodeKind::PROJECTION && pchain.size() < 4u) {
        if (cur->children.size() != 1u || !cur->children[0] || cur->expressions.size() != cur->output_bindings.size()) return false;
        for (size_t i = 0u; i < cur->expressions.size(); ++i) {
            if (!cur->expressions[i]) return false;
            CheckNonBinaryCollationOrThrow(*cur->expressions[i]);
            if (!pruner_helpers::IsNonThrowingPayloadExpr(*cur->expressions[i])) return false;
        }
        pchain.push_back(cur); cur = cur->children[0].get();
    }
    if (!cur || cur->kind != ExecNodeKind::ORDER_BY || cur->orders.empty() || cur->children.size() != 1u || !cur->children[0]) return false;
    ExecNode synth; synth.kind = ExecNodeKind::TOP_N; synth.original_type = LogicalOperatorType::LOGICAL_TOP_N;
    synth.output_bindings = cur->output_bindings; synth.output_types = cur->output_types; synth.projection_map = cur->projection_map;
    synth.children = cur->children; synth.has_limit = true; synth.limit_val = limit_node.limit_val;
    synth.has_offset = limit_node.has_offset; synth.offset_val = limit_node.has_offset ? limit_node.offset_val : 0LL;
    synth.phys_plan.execution_tier = EffectiveWssTier(state, &limit_node.phys_plan);
    for (size_t i = 0u; i < cur->orders.size(); ++i) {
        if (!cur->orders[i].expression) return false;
        ExecOrderSpec os; os.type = cur->orders[i].type; os.null_order = cur->orders[i].null_order;
        os.expression = cur->orders[i].expression->Copy(); synth.orders.push_back(std::move(os));
    }
    DeviceTable stage = GpuSortTopNSink::ExecuteSortOrTopN(state, synth, child_cb_opt);
    for (size_t p = pchain.size(); p > 0u; --p) {
        if (stage.row_count == 0ULL) stage = MakeEmptyTableFromSchema(pchain[p - 1u]->output_types, pchain[p - 1u]->output_bindings, state.device_id);
        else { EnsureHostTableUploadedToGpu(state, stage); stage = ExecuteWssProjWithInput(state, *pchain[p - 1u], std::move(stage)); }
    }
    stage.bindings = limit_node.output_bindings; out_table = std::move(stage); return true;
}

inline bool IsDistinctAggEligibleType(const LogicalType &t) {
    const LogicalTypeId id = t.id();
    return id != LogicalTypeId::INTERVAL && id != LogicalTypeId::LIST && id != LogicalTypeId::STRUCT &&
           id != LogicalTypeId::MAP && id != LogicalTypeId::ARRAY;
}

bool TryExecutePlainDistinctAsFusedAgg(ExecRuntimeState &state, const ExecNode &node, DeviceTable &out_table) {
    if (IsWssTier1Base(state, &node.phys_plan) || node.children.size() != 1u || !node.children[0]) return false;
    int32_t fa = TENZZA_AGG_VARIANT_AUTO;
    if (!state.forced_variant.empty() && !TryParseForcedAggVariant(state.forced_variant, fa)) return false;
    const ExecNode &child = *node.children[0]; const size_t nout = node.output_bindings.size();
    if (!nout || nout > TENZZA_AGG_MAX_KEYS || node.output_types.size() != nout ||
        child.output_bindings.size() != nout || child.output_types.size() != nout) return false;
    for (size_t c = 0u; c < nout; ++c) {
        if (!IsDistinctAggEligibleType(node.output_types[c]) || node.output_types[c] != child.output_types[c]) return false;
        CheckNonBinaryCollationInTypeOrThrow(node.output_types[c]);
    }
    if (!node.expressions.empty()) {
        if (node.expressions.size() != nout) return false;
        std::vector<uint8_t> cov(nout, 0u); size_t cc = 0u;
        for (size_t i = 0u; i < node.expressions.size(); ++i) {
            if (!node.expressions[i]) return false;
            const Expression &e = *node.expressions[i]; CheckNonBinaryCollationOrThrow(e);
            size_t slot = nout;
            if (e.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
                const auto &cr = e.Cast<BoundColumnRefExpression>(); if (cr.depth != 0) return false;
                for (size_t c = 0u; c < nout; ++c) if (child.output_bindings[c] == cr.binding) { slot = c; break; }
            } else if (e.GetExpressionClass() == ExpressionClass::BOUND_REF) {
                if (e.Cast<BoundReferenceExpression>().index < nout) slot = static_cast<size_t>(e.Cast<BoundReferenceExpression>().index);
            } else return false;
            if (slot >= nout || cov[slot] || e.return_type != child.output_types[slot]) return false;
            cov[slot] = 1u; ++cc;
        }
        if (cc != nout) return false;
    }
    ExecNode agg; agg.kind = ExecNodeKind::AGGREGATE; agg.original_type = LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY;
    agg.children.push_back(node.children[0]); agg.output_bindings = node.output_bindings; agg.output_types = node.output_types;
    agg.has_estimated_cardinality = node.has_estimated_cardinality; agg.estimated_cardinality = node.estimated_cardinality;
    agg.opt_fusion_boundary = node.opt_fusion_boundary; agg.opt_dict_output_mask = node.opt_dict_output_mask;
    for (size_t c = 0u; c < nout; ++c) agg.groups.push_back(make_uniq<BoundColumnRefExpression>(child.output_types[c], child.output_bindings[c]));
    ScopedWssActivePlanGuard rp(state, nullptr);
    DeviceTable out;
    if (!TryExecuteFusedExprAggregate(state, agg, nullptr, nullptr, out)) out = ExecuteAggregateNodeImpl(state, agg, nullptr);
    out.bindings = node.output_bindings; out_table = std::move(out); return true;
}

#ifdef TENZZA_PACKED_VARCHAR_130
bool TryExecuteDistinctOnOverStoreScan(ExecRuntimeState &state, const ExecNode &node, DeviceTable &out_table) {
    if (IsWssTier1Base(state, &node.phys_plan) || node.expressions.empty() ||
        node.expressions.size() > TENZZA_AGG_MAX_KEYS || node.children.size() != 1u || !node.children[0]) return false;
    int32_t fa = TENZZA_AGG_VARIANT_AUTO;
    if (!state.forced_variant.empty() && !TryParseForcedAggVariant(state.forced_variant, fa)) return false;

    StoreScanProjFilterStack stack;
    if (!PeelStoreScanProjFilterStack(state, node.children[0].get(), true, stack)) return false;
    std::vector<const Expression *> top_e;
    for (size_t k = 0u; k < node.expressions.size(); ++k) top_e.push_back(node.expressions[k].get());
    if (!ValidateMidProjsStrict(stack, top_e)) return false;

    vector<unique_ptr<Expression>> ikeys; std::unordered_set<uint64_t> kbinds; std::unordered_set<idx_t> krefs;
    bool bad_ref = false, any_ek = false;
    for (size_t k = 0u; k < node.expressions.size(); ++k) {
        unique_ptr<Expression> cp;
        if (!InlineNormalizeStoreExpr(stack, *node.expressions[k], 256u, cp) || ExprContainsErrorFunction(*cp) ||
            !IsDistinctAggEligibleType(cp->return_type) || !CollectExprRefsRecursive(*cp, kbinds, krefs, bad_ref) ||
            bad_ref || !krefs.empty()) return false;
        if (cp->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) any_ek = true;
        else {
            auto bit = stack.base_bind_to_slot.find(PackBindingKey(cp->Cast<BoundColumnRefExpression>().binding));
            if (bit == stack.base_bind_to_slot.end() || stack.base_specs[bit->second].logical_type != cp->return_type) any_ek = true;
        }
        ikeys.push_back(std::move(cp));
    }
    std::vector<StoreColSpec> kspecs; vector<ColumnBinding> kbinds_v;
    for (auto it = kbinds.begin(); it != kbinds.end(); ++it) {
        auto bit = stack.base_bind_to_slot.find(*it); if (bit == stack.base_bind_to_slot.end()) return false;
        kspecs.push_back(stack.base_specs[bit->second]); kbinds_v.push_back(stack.base_bindings[bit->second]);
    }
    if (kspecs.size() >= stack.base_specs.size() && stack.mid_projs.empty()) return false;

    StoreScanFilterState fs;
    if (!EvalStoreScanFilterToLazyMaskOrIds(state, stack, fs)) return false;
    if (fs.empty_result) { out_table = MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id); return true; }
    DeviceTable key_base;
    if (!MaterializeStoreWorkBase(state, stack, fs, kspecs, kbinds_v, false, "TryExecuteDistinctOnOverStoreScan:compact_mask", key_base)) return false;

    std::vector<TenzzaAggSpec> as(1u); std::memset(&as[0], 0, sizeof(TenzzaAggSpec)); as[0].agg_op = TENZZA_AGG_OP_COUNT_STAR;
    std::vector<LogicalType> at(1u, LogicalType::BIGINT); std::vector<TenzzaDType> ad(1u, TENZZA_DTYPE_I64); std::vector<uint64_t> av(1u, 0ULL);
    DeviceBuffer d_rep; std::vector<DeviceColumn> ok, oa; TenzzaAggResultDesc rdesc{}; bool ran_fused = false;

    if (any_ek && GetNativeAnalyticalApi().HasGroupedAggFused() && key_base.columns.size() <= 255u) {
        const size_t nk = ikeys.size();
        std::vector<TenzzaAggKeySpec> fks(nk); std::vector<LoweredExprProgram> kprogs(nk); std::vector<uint8_t> is_ek(nk, 0u);
        std::vector<LogicalType> fkt; std::vector<TenzzaDType> fkd; std::vector<std::vector<TenzzaColumnView>> pkv(nk); bool lok = true;
        for (size_t k = 0u; k < nk && lok; ++k) {
            std::memset(&fks[k], 0, sizeof(TenzzaAggKeySpec)); fkt.push_back(ikeys[k]->return_type);
            TenzzaDType kdt = TENZZA_DTYPE_I64; if (!TryMapLogicalTypeToBridgeDType(ikeys[k]->return_type, kdt)) { lok = false; break; }
            fkd.push_back(kdt); idx_t dslot = 0;
            if (ikeys[k]->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF &&
                key_base.FindColumnByBinding(ikeys[k]->Cast<BoundColumnRefExpression>().binding, dslot) &&
                dslot < key_base.columns.size() && key_base.columns[dslot].logical_type == ikeys[k]->return_type) {
                fks[k].col_idx = static_cast<uint32_t>(dslot); continue;
            }
            ExprLoweringOptions lopts; lopts.site = ExprLoweringSite::GROUP_BY_KEY;
            LoweredExprProgram lp = ExprProgramLowerer::LowerExpression(*ikeys[k], lopts);
            if (!lp.ok || lp.uses_int128 || lp.produces_varchar || !lp.string_ops.empty() || lp.program.collation_is_non_binary != 0u ||
                lp.program.output_dtype == TENZZA_DTYPE_I128 || lp.program.output_dtype == TENZZA_DTYPE_VARCHAR ||
                lp.program.num_instructions == 0u || lp.program.num_instructions > TENZZA_EXPR_MAX_INSTRUCTIONS) { lok = false; break; }
            for (size_t i = 0u; i < lp.inputs.size(); ++i) {
                idx_t cs = lp.inputs[i].is_bound_ref ? lp.inputs[i].ref_index : 0;
                if ((lp.inputs[i].is_bound_ref && cs >= key_base.columns.size()) ||
                    (!lp.inputs[i].is_bound_ref && !key_base.FindColumnByBinding(lp.inputs[i].binding, cs))) { lok = false; break; }
                DeviceColumn &ic = key_base.columns[cs];
                if (ic.dtype == TENZZA_DTYPE_I128 || ic.dtype == TENZZA_DTYPE_VARCHAR || ic.IsNativeNested()) { lok = false; break; }
                if (ic.IsTransientDict() || ic.IsIndexedStoreRef()) EnsureFlatOnGpu(ic, state.device_id);
                pkv[k].push_back(ic.MakeView());
            }
            if (lok) { lp.program.num_inputs = static_cast<uint8_t>(pkv[k].size()); kprogs[k] = std::move(lp); is_ek[k] = 1u; fks[k].is_expr = 1u; }
        }
        if (lok) {
            std::vector<const TenzzaExprProgramDesc *> kp(nk, nullptr); std::vector<const TenzzaColumnView *> kv(nk, nullptr); std::vector<uint32_t> kc(nk, 0u);
            for (size_t k = 0u; k < nk; ++k) if (is_ek[k]) { kp[k] = &kprogs[k].program; kv[k] = pkv[k].empty() ? nullptr : &pkv[k][0]; kc[k] = static_cast<uint32_t>(pkv[k].size()); }
            TenzzaAggFusedExprInput fin{}; fin.key_progs_or_null = &kp[0]; fin.key_prog_cols_or_null = &kv[0]; fin.key_prog_num_cols_or_null = &kc[0];
            bool unsup = false;
            try {
                RunGroupedAggWithRetry(state, key_base, fks, as, at, ad, av, SelectDistinctVariantAqe(state, node, key_base, fs.eff_rows),
                                       false, nullptr, d_rep, ok, oa, rdesc, &fin, &fkt, &fkd, &unsup);
                if (!unsup) ran_fused = true;
            } catch (const OutOfRangeException &) { if (!fs.use_lazy_filter_mask) throw; }
        }
    }
    if (!ran_fused) {
        DeviceTable ktbl; std::vector<TenzzaAggKeySpec> ks_v;
        auto retry_compact = [&](int pass) -> bool {
            if (pass != 0 || !fs.use_lazy_filter_mask) return false;
            return MaterializeStoreWorkBase(state, stack, fs, kspecs, kbinds_v, true, "TryExecuteDistinctOnOverStoreScan:compact_mask", key_base);
        };
        for (int pass = 0; pass < 2; ++pass) {
            try {
                ktbl = DeviceTable(); ktbl.row_count = key_base.row_count; ktbl.device_id = state.device_id;
                ShareFilterBitmaskMeta(key_base, ktbl); ks_v.clear();
                for (size_t k = 0u; k < ikeys.size(); ++k) {
                    TenzzaAggKeySpec ks{}; ks.col_idx = static_cast<uint32_t>(ktbl.columns.size());
                    ktbl.columns.push_back(EvaluateExprOnGpu(state, key_base, *ikeys[k], ExprLoweringSite::GROUP_BY_KEY)); ks_v.push_back(ks);
                }
                break;
            } catch (const OutOfRangeException &) {
                if (!retry_compact(pass)) throw;
                if (fs.empty_result) { out_table = MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id); return true; }
            } catch (const ConversionException &) {
                if (!retry_compact(pass)) throw;
                if (fs.empty_result) { out_table = MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id); return true; }
            }
        }
        RunDistinctAggWithAqeFallback(state, node, ktbl, ks_v, as, at, ad, av, fs.eff_rows, d_rep, ok, oa, rdesc);
    }
    const uint64_t og = rdesc.out_num_groups;
    if (og == 0ULL) { out_table = MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id); return true; }
    DeviceBuffer d_base_rids; const int32_t *rptr = d_rep.As<int32_t>(); const DeviceBuffer *rbuf = &d_rep;
    if (fs.has_sel && !fs.use_lazy_filter_mask) {
        MapLocalRowIdsThroughSelection(state, fs.d_surv_ids, fs.surviving, d_rep, og, d_base_rids, "TryExecuteDistinctOnOverStoreScan:map_rep_rids");
        rptr = d_base_rids.As<int32_t>(); rbuf = &d_base_rids;
    }
    return LateMaterializeStoreRowsAndReplayProjs(state, stack, fs, rptr, rbuf, og, node.output_types, node.output_bindings,
                                                  "TryExecuteDistinctOnOverStoreScan:host_direct_d2h", out_table);
}
#endif

} // namespace

// ============================================================================
// GpuSortTopNSink / GpuLimitOp / GpuDistinctSink / GpuWindowSink / GpuSetOpSink
// ============================================================================

DeviceTable GpuSortTopNSink::FinalizeToTable() { return ExecuteSortOrTopNOnTable(state_, node_, DrainMorselsToTable()); }
void GpuSortTopNSink::Finalize(DeviceId dev, TenzzaStream, PipelineBufferRegistry &reg) { PublishIfNeeded(dev, FinalizeToTable(), reg); }

DeviceTable GpuSortTopNSink::ExecuteSortOrTopNOnTable(ExecRuntimeState &state, const ExecNode &node, DeviceTable input) {
    const bool is_tier1 = IsWssTier1Base(state, &node.phys_plan);
    if (IsHostBackedTable(input)) {
        DeviceTable hs; if (TryExecuteTinyHostSortOrTopN(state, node, input, hs)) return hs;
        EnsureHostTableUploadedToGpu(state, input);
    }
    const bool is_topn = (node.kind == ExecNodeKind::TOP_N);
    const uint64_t eff = ObserveEffectiveRows(state, input);
    const uint64_t aqe_off = (is_topn && node.has_offset && node.offset_val > 0LL) ? static_cast<uint64_t>(node.offset_val) : 0ULL;
    const uint64_t aqe_lim = (is_topn && node.has_limit && node.limit_val >= 0LL) ? static_cast<uint64_t>(node.limit_val) : eff;
    const bool use_topn = ShouldUseTopKModeAqe(state, node, eff, aqe_lim, aqe_off);
    const bool planner_tiny = !is_tier1 && (node.phys_plan.sort_strategy == SortStrategy::TinyAluFusedTopN || node.phys_plan.aot_template == AotTemplateId::SortTinyAluTopN);
    if (!is_tier1 && (planner_tiny || use_topn || state.forced_variant == "sort.tiny_alu_topn")) {
        DeviceTable ts; if (TryExecuteTinyAluTopNOnTable(state, node, input, ts)) return ts;
    }
    if (!is_tier1) { DeviceTable es; if (TryExecuteFusedExprSortOnTable(state, node, input, es)) return es; }
    auto rec_empty = [&]() {
        if (!state.forced_variant.empty()) {
            if (state.forced_variant == "sort.v2_topn_gpu" && is_topn) state.RecordVariant("sort.v2_topn_gpu", "sort_v2_topn");
            else if (state.forced_variant == "sort.v2_multi_key_gpu") state.RecordVariant("sort.v2_multi_key_gpu", "sort_multi_key");
            return;
        }
        state.RecordVariant(use_topn ? "sort.v2_topn_gpu" : "sort.v2_multi_key_gpu", use_topn ? "sort_v2_topn" : "sort_multi_key");
    };

    if (input.has_filter_bitmask && input.row_count > 0ULL && !node.orders.empty() && node.orders.size() <= TENZZA_SORT_MAX_KEYS) {
        const SortV2FilteredApi &fapi = GetSortV2FilteredApi();
        bool any_err = false;
        for (size_t i = 0u; i < node.orders.size(); ++i) if (node.orders[i].expression && ExprContainsErrorFunction(*node.orders[i].expression)) { any_err = true; break; }
        if (fapi.Available() && !any_err) {
            const uint64_t off = (is_topn && node.has_offset && node.offset_val > 0LL) ? static_cast<uint64_t>(node.offset_val) : 0ULL;
            const uint64_t lim = (is_topn && node.has_limit && node.limit_val >= 0LL) ? static_cast<uint64_t>(node.limit_val) : input.row_count;
            if (is_topn && (off >= input.row_count || lim == 0ULL)) { rec_empty(); return MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id); }
            DeviceTable ktbl; std::vector<TenzzaSortKeySpec> kspecs; bool kok = true;
            try { EvalSortKeysIntoTable(state, node, input, ktbl, kspecs); }
            catch (const OutOfRangeException &) { kok = false; } catch (const ConversionException &) { kok = false; }
            if (kok) {
                for (size_t c = 0u; c < ktbl.columns.size(); ++c)
                    if (ktbl.columns[c].IsTransientDict() && !(ktbl.columns[c].dict_is_canonical && ktbl.columns[c].dict_is_sorted_lex))
                        EnsureLexSortedTransientDictOnGpu(ktbl.columns[c], state.device_id);
                std::vector<TenzzaColumnView> kv; const TenzzaTableDesc kd = BuildSortOrKeyTableDescFlexSafe(ktbl, state.device_id, kv);
                const uint64_t ocap = use_topn ? std::min<uint64_t>(lim, input.row_count - off) : input.row_count;
                TenzzaSortPlanDesc plan{}; plan.num_keys = static_cast<uint32_t>(kspecs.size()); plan.stable_tiebreak = 1u;
                plan.has_limit = use_topn ? 1u : 0u; plan.limit_k = use_topn ? ocap : 0ULL; plan.offset_m = use_topn ? off : 0ULL; plan.keys = &kspecs[0];
                DeviceBuffer d_ids(ocap * sizeof(uint32_t), state.device_id); uint64_t ocnt = 0ULL;
                int32_t rc = fapi.multi_key_filtered(&kd, &plan, input.filter_bitmask.As<uint64_t>(), d_ids.As<uint32_t>(), &ocnt, state.device_id);
                if (rc == TENZZA_SORT_ERR_UNSUPPORTED) {
                    bool had_td = false;
                    for (size_t c = 0u; c < ktbl.columns.size(); ++c) if (ktbl.columns[c].IsTransientDict()) { EnsureFlatOnGpu(ktbl.columns[c], state.device_id); had_td = true; }
                    if (had_td) { const TenzzaTableDesc fd = BuildSortOrKeyTableDescFlexSafe(ktbl, state.device_id, kv); rc = fapi.multi_key_filtered(&fd, &plan, input.filter_bitmask.As<uint64_t>(), d_ids.As<uint32_t>(), &ocnt, state.device_id); }
                }
                if (rc == TENZZA_ERR_CANCELLED) throw InterruptException();
                if (rc == TENZZA_SORT_OK) return FinishSortGatherOutput(state, node, input, d_ids, ocnt, is_topn, use_topn, off, lim);
            }
        }
    }

    EnsureCompactedOnGpu(input, state.device_id);
    if (input.row_count == 0ULL) { rec_empty(); return MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id); }
    const uint64_t off = (is_topn && node.has_offset && node.offset_val > 0LL) ? static_cast<uint64_t>(node.offset_val) : 0ULL;
    const uint64_t lim = (is_topn && node.has_limit && node.limit_val >= 0LL) ? static_cast<uint64_t>(node.limit_val) : input.row_count;
    if (is_topn && (off >= input.row_count || lim == 0ULL)) { rec_empty(); return MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id); }
    if (node.orders.empty()) { if (is_topn) return SliceTable(input, off, lim, state.device_id); return input; }

    DeviceTable ktbl; std::vector<TenzzaSortKeySpec> kspecs;
    EvalSortKeysIntoTable(state, node, input, ktbl, kspecs);
    CompactWideSortKeys(state, ktbl, kspecs);

    const bool fshort = (state.forced_variant == "str.short_key128");
    if (!is_tier1 && (state.forced_variant.empty() || fshort) && kspecs.size() == 1u && ktbl.columns.size() == 1u &&
        ktbl.columns[0].dtype == TENZZA_DTYPE_VARCHAR && (ktbl.row_count >= 1024ULL || fshort)) {
        const uint32_t fl = kspecs[0].order_flags;
        const bool desc = (fl & TENZZA_ORDER_DESC) != 0u, nl = (fl & TENZZA_ORDER_NULLS_LAST) != 0u;
        if (!ktbl.columns[0].has_nulls || (!desc && nl) || (desc && !nl)) {
            DeviceColumn hi, lo;
            if (TryPackShortStringKey128OnGpu(state, ktbl.columns[0], nullptr, hi, lo)) {
                ktbl.columns.clear(); ktbl.columns.push_back(std::move(hi)); ktbl.columns.push_back(std::move(lo));
                kspecs.assign(2u, TenzzaSortKeySpec{}); kspecs[0].col_idx = 0u; kspecs[0].order_flags = fl; kspecs[1].col_idx = 1u; kspecs[1].order_flags = fl;
            }
        }
    }
    bool any_td = false;
    for (size_t c = 0u; c < ktbl.columns.size(); ++c)
        if (ktbl.columns[c].IsTransientDict()) {
            if (!(ktbl.columns[c].dict_is_canonical && ktbl.columns[c].dict_is_sorted_lex)) EnsureLexSortedTransientDictOnGpu(ktbl.columns[c], state.device_id);
            any_td = true;
        }
    std::vector<TenzzaColumnView> kv; const TenzzaTableDesc kd = BuildSortOrKeyTableDescFlexSafe(ktbl, state.device_id, kv);
    TenzzaSortPlanDesc plan{}; plan.num_keys = static_cast<uint32_t>(kspecs.size()); plan.stable_tiebreak = 1u;
    plan.has_limit = use_topn ? 1u : 0u; plan.limit_k = use_topn ? lim : 0ULL; plan.offset_m = use_topn ? off : 0ULL; plan.keys = &kspecs[0];
    const uint64_t ocap = use_topn ? std::min<uint64_t>(lim, input.row_count - off) : input.row_count;
    DeviceBuffer d_ids(ocap * sizeof(uint32_t), state.device_id); uint64_t ocnt = 0ULL;
    if (any_td) {
        const NativeAnalyticalApiTable &sapi = GetNativeAnalyticalApi();
        if (!sapi.HasSort()) throw NotImplementedException("Native GPU sort symbol is unavailable in libtenzza_engine");
        int32_t rc = sapi.sort_multi_key(&kd, &plan, d_ids.As<uint32_t>(), &ocnt, state.device_id);
        if (rc == TENZZA_SORT_ERR_UNSUPPORTED) {
            for (size_t c = 0u; c < ktbl.columns.size(); ++c) if (ktbl.columns[c].IsTransientDict()) EnsureFlatOnGpu(ktbl.columns[c], state.device_id);
            const TenzzaTableDesc fd = BuildSortOrKeyTableDescFlexSafe(ktbl, state.device_id, kv);
            DispatchSortMultiKey(fd, plan, d_ids.As<uint32_t>(), &ocnt, state.device_id);
        } else ThrowOnSortStatus(rc);
    } else DispatchSortMultiKey(kd, plan, d_ids.As<uint32_t>(), &ocnt, state.device_id);
    return FinishSortGatherOutput(state, node, input, d_ids, ocnt, is_topn, use_topn, off, lim);
}

DeviceTable GpuSortTopNSink::ExecuteSortOrTopN(ExecRuntimeState &state, const ExecNode &node, const PipelineNodeExecCallback *child_cb_opt) {
    const bool is_tier1 = IsWssTier1Base(state, &node.phys_plan);
    if (is_tier1 && IsTier2OnlySortForcedVariant(state.forced_variant))
        throw NotImplementedException("INELIGIBLE_FORCED_VARIANT: " + state.forced_variant + " (disabled by Tier1Base)");
    if (!is_tier1 && node.kind == ExecNodeKind::TOP_N && state.forced_variant != "sort.tiny_alu_topn" && state.forced_variant != "str.short_key128") {
        DeviceTable fo; ScopedWssActivePlanGuard rp(state, nullptr);
        try { if (TryExecuteTopNOverAggregate(state, node, fo)) return fo; } catch (const FlatVarcharOverflowException &) {}
#ifdef TENZZA_PACKED_VARCHAR_130
        try { if (TryExecuteTopNOverStoreScan(state, node, fo)) return fo; } catch (const FlatVarcharOverflowException &) {}
#endif
        try { if (TryExecuteTopNOverJoin(state, node, fo)) return fo; } catch (const FlatVarcharOverflowException &) {}
    }
    DeviceTable fb_child; bool has_fb = false;
    if (!is_tier1 && state.forced_variant != "sort.tiny_alu_topn") {
        DeviceTable fe; ScopedWssActivePlanGuard rp(state, nullptr);
        try { if (TryExecuteFusedExprSortTopN(state, node, fe, &fb_child, &has_fb)) return fe; } catch (const FlatVarcharOverflowException &) { has_fb = false; }
    }
    if (node.kind == ExecNodeKind::TOP_N && !has_fb && node.has_limit && node.limit_val >= 0LL && node.children.size() == 1u && node.children[0]) {
        DeviceTable po; ScopedWssActivePlanGuard rp(state, nullptr);
        if (TryExecutePartitionedChunkedTopNOverAgg(state, node, po) || TryExecutePartitionedTopNOverDistinctAgg(state, node, po)) return po;
    }
    if (node.kind == ExecNodeKind::TOP_N && !has_fb && !node.children.empty() && node.children[0]) {
        std::vector<const ExecNode *> peeled; const ExecNode *bc = node.children[0].get();
        while (bc != nullptr && bc->kind == ExecNodeKind::PROJECTION && peeled.size() < 4u && bc->children.size() == 1u && bc->children[0]) {
            peeled.push_back(bc); bc = bc->children[0].get();
        }
        bool has_vx = false;
        for (size_t p = 0u; !has_vx && p < peeled.size(); ++p)
            for (size_t i = 0u; i < peeled[p]->expressions.size(); ++i)
                if (peeled[p]->expressions[i] && ExprHasComputedVarcharTransform(*peeled[p]->expressions[i], false)) { has_vx = true; break; }
        for (size_t i = 0u; !has_vx && i < node.orders.size(); ++i)
            if (node.orders[i].expression && ExprHasComputedVarcharTransform(*node.orders[i].expression, false)) has_vx = true;
        if (has_vx && bc != nullptr) {
            DeviceTable btbl = ExecuteWssChildNode(state, *bc, child_cb_opt); EnsureHostTableUploadedToGpu(state, btbl);
            try {
                DeviceTable st = ShareTable(btbl);
                for (size_t p = peeled.size(); p > 0u; --p) st = ExecuteWssProjWithInput(state, *peeled[p - 1u], std::move(st));
                return ExecuteSortOrTopNOnTable(state, node, std::move(st));
            } catch (const FlatVarcharOverflowException &) {
                DeviceTable co; ScopedWssActivePlanGuard rp(state, nullptr);
                if (TryExecuteChunkedVarcharTopNOnBase(state, node, peeled, btbl, co)) return co; throw;
            }
        }
    }
    return ExecuteSortOrTopNOnTable(state, node, has_fb ? std::move(fb_child) : ExecuteWssChildNode(state, *node.children[0], child_cb_opt));
}

DeviceTable GpuLimitOp::ExecuteLimit(ExecRuntimeState &state, const ExecNode &node, const PipelineNodeExecCallback *child_cb_opt) {
    if (!node.expressions.empty()) { ScopedWssActivePlanGuard rp(state, nullptr); return ExecuteLimitPercentNode(state, node); }
    const bool is_tier1 = IsWssTier1Base(state, &node.phys_plan);
    if (is_tier1 && IsTier2OnlyLimitForcedVariant(state.forced_variant))
        throw NotImplementedException("INELIGIBLE_FORCED_VARIANT: " + state.forced_variant + " (disabled by Tier1Base)");
    {
        DeviceTable fo;
        { ScopedWssActivePlanGuard rp(state, nullptr); if (TryExecuteLimitOverOrderBy(state, node, child_cb_opt, fo)) return fo; }
        try { if (TryExecuteLimitOverAggregate(state, node, fo)) return fo; } catch (const FlatVarcharOverflowException &) {}
        { ScopedWssActivePlanGuard rp(state, nullptr); if (TryExecuteEarlyStopDistinctLimit(state, node, fo)) return fo; }
        if (!is_tier1) { ScopedWssActivePlanGuard rp(state, nullptr); if (TryExecuteEarlyStopScanLimit(state, node, fo)) return fo; }
    }
    DeviceTable in = ExecuteWssChildNode(state, *node.children[0], child_cb_opt);
    const uint64_t off = (node.has_offset && node.offset_val > 0LL) ? static_cast<uint64_t>(node.offset_val) : 0ULL;
    const uint64_t lim = (node.has_limit && node.limit_val >= 0LL) ? static_cast<uint64_t>(node.limit_val) : in.row_count;
    if (IsHostBackedTable(in)) {
        shared_ptr<ColumnDataCollection> ic = GetHostBackedCollection(state, in);
        if (ic) {
            shared_ptr<ColumnDataCollection> sl = make_shared_ptr<ColumnDataCollection>(state.exec_ctx.client, ic->Types());
            if (off < in.row_count && lim > 0ULL) {
                const uint64_t wend = std::min<uint64_t>(in.row_count, off + lim);
                ColumnDataScanState ss; ic->InitializeScan(ss); DataChunk ch; ic->InitializeScanChunk(ch);
                ColumnDataAppendState as; sl->InitializeAppend(as); uint64_t cur = 0ULL;
                while (ic->Scan(ss, ch) && cur < wend) {
                    const uint64_t csz = static_cast<uint64_t>(ch.size()), cend = cur + csz;
                    if (cend > off) {
                        const uint64_t lo = (off > cur) ? (off - cur) : 0ULL, hi = std::min<uint64_t>(csz, wend - cur);
                        if (lo > 0ULL || hi < csz) { ch.Slice(static_cast<idx_t>(lo), static_cast<idx_t>(hi - lo)); ch.Flatten(); }
                        sl->Append(as, ch);
                    }
                    cur = cend;
                }
            }
            return MakeHostBackedTable(state, sl, node.output_bindings);
        }
        EnsureHostTableUploadedToGpu(state, in);
    }
    return SliceTable(in, off, lim, state.device_id);
}

void GpuDistinctSink::Finalize(DeviceId dev, TenzzaStream, PipelineBufferRegistry &reg) {
    PublishIfNeeded(dev, ExecuteDistinctOnTable(state_, node_, DrainMorselsToTable()), reg);
}

DeviceTable GpuDistinctSink::ExecuteDistinctOnTable(ExecRuntimeState &state, const ExecNode &node, DeviceTable in) {
    const bool is_tier1 = IsWssTier1Base(state, &node.phys_plan), has_ord = !node.orders.empty();
    EnsureHostTableUploadedToGpu(state, in);
    if (in.row_count == 0ULL) return MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id);
    if (!is_tier1 && has_ord) { DeviceTable ao; ScopedWssActivePlanGuard rp(state, nullptr); if (TryExecuteOrderedDistinctOnAsArgMinMax(state, node, in, ao)) return ao; }
    if (has_ord) {
        if (in.has_filter_bitmask) { EnsureCompactedOnGpu(in, state.device_id); if (in.row_count == 0ULL) return MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id); }
        if (in.row_count > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) throw NotImplementedException("DISTINCT ON with ORDER BY exceeds 2B rows on GPU");
        ExecNode sn; sn.kind = ExecNodeKind::ORDER_BY;
        sn.output_types = (!node.children.empty() && node.children[0]) ? node.children[0]->output_types : node.output_types;
        sn.output_bindings = in.bindings;
        sn.phys_plan.execution_tier = EffectiveWssTier(state, &node.phys_plan);
        for (size_t i = 0u; i < node.orders.size(); ++i) {
            ExecOrderSpec sp; sp.type = node.orders[i].type; sp.null_order = node.orders[i].null_order; sp.expression = node.orders[i].expression->Copy(); sn.orders.push_back(std::move(sp));
        }
        in = GpuSortTopNSink::ExecuteSortOrTopNOnTable(state, sn, std::move(in));
        if (in.row_count == 0ULL) return MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id);
    }
    if (node.expressions.empty()) {
        std::vector<idx_t> ac(in.columns.size()); for (idx_t c = 0u; c < in.columns.size(); ++c) ac[c] = c;
        DeviceTable dd = DeduplicateTableOnGpu(state, in, ac); dd.bindings = node.output_bindings; return dd;
    }
    if (in.has_filter_bitmask) {
        for (size_t i = 0u; i < node.expressions.size(); ++i)
            if (node.expressions[i] && ExprContainsErrorFunction(*node.expressions[i])) {
                EnsureCompactedOnGpu(in, state.device_id); if (in.row_count == 0ULL) return MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id); break;
            }
    }
    DeviceTable ktbl; std::vector<TenzzaAggKeySpec> kspecs;
    auto retry_in = [&](int pass) -> bool {
        if (pass != 0 || !in.has_filter_bitmask) return false;
        EnsureCompactedOnGpu(in, state.device_id); return true;
    };
    for (int pass = 0; pass < 2; ++pass) {
        try {
            ScopedWssActivePlanGuard kp(state, nullptr);
            ktbl = DeviceTable(); ktbl.row_count = in.row_count; ktbl.device_id = state.device_id;
            ShareFilterBitmaskMeta(in, ktbl); kspecs.clear();
            for (size_t i = 0u; i < node.expressions.size(); ++i) {
                CheckNonBinaryCollationOrThrow(*node.expressions[i]);
                TenzzaAggKeySpec ks{}; ks.col_idx = static_cast<uint32_t>(ktbl.columns.size());
                ktbl.columns.push_back(EvaluateExprOnGpu(state, in, *node.expressions[i], ExprLoweringSite::GROUP_BY_KEY)); kspecs.push_back(ks);
            }
            break;
        } catch (const OutOfRangeException &) {
            if (!retry_in(pass)) throw;
            if (in.row_count == 0ULL) return MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id);
        } catch (const ConversionException &) {
            if (!retry_in(pass)) throw;
            if (in.row_count == 0ULL) return MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id);
        }
    }
    if (kspecs.size() > TENZZA_AGG_MAX_KEYS) {
        DeviceColumn rk = AssignCompositeGroupIdsHash(state, ktbl.columns);
        ktbl.columns.clear(); ktbl.columns.push_back(std::move(rk)); kspecs.assign(1u, TenzzaAggKeySpec{});
    }
    std::vector<TenzzaAggSpec> as(1u); std::memset(&as[0], 0, sizeof(TenzzaAggSpec));
    std::vector<LogicalType> at; std::vector<TenzzaDType> ad;
    if (has_ord) {
        DeviceColumn ri; ri.logical_type = LogicalType::INTEGER; ri.dtype = TENZZA_DTYPE_I32; ri.row_count = in.row_count; ri.device_id = state.device_id;
        ri.data = MakeArangeI32OnGpu(0LL, in.row_count, state.device_id);
        as[0].agg_op = TENZZA_AGG_OP_MIN; as[0].value_col_idx = static_cast<uint32_t>(ktbl.columns.size());
        ktbl.columns.push_back(std::move(ri)); at.push_back(LogicalType::INTEGER); ad.push_back(TENZZA_DTYPE_I32);
    } else { as[0].agg_op = TENZZA_AGG_OP_COUNT_STAR; at.push_back(LogicalType::BIGINT); ad.push_back(TENZZA_DTYPE_I64); }
    std::vector<uint64_t> av(1u, 0ULL); DeviceBuffer d_rep; std::vector<DeviceColumn> ok, oa; TenzzaAggResultDesc rdesc{};
    RunDistinctAggWithAqeFallback(state, node, ktbl, kspecs, as, at, ad, av, ObserveEffectiveRows(state, in), d_rep, ok, oa, rdesc);
    if (rdesc.out_num_groups == 0ULL) return MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id);
    DeviceTable out = GatherTable(in, has_ord ? oa[0].data.As<int32_t>() : d_rep.As<int32_t>(), rdesc.out_num_groups, false, state.device_id);
    out.bindings = node.output_bindings; return out;
}

DeviceTable GpuDistinctSink::ExecuteDistinct(ExecRuntimeState &state, const ExecNode &node, const PipelineNodeExecCallback *child_cb_opt) {
    const bool is_tier1 = IsWssTier1Base(state, &node.phys_plan), has_ord = !node.orders.empty();
    if (!is_tier1 && !has_ord) {
        DeviceTable po; if (TryExecutePlainDistinctAsFusedAgg(state, node, po)) return po;
#ifdef TENZZA_PACKED_VARCHAR_130
        { ScopedWssActivePlanGuard rp(state, nullptr); if (TryExecuteDistinctOnOverStoreScan(state, node, po)) return po; }
#endif
    }
#ifdef TENZZA_PACKED_VARCHAR_130
    if (!is_tier1 && has_ord) { DeviceTable oo; ScopedWssActivePlanGuard rp(state, nullptr); if (TryExecuteOrderedDistinctOnOverStoreScan(state, node, oo)) return oo; }
#endif
    return ExecuteDistinctOnTable(state, node, ExecuteWssChildNode(state, *node.children[0], child_cb_opt));
}

void GpuWindowSink::Finalize(DeviceId dev, TenzzaStream, PipelineBufferRegistry &reg) {
    DeviceTable in = DrainMorselsToTable(); ScopedWssActivePlanGuard rp(state_, nullptr);
    PublishIfNeeded(dev, ExecuteWindowExtNodeWithInput(state_, node_, in), reg);
}
DeviceTable GpuWindowSink::ExecuteWindow(ExecRuntimeState &state, const ExecNode &node, const PipelineNodeExecCallback *child_cb_opt) {
    if (child_cb_opt == nullptr || !static_cast<bool>(*child_cb_opt)) { ScopedWssActivePlanGuard rp(state, nullptr); return ExecuteWindowExtNode(state, node); }
    DeviceTable in = ExecuteWssChildNode(state, *node.children[0], child_cb_opt);
    ScopedWssActivePlanGuard rp(state, nullptr);
    return ExecuteWindowExtNodeWithInput(state, node, in);
}

void GpuSetOpSink::Finalize(DeviceId dev, TenzzaStream, PipelineBufferRegistry &reg) { PublishIfNeeded(dev, DrainMorselsToTable(), reg); }

DeviceTable GpuSetOpSink::ExecuteSetOp(ExecRuntimeState &state, const ExecNode &node, const PipelineNodeExecCallback *child_cb_opt) {
    DeviceTable lhs = ExecuteWssChildNode(state, *node.children[0], child_cb_opt);
    DeviceTable rhs = ExecuteWssChildNode(state, *node.children[1], child_cb_opt);
    EnsureHostTableUploadedToGpu(state, lhs); EnsureHostTableUploadedToGpu(state, rhs);
    EnsureCompactedOnGpu(lhs, state.device_id); EnsureCompactedOnGpu(rhs, state.device_id);
    const size_t ncols = node.output_types.size();
    if (!ncols || lhs.columns.size() != ncols || rhs.columns.size() != ncols) throw InternalException("Set operation input and output widths do not match");
    for (size_t c = 0u; c < ncols; ++c) {
        CheckNonBinaryCollationInTypeOrThrow(node.output_types[c]);
        if (lhs.columns[c].logical_type != node.output_types[c]) lhs.columns[c] = CastColumnOnGpu(state, lhs.columns[c], node.output_types[c]);
        if (rhs.columns[c].logical_type != node.output_types[c]) rhs.columns[c] = CastColumnOnGpu(state, rhs.columns[c], node.output_types[c]);
    }
    TenzzaSetOpKind kind = TENZZA_SETOP_UNION;
    if (!TryMapSetOpKind(node.original_type, node.setop_all, kind)) throw NotImplementedException("Unsupported SQL set operation kind");
    if (kind == TENZZA_SETOP_UNION_ALL) {
        std::vector<DeviceTable> parts; parts.push_back(std::move(lhs)); parts.push_back(std::move(rhs));
        DeviceTable out = ConcatDeviceTablesOnGpu(state, parts, node.output_types, node.output_bindings);
        state.RecordVariant("setop.native_gpu", "native_set_op"); return out;
    }
    TenzzaSetOpSpec spec{}; spec.setop_kind = static_cast<int32_t>(kind);
    const uint64_t cap = lhs.row_count + rhs.row_count;
    DeviceBuffer d_side(cap, state.device_id), d_ids(cap * sizeof(uint32_t), state.device_id);
    TenzzaSetOpResult res{}; res.capacity_rows = cap; res.d_out_side = d_side.As<uint8_t>(); res.d_out_row_ids = d_ids.As<uint32_t>();
    EnsureTableFlatOnGpu(lhs, state.device_id); EnsureTableFlatOnGpu(rhs, state.device_id);
    {
        DeviceTable lk = ShareTable(lhs), rk = ShareTable(rhs);
        for (size_t c = 0u; c < ncols; ++c) {
            if (lhs.columns[c].IsNativeNested()) { lk.columns[c] = EncodeNativeNestedSortKeyOnGpu(lhs.columns[c], state.device_id); rk.columns[c] = EncodeNativeNestedSortKeyOnGpu(rhs.columns[c], state.device_id); }
            else if (node.output_types[c].id() == LogicalTypeId::INTERVAL) { lk.columns[c] = MakeTemporalComparisonKey(state, lhs.columns[c]); rk.columns[c] = MakeTemporalComparisonKey(state, rhs.columns[c]); }
        }
        if (ncols > TENZZA_WINDOW_MAX_KEYS) {
            vector<LogicalType> ct; for (size_t c = 0u; c < ncols; ++c) ct.push_back(lk.columns[c].logical_type);
            std::vector<DeviceTable> parts; parts.push_back(std::move(lk)); parts.push_back(std::move(rk));
            DeviceTable all = ConcatDeviceTablesOnGpu(state, parts, ct, node.output_bindings);
            DeviceTable codes; codes.row_count = cap; codes.device_id = state.device_id; codes.columns.push_back(RankCompositeKeys(state, all.columns, {}));
            lk = SliceTable(codes, 0, lhs.row_count, state.device_id); rk = SliceTable(codes, lhs.row_count, rhs.row_count, state.device_id);
        }
        spec.num_cols = static_cast<uint32_t>(lk.columns.size());
        std::vector<TenzzaColumnView> lv, rv;
        DispatchSetOp(lk.BuildTableDesc(lv), rk.BuildTableDesc(rv), spec, res, state.device_id);
    }
    state.RecordVariant("setop.native_gpu", "native_set_op"); state.RecordKernelLaunch(1ULL);
    const uint64_t out_n = res.out_row_count;
    if (out_n == 0ULL) return MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id);

    DeviceColumn sc, rc; sc.logical_type = LogicalType::UTINYINT; sc.dtype = TENZZA_DTYPE_U8; sc.row_count = out_n; sc.device_id = state.device_id; sc.data = std::move(d_side);
    rc.logical_type = LogicalType::INTEGER; rc.dtype = TENZZA_DTYPE_I32; rc.row_count = out_n; rc.device_id = state.device_id; rc.data = std::move(d_ids);
    TenzzaExprProgramDesc ilp{}; ilp.num_instructions = 3u; ilp.output_reg = 2u; ilp.output_dtype = TENZZA_DTYPE_BOOL; ilp.num_inputs = 1u; ilp.max_live_regs = 3u;
    SetJoinInstr(ilp.instructions[0], TENZZA_EOP_COLUMN, 0u, 0u, 0u, 0u, TENZZA_DTYPE_U8);
    SetJoinInstr(ilp.instructions[1], TENZZA_EOP_CONSTANT, 1u, 0u, 0u, 0u, TENZZA_DTYPE_U8, 0LL);
    SetJoinInstr(ilp.instructions[2], TENZZA_EOP_EQUAL, 2u, 0u, 1u, 0u, TENZZA_DTYPE_BOOL);
    DeviceColumn is_lhs = RunCompiledProgramOnGpu(state, ilp, std::vector<const DeviceColumn *>(1u, &sc), LogicalType::BOOLEAN);

    TenzzaExprProgramDesc ml{}; ml.num_instructions = 4u; ml.output_reg = 3u; ml.output_dtype = TENZZA_DTYPE_I32; ml.num_inputs = 2u; ml.max_live_regs = 4u;
    SetJoinInstr(ml.instructions[0], TENZZA_EOP_COLUMN, 0u, 0u, 0u, 0u, TENZZA_DTYPE_BOOL);
    SetJoinInstr(ml.instructions[1], TENZZA_EOP_COLUMN, 1u, 1u, 0u, 0u, TENZZA_DTYPE_I32);
    SetJoinInstr(ml.instructions[2], TENZZA_EOP_CONSTANT, 2u, 0u, 0u, 0u, TENZZA_DTYPE_I32, -1LL);
    SetJoinInstr(ml.instructions[3], TENZZA_EOP_CASE_WHEN, 3u, 0u, 1u, 2u, TENZZA_DTYPE_I32);
    TenzzaExprProgramDesc mr = ml; SetJoinInstr(mr.instructions[3], TENZZA_EOP_CASE_WHEN, 3u, 0u, 2u, 1u, TENZZA_DTYPE_I32);
    std::vector<const DeviceColumn *> ii(2u); ii[0] = &is_lhs; ii[1] = &rc;
    DeviceColumn lidx = RunCompiledProgramOnGpu(state, ml, ii, LogicalType::INTEGER);
    DeviceColumn ridx = RunCompiledProgramOnGpu(state, mr, ii, LogicalType::INTEGER);

    DeviceTable out; out.row_count = out_n; out.device_id = state.device_id; out.bindings = node.output_bindings; out.columns.reserve(ncols);
    for (size_t c = 0u; c < ncols; ++c) {
        DeviceColumn lg = GatherColumn(lhs.columns[c], lidx.data.As<int32_t>(), out_n, true, state.device_id);
        DeviceColumn rg = GatherColumn(rhs.columns[c], ridx.data.As<int32_t>(), out_n, true, state.device_id);
        out.columns.push_back(MuxColumnsOnBoolOnGpu(state, is_lhs, lg, rg, node.output_types[c]));
    }
    return out;
}

} // namespace tenzza
} // namespace duckdb
