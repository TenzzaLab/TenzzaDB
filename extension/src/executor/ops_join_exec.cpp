// SPDX-License-Identifier: Apache-2.0
// Thin cross-TU core join forwarder into `GpuJoinProbeOp`, post-filter non-inner join
// completion, and bounded TOP_N-over-JOIN late materialization.
// Strict -std=c++11; ZERO optimizer/ includes; ZERO TLS; ZERO SC-07/SC-08/SC-19b hits.

#include "executor/ops_internal.hpp"
#include "executor/operators/join_sink_probe.hpp"
#include "executor/dag_cte_cache.hpp"
#include "abi/column_bridge.hpp"
#include "abi/nested_column_bridge.hpp"
#include "abi/ops_dispatch.hpp"
#include "abi/primitives_loader.hpp"
#include "executor/composite_keys.hpp"
#include "executor/expr_eval.hpp"
#include "executor/fragment_executor.hpp"
#include "executor/ops_join_sip.hpp"
#include "planner/fragment_tpch_ops.hpp"

#include "duckdb/common/exception.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_comparison_expression.hpp"
#include "duckdb/planner/expression/bound_conjunction_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <string>
#include <unordered_set>
#include <vector>

namespace duckdb {
namespace tenzza {

using namespace ops_detail;
using namespace join_sink_detail;

namespace ops_detail {

void SetJoinInstr(TenzzaExprInstr &ins, uint8_t opcode, uint8_t dst, uint8_t s0, uint8_t s1, uint8_t s2, uint8_t rtype, int64_t imm_i64) {
    std::memset(&ins, 0, sizeof(ins)); ins.opcode = opcode; ins.dst_reg = dst; ins.src0_reg = s0; ins.src1_reg = s1;
    ins.src2_reg = s2; ins.result_type = rtype; ins.imm_i64 = imm_i64;
}
void AppendProjectedClonedCols(const DeviceTable &src, const vector<idx_t> &proj_map,
                               int32_t /*device_id*/, DeviceTable &dst) {
    const size_t n = proj_map.empty() ? src.columns.size() : proj_map.size();
    for (size_t i = 0u; i < n; ++i) dst.columns.push_back(ShareColumn(src.columns[proj_map.empty() ? i : proj_map[i]]));
}
bool CollectJoinColRefBindings(const Expression &expr, std::unordered_set<uint64_t> &bindings_out) {
    const ExpressionClass cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COLUMN_REF) {
        const BoundColumnRefExpression &cr = expr.Cast<BoundColumnRefExpression>();
        if (cr.depth != 0) return false;
        bindings_out.insert(PackBindingKey(cr.binding));
        return true;
    }
    if (cls == ExpressionClass::BOUND_REF || cls == ExpressionClass::BOUND_SUBQUERY ||
        cls == ExpressionClass::BOUND_LAMBDA || cls == ExpressionClass::BOUND_LAMBDA_REF || cls == ExpressionClass::BOUND_PARAMETER) {
        return false;
    }
    bool ok = true;
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) {
        if (ok && !CollectJoinColRefBindings(child, bindings_out)) ok = false;
    });
    return ok;
}
} // namespace ops_detail

namespace {

bool NormalizeJoinOrderExprAndCollect(unique_ptr<Expression> &expr_ptr, const ExecNode &join_node,
                                      const std::unordered_set<uint64_t> &join_bind_set, std::unordered_set<uint64_t> &needed_out) {
    if (!expr_ptr) return false;
    const ExpressionClass cls = expr_ptr->GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COLUMN_REF) {
        const BoundColumnRefExpression &cr = expr_ptr->Cast<BoundColumnRefExpression>();
        if (cr.depth != 0) return false;
        const uint64_t key = PackBindingKey(cr.binding);
        if (join_bind_set.count(key) == 0u) return false;
        needed_out.insert(key);
        return true;
    }
    if (cls == ExpressionClass::BOUND_REF) {
        const BoundReferenceExpression &br = expr_ptr->Cast<BoundReferenceExpression>();
        if (br.index >= join_node.output_bindings.size()) return false;
        const ColumnBinding &b = join_node.output_bindings[br.index]; needed_out.insert(PackBindingKey(b));
        expr_ptr = make_uniq<BoundColumnRefExpression>(br.return_type, b);
        return true;
    }
    if (cls == ExpressionClass::BOUND_SUBQUERY || cls == ExpressionClass::BOUND_LAMBDA ||
        cls == ExpressionClass::BOUND_LAMBDA_REF || cls == ExpressionClass::BOUND_PARAMETER) { return false; }
    bool ok = true;
    ExpressionIterator::EnumerateChildren(*expr_ptr, [&](unique_ptr<Expression> &child) {
        if (ok && child && !NormalizeJoinOrderExprAndCollect(child, join_node, join_bind_set, needed_out)) ok = false;
    });
    return ok;
}
DeviceColumn EvalUnaryExprOnGpu(ExecRuntimeState &state, uint8_t opcode, const DeviceColumn &col, uint8_t out_dt, const LogicalType &out_lt) {
    TenzzaExprProgramDesc p{};
    p.num_instructions = 2u; p.output_reg = 1u; p.output_dtype = out_dt; p.num_inputs = 1u; p.max_live_regs = 2u;
    if (col.dtype == TENZZA_DTYPE_I128) p.flags |= TENZZA_EXPR_PROG_FLAG_USES_INT128;
    SetJoinInstr(p.instructions[0], TENZZA_EOP_COLUMN, 0u, 0u, 0u, 0u, static_cast<uint8_t>(col.dtype));
    SetJoinInstr(p.instructions[1], opcode, 1u, 0u, 0u, 0u, out_dt); std::vector<const DeviceColumn *> ins(1u, &col);
    return RunCompiledProgramOnGpu(state, p, ins, out_lt);
}
DeviceColumn EvalBoolNotOnGpu(ExecRuntimeState &state, const DeviceColumn &bcol) {
    return EvalUnaryExprOnGpu(state, TENZZA_EOP_NOT, bcol, TENZZA_DTYPE_BOOL, LogicalType::BOOLEAN);
}
DeviceColumn EvalBoolBinOpOnGpu(ExecRuntimeState &state, uint8_t opcode, const DeviceColumn &a, const DeviceColumn &b) {
    TenzzaExprProgramDesc p{};
    p.num_instructions = 3u; p.output_reg = 2u; p.output_dtype = TENZZA_DTYPE_BOOL; p.num_inputs = 2u; p.max_live_regs = 3u;
    SetJoinInstr(p.instructions[0], TENZZA_EOP_COLUMN, 0u, 0u, 0u, 0u, TENZZA_DTYPE_BOOL);
    SetJoinInstr(p.instructions[1], TENZZA_EOP_COLUMN, 1u, 1u, 0u, 0u, TENZZA_DTYPE_BOOL);
    SetJoinInstr(p.instructions[2], opcode, 2u, 0u, 1u, 0u, TENZZA_DTYPE_BOOL); std::vector<const DeviceColumn *> ins(2u); ins[0] = &a; ins[1] = &b;
    return RunCompiledProgramOnGpu(state, p, ins, LogicalType::BOOLEAN);
}
DeviceColumn EvalIsNullBoolOnGpu(ExecRuntimeState &state, const DeviceColumn &col) {
    DeviceColumn src = ShareColumn(col);
    if (!src.IsNativeNested() && (src.IsStoreRef() || src.IsTransientDict())) EnsureFlatOnGpu(src, state.device_id);
    if (!src.has_nulls || src.ValidBitsPtr() == nullptr) {
        return MakeConstantColumnOnGpu(Value::BOOLEAN(false), LogicalType::BOOLEAN, src.row_count, state.device_id);
    }
    return EvalUnaryExprOnGpu(state, TENZZA_EOP_IS_NULL, src, TENZZA_DTYPE_BOOL, LogicalType::BOOLEAN);
}
DeviceColumn BuildPresenceFlagsOnGpu(ExecRuntimeState &state, const int32_t *d_ids_i32, uint64_t count, uint64_t num_rows) {
    if (num_rows == 0ULL) return AllocateDeviceColumn(LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL, 0ULL, 0ULL, false, state.device_id);
    if (count == 0ULL || d_ids_i32 == nullptr) {
        return MakeConstantColumnOnGpu(Value::BOOLEAN(false), LogicalType::BOOLEAN, num_rows, state.device_id);
    }
    DeviceColumn ones = MakeConstantColumnOnGpu(Value::BOOLEAN(true), LogicalType::BOOLEAN, count, state.device_id); DeviceColumn out_flags;
    if (TryScatterBoolMaskOnGpu(ones, reinterpret_cast<const uint32_t *>(d_ids_i32), count, num_rows, state.device_id, out_flags)) {
        state.RecordKernelLaunch(1ULL);
        return out_flags;
    }
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    DeviceColumn hist = AllocateDeviceColumn(LogicalType::UINTEGER, TENZZA_DTYPE_U32, num_rows, 0ULL, false, state.device_id);
    CheckPrimStatus(papi.device_memset(hist.data.Data(), 0, num_rows * sizeof(uint32_t), state.device_id), "JoinPostFilter:zero_presence_hist");
    TenzzaColumnView hview = hist.MakeMutableView();
    CheckPrimStatus(papi.histogram_scatter(reinterpret_cast<const uint32_t *>(d_ids_i32), nullptr,
                                           count, static_cast<uint32_t>(num_rows), &hview, state.device_id), "JoinPostFilter:presence_hist");
    state.RecordKernelLaunch(1ULL);
    return EvalColConstOpOnGpu(state, hist, TENZZA_EOP_GREATER_THAN, 0LL, TENZZA_DTYPE_U32, TENZZA_DTYPE_BOOL, LogicalType::BOOLEAN);
}
void SelectRowsByBoolAndMaskOnGpu(ExecRuntimeState &state, const DeviceColumn &flags_bool, bool invert_flags, const uint64_t *opt_bitmask_or_null,
                                  uint64_t num_rows, DeviceBuffer &d_out_ids, uint64_t &out_count) {
    out_count = 0ULL;
    if (num_rows == 0ULL) return;
    DeviceColumn eff = invert_flags ? EvalBoolNotOnGpu(state, flags_bool) : ShareColumn(flags_bool); EnsureFlatOnGpu(eff, state.device_id);
    d_out_ids.Allocate(num_rows * sizeof(int32_t), state.device_id);
    CheckPrimStatus(GetPrimitivesApi().select_nonzero(eff.data.As<uint8_t>(), opt_bitmask_or_null, num_rows, d_out_ids.As<uint32_t>(),
                                                      &out_count, state.device_id), "JoinPostFilter:select_rows");
    state.RecordKernelLaunch(1ULL);
}
DeviceBuffer ConcatTwoI32BuffersOnGpu(ExecRuntimeState &state, const DeviceBuffer &a, uint64_t na, const DeviceBuffer &b, uint64_t nb) {
    if (na == 0ULL) return (nb > 0ULL) ? b.Share() : DeviceBuffer();
    if (nb == 0ULL) return a.Share();
    DeviceBuffer out((na + nb) * sizeof(int32_t), state.device_id);
    TenzzaColumnView lv{}, rv{}, dv{};
    lv.d_data = a.Data(); lv.row_count = na; lv.dtype = TENZZA_DTYPE_I32; lv.storage_kind = TENZZA_STORAGE_FLAT;
    rv.d_data = b.Data(); rv.row_count = nb; rv.dtype = TENZZA_DTYPE_I32; rv.storage_kind = TENZZA_STORAGE_FLAT;
    dv.d_data = out.Data(); dv.row_count = na + nb; dv.dtype = TENZZA_DTYPE_I32; dv.storage_kind = TENZZA_STORAGE_FLAT;
    CheckPrimStatus(GetPrimitivesApi().elementwise_where(TENZZA_EW_CAT, nullptr, &lv, &rv, 0LL, 0LL,
                                                         &dv, state.device_id), "JoinPostFilter:cat_i32");
    state.RecordKernelLaunch(1ULL);
    return out;
}
void RemapSideOverrideIds(ExecRuntimeState &state, const DeviceTable *orig_tbl, const DeviceBuffer *orig_ids, uint64_t compacted_rows,
                          bool skip_empty_unm, bool allow_null, const DeviceTable *&eff_tbl,
                          DeviceBuffer &map_buf, const int32_t *&eff_ids, uint64_t count) {
    if (!orig_tbl || !orig_ids) return;
    eff_tbl = orig_tbl;
    if (skip_empty_unm && compacted_rows == 0ULL) return;
    map_buf = MapCompactedJoinRowIdsOnGpu(state, *orig_ids, compacted_rows, eff_ids, count, allow_null); eff_ids = map_buf.As<int32_t>();
}
void GatherFilteredBindingsIntoTable(const DeviceTable &src, const int32_t *ids, uint64_t n,
                                     bool have_binds, const std::unordered_set<uint64_t> &used, int32_t device_id, DeviceTable &dst) {
    for (size_t c = 0u; c < src.columns.size(); ++c) {
        if (!have_binds || (c < src.bindings.size() && used.count(PackBindingKey(src.bindings[c])))) {
            dst.bindings.push_back(src.bindings[c]); dst.columns.push_back(GatherColumn(src.columns[c], ids, n, false, device_id));
        }
    }
}
void MarkNullKeyCandidatesOnGpu(ExecRuntimeState &state, const ExecNode &node, const DeviceTable &lhs_table, const DeviceTable &rhs_table,
                                const std::vector<DeviceColumn> &extra_probe_keys, const std::vector<DeviceColumn> &extra_build_keys,
                                const std::vector<TenzzaJoinKeySpec> &key_specs, const LateProbePayloadOverride *late_override,
                                const DeviceColumn &has_true, DeviceColumn &has_null) {
    const uint64_t lhs_rows = lhs_table.row_count, rhs_rows = rhs_table.row_count;
    if (lhs_rows == 0ULL || rhs_rows == 0ULL || key_specs.empty()) return;
    bool any_p = false, any_b = false; DeviceColumn p_null, b_null;
    for (size_t k = 0u; k < key_specs.size(); ++k) {
        if (key_specs[k].is_not_distinct_from != 0u) continue;
        if (k < extra_probe_keys.size() && extra_probe_keys[k].has_nulls) {
            DeviceColumn kn = EvalIsNullBoolOnGpu(state, extra_probe_keys[k]);
            p_null = any_p ? EvalBoolBinOpOnGpu(state, TENZZA_EOP_OR, p_null, kn) : std::move(kn); any_p = true;
        }
        if (k < extra_build_keys.size() && extra_build_keys[k].has_nulls) {
            DeviceColumn kn = EvalIsNullBoolOnGpu(state, extra_build_keys[k]);
            b_null = any_b ? EvalBoolBinOpOnGpu(state, TENZZA_EOP_OR, b_null, kn) : std::move(kn); any_b = true;
        }
    }
    if (!any_p && !any_b) return;
    unique_ptr<BoundConjunctionExpression> full_conj = make_uniq<BoundConjunctionExpression>(ExpressionType::CONJUNCTION_AND);
    for (size_t k = 0u; k < node.join_conditions.size(); ++k) {
        full_conj->children.push_back(make_uniq<BoundComparisonExpression>(
            node.join_conditions[k].comparison, node.join_conditions[k].left->Copy(), node.join_conditions[k].right->Copy()));
    }
    full_conj->children.push_back(node.join_predicate->Copy()); std::unordered_set<uint64_t> conj_used;
    const bool have_binds = CollectJoinColRefBindings(*full_conj, conj_used);
    const uint64_t *lhs_fmask = lhs_table.has_filter_bitmask ? lhs_table.filter_bitmask.As<uint64_t>() : nullptr;
    DeviceColumn unresolved = EvalBoolNotOnGpu(state, EvalBoolBinOpOnGpu(state, TENZZA_EOP_OR, has_true, has_null));
    auto eval_pair_grid = [&](const int32_t *d_p_sub, uint64_t n_p, const int32_t *d_b_sub_or_null, uint64_t n_b) {
        if (n_p == 0ULL || n_b == 0ULL) return;
        const uint64_t chunk_p = std::max<uint64_t>(1ULL, 2097152ULL / n_b); const PrimitivesApiTable &papi = GetPrimitivesApi();
        for (uint64_t p_off = 0ULL; p_off < n_p; p_off += chunk_p) {
            CheckQueryCancelled(state.exec_ctx.client); const uint64_t cur_p = std::min<uint64_t>(chunk_p, n_p - p_off);
            const uint64_t pairs = cur_p * n_b;
            DeviceColumn seq = AllocateDeviceColumn(LogicalType::INTEGER, TENZZA_DTYPE_I32, pairs, 0ULL, false, state.device_id);
            seq.data = MakeArangeI32OnGpu(0LL, pairs, state.device_id);
            DeviceColumn local_p = EvalColConstOpOnGpu(state, seq, TENZZA_EOP_INT_DIV, static_cast<int64_t>(n_b), TENZZA_DTYPE_I32,
                                                       TENZZA_DTYPE_I32, LogicalType::INTEGER);
            DeviceColumn local_b = EvalColConstOpOnGpu(state, seq, TENZZA_EOP_MOD, static_cast<int64_t>(n_b), TENZZA_DTYPE_I32,
                                                       TENZZA_DTYPE_I32, LogicalType::INTEGER);
            if (p_off > 0ULL) {
                local_p = EvalColConstOpOnGpu(state, local_p, TENZZA_EOP_ADD, static_cast<int64_t>(p_off), TENZZA_DTYPE_I32,
                                              TENZZA_DTYPE_I32, LogicalType::INTEGER);
            }
            DeviceBuffer pair_p = GatherI32BufferOnGpu(state, d_p_sub, n_p, local_p.data.As<int32_t>(), pairs); DeviceBuffer pair_b;
            const int32_t *b_ptr = local_b.data.As<int32_t>();
            if (d_b_sub_or_null != nullptr) {
                pair_b = GatherI32BufferOnGpu(state, d_b_sub_or_null, n_b, b_ptr, pairs); b_ptr = pair_b.As<int32_t>();
            }
            const DeviceTable *eff_l = &lhs_table, *eff_r = &rhs_table; const int32_t *ep = pair_p.As<int32_t>(), *eb = b_ptr;
            DeviceBuffer map_l, map_r;
            if (late_override) {
                RemapSideOverrideIds(state, late_override->orig_lhs, late_override->d_lhs_orig_ids,
                                     late_override->lhs_compacted_rows, false, false, eff_l, map_l, ep, pairs);
                RemapSideOverrideIds(state, late_override->orig_rhs, late_override->d_rhs_orig_ids,
                                     late_override->rhs_compacted_rows, false, false, eff_r, map_r, eb, pairs);
            }
            DeviceTable pair_tbl; pair_tbl.row_count = pairs; pair_tbl.device_id = state.device_id;
            GatherFilteredBindingsIntoTable(*eff_l, ep, pairs, have_binds, conj_used, state.device_id, pair_tbl);
            GatherFilteredBindingsIntoTable(*eff_r, eb, pairs, have_binds, conj_used, state.device_id, pair_tbl);
            DeviceColumn c_is_null = EvalIsNullBoolOnGpu(state, EvaluateExprOnGpu(state, pair_tbl, *full_conj, ExprLoweringSite::PROJECTION));
            EnsureFlatOnGpu(c_is_null, state.device_id); DeviceBuffer d_sel(pairs * sizeof(uint32_t), state.device_id); uint64_t null_hits = 0ULL;
            CheckPrimStatus(papi.select_nonzero(c_is_null.data.As<uint8_t>(), nullptr, pairs, d_sel.As<uint32_t>(), &null_hits, state.device_id),
                            "JoinPostFilter:mark_null_key_select");
            state.RecordKernelLaunch(1ULL);
            if (null_hits > 0ULL) {
                DeviceBuffer hit_p = GatherI32BufferOnGpu(state, pair_p.As<int32_t>(), pairs, d_sel.As<int32_t>(), null_hits);
                DeviceColumn more = BuildPresenceFlagsOnGpu(state, hit_p.As<int32_t>(), null_hits, lhs_rows);
                has_null = EvalBoolBinOpOnGpu(state, TENZZA_EOP_OR, has_null, more);
            }
        }
    };
    if (any_p) {
        DeviceBuffer d_pn; uint64_t n_pn = 0ULL;
        SelectRowsByBoolAndMaskOnGpu(state, EvalBoolBinOpOnGpu(state, TENZZA_EOP_AND, unresolved, p_null), false, lhs_fmask, lhs_rows, d_pn, n_pn);
        eval_pair_grid(d_pn.As<int32_t>(), n_pn, nullptr, rhs_rows);
    }
    if (any_b) {
        DeviceBuffer d_bn; uint64_t n_bn = 0ULL; SelectRowsByBoolAndMaskOnGpu(state, b_null, false, nullptr, rhs_rows, d_bn, n_bn);
        if (n_bn > 0ULL) {
            DeviceColumn unres_nn = any_p ? EvalBoolBinOpOnGpu(state, TENZZA_EOP_AND, unresolved, EvalBoolNotOnGpu(state, p_null))
                                          : ShareColumn(unresolved);
            DeviceBuffer d_pnn; uint64_t n_pnn = 0ULL; SelectRowsByBoolAndMaskOnGpu(state, unres_nn, false, lhs_fmask, lhs_rows, d_pnn, n_pnn);
            eval_pair_grid(d_pnn.As<int32_t>(), n_pnn, d_bn.As<int32_t>(), n_bn);
        }
    }
}
} // namespace

namespace join_sink_detail {
bool IsTrivialProjNode(const ExecNode &pn) {
    if (pn.kind != ExecNodeKind::PROJECTION) return false;
    for (size_t i = 0u; i < pn.expressions.size(); ++i) {
        if (!pn.expressions[i]) return false;
        const ExpressionClass cls = pn.expressions[i]->GetExpressionClass();
        if (cls != ExpressionClass::BOUND_COLUMN_REF && cls != ExpressionClass::BOUND_REF) return false;
    }
    return true;
}
bool InlineProjLayerIntoExpr(unique_ptr<Expression> &expr_ptr, const ExecNode &proj) {
    if (!expr_ptr) return false;
    const ExpressionClass cls = expr_ptr->GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COLUMN_REF) {
        const BoundColumnRefExpression &cr = expr_ptr->Cast<BoundColumnRefExpression>();
        if (cr.depth != 0) return false;
        const uint64_t key = PackBindingKey(cr.binding);
        for (size_t i = 0u; i < proj.output_bindings.size(); ++i) {
            if (PackBindingKey(proj.output_bindings[i]) == key) {
                if (i >= proj.expressions.size() || !proj.expressions[i]) return false;
                expr_ptr = proj.expressions[i]->Copy();
                return true;
            }
        }
        return false;
    }
    if (cls == ExpressionClass::BOUND_REF) {
        const idx_t idx = expr_ptr->Cast<BoundReferenceExpression>().index;
        if (idx >= proj.expressions.size() || !proj.expressions[idx]) return false;
        expr_ptr = proj.expressions[idx]->Copy();
        return true;
    }
    if (cls == ExpressionClass::BOUND_SUBQUERY || cls == ExpressionClass::BOUND_LAMBDA ||
        cls == ExpressionClass::BOUND_LAMBDA_REF || cls == ExpressionClass::BOUND_PARAMETER) { return false; }
    bool ok = true;
    ExpressionIterator::EnumerateChildren(*expr_ptr, [&](unique_ptr<Expression> &child) {
        if (ok && child && !InlineProjLayerIntoExpr(child, proj)) ok = false;
    });
    return ok;
}
DeviceColumn EvalColConstOpOnGpu(ExecRuntimeState &state, const DeviceColumn &col, uint8_t opcode,
                                 int64_t imm_i64, uint8_t const_dt, uint8_t out_dt, const LogicalType &out_lt) {
    TenzzaExprProgramDesc p{};
    p.num_instructions = 3u; p.output_reg = 2u; p.output_dtype = out_dt; p.num_inputs = 1u; p.max_live_regs = 3u;
    SetJoinInstr(p.instructions[0], TENZZA_EOP_COLUMN, 0u, 0u, 0u, 0u, static_cast<uint8_t>(col.dtype));
    SetJoinInstr(p.instructions[1], TENZZA_EOP_CONSTANT, 1u, 0u, 0u, 0u, const_dt, imm_i64);
    SetJoinInstr(p.instructions[2], opcode, 2u, 0u, 1u, 0u, out_dt); std::vector<const DeviceColumn *> ins(1u, &col);
    return RunCompiledProgramOnGpu(state, p, ins, out_lt);
}
DeviceBuffer GatherI32BufferOnGpu(ExecRuntimeState &state, const int32_t *d_src_ids,
                                  uint64_t src_rows, const int32_t *d_sel_ids, uint64_t sel_rows) {
    DeviceBuffer out;
    if (sel_rows == 0ULL) return out;
    out.Allocate(sel_rows * sizeof(int32_t), state.device_id);
    TenzzaColumnView sv{}, dv{};
    sv.d_data = const_cast<void *>(static_cast<const void *>(d_src_ids));
    sv.row_count = src_rows; sv.dtype = TENZZA_DTYPE_I32; sv.storage_kind = TENZZA_STORAGE_FLAT;
    dv.d_data = out.Data(); dv.row_count = sel_rows; dv.dtype = TENZZA_DTYPE_I32; dv.storage_kind = TENZZA_STORAGE_FLAT;
    CheckPrimStatus(GetPrimitivesApi().gather(&sv, d_sel_ids, sel_rows, 0u, &dv, state.device_id), "JoinPostFilter:gather_i32");
    state.RecordKernelLaunch(1ULL);
    return out;
}
void AppendProjectedGatheredCols(const DeviceTable &src, const vector<idx_t> &proj_map, const int32_t *d_ids, uint64_t out_rows,
                                 bool allow_null_sentinel, int32_t device_id, DeviceTable &dst) {
    const size_t n = proj_map.empty() ? src.columns.size() : proj_map.size();
    for (size_t i = 0u; i < n; ++i) {
        dst.columns.push_back(GatherColumn(src.columns[proj_map.empty() ? i : proj_map[i]], d_ids, out_rows, allow_null_sentinel, device_id));
    }
}
DeviceBuffer MapCompactedJoinRowIdsOnGpu(ExecRuntimeState &state, const DeviceBuffer &d_orig_ids, uint64_t orig_count,
                                         const int32_t *d_match_ids, uint64_t match_count, bool allow_null_sentinel) {
    DeviceBuffer d_mapped;
    if (match_count == 0ULL) return d_mapped;
    d_mapped.Allocate(match_count * sizeof(int32_t), state.device_id);
    TenzzaColumnView src_v{}, dst_v{};
    src_v.d_data = d_orig_ids.Data(); src_v.row_count = orig_count; src_v.dtype = TENZZA_DTYPE_I32; src_v.storage_kind = TENZZA_STORAGE_FLAT;
    dst_v.d_data = d_mapped.Data(); dst_v.row_count = match_count; dst_v.dtype = TENZZA_DTYPE_I32; dst_v.storage_kind = TENZZA_STORAGE_FLAT;
    DeviceBuffer d_valid;
    if (allow_null_sentinel) {
        d_valid.Allocate(BitmaskWordCount(match_count) * sizeof(uint64_t), state.device_id);
        dst_v.d_valid_bits = d_valid.As<uint64_t>(); dst_v.has_nulls = 1u;
    }
    CheckPrimStatus(GetPrimitivesApi().gather(&src_v, d_match_ids, match_count, allow_null_sentinel ? 1u : 0u, &dst_v, state.device_id),
                    "ExecuteJoinNode:map_late_probe_ids");
    state.RecordKernelLaunch(1ULL);
    if (!allow_null_sentinel) return d_mapped;
    DeviceColumn tmp; tmp.logical_type = LogicalType::INTEGER; tmp.dtype = TENZZA_DTYPE_I32;
    tmp.row_count = match_count; tmp.has_nulls = true; tmp.device_id = state.device_id;
    tmp.data = std::move(d_mapped); tmp.valid_bits = std::move(d_valid);
    return std::move(EvalColConstOpOnGpu(state, tmp, TENZZA_EOP_COALESCE, -1LL, TENZZA_DTYPE_I32, TENZZA_DTYPE_I32, LogicalType::INTEGER).data);
}
bool CaptureJoinLateMatOutput(JoinLateMatContext *ctx, const ExecNode &node, const DeviceTable &lhs_src, const DeviceTable &rhs_src,
                              const DeviceBuffer &lhs_ids_buf, const int32_t *lhs_ids_ptr,
                              const DeviceBuffer &rhs_ids_buf, const int32_t *rhs_ids_ptr,
                              uint64_t out_n, bool lhs_nullable, bool rhs_nullable, int32_t device_id, DeviceTable &out_key_tbl) {
    if (!ctx || ctx->target_join_node != &node || ctx->captured || out_n == 0ULL ||
        out_n > static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) || lhs_ids_buf.Empty() || rhs_ids_buf.Empty() ||
        lhs_ids_buf.As<int32_t>() != lhs_ids_ptr || rhs_ids_buf.As<int32_t>() != rhs_ids_ptr) { return false; }
    const size_t lhs_cnt = node.left_projection_map.empty() ? lhs_src.columns.size() : node.left_projection_map.size();
    const size_t rhs_cnt = node.right_projection_map.empty() ? rhs_src.columns.size() : node.right_projection_map.size();
    if (lhs_cnt + rhs_cnt != node.output_bindings.size()) return false;
    out_key_tbl = DeviceTable(); out_key_tbl.row_count = out_n; out_key_tbl.device_id = device_id;
    out_key_tbl.bindings.reserve(ctx->needed_binds.size()); out_key_tbl.columns.reserve(ctx->needed_binds.size());
    auto capture_side = [&](const DeviceTable &src, const vector<idx_t> &pmap, size_t cnt,
                            size_t bind_off, const int32_t *ids, bool nullable) -> bool {
        for (size_t i = 0u; i < cnt; ++i) {
            const ColumnBinding &b = node.output_bindings[bind_off + i];
            if (ctx->needed_binds.count(PackBindingKey(b)) == 0u) continue;
            const size_t sc = pmap.empty() ? i : static_cast<size_t>(pmap[i]);
            if (sc >= src.columns.size()) return false;
            out_key_tbl.bindings.push_back(b); out_key_tbl.columns.push_back(GatherColumn(src.columns[sc], ids, out_n, nullable, device_id));
        }
        return true;
    };
    if (!capture_side(lhs_src, node.left_projection_map, lhs_cnt, 0u, lhs_ids_ptr, lhs_nullable) ||
        !capture_side(rhs_src, node.right_projection_map, rhs_cnt, lhs_cnt, rhs_ids_ptr, rhs_nullable)) { return false; }
    ctx->lhs_src = ShareTable(lhs_src); ctx->rhs_src = ShareTable(rhs_src);
    ctx->d_lhs_ids = lhs_ids_buf.Share(); ctx->d_rhs_ids = rhs_ids_buf.Share();
    ctx->out_n = out_n; ctx->lhs_nullable = lhs_nullable; ctx->rhs_nullable = rhs_nullable; ctx->captured = true;
    return true;
}
DeviceTable AssembleJoinOutputWithLateMat(ExecRuntimeState &state, const ExecNode &node, JoinLateMatContext *late_mat_opt,
                                          const DeviceTable &lhs_src, const DeviceTable &rhs_src,
                                          const DeviceBuffer &lhs_ids_buf, const int32_t *lhs_ids_ptr,
                                          const DeviceBuffer &rhs_ids_buf, const int32_t *rhs_ids_ptr,
                                          uint64_t out_n, bool lhs_nullable, bool rhs_nullable) {
    DeviceTable late_out;
    if (CaptureJoinLateMatOutput(late_mat_opt, node, lhs_src, rhs_src, lhs_ids_buf, lhs_ids_ptr,
                                 rhs_ids_buf, rhs_ids_ptr, out_n, lhs_nullable, rhs_nullable, state.device_id, late_out)) { return late_out; }
    DeviceTable out; out.row_count = out_n; out.device_id = state.device_id; out.bindings = node.output_bindings;
    AppendProjectedGatheredCols(lhs_src, node.left_projection_map, lhs_ids_ptr, out_n, lhs_nullable, state.device_id, out);
    AppendProjectedGatheredCols(rhs_src, node.right_projection_map, rhs_ids_ptr, out_n, rhs_nullable, state.device_id, out);
    return out;
}
DeviceTable FinishPostFilterNonInnerJoinOnGpu(ExecRuntimeState &state, const ExecNode &node, TenzzaJoinKind join_kind, bool flipped_sides,
    const DeviceTable &lhs_table, const DeviceTable &rhs_table, const std::vector<DeviceColumn> &extra_probe_keys,
    const std::vector<DeviceColumn> &extra_build_keys, const std::vector<TenzzaJoinKeySpec> &key_specs,
    const LateProbePayloadOverride *late_override, JoinLateMatContext *late_mat_opt,
    const DeviceBuffer &d_cand_probe_ids, const DeviceBuffer &d_cand_build_ids, uint64_t cand_n) {
    const PrimitivesApiTable &papi = GetPrimitivesApi(); const DeviceTable &probe_src = flipped_sides ? rhs_table : lhs_table;
    const DeviceTable &build_src = flipped_sides ? lhs_table : rhs_table;
    const uint64_t probe_rows = probe_src.row_count, build_rows = build_src.row_count;
    const uint64_t *probe_fmask = probe_src.has_filter_bitmask ? probe_src.filter_bitmask.As<uint64_t>() : nullptr;
    DeviceBuffer d_true_p, d_true_b, d_null_p; uint64_t true_n = 0ULL, null_n = 0ULL;
    if (cand_n > 0ULL) {
        const DeviceTable *pl = &lhs_table, *pr = &rhs_table;
        const int32_t *clp = (flipped_sides ? d_cand_build_ids : d_cand_probe_ids).As<int32_t>();
        const int32_t *crp = (flipped_sides ? d_cand_probe_ids : d_cand_build_ids).As<int32_t>(); DeviceBuffer mpl, mpr;
        if (late_override) {
            RemapSideOverrideIds(state, late_override->orig_lhs, late_override->d_lhs_orig_ids,
                                 late_override->lhs_compacted_rows, false, false, pl, mpl, clp, cand_n);
            RemapSideOverrideIds(state, late_override->orig_rhs, late_override->d_rhs_orig_ids,
                                 late_override->rhs_compacted_rows, false, false, pr, mpr, crp, cand_n);
        }
        std::unordered_set<uint64_t> pred_used; const bool have_binds = CollectJoinColRefBindings(*node.join_predicate, pred_used);
        DeviceTable comb; comb.row_count = cand_n; comb.device_id = state.device_id;
        GatherFilteredBindingsIntoTable(*pl, clp, cand_n, have_binds, pred_used, state.device_id, comb);
        GatherFilteredBindingsIntoTable(*pr, crp, cand_n, have_binds, pred_used, state.device_id, comb);
        DeviceColumn pred = EvaluateExprOnGpu(state, comb, *node.join_predicate,
            (join_kind == TENZZA_JOIN_MARK) ? ExprLoweringSite::PROJECTION : ExprLoweringSite::JOIN_RESIDUAL);
        if (pred.dtype != TENZZA_DTYPE_BOOL) pred = CastColumnOnGpu(state, pred, LogicalType::BOOLEAN);
        if (pred.IsStoreRef() || pred.IsTransientDict()) EnsureFlatOnGpu(pred, state.device_id);
        DeviceBuffer d_tsel(cand_n * sizeof(uint32_t), state.device_id);
        CheckPrimStatus(papi.select_nonzero(pred.data.As<uint8_t>(), pred.has_nulls ? pred.valid_bits.As<uint64_t>() : nullptr,
                                            cand_n, d_tsel.As<uint32_t>(), &true_n, state.device_id), "JoinPostFilter:select_true");
        state.RecordKernelLaunch(1ULL);
        if (true_n > 0ULL) {
            d_true_p = GatherI32BufferOnGpu(state, d_cand_probe_ids.As<int32_t>(), cand_n, d_tsel.As<int32_t>(), true_n);
            d_true_b = GatherI32BufferOnGpu(state, d_cand_build_ids.As<int32_t>(), cand_n, d_tsel.As<int32_t>(), true_n);
        }
        if (join_kind == TENZZA_JOIN_MARK && pred.has_nulls && !pred.valid_bits.Empty()) {
            DeviceColumn pnull = EvalIsNullBoolOnGpu(state, pred); EnsureFlatOnGpu(pnull, state.device_id);
            DeviceBuffer d_nsel(cand_n * sizeof(uint32_t), state.device_id);
            CheckPrimStatus(papi.select_nonzero(pnull.data.As<uint8_t>(), nullptr, cand_n,
                                                d_nsel.As<uint32_t>(), &null_n, state.device_id), "JoinPostFilter:select_null");
            state.RecordKernelLaunch(1ULL);
            if (null_n > 0ULL) d_null_p = GatherI32BufferOnGpu(state, d_cand_probe_ids.As<int32_t>(), cand_n, d_nsel.As<int32_t>(), null_n);
        }
    }
    if (join_kind == TENZZA_JOIN_MARK) {
        DeviceTable out; out.row_count = lhs_table.row_count; out.device_id = state.device_id; out.bindings = node.output_bindings;
        AppendProjectedClonedCols(lhs_table, node.left_projection_map, state.device_id, out); ShareFilterBitmaskMeta(lhs_table, out);
        if (lhs_table.row_count == 0ULL) {
            out.columns.push_back(AllocateDeviceColumn(LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL, 0ULL, 0ULL, true, state.device_id));
            return out;
        }
        DeviceColumn ht = BuildPresenceFlagsOnGpu(state, d_true_p.As<int32_t>(), true_n, probe_rows);
        DeviceColumn hn = BuildPresenceFlagsOnGpu(state, d_null_p.As<int32_t>(), null_n, probe_rows);
        MarkNullKeyCandidatesOnGpu(state, node, lhs_table, rhs_table, extra_probe_keys, extra_build_keys, key_specs, late_override, ht, hn);
        TenzzaExprProgramDesc mp{};
        mp.num_instructions = 7u; mp.output_reg = 6u; mp.output_dtype = TENZZA_DTYPE_BOOL; mp.num_inputs = 2u; mp.max_live_regs = 7u;
        SetJoinInstr(mp.instructions[0], TENZZA_EOP_COLUMN, 0u, 0u, 0u, 0u, TENZZA_DTYPE_BOOL);
        SetJoinInstr(mp.instructions[1], TENZZA_EOP_COLUMN, 1u, 1u, 0u, 0u, TENZZA_DTYPE_BOOL);
        SetJoinInstr(mp.instructions[2], TENZZA_EOP_CONSTANT, 2u, 0u, 0u, 0u, TENZZA_DTYPE_BOOL, 1LL);
        SetJoinInstr(mp.instructions[3], TENZZA_EOP_CONSTANT, 3u, 0u, 0u, 0u, TENZZA_DTYPE_BOOL, 0LL);
        SetJoinInstr(mp.instructions[4], TENZZA_EOP_CONSTANT, 4u, 0u, 0u, 0u, TENZZA_DTYPE_BOOL, 0LL);
        mp.instructions[4].flags = static_cast<uint8_t>(TENZZA_EXPR_INSTR_FLAG_CONST_NULL);
        SetJoinInstr(mp.instructions[5], TENZZA_EOP_CASE_WHEN, 5u, 1u, 4u, 3u, TENZZA_DTYPE_BOOL);
        SetJoinInstr(mp.instructions[6], TENZZA_EOP_CASE_WHEN, 6u, 0u, 2u, 5u, TENZZA_DTYPE_BOOL);
        std::vector<const DeviceColumn *> mins(2u); mins[0] = &ht; mins[1] = &hn;
        out.columns.push_back(RunCompiledProgramOnGpu(state, mp, mins, LogicalType::BOOLEAN));
        return out;
    }
    if (join_kind == TENZZA_JOIN_SEMI || join_kind == TENZZA_JOIN_ANTI) {
        DeviceColumn mp = BuildPresenceFlagsOnGpu(state, d_true_p.As<int32_t>(), true_n, probe_rows); DeviceBuffer d_sp; uint64_t surv_n = 0ULL;
        SelectRowsByBoolAndMaskOnGpu(state, mp, join_kind == TENZZA_JOIN_ANTI, probe_fmask, probe_rows, d_sp, surv_n);
        if (surv_n == 0ULL) return MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id);
        DeviceTable out; out.row_count = surv_n; out.device_id = state.device_id; out.bindings = node.output_bindings;
        const DeviceTable *base = &(flipped_sides ? rhs_table : lhs_table);
        const vector<idx_t> &pm = flipped_sides ? node.right_projection_map : node.left_projection_map; const int32_t *sp_ids = d_sp.As<int32_t>();
        DeviceBuffer dm;
        if (late_override) {
            RemapSideOverrideIds(state, flipped_sides ? late_override->orig_rhs : late_override->orig_lhs,
                                 flipped_sides ? late_override->d_rhs_orig_ids : late_override->d_lhs_orig_ids,
                                 flipped_sides ? late_override->rhs_compacted_rows : late_override->lhs_compacted_rows,
                                 false, false, base, dm, sp_ids, surv_n);
        }
        AppendProjectedGatheredCols(*base, pm, sp_ids, surv_n, false, state.device_id, out);
        return out;
    }
    if (join_kind == TENZZA_JOIN_SINGLE && true_n > 0ULL) {
        DeviceColumn cnt = AllocateDeviceColumn(LogicalType::UINTEGER, TENZZA_DTYPE_U32, probe_rows, 0ULL, false, state.device_id);
        CheckPrimStatus(papi.device_memset(cnt.data.Data(), 0, probe_rows * sizeof(uint32_t), state.device_id), "JoinPostFilter:single_zero_cnt");
        TenzzaColumnView cv = cnt.MakeMutableView();
        CheckPrimStatus(papi.histogram_scatter(reinterpret_cast<const uint32_t *>(d_true_p.Data()),
                                               nullptr, true_n, static_cast<uint32_t>(probe_rows),
                                               &cv, state.device_id), "JoinPostFilter:single_cnt");
        state.RecordKernelLaunch(1ULL);
        DeviceColumn too_many = EvalColConstOpOnGpu(state, cnt, TENZZA_EOP_GREATER_THAN, 1LL,
                                                    TENZZA_DTYPE_U32, TENZZA_DTYPE_BOOL, LogicalType::BOOLEAN);
        DeviceBuffer d_bad(std::max<uint64_t>(1ULL, probe_rows) * sizeof(uint32_t), state.device_id); uint64_t bad_n = 0ULL;
        CheckPrimStatus(papi.select_nonzero(too_many.data.As<uint8_t>(), nullptr, probe_rows,
                                            d_bad.As<uint32_t>(), &bad_n, state.device_id), "JoinPostFilter:single_check");
        state.RecordKernelLaunch(1ULL);
        if (bad_n > 0ULL) throw InvalidInputException("More than one row returned by a subquery used as an expression");
    }
    const bool emit_unm_l = (join_kind == TENZZA_JOIN_LEFT || join_kind == TENZZA_JOIN_FULL || join_kind == TENZZA_JOIN_SINGLE);
    const bool emit_unm_r = (join_kind == TENZZA_JOIN_RIGHT || join_kind == TENZZA_JOIN_FULL);
    DeviceBuffer d_fl = (true_n > 0ULL) ? d_true_p.Share() : DeviceBuffer();
    DeviceBuffer d_fr = (true_n > 0ULL) ? d_true_b.Share() : DeviceBuffer(); uint64_t final_n = true_n;
    auto append_unmatched = [&](const int32_t *matched_ids, uint64_t side_rows, const uint64_t *fmask, bool is_lhs) {
        if (side_rows == 0ULL) return;
        DeviceColumn m = BuildPresenceFlagsOnGpu(state, matched_ids, true_n, side_rows); DeviceBuffer d_unm; uint64_t unm_n = 0ULL;
        SelectRowsByBoolAndMaskOnGpu(state, m, true, fmask, side_rows, d_unm, unm_n);
        if (unm_n == 0ULL) return;
        DeviceColumn n1 = MakeConstantColumnOnGpu(Value::INTEGER(-1), LogicalType::INTEGER, unm_n, state.device_id);
        d_fl = ConcatTwoI32BuffersOnGpu(state, d_fl, final_n, is_lhs ? d_unm : n1.data, unm_n);
        d_fr = ConcatTwoI32BuffersOnGpu(state, d_fr, final_n, is_lhs ? n1.data : d_unm, unm_n); final_n += unm_n;
    };
    if (emit_unm_l) append_unmatched(d_true_p.As<int32_t>(), probe_rows, probe_fmask, true);
    if (emit_unm_r) append_unmatched(d_true_b.As<int32_t>(), build_rows, nullptr, false);
    if (final_n == 0ULL) return MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id);
    const DeviceTable *el = &lhs_table, *er = &rhs_table; DeviceBuffer dml, dmr; const int32_t *eli = d_fl.As<int32_t>(), *eri = d_fr.As<int32_t>();
    if (late_override) {
        RemapSideOverrideIds(state, late_override->orig_lhs, late_override->d_lhs_orig_ids,
                             late_override->lhs_compacted_rows, emit_unm_r, emit_unm_r, el, dml, eli, final_n);
        RemapSideOverrideIds(state, late_override->orig_rhs, late_override->d_rhs_orig_ids,
                             late_override->rhs_compacted_rows, emit_unm_l, emit_unm_l, er, dmr, eri, final_n);
    }
    return AssembleJoinOutputWithLateMat(state, node, late_mat_opt, *el, *er, !dml.Empty() ? dml : d_fl, eli,
                                         !dmr.Empty() ? dmr : d_fr, eri, final_n, emit_unm_r, emit_unm_l);
}
} // namespace join_sink_detail

void RecordExecutedJoinVariant(ExecRuntimeState &state, int32_t executed_variant) {
    const TenzzaJoinVariant variant = static_cast<TenzzaJoinVariant>(executed_variant); const char *id = JoinVariantToRegistryId(variant);
    if (!*id) throw InternalException("[OWNER:EXECUTOR_EXEC] Native join returned an unknown physical variant");
    state.RecordVariant(id, JoinVariantToFamily(variant));
}
DeviceTable ExecuteJoinOnTables(ExecRuntimeState &state, const ExecNode &node, const DeviceTable &lhs_table, const DeviceTable &rhs_table,
                                const LateProbePayloadOverride *late_override,
                                const TenzzaJoinBloomFilterHandle *sip_bloom, bool sip_bloom_on_lhs) {
    JoinExecOptions opts; opts.late_override = late_override; opts.sip_bloom = sip_bloom; opts.sip_bloom_on_lhs = sip_bloom_on_lhs;
    return GpuJoinProbeOp::ExecuteJoinOnTables(state, node, lhs_table, rhs_table, opts);
}
bool ExecuteTopNOverJoin(ExecRuntimeState &state, const ExecNode &topn_node, DeviceTable &out_table) {
    CheckQueryCancelled(state.exec_ctx.client);
    if (topn_node.kind != ExecNodeKind::TOP_N || !state.forced_variant.empty() ||
        !topn_node.has_limit || topn_node.limit_val <= 0LL || topn_node.orders.empty() ||
        topn_node.children.size() != 1u || !topn_node.children[0]) { return false; }
    const uint64_t limit_k = static_cast<uint64_t>(topn_node.limit_val);
    const uint64_t offset_m = (topn_node.has_offset && topn_node.offset_val > 0LL) ? static_cast<uint64_t>(topn_node.offset_val) : 0ULL;
    if (limit_k + offset_m > 100000ULL) return false;
    std::vector<const ExecNode *> peeled_projs; const ExecNode *cur = topn_node.children[0].get();
    while (cur != nullptr && cur->kind == ExecNodeKind::PROJECTION && peeled_projs.size() < 2u && cur->children.size() == 1u && cur->children[0]) {
        if (cur->output_bindings.size() != cur->expressions.size()) return false;
        std::unordered_set<uint64_t> seen_pb;
        for (size_t i = 0u; i < cur->output_bindings.size(); ++i) {
            if (!cur->expressions[i] || cur->expressions[i]->IsVolatile() || ExprContainsErrorFunction(*cur->expressions[i])) return false;
            const uint64_t bk = PackBindingKey(cur->output_bindings[i]);
            if (seen_pb.count(bk) != 0u) return false;
            seen_pb.insert(bk);
        }
        peeled_projs.push_back(cur); cur = cur->children[0].get();
    }
    if (!cur || cur->kind != ExecNodeKind::COMPARISON_JOIN || cur->output_bindings.size() < 2u ||
        (cur->join_type != JoinType::INNER && cur->join_type != JoinType::LEFT &&
         cur->join_type != JoinType::RIGHT && cur->join_type != JoinType::OUTER && cur->join_type != JoinType::SINGLE)) { return false; }
    const ExecNode *join_node = cur;
    if (state.dag_cte_cache != nullptr && state.dag_cte_cache->Summary().shared_groups > 0u &&
        state.dag_cte_cache->FindBinding(*join_node) != nullptr) return false;
    std::unordered_set<uint64_t> join_bind_set; join_bind_set.reserve(join_node->output_bindings.size());
    for (size_t i = 0u; i < join_node->output_bindings.size(); ++i) {
        if (!join_bind_set.insert(PackBindingKey(join_node->output_bindings[i])).second) return false;
    }
    std::vector<unique_ptr<Expression>> order_exprs; order_exprs.reserve(topn_node.orders.size()); std::unordered_set<uint64_t> needed_join_binds;
    for (size_t i = 0u; i < topn_node.orders.size(); ++i) {
        if (!topn_node.orders[i].expression || topn_node.orders[i].expression->IsVolatile() ||
            ExprContainsErrorFunction(*topn_node.orders[i].expression)) return false;
        CheckNonBinaryCollationOrThrow(*topn_node.orders[i].expression); unique_ptr<Expression> cp = topn_node.orders[i].expression->Copy();
        for (size_t p = 0u; p < peeled_projs.size(); ++p) {
            if (!InlineProjLayerIntoExpr(cp, *peeled_projs[p])) return false;
        }
        if (cp->IsVolatile() || ExprContainsErrorFunction(*cp) ||
            !NormalizeJoinOrderExprAndCollect(cp, *join_node, join_bind_set, needed_join_binds)) { return false; }
        CheckNonBinaryCollationOrThrow(*cp); order_exprs.push_back(std::move(cp));
    }
    if (needed_join_binds.empty() || needed_join_binds.size() >= join_node->output_bindings.size()) return false;
    JoinLateMatContext ctx; ctx.target_join_node = join_node; ctx.needed_binds = needed_join_binds; JoinExecOptions jopts;
    jopts.late_mat_opt = &ctx; DeviceTable join_out = GpuJoinProbeOp::ExecuteJoinNode(state, *join_node, &jopts);
    EnsureHostTableUploadedToGpu(state, join_out); EnsureCompactedOnGpu(join_out, state.device_id);
    if (join_out.row_count == 0ULL || offset_m >= join_out.row_count) {
        state.RecordVariant("sort.v2_topn_gpu", "sort_v2_topn");
        out_table = MakeEmptyTableFromSchema(topn_node.output_types, topn_node.output_bindings, state.device_id);
        return true;
    }
    DeviceTable key_table; key_table.row_count = join_out.row_count; key_table.device_id = state.device_id;
    std::vector<TenzzaSortKeySpec> key_specs; key_specs.reserve(order_exprs.size());
    for (size_t i = 0u; i < order_exprs.size(); ++i) {
        const ExecOrderSpec &ord = topn_node.orders[i];
        TenzzaSortKeySpec ks{};
        ks.col_idx = static_cast<uint32_t>(key_table.columns.size());
        ks.order_flags = ((ord.type == OrderType::DESCENDING) ? TENZZA_ORDER_DESC : TENZZA_ORDER_ASC) |
                         ((ord.null_order == OrderByNullType::NULLS_LAST || ord.null_order == OrderByNullType::ORDER_DEFAULT)
                              ? TENZZA_ORDER_NULLS_LAST : TENZZA_ORDER_NULLS_FIRST);
        key_table.columns.push_back(EvaluateExprOnGpu(state, join_out, *order_exprs[i], ExprLoweringSite::PROJECTION)); key_specs.push_back(ks);
    }
    CompactWideSortKeys(state, key_table, key_specs); std::vector<TenzzaColumnView> key_views; key_views.reserve(key_table.columns.size());
    for (size_t c = 0u; c < key_table.columns.size(); ++c) {
        if (key_table.columns[c].IsIndexedStoreRef() && !key_table.columns[c].CanUseIndexedFlexStr()) {
            EnsureFlatOnGpu(key_table.columns[c], state.device_id);
        }
        key_views.push_back(key_table.columns[c].MakeViewAllowIndexed());
    }
    TenzzaTableDesc key_desc{};
    key_desc.num_cols = static_cast<uint32_t>(key_views.size()); key_desc.row_count = key_table.row_count;
    key_desc.cols = key_views.empty() ? nullptr : &key_views[0];
    TenzzaSortPlanDesc splan{};
    splan.num_keys = static_cast<uint32_t>(key_specs.size()); splan.stable_tiebreak = 1u; splan.has_limit = 1u;
    splan.limit_k = limit_k; splan.offset_m = offset_m; splan.keys = &key_specs[0];
    const uint64_t out_cap = std::min<uint64_t>(limit_k, join_out.row_count - offset_m);
    DeviceBuffer d_win_ids(out_cap * sizeof(uint32_t), state.device_id); uint64_t out_count = 0ULL;
    DispatchSortMultiKey(key_desc, splan, d_win_ids.As<uint32_t>(), &out_count, state.device_id);
    state.RecordVariant("sort.v2_topn_gpu", "sort_v2_topn"); state.RecordKernelLaunch(1ULL); key_table = DeviceTable();
    if (out_count == 0ULL) {
        out_table = MakeEmptyTableFromSchema(topn_node.output_types, topn_node.output_bindings, state.device_id);
        return true;
    }
    DeviceTable stage; stage.row_count = out_count; stage.device_id = state.device_id; stage.bindings = join_node->output_bindings;
    if (ctx.captured) {
        join_out = DeviceTable();
        DeviceBuffer d_top_l = GatherI32BufferOnGpu(state, ctx.d_lhs_ids.As<int32_t>(), ctx.out_n, d_win_ids.As<int32_t>(), out_count);
        DeviceBuffer d_top_r = GatherI32BufferOnGpu(state, ctx.d_rhs_ids.As<int32_t>(), ctx.out_n, d_win_ids.As<int32_t>(), out_count);
        AppendProjectedGatheredCols(ctx.lhs_src, join_node->left_projection_map,
                                    d_top_l.As<int32_t>(), out_count, ctx.lhs_nullable, state.device_id, stage);
        AppendProjectedGatheredCols(ctx.rhs_src, join_node->right_projection_map,
                                    d_top_r.As<int32_t>(), out_count, ctx.rhs_nullable, state.device_id, stage);
    } else {
        stage.columns.reserve(join_out.columns.size());
        for (size_t c = 0u; c < join_out.columns.size(); ++c) {
            stage.columns.push_back(GatherColumn(join_out.columns[c], d_win_ids.As<int32_t>(), out_count, false, state.device_id));
        }
    }
    for (size_t p = peeled_projs.size(); p > 0u; --p) stage = ApplyGpuProjectionOnVram(state, *peeled_projs[p - 1u], stage);
    DeviceTable res; res.row_count = stage.row_count; res.device_id = state.device_id; res.bindings = topn_node.output_bindings;
    if (topn_node.projection_map.empty()) {
        res.columns = std::move(stage.columns);
    } else { AppendProjectedClonedCols(stage, topn_node.projection_map, state.device_id, res); }
    out_table = std::move(res);
    return true;
}
bool TryExecuteTopNOverJoin(ExecRuntimeState &state, const ExecNode &topn_node, DeviceTable &out_table) { return ExecuteTopNOverJoin(state, topn_node, out_table); } // ZT-TEMP-ALIAS
} // namespace tenzza
} // namespace duckdb
