// SPDX-License-Identifier: Apache-2.0
// HAVING COUNT lower-bound extraction, tiny host-batch projection, and
// ExecuteProjectionNodeWithInput forwarder into scan_source.
// Strict -std=c++11; ZERO static estimates (SC-19b); ZERO non-alias Try* defs (SC-19a).
#include "executor/ops_internal.hpp"
#include "executor/operators/scan_source.hpp"
#include "abi/column_bridge.hpp"
#include "plan/func_alias_canonical.hpp"
#include "planner/expr_ast_analysis.hpp"
#include "duckdb/common/allocator.hpp"
#include "duckdb/common/types/column/column_data_collection.hpp"
#include "duckdb/common/types/data_chunk.hpp"
#include "duckdb/common/types/hugeint.hpp"
#include "duckdb/execution/expression_executor.hpp"
#include "duckdb/planner/expression/bound_aggregate_expression.hpp"
#include "duckdb/planner/expression/bound_cast_expression.hpp"
#include "duckdb/planner/expression/bound_comparison_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"
#include <cmath>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

namespace duckdb {
namespace tenzza {
using namespace ops_detail;

namespace {
inline bool IsForcedGpuExprVariant(const std::string &fv) {
    return fv == "expr.e3_bytecode_vm" || fv == "expr.e4_microtile" || fv == "expr.tiny_alu" || fv == "expr.e5_jit" || fv == "str.s2_flat";
}
const Expression *PeelCountCast(const Expression *e) {
    for (int d = 0; d < 4 && e && e->GetExpressionClass() == ExpressionClass::BOUND_CAST; ++d) {
        const auto &ce = e->Cast<BoundCastExpression>(); if (ce.try_cast || !ce.child) break;
        const LogicalTypeId s = ce.child->return_type.id(), t = ce.return_type.id();
        if (!((s == LogicalTypeId::BIGINT && (t == LogicalTypeId::HUGEINT || t == LogicalTypeId::DOUBLE || t == LogicalTypeId::DECIMAL)) ||
              (s == LogicalTypeId::INTEGER && (t == LogicalTypeId::BIGINT || t == LogicalTypeId::HUGEINT || t == LogicalTypeId::DOUBLE)))) break;
        e = ce.child.get();
    }
    return e;
}
bool ValidateHostProjOutputs(const ExecNode &node, const vector<LogicalType> &ot, size_t *nt_out = nullptr) {
    if (ot.size() != node.expressions.size()) return false;
    size_t nt = 0u;
    for (size_t i = 0u; i < node.expressions.size(); ++i) {
        if (!node.expressions[i]) return false;
        CheckNonBinaryCollationOrThrow(*node.expressions[i]);
        if (ot[i] != node.expressions[i]->return_type) return false;
        if (!ast_analysis::IsBareColOrBoundRef(*node.expressions[i])) ++nt;
    }
    if (nt_out) *nt_out = nt;
    return true;
}
} // namespace

namespace ops_detail {
uint64_t ExtractHavingMinGroupCount(const ExecNode &an, const ExecNode *mp, const vector<unique_ptr<Expression>> &fe) {
    if (an.groups.empty() || an.expressions.empty() || fe.empty()) return 0ULL;
    const size_t nk = an.groups.size(); std::vector<const Expression *> flat;
    for (size_t i = 0u; i < fe.size(); ++i) if (fe[i]) ast_analysis::FlattenConjunctionAnd(*fe[i], flat);
    auto is_cnt = [&](const Expression *e) -> bool {
        size_t sl = 0u; if (!(e = PeelCountCast(e))) return false;
        if (mp && (!ast_analysis::ResolveExprColSlotAst(*e, mp->output_bindings, mp->expressions.size(), sl) || !(e = PeelCountCast(mp->expressions[sl].get())))) return false;
        if (!ast_analysis::ResolveExprColSlotAst(*e, an.output_bindings, nk + an.expressions.size(), sl) || sl < nk) return false;
        const Expression *ae = an.expressions[sl - nk].get();
        if (!ae || ae->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) return false;
        const std::string cn = CanonicalFuncName(ae->Cast<BoundAggregateExpression>()); return cn == "count_star" || cn == "count";
    };
    uint64_t best = 0ULL; const uint64_t kMaxI64 = static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
    for (size_t i = 0u; i < flat.size(); ++i) {
        if (!flat[i] || flat[i]->GetExpressionClass() != ExpressionClass::BOUND_COMPARISON) continue;
        const auto &cmp = flat[i]->Cast<BoundComparisonExpression>(); if (!cmp.left || !cmp.right) continue;
        ExpressionType op = cmp.GetExpressionType(); const BoundConstantExpression *ce = nullptr;
        if (is_cnt(cmp.left.get()) && cmp.right->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) ce = &cmp.right->Cast<BoundConstantExpression>();
        else if (is_cnt(cmp.right.get()) && cmp.left->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) { op = ast_analysis::FlipComparisonType(op); ce = &cmp.left->Cast<BoundConstantExpression>(); }
        if (!ce || ce->value.IsNull() || (op != ExpressionType::COMPARE_GREATERTHAN && op != ExpressionType::COMPARE_GREATERTHANOREQUALTO && op != ExpressionType::COMPARE_EQUAL)) continue;
        const bool gt = (op == ExpressionType::COMPARE_GREATERTHAN); uint64_t lb = 0ULL; const LogicalTypeId vid = ce->value.type().id();
        auto fu = [&](uint64_t kv) { return (kv <= kMaxI64) ? (gt ? (kv < kMaxI64 ? kv + 1ULL : 0ULL) : kv) : 0ULL; };
        if (vid == LogicalTypeId::TINYINT || vid == LogicalTypeId::SMALLINT || vid == LogicalTypeId::INTEGER || vid == LogicalTypeId::BIGINT) { const int64_t kv = ce->value.GetValue<int64_t>(); if (kv >= 0LL) lb = fu(static_cast<uint64_t>(kv)); }
        else if (vid == LogicalTypeId::UTINYINT || vid == LogicalTypeId::USMALLINT || vid == LogicalTypeId::UINTEGER || vid == LogicalTypeId::UBIGINT) lb = fu(ce->value.GetValue<uint64_t>());
        else if (vid == LogicalTypeId::HUGEINT) { int64_t kv = 0LL; if (Hugeint::TryCast<int64_t>(HugeIntValue::Get(ce->value), kv) && kv >= 0LL) lb = fu(static_cast<uint64_t>(kv)); }
        else if (vid == LogicalTypeId::DOUBLE || vid == LogicalTypeId::FLOAT) { const double dv = ce->value.GetValue<double>(); if (std::isfinite(dv) && dv > 0.0 && dv <= 4503599627370496.0) lb = gt ? (static_cast<uint64_t>(std::floor(dv)) + 1ULL) : static_cast<uint64_t>(std::ceil(dv)); }
        if (lb > best) best = lb;
    }
    return best;
}

bool RewriteExprForHostBatchSchema(unique_ptr<Expression> &ep, const vector<ColumnBinding> &ib, const vector<LogicalType> &it,
                                   std::unordered_map<idx_t, idx_t> &c2s, std::vector<idx_t> &used) {
    if (!ep) return false;
    const ExpressionClass cls = ep->GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COLUMN_REF || cls == ExpressionClass::BOUND_REF) {
        size_t ci = 0u; if (!ast_analysis::ResolveExprColSlotAst(*ep, ib, it.size(), ci) || it[ci] != ep->return_type) return false;
        auto f = c2s.find(static_cast<idx_t>(ci)); idx_t sl = (f != c2s.end()) ? f->second : static_cast<idx_t>(used.size());
        if (f == c2s.end()) { used.push_back(static_cast<idx_t>(ci)); c2s[static_cast<idx_t>(ci)] = sl; }
        ep = make_uniq<BoundReferenceExpression>(ep->return_type, sl); return true;
    }
    if (cls != ExpressionClass::BOUND_CONSTANT && cls != ExpressionClass::BOUND_CAST && cls != ExpressionClass::BOUND_FUNCTION && cls != ExpressionClass::BOUND_COMPARISON &&
        cls != ExpressionClass::BOUND_CONJUNCTION && cls != ExpressionClass::BOUND_OPERATOR && cls != ExpressionClass::BOUND_BETWEEN && cls != ExpressionClass::BOUND_CASE) return false;
    bool ok = true; ExpressionIterator::EnumerateChildren(*ep, [&](unique_ptr<Expression> &ch) { if (ok && ch && !RewriteExprForHostBatchSchema(ch, ib, it, c2s, used)) ok = false; });
    return ok;
}
} // namespace ops_detail

bool ExecuteHostProjectionOnCollection(ExecRuntimeState &state, const ExecNode &node, const ColumnDataCollection &in_coll,
                                       const vector<ColumnBinding> &ib, ColumnDataCollection &out_coll) {
    const auto &ot = out_coll.Types(), &st = in_coll.Types();
    if (IsForcedGpuExprVariant(state.forced_variant) || in_coll.ColumnCount() != ib.size() || !ValidateHostProjOutputs(node, ot)) return false;
    if (!in_coll.Count()) return true;
    std::vector<int64_t> ps(node.expressions.size(), -1LL); std::unordered_map<idx_t, idx_t> c2s; std::vector<idx_t> used;
    vector<unique_ptr<Expression>> rew; vector<LogicalType> et, ut;
    for (size_t i = 0u; i < node.expressions.size(); ++i) {
        size_t si = 0u; if (ast_analysis::ResolveExprColSlotAst(*node.expressions[i], ib, st.size(), si) && st[si] == ot[i]) { ps[i] = static_cast<int64_t>(si); continue; }
        unique_ptr<Expression> cp = node.expressions[i]->Copy(); if (!RewriteExprForHostBatchSchema(cp, ib, st, c2s, used)) return false;
        et.push_back(ot[i]); rew.push_back(std::move(cp));
    }
    for (size_t i = 0u; i < used.size(); ++i) ut.push_back(st[used[i]]);
    ColumnDataScanState ss; in_coll.InitializeScan(ss); DataChunk sc, oc, ic, ec; in_coll.InitializeScanChunk(sc); oc.InitializeEmpty(ot);
    ColumnDataAppendState as; out_coll.InitializeAppend(as); ExpressionExecutor ex(state.exec_ctx.client);
    for (size_t i = 0u; i < rew.size(); ++i) ex.AddExpression(*rew[i]);
    if (!ut.empty()) { ic.InitializeEmpty(ut); }
    if (!et.empty()) { ec.Initialize(Allocator::Get(state.exec_ctx.client), et); }
    while (in_coll.Scan(ss, sc)) {
        if (!rew.empty()) { for (size_t i = 0u; i < used.size(); ++i) ic.data[i].Reference(sc.data[used[i]]); ic.SetCardinality(sc.size()); ec.Reset(); ex.Execute(ic, ec); state.stats.host_projection_rows += ic.size(); }
        size_t ep = 0u; for (size_t i = 0u; i < node.expressions.size(); ++i) oc.data[i].Reference(ps[i] >= 0LL ? sc.data[static_cast<idx_t>(ps[i])] : ec.data[ep++]);
        oc.SetCardinality(sc.size()); out_coll.Append(as, oc);
    }
    return true;
}

bool TryExecuteHostProjectionOnCollection(ExecRuntimeState &s, const ExecNode &n, const ColumnDataCollection &ic, const vector<ColumnBinding> &ib, ColumnDataCollection &oc) { return ExecuteHostProjectionOnCollection(s, n, ic, ib, oc); } // ZT-TEMP-ALIAS

bool ExecuteTinyHostProjectionToCollection(ExecRuntimeState &state, const ExecNode &node, const DeviceTable &in, ColumnDataCollection &out_coll) {
    if (IsHostBackedTable(in)) { auto c = GetHostBackedCollection(state, in); return c && ExecuteHostProjectionOnCollection(state, node, *c, in.bindings, out_coll); }
    size_t nt = 0u;
    if (in.has_filter_bitmask || !in.row_count || in.row_count > static_cast<uint64_t>(STANDARD_VECTOR_SIZE) ||
        node.expressions.size() < 16u || IsForcedGpuExprVariant(state.forced_variant) || !ValidateHostProjOutputs(node, out_coll.Types(), &nt) || nt < 8u) return false;
    vector<LogicalType> it, ut; for (size_t i = 0u; i < in.columns.size(); ++i) it.push_back(in.columns[i].logical_type);
    std::unordered_map<idx_t, idx_t> c2s; std::vector<idx_t> used; vector<unique_ptr<Expression>> rew;
    for (size_t i = 0u; i < node.expressions.size(); ++i) { unique_ptr<Expression> cp = node.expressions[i]->Copy(); if (!RewriteExprForHostBatchSchema(cp, in.bindings, it, c2s, used)) return false; rew.push_back(std::move(cp)); }
    for (size_t i = 0u; i < used.size(); ++i) ut.push_back(it[used[i]]);
    DataChunk ic, oc;
    if (!ut.empty()) { ic.Initialize(Allocator::Get(state.exec_ctx.client), ut); for (size_t i = 0u; i < used.size(); ++i) DownloadColumnToVector(in.columns[used[i]], 0ULL, in.row_count, state.device_id, ic.data[i]); }
    ic.SetCardinality(static_cast<idx_t>(in.row_count)); ExpressionExecutor ex(state.exec_ctx.client); for (size_t i = 0u; i < rew.size(); ++i) ex.AddExpression(*rew[i]);
    oc.Initialize(Allocator::Get(state.exec_ctx.client), out_coll.Types()); ex.Execute(ic, oc); state.stats.host_projection_rows += ic.size();
    ColumnDataAppendState as; out_coll.InitializeAppend(as); out_coll.Append(as, oc); return true;
}

DeviceTable ExecuteProjectionNodeWithInput(ExecRuntimeState &state, const ExecNode &node, DeviceTable input) {
    return scan_source_detail::ExecuteUnifiedProjectionNodeWithInput(state, node, std::move(input));
}
} // namespace tenzza
} // namespace duckdb
