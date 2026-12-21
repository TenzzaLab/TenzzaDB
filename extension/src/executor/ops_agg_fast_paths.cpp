// SPDX-License-Identifier: Apache-2.0
// Metadata COUNT(*), resident algebraic CSE ungrouped agg, filtered store COUNT(*), and NDV estimation.
// Strict -std=c++11.

#include "executor/ops_internal.hpp"
#include "planner/fragment_tpch_ops.hpp"
#include "planner/column_type.hpp"
#include "planner/expr_cast_policy.hpp"
#include "abi/ops_dispatch.hpp"
#include "storage/gpu_column_store_loader_internal.hpp"
#include "abi/column_bridge.hpp"
#include "executor/composite_keys.hpp"
#include "executor/expr_eval.hpp"
#include "executor/fragment_executor.hpp"
#include "executor/case_enum_key.hpp"
#include "executor/chunked_varchar_ops.hpp"
#include "executor/ops_agg_ext.hpp"
#include "executor/ops_join_sip.hpp"
#include "executor/ops_scan_limit.hpp"
#include "executor/ops_window_ext.hpp"
#include "executor/ops_pruner_helpers.hpp"
#include "abi/primitives_loader.hpp"
#include "storage/tzdb_cpu_plan.hpp"
#include "storage/tzdb_store.hpp"
#include "storage/tzdb_table_function.hpp"
#include "storage/duckdb_storage_stats.hpp"
#include "storage/row_group_pruner.hpp"
#include "tenzza_storage_api.h"
#include "tenzza_types.h"

#include "duckdb/catalog/catalog_entry/duck_table_entry.hpp"
#include "duckdb/function/table/table_scan.hpp"

#include "duckdb/common/allocator.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/common/exception/conversion_exception.hpp"
#include "duckdb/common/operator/add.hpp"
#include "duckdb/common/operator/multiply.hpp"
#include "duckdb/common/operator/subtract.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/common/types/column/column_data_collection.hpp"
#include "duckdb/common/types/data_chunk.hpp"
#include "duckdb/common/types/decimal.hpp"
#include "duckdb/common/types/hugeint.hpp"
#include "duckdb/execution/expression_executor.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/planner/expression/bound_aggregate_expression.hpp"
#include "duckdb/planner/expression/bound_between_expression.hpp"
#include "duckdb/planner/expression/bound_case_expression.hpp"
#include "duckdb/planner/expression/bound_cast_expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_comparison_expression.hpp"
#include "duckdb/planner/expression/bound_conjunction_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/planner/expression/bound_operator_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"
#include "duckdb/planner/filter/conjunction_filter.hpp"
#include "duckdb/planner/filter/constant_filter.hpp"
#include "duckdb/planner/filter/optional_filter.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#if !defined(_WIN32)
#include <dlfcn.h>
#endif


namespace duckdb {
namespace tenzza {

using namespace ops_detail;

namespace ops_detail {

bool TryTzdbMetadataCountStar(ExecRuntimeState &state, const ExecNode &node,
                              DeviceTable &out_table) {
    if (state.disable_specializations) {
        return false;
    }
    if (!state.forced_variant.empty() && state.forced_variant != "agg.a0_tree_rle") {
        return false;
    }
    if (!node.groups.empty() || node.expressions.size() != 1u || node.children.size() != 1u ||
        !node.children[0]) {
        return false;
    }
    if (node.expressions[0]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) {
        return false;
    }
    const BoundAggregateExpression &agg = node.expressions[0]->Cast<BoundAggregateExpression>();
    const std::string lname = StringUtil::Lower(agg.function.name);
    if (agg.IsDistinct() || agg.filter || (agg.order_bys && !agg.order_bys->orders.empty()) ||
        !(lname == "count_star" || (lname == "count" && agg.children.empty())) ||
        agg.return_type.id() != LogicalTypeId::BIGINT) {
        return false;
    }

    const ExecNode &scan_node = *node.children[0];
    if (scan_node.kind != ExecNodeKind::SEQ_SCAN || !scan_node.bind_data ||
        !scan_node.expressions.empty()) {
        return false;
    }

    std::shared_ptr<TzdbTableHandle> tz = GetTzdbHandleFromBindData(scan_node.bind_data.get());
    if (!tz && scan_node.table_function.name == "seq_scan") {
        auto &bind = scan_node.bind_data->Cast<TableScanBindData>();
        if (bind.table.IsDuckTable()) {
            auto &dt = bind.table.Cast<DuckTableEntry>();
            if (TenzzaIsReadOnlyCheckpointedTable(state.exec_ctx.client, dt)) {
                tz = TzdbRegistry::Instance().FindForDuckTable(state.exec_ctx.client, dt);
            }
        }
    }
    if (!tz) {
        return false;
    }

    uint64_t matched = 0ULL;
    uint32_t pruned_rgs = tz->rg_count();
    if (!scan_node.table_filters || scan_node.table_filters->filters.empty()) {
        matched = tz->total_rows();
    } else if (scan_node.table_filters->filters.size() == 1u) {
        const auto &tf_entry = *scan_node.table_filters->filters.begin();
        if (tf_entry.first >= scan_node.column_ids.size() ||
            scan_node.column_ids[tf_entry.first].IsVirtualColumn()) {
            return false;
        }
        int32_t pred_op = 0;
        int64_t cmp_val = 0LL;
        if (!TenzzaExtractSingleIntFilter(*tf_entry.second, pred_op, cmp_val)) {
            return false;
        }
        RgPredOp rg_op = RG_PRED_UNKNOWN_KEEP;
        if (pred_op == TENZZA_PRED_NE) rg_op = RG_PRED_NE;
        else if (pred_op == TENZZA_PRED_EQ) rg_op = RG_PRED_EQ;
        else if (pred_op == TENZZA_PRED_GT) rg_op = RG_PRED_GT;
        else if (pred_op == TENZZA_PRED_LT) rg_op = RG_PRED_LT;
        if (rg_op == RG_PRED_UNKNOWN_KEEP) {
            return false;
        }
        const idx_t col_idx = scan_node.column_ids[tf_entry.first].GetPrimaryIndex();
        if (col_idx >= tz->num_cols()) {
            return false;
        }
        if (!RowGroupPruner::ComputeFilteredCountTzdb(*tz, col_idx, tz->duckdb_types()[col_idx],
                                                      rg_op, cmp_val, matched, pruned_rgs)) {
            return false;
        }
    } else {
        return false;
    }

    AddStorageRgPruned(static_cast<int64_t>(pruned_rgs));
    SetStorageBackend("tzdb");
    SetStorageIoTransport(IoTransportKindToName(tz->transport_kind()));
    state.RecordVariant("agg.a0_tree_rle", "ungrouped_fixed_aggregate");

    vector<LogicalType> out_types(1u, LogicalType::BIGINT);
    shared_ptr<ColumnDataCollection> one_row =
        make_shared_ptr<ColumnDataCollection>(state.exec_ctx.client, out_types);
    DataChunk ch;
    ch.Initialize(Allocator::Get(state.exec_ctx.client), out_types);
    ch.SetCardinality(1u);
    ch.SetValue(0u, 0u, Value::BIGINT(static_cast<int64_t>(matched)));
    one_row->Append(ch);
    out_table = MakeHostBackedTable(state, one_row, node.output_bindings);
    return true;
}

} // namespace ops_detail

#ifdef TENZZA_PACKED_VARCHAR_130

namespace {

bool CseIsSignedFixedInt(const LogicalType &lt) {
    const LogicalTypeId id = lt.id();
    return id == LogicalTypeId::TINYINT || id == LogicalTypeId::SMALLINT ||
           id == LogicalTypeId::INTEGER || id == LogicalTypeId::BIGINT;
}

bool CseIsFilterFixedType(const LogicalType &lt) {
    const LogicalTypeId id = lt.id();
    return CseIsSignedFixedInt(lt) || id == LogicalTypeId::DATE ||
           id == LogicalTypeId::TIMESTAMP || id == LogicalTypeId::TIMESTAMP_TZ;
}

int CseSignedIntWidthRank(LogicalTypeId id) {
    switch (id) {
    case LogicalTypeId::TINYINT: return 1;
    case LogicalTypeId::SMALLINT: return 2;
    case LogicalTypeId::INTEGER: return 4;
    case LogicalTypeId::BIGINT: return 8;
    case LogicalTypeId::HUGEINT: return 16;
    default: return 0;
    }
}

bool CseValueFitsSignedType(const hugeint_t &v, LogicalTypeId id) {
    switch (id) {
    case LogicalTypeId::TINYINT:
        return v >= Hugeint::Convert(static_cast<int64_t>(std::numeric_limits<int8_t>::min())) &&
               v <= Hugeint::Convert(static_cast<int64_t>(std::numeric_limits<int8_t>::max()));
    case LogicalTypeId::SMALLINT:
        return v >= Hugeint::Convert(static_cast<int64_t>(std::numeric_limits<int16_t>::min())) &&
               v <= Hugeint::Convert(static_cast<int64_t>(std::numeric_limits<int16_t>::max()));
    case LogicalTypeId::INTEGER:
        return v >= Hugeint::Convert(static_cast<int64_t>(std::numeric_limits<int32_t>::min())) &&
               v <= Hugeint::Convert(static_cast<int64_t>(std::numeric_limits<int32_t>::max()));
    case LogicalTypeId::BIGINT:
        return v >= Hugeint::Convert(std::numeric_limits<int64_t>::min()) &&
               v <= Hugeint::Convert(std::numeric_limits<int64_t>::max());
    case LogicalTypeId::HUGEINT:
        return true;
    default:
        return false;
    }
}

bool CseExtractTableFilter(const TableFilter &tf, uint32_t col_id, const LogicalType &col_type,
                           std::vector<TenzzaResAggFilter> &out, int depth) {
    if (depth > 8) return false;
    if (tf.filter_type == TableFilterType::OPTIONAL_FILTER ||
        tf.filter_type == TableFilterType::DYNAMIC_FILTER) {
        return true;
    }
    if (tf.filter_type == TableFilterType::CONJUNCTION_AND) {
        const auto &conj = tf.Cast<ConjunctionAndFilter>();
        for (size_t i = 0u; i < conj.child_filters.size(); ++i) {
            if (!conj.child_filters[i]) continue;
            if (!CseExtractTableFilter(*conj.child_filters[i], col_id, col_type, out, depth + 1)) {
                return false;
            }
        }
        return true;
    }
    if (!CseIsFilterFixedType(col_type)) return false;
    if (tf.filter_type == TableFilterType::IS_NULL ||
        tf.filter_type == TableFilterType::IS_NOT_NULL) {
        TenzzaResAggFilter f;
        f.col_id = col_id;
        f.pred_op = (tf.filter_type == TableFilterType::IS_NULL)
                        ? TENZZA_MA_PRED_IS_NULL
                        : TENZZA_MA_PRED_IS_NOT_NULL;
        f.val = 0LL;
        out.push_back(f);
        return true;
    }
    if (tf.filter_type == TableFilterType::CONSTANT_COMPARISON) {
        const auto &cf = tf.Cast<ConstantFilter>();
        int64_t cv = 0LL;
        if (!TenzzaExtractIntConstant(cf.constant, cv)) return false;
        int32_t op = -1;
        switch (cf.comparison_type) {
        case ExpressionType::COMPARE_EQUAL: op = TENZZA_MA_PRED_EQ; break;
        case ExpressionType::COMPARE_NOTEQUAL: op = TENZZA_MA_PRED_NE; break;
        case ExpressionType::COMPARE_LESSTHAN: op = TENZZA_MA_PRED_LT; break;
        case ExpressionType::COMPARE_LESSTHANOREQUALTO: op = TENZZA_MA_PRED_LE; break;
        case ExpressionType::COMPARE_GREATERTHAN: op = TENZZA_MA_PRED_GT; break;
        case ExpressionType::COMPARE_GREATERTHANOREQUALTO: op = TENZZA_MA_PRED_GE; break;
        default: return false;
        }
        TenzzaResAggFilter f;
        f.col_id = col_id;
        f.pred_op = op;
        f.val = cv;
        out.push_back(f);
        return true;
    }
    return false;
}

} // namespace

namespace ops_detail {

// General algebraic CSE fast path for ungrouped fixed-column aggregates over resident GPU storage.
// Collapses arbitrary numbers of SUM(scale*col + c) / AVG(scale*col + c) / COUNT(col + c) /
// MIN(col + c) / MAX(col + c) / COUNT(*) referencing the same base integer column(s) into ONE
// genuine GPU scan per base column (strictly zero pre-aggregated metadata or result caching).
bool TryResidentAlgebraicCseUngroupedAgg(ExecRuntimeState &state, const ExecNode &node,
                                         DeviceTable &out_table) {
    if (state.disable_specializations) {
        return false;
    }
    if (!state.forced_variant.empty() && state.forced_variant != "agg.a0_tree_rle") {
        return false;
    }
    if (!node.groups.empty() || node.expressions.empty() || node.children.size() != 1u ||
        !node.children[0]) {
        return false;
    }
    const auto *store = NativeEngineBackend::FastGpuColumnStoreAPI();
    if (!store || !HasAggResFixedMultiApi() || !TenzzaGpuStoreEnabled()) {
        return false;
    }

    // Walk down optional PROJECTION / FILTER chain to a SEQ_SCAN over a read-only table.
    std::vector<const ExecNode *> proj_chain;
    std::vector<std::pair<const ExecNode *, size_t>> filter_nodes;
    const ExecNode *cur = node.children[0].get();
    while (cur != nullptr) {
        if (cur->kind == ExecNodeKind::PROJECTION) {
            if (cur->children.size() != 1u || !cur->children[0]) return false;
            proj_chain.push_back(cur);
            cur = cur->children[0].get();
        } else if (cur->kind == ExecNodeKind::FILTER) {
            if (cur->children.size() != 1u || !cur->children[0]) return false;
            filter_nodes.push_back(std::make_pair(cur, proj_chain.size()));
            cur = cur->children[0].get();
        } else {
            break;
        }
    }
    if (!cur || cur->kind != ExecNodeKind::SEQ_SCAN || !cur->bind_data ||
        !cur->expressions.empty()) {
        return false;
    }
    const ExecNode &scan_node = *cur;
    std::shared_ptr<TzdbTableHandle> tz_direct =
        GetTzdbHandleFromBindData(scan_node.bind_data.get());
    DuckTableEntry *dt_ptr = nullptr;
    uint64_t total_rows = 0ULL;
    uint64_t th = 0ULL;
    if (tz_direct) {
        total_rows = tz_direct->total_rows();
        th = tz_direct->table_hash();
    } else if (scan_node.table_function.name == "seq_scan") {
        auto &bind = scan_node.bind_data->Cast<TableScanBindData>();
        if (!bind.table.IsDuckTable()) {
            return false;
        }
        dt_ptr = &bind.table.Cast<DuckTableEntry>();
        if (!TenzzaIsReadOnlyCheckpointedTable(state.exec_ctx.client, *dt_ptr)) {
            return false;
        }
        std::shared_ptr<TzdbTableHandle> companion =
            TzdbRegistry::Instance().FindForDuckTable(state.exec_ctx.client, *dt_ptr);
        if (companion) {
            tz_direct = companion;
            total_rows = tz_direct->total_rows();
            th = tz_direct->table_hash();
        } else {
            total_rows = TenzzaGetTableTotalRows(state.exec_ctx.client, *dt_ptr);
            th = TenzzaGpuTableHash(*dt_ptr);
        }
    } else {
        return false;
    }
    if (total_rows == 0ULL || total_rows > (1ULL << 30)) {
        return false;
    }

    auto resolve_scan_col = [&](const ColumnIndex &ci, StorageIndex &out_si, uint32_t &out_cidx,
                                LogicalType &out_type) -> bool {
        if (ci.IsVirtualColumn() || ci.IsRowIdColumn()) return false;
        if (tz_direct) {
            const uint32_t cidx = static_cast<uint32_t>(ci.GetPrimaryIndex());
            if (cidx >= tz_direct->num_cols()) return false;
            out_si = StorageIndex(cidx);
            out_cidx = cidx;
            out_type = tz_direct->duckdb_types()[cidx];
            return true;
        }
        out_si = TzdbCpuResolveStorageIndex(*dt_ptr, ci);
        out_cidx = static_cast<uint32_t>(out_si.GetPrimaryIndex());
        out_type = dt_ptr->GetColumn(ci.ToLogical()).GetType();
        return true;
    };

    // Build binding & positional slot resolver from SEQ_SCAN up through each PROJECTION layer.
    struct ScanColTarget {
        StorageIndex si;
        uint32_t cidx;
        LogicalType col_type;
        bool valid;
        ScanColTarget() : cidx(0u), valid(false) {}
    };
    std::unordered_map<uint64_t, ScanColTarget> scan_bindings;
    std::vector<ScanColTarget> scan_out_targets(scan_node.output_bindings.size());
    auto bind_key = [](const ColumnBinding &b) -> uint64_t {
        return (static_cast<uint64_t>(b.table_index) << 32u) |
               static_cast<uint64_t>(b.column_index);
    };
    const bool use_proj_ids = !scan_node.projection_ids.empty();
    for (size_t i = 0u; i < scan_node.output_bindings.size(); ++i) {
        const idx_t cid_slot =
            use_proj_ids
                ? ((i < scan_node.projection_ids.size()) ? scan_node.projection_ids[i]
                                                         : scan_node.column_ids.size())
                : static_cast<idx_t>(i);
        if (cid_slot >= scan_node.column_ids.size()) continue;
        ScanColTarget tgt;
        if (!resolve_scan_col(scan_node.column_ids[cid_slot], tgt.si, tgt.cidx, tgt.col_type)) {
            continue;
        }
        tgt.valid = true;
        scan_out_targets[i] = tgt;
        scan_bindings[bind_key(scan_node.output_bindings[i])] = tgt;
    }

    struct ProjExprEntry {
        const Expression *expr;
        size_t next_proj_level;
        ProjExprEntry() : expr(nullptr), next_proj_level(0u) {}
        ProjExprEntry(const Expression *e, size_t lvl) : expr(e), next_proj_level(lvl) {}
    };
    std::unordered_map<uint64_t, ProjExprEntry> proj_expr_map;
    for (size_t p = proj_chain.size(); p > 0u; --p) {
        const size_t level = p - 1u;
        const ExecNode *pn = proj_chain[level];
        if (pn->output_bindings.size() != pn->expressions.size()) return false;
        for (size_t i = 0u; i < pn->output_bindings.size(); ++i) {
            proj_expr_map[bind_key(pn->output_bindings[i])] =
                ProjExprEntry(pn->expressions[i].get(), level + 1u);
        }
    }

    // Recursive affine expression parser: resolves `expr` to `scale * base_col + offset`.
    struct AffineRef {
        bool has_col;
        ScanColTarget col;
        int64_t scale;
        int64_t offset;
        LogicalTypeId narrowest_arith_type;
        bool has_arith;
        AffineRef()
            : has_col(false),
              scale(0LL),
              offset(0LL),
              narrowest_arith_type(LogicalTypeId::HUGEINT),
              has_arith(false) {}
    };

    auto update_narrowest = [](LogicalTypeId cur_t, LogicalTypeId cand_t) -> LogicalTypeId {
        const int r_cur = CseSignedIntWidthRank(cur_t);
        const int r_cand = CseSignedIntWidthRank(cand_t);
        if (r_cand > 0 && (r_cur == 0 || r_cand < r_cur)) {
            return cand_t;
        }
        return cur_t;
    };

    std::function<bool(const Expression &, size_t, AffineRef &, int)> parse_affine =
        [&](const Expression &e, size_t proj_level, AffineRef &out, int depth) -> bool {
        if (depth > 16) return false;
        const ExpressionClass cls = e.GetExpressionClass();
        if (cls == ExpressionClass::BOUND_CONSTANT) {
            const auto &ce = e.Cast<BoundConstantExpression>();
            int64_t cv = 0LL;
            if (!TenzzaExtractIntConstant(ce.value, cv)) return false;
            out.has_col = false;
            out.scale = 0LL;
            out.offset = cv;
            return true;
        }
        if (cls == ExpressionClass::BOUND_REF) {
            const auto &br = e.Cast<BoundReferenceExpression>();
            if (proj_level < proj_chain.size()) {
                const ExecNode *pn = proj_chain[proj_level];
                if (br.index >= pn->expressions.size() || !pn->expressions[br.index]) {
                    return false;
                }
                return parse_affine(*pn->expressions[br.index], proj_level + 1u, out, depth + 1);
            }
            if (br.index >= scan_out_targets.size() || !scan_out_targets[br.index].valid) {
                return false;
            }
            const ScanColTarget &tgt = scan_out_targets[br.index];
            if (!CseIsFilterFixedType(tgt.col_type)) return false;
            out.has_col = true;
            out.col = tgt;
            out.scale = 1LL;
            out.offset = 0LL;
            return true;
        }
        if (cls == ExpressionClass::BOUND_COLUMN_REF) {
            const auto &cr = e.Cast<BoundColumnRefExpression>();
            if (cr.depth != 0) return false;
            const uint64_t bk = bind_key(cr.binding);
            auto pit = proj_expr_map.find(bk);
            if (pit != proj_expr_map.end() && pit->second.expr != nullptr) {
                return parse_affine(*pit->second.expr, pit->second.next_proj_level, out, depth + 1);
            }
            auto sit = scan_bindings.find(bk);
            if (sit == scan_bindings.end()) return false;
            if (!CseIsFilterFixedType(sit->second.col_type)) return false;
            out.has_col = true;
            out.col = sit->second;
            out.scale = 1LL;
            out.offset = 0LL;
            return true;
        }
        if (cls == ExpressionClass::BOUND_CAST) {
            const auto &ca = e.Cast<BoundCastExpression>();
            if (ca.try_cast || !ca.child) return false;
            const int src_r = CseSignedIntWidthRank(ca.child->return_type.id());
            const int dst_r = CseSignedIntWidthRank(ca.return_type.id());
            if (src_r == 0 || dst_r < src_r) return false;
            return parse_affine(*ca.child, proj_level, out, depth + 1);
        }
        if (cls == ExpressionClass::BOUND_FUNCTION) {
            const auto &fn = e.Cast<BoundFunctionExpression>();
            const std::string lname = StringUtil::Lower(fn.function.name);
            if (fn.children.size() != 2u || !fn.children[0] || !fn.children[1]) return false;
            if (CseSignedIntWidthRank(fn.return_type.id()) == 0) return false;
            AffineRef lhs, rhs;
            if (!parse_affine(*fn.children[0], proj_level, lhs, depth + 1) ||
                !parse_affine(*fn.children[1], proj_level, rhs, depth + 1)) {
                return false;
            }
            const bool is_add = (lname == "+" || lname == "add");
            const bool is_sub = (lname == "-" || lname == "subtract");
            const bool is_mul = (lname == "*" || lname == "multiply");
            if (!is_add && !is_sub && !is_mul) return false;

            if (is_add || is_sub) {
                if (lhs.has_col && rhs.has_col) return false;
                if (!lhs.has_col && !rhs.has_col) return false;
                if (lhs.has_col) {
                    if (!CseIsSignedFixedInt(lhs.col.col_type)) return false;
                    int64_t new_off = 0LL;
                    if (is_add) {
                        if (!TryAddOperator::Operation(lhs.offset, rhs.offset, new_off)) return false;
                    } else {
                        if (!TrySubtractOperator::Operation(lhs.offset, rhs.offset, new_off))
                            return false;
                    }
                    out = lhs;
                    out.offset = new_off;
                    out.has_arith = true;
                    out.narrowest_arith_type =
                        update_narrowest(lhs.narrowest_arith_type, fn.return_type.id());
                    return true;
                } else {
                    if (!CseIsSignedFixedInt(rhs.col.col_type)) return false;
                    int64_t new_scale = rhs.scale;
                    int64_t new_off = 0LL;
                    if (is_add) {
                        if (!TryAddOperator::Operation(lhs.offset, rhs.offset, new_off)) return false;
                    } else {
                        if (!TryMultiplyOperator::Operation(rhs.scale, static_cast<int64_t>(-1),
                                                            new_scale) ||
                            !TrySubtractOperator::Operation(lhs.offset, rhs.offset, new_off)) {
                            return false;
                        }
                    }
                    out = rhs;
                    out.scale = new_scale;
                    out.offset = new_off;
                    out.has_arith = true;
                    out.narrowest_arith_type =
                        update_narrowest(rhs.narrowest_arith_type, fn.return_type.id());
                    return true;
                }
            } else {
                // Multiplication: exactly one side is constant, the other is affine over a column.
                if (lhs.has_col == rhs.has_col) return false;
                const AffineRef &col_side = lhs.has_col ? lhs : rhs;
                const int64_t mul_c = lhs.has_col ? rhs.offset : lhs.offset;
                if (!CseIsSignedFixedInt(col_side.col.col_type)) return false;
                int64_t new_scale = 0LL;
                int64_t new_off = 0LL;
                if (!TryMultiplyOperator::Operation(col_side.scale, mul_c, new_scale) ||
                    !TryMultiplyOperator::Operation(col_side.offset, mul_c, new_off)) {
                    return false;
                }
                out = col_side;
                out.scale = new_scale;
                out.offset = new_off;
                out.has_arith = true;
                out.narrowest_arith_type =
                    update_narrowest(col_side.narrowest_arith_type, fn.return_type.id());
                return true;
            }
        }
        return false;
    };

    // Parse filters from SEQ_SCAN table_filters and any stacked FILTER nodes.
    std::vector<TenzzaResAggFilter> ma_filters;
    std::vector<GpuFixedCompColSpec> req_cols;
    std::unordered_map<uint32_t, bool> req_seen;
    auto add_req_col = [&](const StorageIndex &si, const LogicalType &lt) {
        const uint32_t cidx = static_cast<uint32_t>(si.GetPrimaryIndex());
        if (req_seen.find(cidx) == req_seen.end()) {
            req_seen[cidx] = true;
            req_cols.push_back(GpuFixedCompColSpec(si, lt));
        }
    };

    if (scan_node.table_filters && !scan_node.table_filters->filters.empty()) {
        for (auto it = scan_node.table_filters->filters.begin();
             it != scan_node.table_filters->filters.end(); ++it) {
            if (!it->second) continue;
            const idx_t tf_slot = it->first;
            if (tf_slot >= scan_node.column_ids.size() ||
                scan_node.column_ids[tf_slot].IsVirtualColumn()) {
                return false;
            }
            StorageIndex fsi;
            uint32_t fcidx = 0u;
            LogicalType ftype;
            if (!resolve_scan_col(scan_node.column_ids[tf_slot], fsi, fcidx, ftype)) {
                return false;
            }
            const size_t prev_filters = ma_filters.size();
            if (!CseExtractTableFilter(*it->second, fcidx, ftype, ma_filters, 0)) {
                return false;
            }
            if (ma_filters.size() > prev_filters) {
                add_req_col(fsi, ftype);
            }
        }
    }

    std::function<bool(const Expression &, size_t, int)> parse_filter_expr =
        [&](const Expression &e, size_t proj_level, int depth) -> bool {
        if (depth > 8) return false;
        const ExpressionClass cls = e.GetExpressionClass();
        if (cls == ExpressionClass::BOUND_CONJUNCTION) {
            const auto &conj = e.Cast<BoundConjunctionExpression>();
            if (conj.type != ExpressionType::CONJUNCTION_AND) return false;
            for (size_t i = 0u; i < conj.children.size(); ++i) {
                if (!conj.children[i] ||
                    !parse_filter_expr(*conj.children[i], proj_level, depth + 1)) {
                    return false;
                }
            }
            return true;
        }
        if (cls == ExpressionClass::BOUND_OPERATOR) {
            const auto &op = e.Cast<BoundOperatorExpression>();
            if ((op.type == ExpressionType::OPERATOR_IS_NULL ||
                 op.type == ExpressionType::OPERATOR_IS_NOT_NULL) &&
                op.children.size() == 1u && op.children[0]) {
                AffineRef ar;
                if (!parse_affine(*op.children[0], proj_level, ar, 0) || !ar.has_col ||
                    ar.has_arith) {
                    return false;
                }
                TenzzaResAggFilter f;
                f.col_id = ar.col.cidx;
                f.pred_op = (op.type == ExpressionType::OPERATOR_IS_NULL)
                                ? TENZZA_MA_PRED_IS_NULL
                                : TENZZA_MA_PRED_IS_NOT_NULL;
                f.val = 0LL;
                ma_filters.push_back(f);
                add_req_col(ar.col.si, ar.col.col_type);
                return true;
            }
            return false;
        }
        if (cls == ExpressionClass::BOUND_COMPARISON) {
            const auto &cmp = e.Cast<BoundComparisonExpression>();
            if (!cmp.left || !cmp.right) return false;
            AffineRef lr, rr;
            if (!parse_affine(*cmp.left, proj_level, lr, 0) ||
                !parse_affine(*cmp.right, proj_level, rr, 0)) {
                return false;
            }
            if (lr.has_col == rr.has_col) return false;
            const bool col_on_left = lr.has_col;
            const AffineRef &col_r = col_on_left ? lr : rr;
            const int64_t cv = col_on_left ? rr.offset : lr.offset;
            if (col_r.has_arith || col_r.scale != 1LL || col_r.offset != 0LL) return false;
            ExpressionType et = cmp.type;
            if (!col_on_left) {
                switch (et) {
                case ExpressionType::COMPARE_LESSTHAN: et = ExpressionType::COMPARE_GREATERTHAN; break;
                case ExpressionType::COMPARE_LESSTHANOREQUALTO: et = ExpressionType::COMPARE_GREATERTHANOREQUALTO; break;
                case ExpressionType::COMPARE_GREATERTHAN: et = ExpressionType::COMPARE_LESSTHAN; break;
                case ExpressionType::COMPARE_GREATERTHANOREQUALTO: et = ExpressionType::COMPARE_LESSTHANOREQUALTO; break;
                default: break;
                }
            }
            int32_t op = -1;
            switch (et) {
            case ExpressionType::COMPARE_EQUAL: op = TENZZA_MA_PRED_EQ; break;
            case ExpressionType::COMPARE_NOTEQUAL: op = TENZZA_MA_PRED_NE; break;
            case ExpressionType::COMPARE_LESSTHAN: op = TENZZA_MA_PRED_LT; break;
            case ExpressionType::COMPARE_LESSTHANOREQUALTO: op = TENZZA_MA_PRED_LE; break;
            case ExpressionType::COMPARE_GREATERTHAN: op = TENZZA_MA_PRED_GT; break;
            case ExpressionType::COMPARE_GREATERTHANOREQUALTO: op = TENZZA_MA_PRED_GE; break;
            default: return false;
            }
            TenzzaResAggFilter f;
            f.col_id = col_r.col.cidx;
            f.pred_op = op;
            f.val = cv;
            ma_filters.push_back(f);
            add_req_col(col_r.col.si, col_r.col.col_type);
            return true;
        }
        return false;
    };

    for (size_t fi = 0u; fi < filter_nodes.size(); ++fi) {
        const ExecNode *fn = filter_nodes[fi].first;
        const size_t flvl = filter_nodes[fi].second;
        for (size_t ei = 0u; ei < fn->expressions.size(); ++ei) {
            if (!fn->expressions[ei] || !parse_filter_expr(*fn->expressions[ei], flvl, 0)) {
                return false;
            }
        }
    }
    if (static_cast<int32_t>(ma_filters.size()) > TENZZA_RES_MULTI_AGG_MAX_FILTERS) {
        return false;
    }

    // Parse all N ungrouped aggregates and deduplicate by distinct base column.
    enum CseAggKind { CSE_COUNT_STAR, CSE_COUNT_VAL, CSE_SUM, CSE_AVG, CSE_MIN, CSE_MAX };
    struct CseOutAgg {
        CseAggKind kind;
        size_t base_col_slot;
        int64_t scale;
        int64_t offset;
        LogicalType return_type;
        LogicalTypeId narrowest_arith_type;
        bool check_arith_overflow;
        CseOutAgg()
            : kind(CSE_COUNT_STAR),
              base_col_slot(0u),
              scale(1LL),
              offset(0LL),
              narrowest_arith_type(LogicalTypeId::HUGEINT),
              check_arith_overflow(false) {}
    };
    struct CseBaseColState {
        ScanColTarget col;
        bool need_sum_cnt;
        bool need_min;
        bool need_max;
        hugeint_t sum128;
        int64_t count;
        int64_t min_val;
        int64_t max_val;
        CseBaseColState()
            : need_sum_cnt(false),
              need_min(false),
              need_max(false),
              sum128(0),
              count(0LL),
              min_val(0LL),
              max_val(0LL) {}
    };

    std::vector<CseOutAgg> out_aggs;
    out_aggs.reserve(node.expressions.size());
    std::vector<CseBaseColState> base_cols;
    std::unordered_map<uint32_t, size_t> cidx_to_base;
    bool need_count_star = false;

    auto get_base_slot = [&](const ScanColTarget &t) -> size_t {
        auto it = cidx_to_base.find(t.cidx);
        if (it != cidx_to_base.end()) return it->second;
        const size_t slot = base_cols.size();
        CseBaseColState bs;
        bs.col = t;
        base_cols.push_back(bs);
        cidx_to_base[t.cidx] = slot;
        add_req_col(t.si, t.col_type);
        return slot;
    };

    for (size_t a = 0u; a < node.expressions.size(); ++a) {
        if (!node.expressions[a] ||
            node.expressions[a]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) {
            return false;
        }
        const BoundAggregateExpression &agg = node.expressions[a]->Cast<BoundAggregateExpression>();
        if (agg.IsDistinct() || agg.filter || (agg.order_bys && !agg.order_bys->orders.empty())) {
            return false;
        }
        const std::string lname = StringUtil::Lower(agg.function.name);
        CseOutAgg oa;
        oa.return_type = agg.return_type;
        if (lname == "count_star" || (lname == "count" && agg.children.empty())) {
            if (agg.return_type.id() != LogicalTypeId::BIGINT) return false;
            oa.kind = CSE_COUNT_STAR;
            need_count_star = true;
            out_aggs.push_back(oa);
            continue;
        }
        if (agg.children.size() != 1u || !agg.children[0]) return false;
        AffineRef ar;
        if (!parse_affine(*agg.children[0], 0u, ar, 0) || !ar.has_col) return false;

        const size_t bslot = get_base_slot(ar.col);
        oa.base_col_slot = bslot;
        oa.scale = ar.scale;
        oa.offset = ar.offset;
        oa.narrowest_arith_type = ar.narrowest_arith_type;
        oa.check_arith_overflow = ar.has_arith;

        if (lname == "count") {
            if (agg.return_type.id() != LogicalTypeId::BIGINT) return false;
            oa.kind = CSE_COUNT_VAL;
            base_cols[bslot].need_sum_cnt = true;
        } else if (lname == "sum" || lname == "sum_no_overflow") {
            if (!CseIsSignedFixedInt(ar.col.col_type) ||
                (agg.return_type.id() != LogicalTypeId::HUGEINT &&
                 agg.return_type.id() != LogicalTypeId::BIGINT)) {
                return false;
            }
            oa.kind = CSE_SUM;
            base_cols[bslot].need_sum_cnt = true;
        } else if (lname == "avg") {
            if (!CseIsSignedFixedInt(ar.col.col_type) ||
                agg.return_type.id() != LogicalTypeId::DOUBLE) {
                return false;
            }
            oa.kind = CSE_AVG;
            base_cols[bslot].need_sum_cnt = true;
        } else if (lname == "min" || lname == "max") {
            if (ar.scale != 1LL) return false;
            if (ar.offset != 0LL && !CseIsSignedFixedInt(ar.col.col_type)) return false;
            if (!CseIsFilterFixedType(agg.return_type)) return false;
            oa.kind = (lname == "min") ? CSE_MIN : CSE_MAX;
            if (oa.kind == CSE_MIN) base_cols[bslot].need_min = true;
            else base_cols[bslot].need_max = true;
        } else {
            return false;
        }
        if (oa.check_arith_overflow) {
            base_cols[bslot].need_min = true;
            base_cols[bslot].need_max = true;
        }
        out_aggs.push_back(oa);
    }

    if (base_cols.empty() && !need_count_star) {
        return false;
    }
    // Only dispatch here when at least one base column or filter is resident/loadable; avoid
    // interfering with pure COUNT(*) (handled by TryTzdbMetadataCountStar or standard scan).
    if (req_cols.empty()) {
        return false;
    }

    // Under selective filters on `.tzdb`, avoid eagerly uploading cold secondary aggregate columns
    // when VRAM is tight — defer to staged ZoneMap filter + selective `.tzdb` fetch instead.
    if (tz_direct && !ma_filters.empty() && !base_cols.empty()) {
        std::unordered_set<uint32_t> filter_cids;
        for (size_t fi = 0u; fi < ma_filters.size(); ++fi) {
            filter_cids.insert(ma_filters[fi].col_id);
        }
        const uint64_t budget_bytes = EstimateCoordinatedStoreBudgetBytes();
        uint64_t cur_resident = 0ULL;
        if (store->get_storage_stats != nullptr) {
            TenzzaStorageStats st;
            std::memset(&st, 0, sizeof(st));
            if (store->get_storage_stats(&st) == 0) {
                cur_resident = st.resident_bytes;
            }
        } else if (store->resident_bytes != nullptr) {
            cur_resident = store->resident_bytes();
        }
        uint64_t total_cold_bytes = 0ULL;
        bool has_cold_secondary = false;
        for (size_t bi = 0u; bi < base_cols.size(); ++bi) {
            const uint32_t bcid = base_cols[bi].col.cidx;
            const TenzzaColKey ck{th, total_rows, bcid, 0u};
            TenzzaColumnStorageKind sk = TENZZA_STORAGE_FLAT;
            if (MapStoreLayoutToStorageKind(store->has_col(ck), false, sk)) {
                continue;
            }
            if (filter_cids.find(bcid) == filter_cids.end()) {
                has_cold_secondary = true;
            }
            StoreColSpec sp;
            sp.cidx = bcid;
            sp.is_row_id = false;
            sp.is_varchar = false;
            const uint64_t est_b = EstimateTzdbFullColGpuBytes(*tz_direct, sp);
            if (est_b <= std::numeric_limits<uint64_t>::max() - total_cold_bytes) {
                total_cold_bytes += est_b;
            } else {
                total_cold_bytes = std::numeric_limits<uint64_t>::max();
            }
        }
        if (has_cold_secondary &&
            (IsVramTightForColdCol(cur_resident, total_cold_bytes, budget_bytes) ||
             (budget_bytes > 0ULL && cur_resident >= (budget_bytes * 3ULL) / 4ULL))) {
            return false;
        }
    }

    if (tz_direct) {
        for (size_t i = 0u; i < req_cols.size(); ++i) {
            if (!EnsureGpuTzdbFixedCompColumn(
                    *tz_direct, th, static_cast<uint32_t>(req_cols[i].col_idx.GetPrimaryIndex()),
                    store)) {
                return false;
            }
        }
    } else if (req_cols.size() == 1u) {
        if (!EnsureGpuFixedCompColumn(state.exec_ctx.client, *dt_ptr, th, total_rows,
                                      req_cols[0].col_idx, req_cols[0].col_type, store)) {
            return false;
        }
    } else {
        if (!EnsureGpuFixedCompColumns(state.exec_ctx.client, *dt_ptr, th, total_rows, req_cols,
                                       store)) {
            return false;
        }
    }

    // Build deduplicated GPU aggregate specs (at most 3 slots per distinct base column instead of N).
    struct GpuAggJob {
        TenzzaResAggSpec spec;
        int kind_tag; // 0=count_star, 1=sum_cnt, 2=min, 3=max
        size_t base_slot;
    };
    std::vector<GpuAggJob> gpu_jobs;
    if (need_count_star) {
        GpuAggJob j;
        std::memset(&j.spec, 0, sizeof(j.spec));
        j.spec.kind = TENZZA_MA_AGG_COUNT_STAR;
        j.spec.col_id = TENZZA_NO_COL;
        j.kind_tag = 0;
        j.base_slot = 0u;
        gpu_jobs.push_back(j);
    }
    for (size_t b = 0u; b < base_cols.size(); ++b) {
        if (base_cols[b].need_sum_cnt) {
            GpuAggJob j;
            std::memset(&j.spec, 0, sizeof(j.spec));
            j.spec.kind = CseIsSignedFixedInt(base_cols[b].col.col_type)
                              ? TENZZA_MA_AGG_SUM_I64
                              : TENZZA_MA_AGG_COUNT_NONNULL;
            j.spec.col_id = base_cols[b].col.cidx;
            j.kind_tag = 1;
            j.base_slot = b;
            gpu_jobs.push_back(j);
        }
        if (base_cols[b].need_min) {
            GpuAggJob j;
            std::memset(&j.spec, 0, sizeof(j.spec));
            j.spec.kind = TENZZA_MA_AGG_MIN_I64;
            j.spec.col_id = base_cols[b].col.cidx;
            j.spec.aux_op = TENZZA_MA_KEY_IDENTITY;
            j.kind_tag = 2;
            j.base_slot = b;
            gpu_jobs.push_back(j);
        }
        if (base_cols[b].need_max) {
            GpuAggJob j;
            std::memset(&j.spec, 0, sizeof(j.spec));
            j.spec.kind = TENZZA_MA_AGG_MAX_I64;
            j.spec.col_id = base_cols[b].col.cidx;
            j.spec.aux_op = TENZZA_MA_KEY_IDENTITY;
            j.kind_tag = 3;
            j.base_slot = b;
            gpu_jobs.push_back(j);
        }
    }

    int64_t matched_rows = 0LL;
    static const size_t kMaxBatchAggs =
        static_cast<size_t>(TENZZA_RES_MULTI_AGG_MAX_AGGS);
    for (size_t off = 0u; off < gpu_jobs.size(); off += kMaxBatchAggs) {
        const size_t bn = std::min<size_t>(kMaxBatchAggs, gpu_jobs.size() - off);
        TenzzaResAggSpec batch_specs[TENZZA_RES_MULTI_AGG_MAX_AGGS];
        uint64_t out_lo[TENZZA_RES_MULTI_AGG_MAX_AGGS] = {0};
        int64_t out_hi[TENZZA_RES_MULTI_AGG_MAX_AGGS] = {0};
        int64_t out_cnt[TENZZA_RES_MULTI_AGG_MAX_AGGS] = {0};
        for (size_t i = 0u; i < bn; ++i) {
            batch_specs[i] = gpu_jobs[off + i].spec;
        }
        int out_groups = 0;
        const int rc = DispatchAggResFixedMulti(
            th, total_rows, ma_filters.empty() ? nullptr : ma_filters.data(),
            static_cast<int>(ma_filters.size()), nullptr, 0, batch_specs, static_cast<int>(bn),
            nullptr, nullptr, out_lo, out_hi, out_cnt, 1, &out_groups);
        if (rc != 0 || out_groups != 1) {
            return false;
        }
        state.RecordKernelLaunch(1ULL);
        for (size_t i = 0u; i < bn; ++i) {
            const GpuAggJob &j = gpu_jobs[off + i];
            if (j.kind_tag == 0) {
                matched_rows = out_cnt[i];
            } else if (j.kind_tag == 1) {
                base_cols[j.base_slot].sum128.lower = out_lo[i];
                base_cols[j.base_slot].sum128.upper = out_hi[i];
                base_cols[j.base_slot].count = out_cnt[i];
            } else if (j.kind_tag == 2) {
                int64_t mv = 0LL;
                std::memcpy(&mv, &out_lo[i], sizeof(int64_t));
                base_cols[j.base_slot].min_val = mv;
                if (!base_cols[j.base_slot].need_sum_cnt) {
                    base_cols[j.base_slot].count = out_cnt[i];
                }
            } else if (j.kind_tag == 3) {
                int64_t xv = 0LL;
                std::memcpy(&xv, &out_lo[i], sizeof(int64_t));
                base_cols[j.base_slot].max_val = xv;
                if (!base_cols[j.base_slot].need_sum_cnt) {
                    base_cols[j.base_slot].count = out_cnt[i];
                }
            }
        }
    }

    // Derive all N SQL aggregate outputs in exact 128-bit arithmetic with strict overflow & NULL
    // verification.
    vector<Value> final_vals;
    final_vals.reserve(out_aggs.size());
    for (size_t a = 0u; a < out_aggs.size(); ++a) {
        const CseOutAgg &oa = out_aggs[a];
        if (oa.kind == CSE_COUNT_STAR) {
            final_vals.push_back(Value::BIGINT(matched_rows));
            continue;
        }
        const CseBaseColState &bs = base_cols[oa.base_col_slot];
        if (bs.count > 0LL && oa.check_arith_overflow) {
            hugeint_t lo_v, hi_v;
            if (!Hugeint::TryMultiply(Hugeint::Convert(oa.scale), Hugeint::Convert(bs.min_val),
                                      lo_v) ||
                !Hugeint::TryAddInPlace(lo_v, Hugeint::Convert(oa.offset)) ||
                !Hugeint::TryMultiply(Hugeint::Convert(oa.scale), Hugeint::Convert(bs.max_val),
                                      hi_v) ||
                !Hugeint::TryAddInPlace(hi_v, Hugeint::Convert(oa.offset)) ||
                !CseValueFitsSignedType(lo_v, oa.narrowest_arith_type) ||
                !CseValueFitsSignedType(hi_v, oa.narrowest_arith_type)) {
                return false;
            }
        }

        if (oa.kind == CSE_COUNT_VAL) {
            final_vals.push_back(Value::BIGINT(bs.count));
            continue;
        }
        if (bs.count == 0LL) {
            final_vals.push_back(Value(oa.return_type));
            continue;
        }
        if (oa.kind == CSE_SUM || oa.kind == CSE_AVG) {
            hugeint_t scaled_sum;
            hugeint_t off_term;
            if (!Hugeint::TryMultiply(Hugeint::Convert(oa.scale), bs.sum128, scaled_sum) ||
                !Hugeint::TryMultiply(Hugeint::Convert(oa.offset), Hugeint::Convert(bs.count),
                                      off_term) ||
                !Hugeint::TryAddInPlace(scaled_sum, off_term)) {
                return false;
            }
            if (oa.kind == CSE_SUM) {
                if (oa.return_type.id() == LogicalTypeId::BIGINT) {
                    int64_t v64 = 0LL;
                    if (!Hugeint::TryCast<int64_t>(scaled_sum, v64)) {
                        return false;
                    }
                    final_vals.push_back(Value::BIGINT(v64));
                } else {
                    final_vals.push_back(Value::HUGEINT(scaled_sum));
                }
            } else {
                const double avg_v =
                    Hugeint::Cast<double>(scaled_sum) / static_cast<double>(bs.count);
                final_vals.push_back(Value::DOUBLE(avg_v));
            }
        } else {
            const int64_t raw_ext = (oa.kind == CSE_MIN) ? bs.min_val : bs.max_val;
            int64_t shifted = raw_ext;
            if (oa.offset != 0LL && !TryAddOperator::Operation(raw_ext, oa.offset, shifted)) {
                return false;
            }
            switch (oa.return_type.id()) {
            case LogicalTypeId::TINYINT:
                final_vals.push_back(Value::TINYINT(NumericCast<int8_t>(shifted)));
                break;
            case LogicalTypeId::SMALLINT:
                final_vals.push_back(Value::SMALLINT(NumericCast<int16_t>(shifted)));
                break;
            case LogicalTypeId::INTEGER:
                final_vals.push_back(Value::INTEGER(NumericCast<int32_t>(shifted)));
                break;
            case LogicalTypeId::BIGINT:
                final_vals.push_back(Value::BIGINT(shifted));
                break;
            case LogicalTypeId::DATE:
                final_vals.push_back(Value::DATE(date_t(NumericCast<int32_t>(shifted))));
                break;
            case LogicalTypeId::TIMESTAMP:
                final_vals.push_back(Value::TIMESTAMP(timestamp_t(shifted)));
                break;
            case LogicalTypeId::TIMESTAMP_TZ:
                final_vals.push_back(Value::TIMESTAMPTZ(timestamp_tz_t(shifted)));
                break;
            default:
                return false;
            }
        }
    }

    if (tz_direct) {
        SetStorageBackend("tzdb");
        SetStorageIoTransport(IoTransportKindToName(tz_direct->transport_kind()));
    }
    state.RecordVariant("agg.a0_tree_rle", "ungrouped_fixed_aggregate");
    shared_ptr<ColumnDataCollection> one_row =
        make_shared_ptr<ColumnDataCollection>(state.exec_ctx.client, node.output_types);
    DataChunk ch;
    ch.Initialize(Allocator::Get(state.exec_ctx.client), node.output_types);
    ch.SetCardinality(1u);
    for (size_t a = 0u; a < final_vals.size(); ++a) {
        ch.SetValue(a, 0u, final_vals[a]);
    }
    one_row->Append(ch);
    out_table = MakeHostBackedTable(state, one_row, node.output_bindings);
    return true;
}

} // namespace ops_detail

namespace {

bool RewriteColRefToRef0InPlace(unique_ptr<Expression> &expr_ptr,
                                const std::unordered_set<uint64_t> &allowed_bindings,
                                const LogicalType &col_type) {
    if (!expr_ptr) {
        return false;
    }
    const ExpressionClass cls = expr_ptr->GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COLUMN_REF) {
        const BoundColumnRefExpression &cr = expr_ptr->Cast<BoundColumnRefExpression>();
        if (cr.depth != 0 || allowed_bindings.find(PackBindingKey(cr.binding)) == allowed_bindings.end()) {
            return false;
        }
        expr_ptr = make_uniq<BoundReferenceExpression>(col_type, 0);
        return true;
    }
    if (cls == ExpressionClass::BOUND_REF) {
        return false;
    }
    if (cls == ExpressionClass::BOUND_SUBQUERY || cls == ExpressionClass::BOUND_LAMBDA ||
        cls == ExpressionClass::BOUND_LAMBDA_REF || cls == ExpressionClass::BOUND_PARAMETER) {
        return false;
    }
    bool ok = true;
    ExpressionIterator::EnumerateChildren(*expr_ptr, [&](unique_ptr<Expression> &child) {
        if (ok && child && !RewriteColRefToRef0InPlace(child, allowed_bindings, col_type)) {
            ok = false;
        }
    });
    return ok;
}

bool IsDirectRef0(const Expression &expr) {
    return expr.GetExpressionClass() == ExpressionClass::BOUND_REF &&
           expr.Cast<BoundReferenceExpression>().index == 0;
}

bool IsConstEmptyVarchar(const Expression &expr) {
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) {
        return false;
    }
    const BoundConstantExpression &ce = expr.Cast<BoundConstantExpression>();
    return !ce.value.IsNull() && ce.value.type().id() == LogicalTypeId::VARCHAR &&
           StringValue::Get(ce.value).empty();
}

} // namespace

namespace ops_detail {

// Inspects all scan table_filters, scan residual expressions, and optional stacked FILTER
// expressions. Succeeds iff every predicate references ONLY one VARCHAR base column (matching
// `required_cidx_or_null` if provided) and decomposes into optional `col <> ''` and/or at most
// one S1 string predicate (LIKE/ILIKE/CONTAINS/PREFIX/SUFFIX/EQ/NEQ/LT/LE/GT/GE).
bool TryExtractSingleVarcharS1Filter(const StoreScanSource &src, const ExecNode &scan_node,
                                     const ExecNode *mid_filter_or_null,
                                     const std::vector<StoreColSpec> &scan_out_specs,
                                     const StoreColSpec *required_col_or_null,
                                     bool allow_order_ops,
                                     SingleVarcharS1FilterInfo &out) {
    out = SingleVarcharS1FilterInfo();
    if (required_col_or_null != nullptr) {
        if (!required_col_or_null->is_varchar || required_col_or_null->is_row_id) {
            return false;
        }
        out.has_col = true;
        out.col_spec = *required_col_or_null;
    }

    auto bind_col = [&](const StoreColSpec &sp) -> bool {
        if (!sp.is_varchar || sp.is_row_id) {
            return false;
        }
        if (!out.has_col) {
            out.has_col = true;
            out.col_spec = sp;
            return true;
        }
        return out.col_spec.cidx == sp.cidx;
    };

    const bool pushdown_proj = scan_node.table_function.projection_pushdown;
    vector<unique_ptr<Expression>> raw_preds;

    // 1. Pushed TableFilterSet
    if (scan_node.table_filters && !scan_node.table_filters->filters.empty()) {
        for (auto it = scan_node.table_filters->filters.begin();
             it != scan_node.table_filters->filters.end(); ++it) {
            if (!it->second || IsTableFilterNoOpOptional(*it->second, 0)) {
                continue;
            }
            if (!IsTableFilterGpuExprSafe(*it->second, 0)) {
                return false;
            }
            const idx_t rel_col = it->first;
            if (rel_col >= scan_node.column_ids.size()) {
                return false;
            }
            StoreColSpec sp;
            if (!TryResolveStoreColSpec(src, scan_node.column_ids[rel_col], sp) || !bind_col(sp)) {
                return false;
            }
            unique_ptr<Expression> ref0 = make_uniq<BoundReferenceExpression>(sp.logical_type, 0);
            bool tf_noop = false;
            unique_ptr<Expression> fexpr =
                TableFilterToGpuExpression(*it->second, *ref0, 0, tf_noop);
            if (tf_noop) {
                continue;
            }
            if (!fexpr) {
                return false;
            }
            raw_preds.push_back(std::move(fexpr));
        }
    }

    // 2. Scan residual expressions (BoundReferenceExpression -> scan output)
    if (!scan_node.expressions.empty()) {
        std::unordered_set<uint64_t> dummy_b;
        std::unordered_set<idx_t> ref_idxs;
        bool bad = false;
        for (size_t i = 0u; i < scan_node.expressions.size(); ++i) {
            if (!scan_node.expressions[i] ||
                !CollectExprRefsRecursive(*scan_node.expressions[i], dummy_b, ref_idxs, bad) ||
                bad || !dummy_b.empty()) {
                return false;
            }
        }
        std::unordered_map<idx_t, idx_t> remap_to_0;
        for (std::unordered_set<idx_t>::const_iterator it = ref_idxs.begin(); it != ref_idxs.end();
             ++it) {
            const idx_t scan_out_col = *it;
            StoreColSpec sp;
            if (!pushdown_proj) {
                if (!TryResolveStoreColByPrimaryIdx(src, scan_out_col, sp)) {
                    return false;
                }
            } else if (!scan_node.projection_ids.empty()) {
                if (scan_out_col >= scan_node.projection_ids.size()) {
                    return false;
                }
                const idx_t rel_col = scan_node.projection_ids[scan_out_col];
                if (rel_col >= scan_node.column_ids.size() ||
                    !TryResolveStoreColSpec(src, scan_node.column_ids[rel_col], sp)) {
                    return false;
                }
            } else {
                if (scan_out_col >= scan_node.column_ids.size() ||
                    !TryResolveStoreColSpec(src, scan_node.column_ids[scan_out_col], sp)) {
                    return false;
                }
            }
            if (!bind_col(sp)) {
                return false;
            }
            remap_to_0[scan_out_col] = 0;
        }
        for (size_t i = 0u; i < scan_node.expressions.size(); ++i) {
            unique_ptr<Expression> cp = scan_node.expressions[i]->Copy();
            if (!RemapBoundRefsInPlace(*cp, remap_to_0)) {
                return false;
            }
            raw_preds.push_back(std::move(cp));
        }
    }

    // 3. Optional stacked FILTER node expressions (BoundColumnRefExpression -> scan_node.output_bindings)
    if (mid_filter_or_null != nullptr && !mid_filter_or_null->expressions.empty()) {
        std::unordered_map<uint64_t, size_t> scan_bind_to_out;
        for (size_t i = 0u; i < scan_node.output_bindings.size() && i < scan_out_specs.size(); ++i) {
            scan_bind_to_out[PackBindingKey(scan_node.output_bindings[i])] = i;
        }
        std::unordered_set<uint64_t> extra_binds;
        std::unordered_set<idx_t> extra_refs;
        bool bad = false;
        for (size_t i = 0u; i < mid_filter_or_null->expressions.size(); ++i) {
            if (!mid_filter_or_null->expressions[i] ||
                !CollectExprRefsRecursive(*mid_filter_or_null->expressions[i], extra_binds,
                                          extra_refs, bad) ||
                bad || !extra_refs.empty()) {
                return false;
            }
        }
        for (std::unordered_set<uint64_t>::const_iterator it = extra_binds.begin();
             it != extra_binds.end(); ++it) {
            std::unordered_map<uint64_t, size_t>::const_iterator oit = scan_bind_to_out.find(*it);
            if (oit == scan_bind_to_out.end() || !bind_col(scan_out_specs[oit->second])) {
                return false;
            }
        }
        if (!out.has_col) {
            return false;
        }
        for (size_t i = 0u; i < mid_filter_or_null->expressions.size(); ++i) {
            unique_ptr<Expression> cp = mid_filter_or_null->expressions[i]->Copy();
            if (!RewriteColRefToRef0InPlace(cp, extra_binds, out.col_spec.logical_type)) {
                return false;
            }
            raw_preds.push_back(std::move(cp));
        }
    }

    if (raw_preds.empty()) {
        return true;
    }
    if (!out.has_col) {
        return false;
    }

    CheckNonBinaryCollationInTypeOrThrow(out.col_spec.logical_type);
    std::vector<const Expression *> flat;
    flat.reserve(raw_preds.size());
    for (size_t i = 0u; i < raw_preds.size(); ++i) {
        if (raw_preds[i]) {
            FlattenAndExprsForPrune(*raw_preds[i], flat);
        }
    }

    bool saw_is_not_null = false;
    for (size_t i = 0u; i < flat.size(); ++i) {
        const Expression *e = flat[i];
        if (!e || e->IsVolatile() || e->HasSubquery() || ExprContainsErrorFunction(*e)) {
            return false;
        }
        CheckNonBinaryCollationOrThrow(*e);

        if (e->GetExpressionClass() == ExpressionClass::BOUND_OPERATOR &&
            e->GetExpressionType() == ExpressionType::OPERATOR_IS_NOT_NULL) {
            const BoundOperatorExpression &op = e->Cast<BoundOperatorExpression>();
            if (op.children.size() == 1u && op.children[0] && IsDirectRef0(*op.children[0])) {
                saw_is_not_null = true;
                continue;
            }
            return false;
        }

        if (e->GetExpressionClass() == ExpressionClass::BOUND_COMPARISON &&
            e->GetExpressionType() == ExpressionType::COMPARE_NOTEQUAL) {
            const BoundComparisonExpression &cmp = e->Cast<BoundComparisonExpression>();
            if (cmp.left && cmp.right &&
                ((IsDirectRef0(*cmp.left) && IsConstEmptyVarchar(*cmp.right)) ||
                 (IsDirectRef0(*cmp.right) && IsConstEmptyVarchar(*cmp.left)))) {
                out.has_neq_empty = true;
                continue;
            }
        }

        if (out.has_s1_pred) {
            return false;
        }
        ExprLoweringOptions opts;
        opts.site = ExprLoweringSite::WHERE_FILTER;
        opts.is_compressed_storage = true;
        opts.external_input_types.push_back(out.col_spec.logical_type);
        LoweredExprProgram lowered = ExprProgramLowerer::LowerExpression(*e, opts);
        if (!lowered.ok) {
            if (lowered.fail_code == static_cast<int32_t>(TENZZA_EXPR_ERR_NON_BINARY_COLLATION)) {
                MapExprEngineStatusToDuckDBException(lowered.fail_code, "s1_local_dict_filter");
            }
            return false;
        }
        if (lowered.inputs.size() != 1u || lowered.string_ops.size() != 1u ||
            lowered.program.num_instructions != 1u ||
            lowered.program.instructions[0].opcode != TENZZA_EOP_STRING_PRED_REF) {
            return false;
        }
        const LoweredStringOp &sop = lowered.string_ops[0];
        const bool is_basic_pred =
            (sop.op_kind == TENZZA_STR_OP_EQ || sop.op_kind == TENZZA_STR_OP_NEQ ||
             sop.op_kind == TENZZA_STR_OP_CONTAINS || sop.op_kind == TENZZA_STR_OP_PREFIX ||
             sop.op_kind == TENZZA_STR_OP_SUFFIX ||
             sop.op_kind == TENZZA_STR_OP_LIKE_MULTI_PERCENT);
        const bool is_order_pred =
            (sop.op_kind == TENZZA_STR_OP_LT || sop.op_kind == TENZZA_STR_OP_LE ||
             sop.op_kind == TENZZA_STR_OP_GT || sop.op_kind == TENZZA_STR_OP_GE);
        if (!is_basic_pred && !(allow_order_ops && is_order_pred)) {
            return false;
        }
        out.has_s1_pred = true;
        out.s1_op = sop;
    }

    if (saw_is_not_null && !out.has_neq_empty && !out.has_s1_pred) {
        return false;
    }
    return true;
}

// Fast GPU ungrouped COUNT(*) directly over filtered GpuColumnStore scans: evaluates only the
// filter predicate(s) into a BOOL mask and reduces true bits via A0 without allocating a
// row-index buffer or gathering/copying any unused payload/VARCHAR column.
bool TryStoreFilteredCountStar(ExecRuntimeState &state, const ExecNode &node,
                               DeviceTable &out_table) {
    if (state.disable_specializations) {
        return false;
    }
    if (!state.forced_variant.empty() && state.forced_variant != "agg.a0_tree_rle") {
        return false;
    }
    if (!node.groups.empty() || node.expressions.empty() ||
        node.output_types.size() != node.expressions.size() ||
        node.output_bindings.size() != node.expressions.size() ||
        node.children.size() != 1u || !node.children[0]) {
        return false;
    }
    for (size_t a = 0u; a < node.expressions.size(); ++a) {
        if (!node.expressions[a] ||
            node.expressions[a]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) {
            return false;
        }
        const BoundAggregateExpression &agg =
            node.expressions[a]->Cast<BoundAggregateExpression>();
        const std::string lname = StringUtil::Lower(agg.function.name);
        if (agg.IsDistinct() || agg.filter || (agg.order_bys && !agg.order_bys->orders.empty()) ||
            !(lname == "count_star" || (lname == "count" && agg.children.empty())) ||
            agg.return_type.id() != LogicalTypeId::BIGINT) {
            return false;
        }
    }

    // Peel only pure pass-through/constant PROJECTION layers (never throw-capable expressions).
    const ExecNode *cur = node.children[0].get();
    while (cur != nullptr && cur->kind == ExecNodeKind::PROJECTION) {
        if (cur->children.size() != 1u || !cur->children[0]) {
            return false;
        }
        for (size_t i = 0u; i < cur->expressions.size(); ++i) {
            if (!cur->expressions[i]) {
                return false;
            }
            const ExpressionClass cls = cur->expressions[i]->GetExpressionClass();
            if (cls != ExpressionClass::BOUND_COLUMN_REF && cls != ExpressionClass::BOUND_REF &&
                cls != ExpressionClass::BOUND_CONSTANT) {
                return false;
            }
        }
        cur = cur->children[0].get();
    }

    const ExecNode *mid_filter = nullptr;
    const ExecNode *scan_node = nullptr;
    if (cur && cur->kind == ExecNodeKind::SEQ_SCAN) {
        scan_node = cur;
    } else if (cur && cur->kind == ExecNodeKind::FILTER && cur->children.size() == 1u &&
               cur->children[0] && cur->children[0]->kind == ExecNodeKind::SEQ_SCAN) {
        mid_filter = cur;
        scan_node = cur->children[0].get();
    } else {
        return false;
    }

    StoreScanSource src;
    if (!TryResolveStoreScanSource(state, *scan_node, src)) {
        return false;
    }
    std::vector<StoreColSpec> scan_out_specs;
    if (!ResolveScanOutputSpecs(src, *scan_node, scan_out_specs)) {
        return false;
    }

    // Zero-copy S1 LocalDict predicate-count fast path (eliminates 100 MB BOOL broadcast & A0 pass).
    const S1LocalDictAggApi &s1_api = GetS1LocalDictAggApi();
    if (s1_api.HasCountPred()) {
        SingleVarcharS1FilterInfo finfo;
        if (TryExtractSingleVarcharS1Filter(src, *scan_node, mid_filter, scan_out_specs, nullptr,
                                            /*allow_order_ops=*/true, finfo) &&
            finfo.has_col && (finfo.has_s1_pred != finfo.has_neq_empty)) {
            std::unordered_map<uint32_t, DeviceColumn> s1_refs;
            std::vector<StoreColSpec> one_spec(1u, finfo.col_spec);
            if (EnsureStoreBaseColumnRefs(state, src, one_spec, s1_refs)) {
                std::unordered_map<uint32_t, DeviceColumn>::const_iterator rit =
                    s1_refs.find(finfo.col_spec.cidx);
                if (rit != s1_refs.end() && rit->second.IsDirectStoreRef() &&
                    rit->second.storage_kind == TENZZA_STORAGE_VARCHAR_NATIVE_REF) {
                    TenzzaColumnView str_view = rit->second.MakeView();
                    LoweredStringOp eff_op;
                    if (finfo.has_s1_pred) {
                        eff_op = finfo.s1_op;
                    } else {
                        eff_op.op_kind = TENZZA_STR_OP_NEQ;
                        eff_op.has_like_desc = true;
                        eff_op.like_desc.num_segments = 0u;
                        eff_op.like_desc.anchored_start = 1u;
                        eff_op.like_desc.anchored_end = 1u;
                        eff_op.like_desc.negated = 1u;
                        eff_op.like_desc.collation_is_non_binary = 0u;
                        eff_op.SyncPointers();
                    }
                    TenzzaLikePatternDesc pat_desc = eff_op.BuildLikeDesc();
                    pat_desc.collation_is_non_binary = 0u;
                    uint64_t fast_count = 0ULL;
                    const int32_t s1_rc = s1_api.count_pred(
                        &str_view, static_cast<int32_t>(eff_op.op_kind),
                        eff_op.has_like_desc ? &pat_desc : nullptr, &fast_count, state.device_id);
                    if (s1_rc == TENZZA_STRING_OK) {
                        state.RecordKernelLaunch(1ULL);
                        state.RecordVariant("agg.a0_tree_rle", "ungrouped_fixed_aggregate");
                        shared_ptr<ColumnDataCollection> one_row =
                            make_shared_ptr<ColumnDataCollection>(state.exec_ctx.client,
                                                                  node.output_types);
                        DataChunk ch;
                        ch.Initialize(Allocator::Get(state.exec_ctx.client), node.output_types);
                        ch.SetCardinality(1u);
                        const Value matched_val = Value::BIGINT(static_cast<int64_t>(fast_count));
                        for (size_t a = 0u; a < node.expressions.size(); ++a) {
                            ch.SetValue(a, 0u, matched_val);
                        }
                        one_row->Append(ch);
                        out_table = MakeHostBackedTable(state, one_row, node.output_bindings);
                        return true;
                    }
                    if (s1_rc == TENZZA_STRING_ERR_NON_BINARY_COLLATION) {
                        MapStringEngineStatusToDuckDBException(s1_rc, "s1_local_dict_count_pred");
                    }
                }
            }
        }
    }

    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    if (!api.HasGroupedAgg()) {
        return false;
    }

    std::unordered_map<uint32_t, DeviceColumn> resident_refs;
    bool has_sel = false;
    DeviceBuffer d_surv_ids;
    uint64_t surviving = src.total_rows;
    DeviceColumn pred_col;
    DeviceBuffer direct_bitmask;
    if (!TryEvalStoreScanFiltersToSelection(state, src, *scan_node, mid_filter, scan_out_specs,
                                            resident_refs, has_sel, d_surv_ids, surviving,
                                            &pred_col, /*skip_select_nonzero=*/true,
                                            /*allow_varchar_lazy_mask=*/false,
                                            /*defer_select_nonzero_for_lazy_mask=*/false,
                                            &direct_bitmask)) {
        return false;
    }

    uint64_t matched = src.total_rows;
    if (has_sel) {
        if (!direct_bitmask.Empty()) {
            if (!TryCountBitmaskSetBitsOnGpu(state, direct_bitmask, src.total_rows, matched)) {
                return false;
            }
        } else if (pred_col.row_count == 0ULL) {
            // Exact surviving count already computed by ZoneMap pruning or direct row-ID cascade.
            matched = surviving;
        } else {
            if (pred_col.dtype != TENZZA_DTYPE_BOOL || pred_col.row_count != src.total_rows) {
                return false;
            }
            if (!TryCountBoolTrueOnGpu(state, pred_col, matched)) {
                return false;
            }
        }
    }

    state.RecordVariant("agg.a0_tree_rle", "ungrouped_fixed_aggregate");
    shared_ptr<ColumnDataCollection> one_row =
        make_shared_ptr<ColumnDataCollection>(state.exec_ctx.client, node.output_types);
    DataChunk ch;
    ch.Initialize(Allocator::Get(state.exec_ctx.client), node.output_types);
    ch.SetCardinality(1u);
    const Value matched_val = Value::BIGINT(static_cast<int64_t>(matched));
    for (size_t a = 0u; a < node.expressions.size(); ++a) {
        ch.SetValue(a, 0u, matched_val);
    }
    one_row->Append(ch);
    out_table = MakeHostBackedTable(state, one_row, node.output_bindings);
    return true;
}

} // namespace ops_detail

#endif // TENZZA_PACKED_VARCHAR_130

namespace ops_detail {

// Estimates grouped-aggregation distinct group count from DuckDB optimizer cardinality and
// `.tzdb` per-RG ZoneMap `distinct_count` / integer range bounds to size attempt-0 hash tables
// accurately without multi-pass 100M-row retries.
uint64_t EstimateKeyExprsNdv(ExecRuntimeState &state, const ExecNode *child_node,
                             const std::vector<const Expression *> &key_exprs,
                             uint64_t input_row_count, uint64_t opt_card_hint) {
    if (key_exprs.empty() || input_row_count == 0ULL) {
        return 1ULL;
    }
    uint64_t est = 0ULL;
    if (opt_card_hint > 0ULL) {
        est = std::min<uint64_t>(input_row_count, opt_card_hint);
    }

    // Refine 1..N-key estimates using static expression domain bounds (works identically after
    // scans, JOINs, CTEs, and subqueries) and, when a `.tzdb` scan sits below the projection/filter
    // chain, `.tzdb` ZoneMap distinct_count, integer range span, and DATE_TRUNC bucket bounds.
    const ExecNode *cur = child_node;
    bool has_intervening_filter = false;
    std::vector<const ExecNode *> proj_chain;
    while (cur != nullptr) {
        if (cur->kind == ExecNodeKind::PROJECTION) {
            if (cur->children.size() != 1u || !cur->children[0]) {
                cur = nullptr;
                break;
            }
            proj_chain.push_back(cur);
            cur = cur->children[0].get();
        } else if (cur->kind == ExecNodeKind::FILTER) {
            if (cur->children.size() != 1u || !cur->children[0]) {
                cur = nullptr;
                break;
            }
            has_intervening_filter = true;
            cur = cur->children[0].get();
        } else {
            break;
        }
    }

    std::shared_ptr<TzdbTableHandle> tz;
    if (cur && cur->kind == ExecNodeKind::SEQ_SCAN && cur->bind_data) {
        if ((cur->table_filters && !cur->table_filters->filters.empty()) ||
            !cur->expressions.empty()) {
            has_intervening_filter = true;
        }
        tz = GetTzdbHandleFromBindData(cur->bind_data.get());
        if (!tz && cur->table_function.name == "seq_scan") {
            TableScanBindData &bind = cur->bind_data->Cast<TableScanBindData>();
            if (bind.table.IsDuckTable()) {
                tz = TzdbRegistry::Instance().FindForDuckTable(
                    state.exec_ctx.client, bind.table.Cast<DuckTableEntry>());
            }
        }
        if (tz && tz->rg_count() == 0u) {
            tz.reset();
        }
    }

    auto is_const_branch = [](const Expression *b) -> bool {
        for (int depth = 0; depth < 8 && b != nullptr; ++depth) {
            if (b->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
                return true;
            }
            if (b->GetExpressionClass() == ExpressionClass::BOUND_CAST) {
                b = b->Cast<BoundCastExpression>().child.get();
                continue;
            }
            break;
        }
        return false;
    };

    auto try_get_small_int_const = [](const Expression *c, int64_t &out_val) -> bool {
        for (int depth = 0; depth < 4 && c != nullptr; ++depth) {
            if (c->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
                const Value &v = c->Cast<BoundConstantExpression>().value;
                if (v.IsNull()) {
                    return false;
                }
                const LogicalTypeId vid = v.type().id();
                if (vid == LogicalTypeId::TINYINT || vid == LogicalTypeId::SMALLINT ||
                    vid == LogicalTypeId::INTEGER || vid == LogicalTypeId::BIGINT) {
                    out_val = v.GetValue<int64_t>();
                    return true;
                }
                if (vid == LogicalTypeId::UTINYINT || vid == LogicalTypeId::USMALLINT ||
                    vid == LogicalTypeId::UINTEGER) {
                    out_val = static_cast<int64_t>(v.GetValue<uint64_t>());
                    return true;
                }
                if (vid == LogicalTypeId::UBIGINT) {
                    const uint64_t uv = v.GetValue<uint64_t>();
                    if (uv <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
                        out_val = static_cast<int64_t>(uv);
                        return true;
                    }
                }
                return false;
            }
            if (c->GetExpressionClass() == ExpressionClass::BOUND_CAST &&
                c->return_type.IsIntegral()) {
                c = c->Cast<BoundCastExpression>().child.get();
                continue;
            }
            break;
        }
        return false;
    };

    auto temporal_extract_upper = [](const std::string &unit) -> uint64_t {
        if (unit == "quarter" || unit == "quarters") return 5ULL;
        if (unit == "month" || unit == "months") return 13ULL;
        if (unit == "day" || unit == "days" || unit == "dayofmonth") return 32ULL;
        if (unit == "hour" || unit == "hours") return 25ULL;
        if (unit == "minute" || unit == "minutes" || unit == "second" || unit == "seconds") {
            return 61ULL;
        }
        if (unit == "dow" || unit == "dayofweek" || unit == "isodow") return 8ULL;
        if (unit == "week" || unit == "weeks") return 55ULL;
        if (unit == "doy" || unit == "dayofyear") return 367ULL;
        return 0ULL;
    };

    auto infer_static_expr_upper = [&](const Expression *e) -> uint64_t {
        uint64_t best = 0ULL;
        auto upd = [&](uint64_t u) {
            if (u > 0ULL && (best == 0ULL || u < best)) {
                best = u;
            }
        };
        for (int depth = 0; depth < 8 && e != nullptr; ++depth) {
            const LogicalTypeId rtid = e->return_type.id();
            if (rtid == LogicalTypeId::BOOLEAN) upd(3ULL);
            else if (rtid == LogicalTypeId::TINYINT || rtid == LogicalTypeId::UTINYINT) {
                upd(257ULL);
            } else if (rtid == LogicalTypeId::SMALLINT || rtid == LogicalTypeId::USMALLINT) {
                upd(65537ULL);
            }
            const ExpressionClass ec = e->GetExpressionClass();
            if (ec == ExpressionClass::BOUND_CONSTANT) {
                upd(1ULL);
                break;
            }
            if (ec == ExpressionClass::BOUND_CASE) {
                const BoundCaseExpression *cur_case = &e->Cast<BoundCaseExpression>();
                uint64_t total_branches = 0ULL;
                bool all_const_out = true;
                for (int cdepth = 0; cdepth < 64 && cur_case != nullptr; ++cdepth) {
                    for (size_t ci = 0u; ci < cur_case->case_checks.size(); ++ci) {
                        if (!cur_case->case_checks[ci].then_expr ||
                            !is_const_branch(cur_case->case_checks[ci].then_expr.get())) {
                            all_const_out = false;
                            break;
                        }
                    }
                    if (!all_const_out) {
                        break;
                    }
                    total_branches += static_cast<uint64_t>(cur_case->case_checks.size());
                    if (!cur_case->else_expr || is_const_branch(cur_case->else_expr.get())) {
                        break;
                    }
                    if (cur_case->else_expr->GetExpressionClass() == ExpressionClass::BOUND_CASE) {
                        cur_case = &cur_case->else_expr->Cast<BoundCaseExpression>();
                    } else {
                        all_const_out = false;
                        break;
                    }
                }
                if (all_const_out) {
                    upd(total_branches + 2ULL);
                }
                break;
            }
            if (ec == ExpressionClass::BOUND_FUNCTION) {
                const BoundFunctionExpression &fn = e->Cast<BoundFunctionExpression>();
                const std::string lname = StringUtil::Lower(fn.function.name);
                if (lname == "__internal_compress_integral_utinyint") {
                    upd(257ULL);
                } else if (lname == "__internal_compress_integral_usmallint") {
                    upd(65537ULL);
                } else if (fn.children.size() == 1u && fn.children[0]) {
                    upd(temporal_extract_upper(lname));
                } else if ((lname == "date_part" || lname == "extract" || lname == "datepart") &&
                           fn.children.size() == 2u && fn.children[0] && fn.children[1] &&
                           fn.children[0]->GetExpressionClass() ==
                               ExpressionClass::BOUND_CONSTANT) {
                    const Value &uv = fn.children[0]->Cast<BoundConstantExpression>().value;
                    if (!uv.IsNull() && uv.type().id() == LogicalTypeId::VARCHAR) {
                        upd(temporal_extract_upper(StringUtil::Lower(StringValue::Get(uv))));
                    }
                } else if ((lname == "%" || lname == "mod") && fn.children.size() == 2u &&
                           fn.children[0] && fn.children[1] && fn.return_type.IsIntegral()) {
                    int64_t kv = 0LL;
                    if (try_get_small_int_const(fn.children[1].get(), kv) && kv != 0LL) {
                        const uint64_t ak =
                            (kv < 0LL) ? static_cast<uint64_t>(-(kv + 1LL)) + 1ULL
                                       : static_cast<uint64_t>(kv);
                        if (ak <= 65536ULL) {
                            const LogicalTypeId lhs_id = fn.children[0]->return_type.id();
                            const bool is_u = (lhs_id == LogicalTypeId::UTINYINT ||
                                               lhs_id == LogicalTypeId::USMALLINT ||
                                               lhs_id == LogicalTypeId::UINTEGER ||
                                               lhs_id == LogicalTypeId::UBIGINT);
                            upd(is_u ? (ak + 1ULL) : (2ULL * ak));
                        }
                    }
                } else if ((lname == "&" || lname == "bit_and") && fn.children.size() == 2u &&
                           fn.children[0] && fn.children[1] && fn.return_type.IsIntegral()) {
                    int64_t kv = -1LL;
                    bool got_k = try_get_small_int_const(fn.children[1].get(), kv);
                    if (!got_k || kv < 0LL || kv > 65535LL) {
                        got_k = try_get_small_int_const(fn.children[0].get(), kv);
                    }
                    if (got_k && kv >= 0LL && kv <= 65535LL) {
                        uint32_t m = static_cast<uint32_t>(kv);
                        uint32_t pc = 0u;
                        while (m != 0u) {
                            pc += (m & 1u);
                            m >>= 1u;
                        }
                        upd((1ULL << pc) + 1ULL);
                    }
                }
                break;
            }
            if (ec == ExpressionClass::BOUND_CAST) {
                e = e->Cast<BoundCastExpression>().child.get();
                continue;
            }
            break;
        }
        return best;
    };

    auto peel_ndv_wrapper = [](const Expression *e, uint64_t &compress_cap_out,
                               uint64_t &trunc_div_out) -> const Expression * {
        while (e != nullptr && e->GetExpressionClass() == ExpressionClass::BOUND_FUNCTION) {
            const BoundFunctionExpression &fn = e->Cast<BoundFunctionExpression>();
            const std::string lname = StringUtil::Lower(fn.function.name);
            if ((lname == "__internal_compress_integral_utinyint" ||
                 lname == "__internal_compress_integral_usmallint" ||
                 lname == "__internal_compress_integral_uinteger" ||
                 lname == "__internal_compress_integral_ubigint") &&
                fn.children.size() == 2u && fn.children[0]) {
                if (lname == "__internal_compress_integral_utinyint") {
                    compress_cap_out = (compress_cap_out == 0ULL)
                                           ? 257ULL
                                           : std::min<uint64_t>(compress_cap_out, 257ULL);
                } else if (lname == "__internal_compress_integral_usmallint") {
                    compress_cap_out = (compress_cap_out == 0ULL)
                                           ? 65537ULL
                                           : std::min<uint64_t>(compress_cap_out, 65537ULL);
                }
                e = fn.children[0].get();
                continue;
            }
            if ((lname == "date_trunc" || lname == "datetrunc") && fn.children.size() == 2u &&
                fn.children[0] && fn.children[1] &&
                fn.children[0]->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
                const Value &uv = fn.children[0]->Cast<BoundConstantExpression>().value;
                if (!uv.IsNull() && uv.type().id() == LogicalTypeId::VARCHAR) {
                    const std::string unit = StringUtil::Lower(StringValue::Get(uv));
                    const LogicalTypeId tid = fn.children[1]->return_type.id();
                    uint64_t div_u = 0ULL;
                    if (tid == LogicalTypeId::TIMESTAMP || tid == LogicalTypeId::TIMESTAMP_TZ) {
                        if (unit == "second" || unit == "seconds" || unit == "s") {
                            div_u = 1000000ULL;
                        } else if (unit == "minute" || unit == "minutes" || unit == "min") {
                            div_u = 60000000ULL;
                        } else if (unit == "hour" || unit == "hours" || unit == "h") {
                            div_u = 3600000000ULL;
                        } else if (unit == "day" || unit == "days" || unit == "d") {
                            div_u = 86400000000ULL;
                        } else if (unit == "week" || unit == "weeks") {
                            div_u = 604800000000ULL;
                        } else if (unit == "month" || unit == "months") {
                            div_u = 2419200000000ULL;
                        } else if (unit == "year" || unit == "years") {
                            div_u = 31536000000000ULL;
                        }
                    } else if (tid == LogicalTypeId::DATE) {
                        if (unit == "day" || unit == "days" || unit == "d") {
                            div_u = 1ULL;
                        } else if (unit == "week" || unit == "weeks") {
                            div_u = 7ULL;
                        } else if (unit == "month" || unit == "months") {
                            div_u = 28ULL;
                        } else if (unit == "year" || unit == "years") {
                            div_u = 365ULL;
                        }
                    }
                    if (div_u > 0ULL) {
                        trunc_div_out = std::max<uint64_t>(trunc_div_out, div_u);
                        e = fn.children[1].get();
                        continue;
                    }
                }
            }
            break;
        }
        return e;
    };

    auto estimate_single_key = [&](const Expression *orig_key, uint64_t &zm_est_out,
                                   uint64_t &strict_upper_out) {
        zm_est_out = 0ULL;
        strict_upper_out = 0ULL;
        auto apply_upper = [&](uint64_t u) {
            if (u > 0ULL) {
                strict_upper_out =
                    (strict_upper_out == 0ULL) ? u : std::min<uint64_t>(strict_upper_out, u);
            }
        };
        apply_upper(infer_static_expr_upper(orig_key));
        uint64_t compress_cap = 0ULL;
        uint64_t trunc_div = 0ULL;
        const Expression *key_expr = peel_ndv_wrapper(orig_key, compress_cap, trunc_div);
        for (size_t p = 0u; p < proj_chain.size() && key_expr != nullptr; ++p) {
            const ExecNode *pn = proj_chain[p];
            const Expression *next_e = nullptr;
            if (key_expr->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
                const BoundColumnRefExpression &cr = key_expr->Cast<BoundColumnRefExpression>();
                for (size_t i = 0u; i < pn->output_bindings.size() && i < pn->expressions.size();
                     ++i) {
                    if (pn->output_bindings[i] == cr.binding) {
                        next_e = pn->expressions[i].get();
                        break;
                    }
                }
            } else if (key_expr->GetExpressionClass() == ExpressionClass::BOUND_REF) {
                const BoundReferenceExpression &br = key_expr->Cast<BoundReferenceExpression>();
                if (br.index < pn->expressions.size()) {
                    next_e = pn->expressions[br.index].get();
                }
            } else {
                break;
            }
            apply_upper(infer_static_expr_upper(next_e));
            key_expr = peel_ndv_wrapper(next_e, compress_cap, trunc_div);
        }
        apply_upper(compress_cap);
        apply_upper(infer_static_expr_upper(key_expr));

        if (!tz || !cur || !key_expr ||
            (key_expr->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF &&
             key_expr->GetExpressionClass() != ExpressionClass::BOUND_REF)) {
            return;
        }
        const bool pushdown_proj = cur->table_function.projection_pushdown;
        const bool use_proj = (pushdown_proj && !cur->projection_ids.empty());
        uint32_t cidx = std::numeric_limits<uint32_t>::max();
        if (key_expr->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
            const BoundColumnRefExpression &cr = key_expr->Cast<BoundColumnRefExpression>();
            for (size_t i = 0u; i < cur->output_bindings.size(); ++i) {
                if (cur->output_bindings[i] == cr.binding) {
                    const idx_t rel = use_proj ? cur->projection_ids[i] : i;
                    if (rel < cur->column_ids.size() && !cur->column_ids[rel].IsVirtualColumn()) {
                        cidx = static_cast<uint32_t>(cur->column_ids[rel].GetPrimaryIndex());
                    }
                    break;
                }
            }
        } else {
            const BoundReferenceExpression &br = key_expr->Cast<BoundReferenceExpression>();
            const idx_t idx = br.index;
            const bool ok =
                use_proj ? (idx < cur->projection_ids.size()) : (idx < cur->column_ids.size());
            if (ok) {
                const idx_t rel = use_proj ? cur->projection_ids[idx] : idx;
                if (rel < cur->column_ids.size() && !cur->column_ids[rel].IsVirtualColumn()) {
                    cidx = static_cast<uint32_t>(cur->column_ids[rel].GetPrimaryIndex());
                }
            }
        }
        if (cidx >= tz->num_cols()) {
            return;
        }
        uint64_t max_rg_ndv = 0ULL;
        uint64_t sum_rg_ndv = 0ULL;
        bool all_have_mm = true;
        int64_t gmin = std::numeric_limits<int64_t>::max();
        int64_t gmax = std::numeric_limits<int64_t>::min();
        const uint32_t nrgs = tz->rg_count();
        for (uint32_t rg = 0u; rg < nrgs; ++rg) {
            const TzdbRgZoneMap &zm = tz->chunk(cidx, rg).zone_map;
            if (zm.distinct_count > max_rg_ndv) {
                max_rg_ndv = zm.distinct_count;
            }
            if (sum_rg_ndv <= input_row_count - zm.distinct_count) {
                sum_rg_ndv += zm.distinct_count;
            } else {
                sum_rg_ndv = input_row_count;
            }
            if (zm.has_min_max != 0u && zm.is_floating == 0u && zm.is_unsigned == 0u) {
                if (zm.min_i64 < gmin) gmin = zm.min_i64;
                if (zm.max_i64 > gmax) gmax = zm.max_i64;
            } else {
                all_have_mm = false;
            }
        }
        if (max_rg_ndv > 0ULL) {
            uint64_t zm_est = sum_rg_ndv;
            if (has_intervening_filter && tz->total_rows() > 0ULL) {
                const double sel = static_cast<double>(input_row_count) /
                                   static_cast<double>(tz->total_rows());
                const uint64_t scaled = static_cast<uint64_t>(
                    static_cast<double>(sum_rg_ndv) * std::min(1.0, sel));
                zm_est = std::max<uint64_t>(64ULL, scaled);
            } else if (sum_rg_ndv > max_rg_ndv * 8ULL && est > max_rg_ndv) {
                zm_est = std::max<uint64_t>(est, max_rg_ndv * 2ULL);
            }
            zm_est_out = std::min<uint64_t>(input_row_count, zm_est);
        }
        if (all_have_mm && gmin <= gmax) {
            const uint64_t span = static_cast<uint64_t>(gmax) - static_cast<uint64_t>(gmin);
            if (trunc_div > 0ULL) {
                const uint64_t buckets = (span / trunc_div) + 3ULL;
                apply_upper(buckets);
            } else if (span < std::numeric_limits<uint64_t>::max() - 2ULL) {
                apply_upper(span + 2ULL); // +1 inclusive, +1 for NULL
            }
        }
    };

    uint64_t max_zm = 0ULL;
    uint64_t prod_upper = 1ULL;
    bool all_have_upper = !key_exprs.empty();
    bool upper_overflow = false;
    for (size_t k = 0u; k < key_exprs.size(); ++k) {
        if (!key_exprs[k]) {
            all_have_upper = false;
            continue;
        }
        uint64_t zm_k = 0ULL;
        uint64_t up_k = 0ULL;
        estimate_single_key(key_exprs[k], zm_k, up_k);
        if (zm_k > max_zm) {
            max_zm = zm_k;
        }
        if (up_k == 0ULL) {
            all_have_upper = false;
        } else if (!upper_overflow) {
            if (prod_upper > std::numeric_limits<uint64_t>::max() / up_k) {
                upper_overflow = true;
            } else {
                prod_upper *= up_k;
            }
        }
    }
    if (max_zm > 0ULL) {
        est = std::max<uint64_t>(est, std::min<uint64_t>(input_row_count, max_zm));
    }
    if (all_have_upper && !upper_overflow && prod_upper > 0ULL &&
        (est == 0ULL || prod_upper < est)) {
        est = std::min<uint64_t>(input_row_count, prod_upper);
    }
    return est;
}

} // namespace ops_detail

uint64_t EstimateGroupedAggNdv(ExecRuntimeState &state, const ExecNode &agg_node,
                               uint64_t input_row_count) {
    if (agg_node.groups.empty() || input_row_count == 0ULL) {
        return 1ULL;
    }
    std::vector<const Expression *> key_exprs;
    key_exprs.reserve(agg_node.groups.size());
    for (size_t k = 0u; k < agg_node.groups.size(); ++k) {
        key_exprs.push_back(agg_node.groups[k].get());
    }
    const ExecNode *child =
        (!agg_node.children.empty() && agg_node.children[0]) ? agg_node.children[0].get() : nullptr;
    const uint64_t opt_hint =
        (agg_node.has_estimated_cardinality && agg_node.estimated_cardinality > 0ULL)
            ? agg_node.estimated_cardinality
            : 0ULL;
    return EstimateKeyExprsNdv(state, child, key_exprs, input_row_count, opt_hint);
}

} // namespace tenzza
} // namespace duckdb
