// SPDX-License-Identifier: Apache-2.0
// Bitmask COUNT(DISTINCT) bounds extraction and low-cardinality dict lifting helpers
// shared by ops_agg_dispatch.cpp. Strict -std=c++11.
#pragma once

#include "abi/column_bridge.hpp"
#include "abi/ops_dispatch.hpp"
#include "executor/ops_agg_dict_lift.hpp"
#include "executor/ops_internal.hpp"
#include "planner/expr_program_lowerer.hpp"
#include "planner/gpu_cost_model.hpp"
#include "storage/row_group_pruner.hpp"
#include "storage/tzdb_store.hpp"
#include "storage/tzdb_table_function.hpp"

#include "duckdb/catalog/catalog_entry/duck_table_entry.hpp"
#include "duckdb/common/types/string_type.hpp"
#include "duckdb/function/table/table_scan.hpp"
#include "duckdb/planner/expression/bound_aggregate_expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"

#include <cstring>
#include <limits>
#include <memory>
#include <unordered_map>
#include <utility>
#include <vector>

namespace duckdb {
namespace tenzza {
namespace ops_detail {

// Resolves verified integer/date/bool [min_val, max_val] bounds for a COUNT(DISTINCT col) input
// using type bounds, .tzdb RG zone maps, or DuckDB column NumericStats (zero hardcoding).
inline bool TryExtractVerifiedColMinMaxForBitmask(ExecRuntimeState &state, const ExecNode &agg_node,
                                                  const Expression &val_expr,
                                                  const DeviceColumn &val_col, int64_t &min_out,
                                                  int64_t &max_out, bool &is_signed_out) {
    min_out = 0LL;
    max_out = 0LL;
    is_signed_out = true;

    bool have_type_fallback = false;
    int64_t fb_min = 0LL;
    int64_t fb_max = 0LL;
    switch (val_col.dtype) {
    case TENZZA_DTYPE_BOOL:
        min_out = 0LL;
        max_out = 1LL;
        is_signed_out = false;
        return true;
    case TENZZA_DTYPE_I8:
        is_signed_out = true;
        have_type_fallback = true;
        fb_min = -128LL;
        fb_max = 127LL;
        break;
    case TENZZA_DTYPE_U8:
        is_signed_out = false;
        have_type_fallback = true;
        fb_min = 0LL;
        fb_max = 255LL;
        break;
    case TENZZA_DTYPE_I16:
    case TENZZA_DTYPE_I32:
    case TENZZA_DTYPE_I64:
        is_signed_out = true;
        break;
    case TENZZA_DTYPE_U16:
    case TENZZA_DTYPE_U32:
    case TENZZA_DTYPE_U64:
        is_signed_out = false;
        break;
    default:
        return false;
    }

    // Walk down up to 4 simple PROJECTION/FILTER nodes to SEQ_SCAN to inspect RG/column stats.
    std::vector<const ExecNode *> proj_chain;
    const ExecNode *cur = (!agg_node.children.empty() && agg_node.children[0])
                              ? agg_node.children[0].get()
                              : nullptr;
    for (int hop = 0; hop < 6 && cur != nullptr; ++hop) {
        if (cur->kind == ExecNodeKind::SEQ_SCAN) {
            break;
        }
        if (cur->kind == ExecNodeKind::PROJECTION && cur->children.size() == 1u &&
            cur->children[0]) {
            proj_chain.push_back(cur);
            cur = cur->children[0].get();
        } else if (cur->kind == ExecNodeKind::FILTER && cur->children.size() == 1u &&
                   cur->children[0]) {
            cur = cur->children[0].get();
        } else {
            cur = nullptr;
            break;
        }
    }

    const Expression *col_expr = &val_expr;
    for (size_t p = 0u; p < proj_chain.size() && col_expr != nullptr; ++p) {
        if (col_expr->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) {
            col_expr = nullptr;
            break;
        }
        const BoundColumnRefExpression &cr = col_expr->Cast<BoundColumnRefExpression>();
        const ExecNode *pn = proj_chain[p];
        const Expression *next_e = nullptr;
        for (size_t i = 0u; i < pn->output_bindings.size() && i < pn->expressions.size(); ++i) {
            if (pn->output_bindings[i] == cr.binding) {
                next_e = pn->expressions[i].get();
                break;
            }
        }
        col_expr = next_e;
    }

    if (cur != nullptr && cur->kind == ExecNodeKind::SEQ_SCAN && cur->bind_data &&
        col_expr != nullptr &&
        col_expr->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
        const BoundColumnRefExpression &cr = col_expr->Cast<BoundColumnRefExpression>();
        const bool pushdown_proj = cur->table_function.projection_pushdown;
        const bool use_proj = (pushdown_proj && !cur->projection_ids.empty());
        uint32_t cidx = std::numeric_limits<uint32_t>::max();
        for (size_t i = 0u; i < cur->output_bindings.size(); ++i) {
            if (cur->output_bindings[i] == cr.binding) {
                const idx_t rel = use_proj ? cur->projection_ids[i] : i;
                if (rel < cur->column_ids.size() && !cur->column_ids[rel].IsVirtualColumn()) {
                    cidx = static_cast<uint32_t>(cur->column_ids[rel].GetPrimaryIndex());
                }
                break;
            }
        }

        std::shared_ptr<TzdbTableHandle> tz = GetTzdbHandleFromBindData(cur->bind_data.get());
        DuckTableEntry *duck_tbl = nullptr;
        if (cur->table_function.name == "seq_scan") {
            TableScanBindData &bind = cur->bind_data->Cast<TableScanBindData>();
            if (bind.table.IsDuckTable()) {
                duck_tbl = &bind.table.Cast<DuckTableEntry>();
                if (!tz) {
                    tz = TzdbRegistry::Instance().FindForDuckTable(state.exec_ctx.client,
                                                                   *duck_tbl);
                }
            }
        }

        if (tz && cidx < tz->num_cols() && tz->rg_count() > 0u) {
            bool all_ok = true;
            bool any_non_null_rg = false;
            int64_t gmin_s = std::numeric_limits<int64_t>::max();
            int64_t gmax_s = std::numeric_limits<int64_t>::min();
            uint64_t gmin_u = std::numeric_limits<uint64_t>::max();
            uint64_t gmax_u = 0ULL;
            const uint32_t nrgs = tz->rg_count();
            for (uint32_t rg = 0u; rg < nrgs; ++rg) {
                const TzdbChunkDesc &cd = tz->chunk(cidx, rg);
                if (cd.row_count == 0u || cd.validity_mode == TZDB_VAL_ALL_NULL ||
                    cd.zone_map.null_count >= cd.row_count) {
                    continue;
                }
                const TzdbRgZoneMap &zm = cd.zone_map;
                if (zm.has_min_max == 0u || zm.is_floating != 0u ||
                    (zm.is_unsigned != 0u) != (!is_signed_out)) {
                    all_ok = false;
                    break;
                }
                any_non_null_rg = true;
                if (is_signed_out) {
                    if (zm.min_i64 < gmin_s) gmin_s = zm.min_i64;
                    if (zm.max_i64 > gmax_s) gmax_s = zm.max_i64;
                } else {
                    const uint64_t lo = static_cast<uint64_t>(zm.min_i64);
                    const uint64_t hi = static_cast<uint64_t>(zm.max_i64);
                    if (lo < gmin_u) gmin_u = lo;
                    if (hi > gmax_u) gmax_u = hi;
                }
            }
            if (all_ok) {
                if (!any_non_null_rg) {
                    min_out = 0LL;
                    max_out = 0LL;
                    return true;
                }
                if (is_signed_out && gmin_s <= gmax_s) {
                    min_out = gmin_s;
                    max_out = gmax_s;
                    return true;
                }
                if (!is_signed_out && gmin_u <= gmax_u) {
                    min_out = static_cast<int64_t>(gmin_u);
                    max_out = static_cast<int64_t>(gmax_u);
                    return true;
                }
            }
        } else if (duck_tbl != nullptr && cidx != std::numeric_limits<uint32_t>::max()) {
            unique_ptr<BaseStatistics> stats =
                duck_tbl->GetStatistics(state.exec_ctx.client, NumericCast<column_t>(cidx));
            if (stats) {
                if (!stats->CanHaveNoNull()) {
                    min_out = 0LL;
                    max_out = 0LL;
                    return true;
                }
                int64_t mn = 0LL;
                int64_t mx = 0LL;
                if (RowGroupPruner::ExtractFixedStatsMinMax(*stats, val_col.logical_type, mn, mx)) {
                    min_out = mn;
                    max_out = mx;
                    return true;
                }
            }
        }
    }

    if (have_type_fallback) {
        min_out = fb_min;
        max_out = fb_max;
        return true;
    }
    return false;
}

inline bool TryLiftLowCardDictForBitmaskDistinct(ExecRuntimeState &state,
                                                 const DeviceColumn &val_col,
                                                 DeviceColumn &u32_out, int64_t &min_out,
                                                 int64_t &max_out, bool &is_signed_out) {
    if (val_col.dtype != TENZZA_DTYPE_VARCHAR || val_col.row_count == 0ULL ||
        !StringType::GetCollation(val_col.logical_type).empty()) {
        return false;
    }
    DeviceColumn td;
    if (val_col.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT) {
        if (!val_col.dict_is_canonical || !val_col.dict_valid_bits.Empty() ||
            val_col.dict_cardinality > 256u) {
            return false;
        }
        td = ShareColumn(val_col);
    } else if (val_col.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_REF) {
        const StringExprEngineApiTable &sapi = GetStringExprEngineApi();
        if (!sapi.HasTransientDictApi()) return false;
        TenzzaTransientDictOpDesc id_op;
        std::memset(&id_op, 0, sizeof(id_op));
        id_op.op_kind = static_cast<int32_t>(TENZZA_TDICT_OP_IDENTITY);
        id_op.param0 = 256LL;
        const TenzzaColumnView src_view = val_col.MakeViewAllowIndexed();
        TenzzaColumnView dv;
        std::memset(&dv, 0, sizeof(dv));
        uint8_t owns = 0u;
        if (sapi.expr_eval_transient_dict_string(&src_view, &id_op, 1u, 0u, &dv, &owns,
                                                 state.device_id) != TENZZA_EXPR_OK) {
            return false;
        }
        const uint64_t c64 = static_cast<uint64_t>(dv.dict_cardinality);
        td.logical_type = val_col.logical_type;
        td.dtype = TENZZA_DTYPE_VARCHAR;
        td.row_count = (dv.row_count > 0ULL) ? dv.row_count : val_col.row_count;
        td.byte_count = dv.byte_count;
        td.has_nulls = (dv.has_nulls != 0u);
        td.device_id = state.device_id;
        td.storage_kind = TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT;
        td.dict_cardinality = dv.dict_cardinality;
        td.dict_is_canonical = (dv.dict_is_canonical != 0u);
        td.dict_is_sorted_lex = (dv.dict_is_sorted_lex != 0u);
        if (dv.d_data) {
            td.data = DeviceBuffer::Adopt(dv.d_data, std::max<uint64_t>(16ULL, dv.byte_count),
                                          state.device_id);
        }
        if (dv.d_offs) {
            td.offsets = DeviceBuffer::Adopt(dv.d_offs, (c64 + 1ULL) * sizeof(uint32_t),
                                             state.device_id);
        }
        if (dv.d_lens && c64 > 0ULL) {
            td.lengths = DeviceBuffer::Adopt(dv.d_lens, c64 * sizeof(uint32_t), state.device_id);
        }
        if (dv.d_dict_valid_bits && c64 > 0ULL) {
            td.dict_valid_bits = DeviceBuffer::Adopt(
                const_cast<uint64_t *>(dv.d_dict_valid_bits),
                BitmaskWordCount(c64) * sizeof(uint64_t), state.device_id);
        }
        if (dv.d_dict_codes) {
            if (owns) {
                td.dict_codes = DeviceBuffer::Adopt(const_cast<uint32_t *>(dv.d_dict_codes),
                                                    td.row_count * sizeof(uint32_t),
                                                    state.device_id);
            } else {
                td.borrowed_dict_codes = dv.d_dict_codes;
            }
        }
        if (dv.d_valid_bits) {
            if (dv.d_valid_bits == src_view.d_valid_bits && !val_col.valid_bits.Empty()) {
                td.valid_bits = val_col.valid_bits.Share();
            } else if (owns && dv.d_valid_bits != src_view.d_valid_bits) {
                td.valid_bits = DeviceBuffer::Adopt(dv.d_valid_bits,
                                                    BitmaskWordCount(td.row_count) *
                                                        sizeof(uint64_t),
                                                    state.device_id);
            } else {
                td.borrowed_valid_bits = dv.d_valid_bits;
            }
        }
        if (!td.dict_is_canonical || !td.dict_valid_bits.Empty() || td.dict_cardinality > 256u) {
            return false;
        }
    } else {
        return false;
    }
    if (td.dict_cardinality == 0u) {
        u32_out = MakeAllNullColumnOnGpu(LogicalType::UINTEGER, val_col.row_count, state.device_id);
        min_out = 0LL;
        max_out = 0LL;
        is_signed_out = false;
        return true;
    }
    DeviceColumn dummy_vals;
    uint32_t card = 0u;
    bool has_restore = false;
    if (!LiftCanonicalTransientDictToU32Key(state, std::move(td), u32_out, dummy_vals, card,
                                            has_restore) ||
        card == 0u || card > 256u) {
        return false;
    }
    min_out = 0LL;
    max_out = static_cast<int64_t>(card - 1u);
    is_signed_out = false;
    return true;
}

inline bool BuildBitmaskDistinctHints(ExecRuntimeState &state, const ExecNode &agg_node,
                                      const DeviceTable &work_table,
                                      const std::vector<TenzzaAggSpec> &agg_specs,
                                      std::vector<TenzzaBitmaskDistinctHint> &hints_out,
                                      DeviceTable &bm_work_out,
                                      std::vector<TenzzaAggSpec> &bm_agg_specs_out,
                                      bool &use_bm_work_out) {
    hints_out.clear();
    bm_agg_specs_out.clear();
    use_bm_work_out = false;
    bool saw_distinct = false;
    std::vector<TenzzaAggSpec> eff_specs = agg_specs;
    std::vector<DeviceColumn> lifted_cols;
    std::unordered_map<uint32_t, std::pair<uint32_t, int64_t>> lifted_map;
    for (size_t a = 0u; a < agg_specs.size(); ++a) {
        if (agg_specs[a].agg_op != TENZZA_AGG_OP_COUNT_DISTINCT) continue;
        saw_distinct = true;
        if (agg_specs[a].has_filter_mask != 0u ||
            agg_specs[a].val_transform != static_cast<uint8_t>(TENZZA_AGG_VAL_IDENTITY) ||
            agg_specs[a].value_col_idx >= work_table.columns.size() ||
            a >= agg_node.expressions.size() || !agg_node.expressions[a] ||
            agg_node.expressions[a]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) {
            hints_out.clear();
            return false;
        }
        const BoundAggregateExpression &ba =
            agg_node.expressions[a]->Cast<BoundAggregateExpression>();
        if (ba.children.size() != 1u || !ba.children[0]) {
            hints_out.clear();
            return false;
        }
        const uint32_t orig_c = agg_specs[a].value_col_idx;
        const DeviceColumn &val_col = work_table.columns[orig_c];
        int64_t min_v = 0LL, max_v = 0LL;
        bool is_signed = true;
        if (val_col.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_REF ||
            val_col.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT) {
            std::unordered_map<uint32_t, std::pair<uint32_t, int64_t>>::const_iterator it =
                lifted_map.find(orig_c);
            if (it != lifted_map.end()) {
                eff_specs[a].value_col_idx = it->second.first;
                max_v = it->second.second;
                is_signed = false;
            } else {
                DeviceColumn u32_col;
                if (!TryLiftLowCardDictForBitmaskDistinct(state, val_col, u32_col, min_v, max_v,
                                                          is_signed)) {
                    hints_out.clear();
                    return false;
                }
                const uint32_t new_c =
                    static_cast<uint32_t>(work_table.columns.size() + lifted_cols.size());
                lifted_cols.push_back(std::move(u32_col));
                lifted_map[orig_c] = std::make_pair(new_c, max_v);
                eff_specs[a].value_col_idx = new_c;
            }
        } else if (!TryExtractVerifiedColMinMaxForBitmask(state, agg_node, *ba.children[0], val_col,
                                                          min_v, max_v, is_signed)) {
            hints_out.clear();
            return false;
        }
        uint16_t max_span = 0u;
        if (!EvaluateBitmaskDistinctEligibility(min_v, max_v, is_signed, max_span)) {
            hints_out.clear();
            return false;
        }
        TenzzaBitmaskDistinctHint h;
        std::memset(&h, 0, sizeof(h));
        h.min_val = min_v;
        h.max_val = max_v;
        h.agg_index = static_cast<uint32_t>(a);
        h.max_span = max_span;
        h.is_signed = is_signed ? 1u : 0u;
        h.stats_verified = 1u;
        hints_out.push_back(h);
    }
    if (!saw_distinct || hints_out.empty()) return false;
    if (!lifted_cols.empty()) {
        bm_work_out = ShareTable(work_table);
        for (size_t i = 0u; i < lifted_cols.size(); ++i) {
            bm_work_out.columns.push_back(std::move(lifted_cols[i]));
        }
        bm_agg_specs_out = std::move(eff_specs);
        use_bm_work_out = true;
    }
    return true;
}

} // namespace ops_detail
} // namespace tenzza
} // namespace duckdb
