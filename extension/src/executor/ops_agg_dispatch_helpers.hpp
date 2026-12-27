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
#include "storage/tzdb_gpu_rg_loader.hpp"

#include "duckdb/common/types/string_type.hpp"
#include "duckdb/planner/expression/bound_aggregate_expression.hpp"

#include <cstring>
#include <unordered_map>
#include <utility>
#include <vector>

namespace duckdb {
namespace tenzza {
namespace ops_detail {

// Resolves verified integer/date/bool [min_val, max_val] bounds for a COUNT(DISTINCT col) input
// using type bounds, .tzdb RG zone maps, or DuckDB column NumericStats (zero hardcoding).
inline bool ExtractVerifiedColMinMaxForBitmask(ExecRuntimeState &state, const ExecNode &agg_node,
                                                  const Expression &val_expr,
                                                  const DeviceColumn &val_col, int64_t &min_out,
                                                  int64_t &max_out, bool &is_signed_out) {
    return TryExtractVerifiedColMinMaxMetadata(state.exec_ctx.client, agg_node, val_expr,
                                               val_col.dtype, val_col.logical_type, min_out,
                                               max_out, is_signed_out);
}

inline bool LiftLowCardDictForBitmaskDistinct(ExecRuntimeState &state,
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
        if (!EvalIdentityTransientDictOnGpu(val_col, 256LL, 0u, state.device_id, td) ||
            !td.dict_is_canonical || !td.dict_valid_bits.Empty() || td.dict_cardinality > 256u) {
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
                if (!LiftLowCardDictForBitmaskDistinct(state, val_col, u32_col, min_v, max_v,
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
        } else if (!ExtractVerifiedColMinMaxForBitmask(state, agg_node, *ba.children[0], val_col,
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
