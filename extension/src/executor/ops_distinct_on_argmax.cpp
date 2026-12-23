// SPDX-License-Identifier: Apache-2.0
// Single-Pass GPU ARG_MIN / ARG_MAX for Ordered DISTINCT ON.
// Eliminates full-table multi-key GPU sort + wide table gather on
// `DISTINCT ON (k1..km) ... ORDER BY k1..km, v [ASC|DESC] [NULLS FIRST|LAST]`
// while preserving exact SQL NULLS FIRST/LAST, tie-break safety, filter_bitmask
// zero-copy, and StoreScan late payload materialization.
// Strict -std=c++11.

#include "executor/ops_internal.hpp"
#include "abi/column_bridge.hpp"
#include "abi/nested_column_bridge.hpp"
#include "abi/ops_dispatch.hpp"
#include "abi/primitives_loader.hpp"
#include "executor/chunked_varchar_ops.hpp"
#include "executor/dag_cte_cache.hpp"
#include "executor/expr_eval.hpp"
#include "executor/fragment_executor.hpp"
#include "executor/ops_join_sip.hpp"
#include "executor/ops_pruner_helpers.hpp"
#include "planner/gpu_cost_model.hpp"
#include "tenzza_agg_api.h"
#include "tenzza_join_api.h"
#include "tenzza_types.h"

#include "duckdb/common/exception.hpp"
#include "duckdb/common/exception/conversion_exception.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/main/config.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/planner/expression/bound_operator_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace duckdb {
namespace tenzza {
namespace ops_detail {

namespace {

static const size_t kMaxOrdDistProjDepth = 4u;
static const size_t kMaxOrdDistInlinedNodes = 256u;

bool IsOrdDistKeyEligibleType(const LogicalType &t) {
    const LogicalTypeId id = t.id();
    return id != LogicalTypeId::INTERVAL && id != LogicalTypeId::LIST &&
           id != LogicalTypeId::STRUCT && id != LogicalTypeId::MAP &&
           id != LogicalTypeId::ARRAY;
}

bool IsOrdDistOrderEligibleType(const LogicalType &t) {
    const LogicalTypeId id = t.id();
    if (id == LogicalTypeId::SQLNULL) {
        return true;
    }
    if (!IsOrdDistKeyEligibleType(t)) {
        return false;
    }
    TenzzaDType dt = TENZZA_DTYPE_I64;
    if (!TryMapLogicalTypeToBridgeDType(t, dt)) {
        return false;
    }
    return dt == TENZZA_DTYPE_I8 || dt == TENZZA_DTYPE_I16 || dt == TENZZA_DTYPE_I32 ||
           dt == TENZZA_DTYPE_I64 || dt == TENZZA_DTYPE_U8 || dt == TENZZA_DTYPE_U16 ||
           dt == TENZZA_DTYPE_U32 || dt == TENZZA_DTYPE_U64 || dt == TENZZA_DTYPE_BOOL ||
           dt == TENZZA_DTYPE_F32 || dt == TENZZA_DTYPE_F64 || dt == TENZZA_DTYPE_I128 ||
           dt == TENZZA_DTYPE_VARCHAR;
}

bool IsNodeCteCachedOrdDist(const ExecRuntimeState &state, const ExecNode &node) {
    return state.dag_cte_cache != nullptr && state.dag_cte_cache->FindBinding(node) != nullptr;
}

bool ResolveDirectChildSlot(const Expression &e, const ExecNode &child, size_t &slot_out) {
    const ExpressionClass cls = e.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COLUMN_REF) {
        const BoundColumnRefExpression &cr = e.Cast<BoundColumnRefExpression>();
        if (cr.depth != 0) {
            return false;
        }
        for (size_t c = 0u; c < child.output_bindings.size(); ++c) {
            if (child.output_bindings[c] == cr.binding) {
                slot_out = c;
                return true;
            }
        }
        return false;
    }
    if (cls == ExpressionClass::BOUND_REF) {
        const idx_t idx = e.Cast<BoundReferenceExpression>().index;
        if (idx < child.output_bindings.size()) {
            slot_out = static_cast<size_t>(idx);
            return true;
        }
    }
    return false;
}

bool ExprsSemanticallyEqualOnChild(const Expression &a, const Expression &b,
                                   const ExecNode &child) {
    if (a.return_type != b.return_type) {
        return false;
    }
    if (a.Equals(b)) {
        return true;
    }
    size_t sa = 0u;
    size_t sb = 0u;
    if (ResolveDirectChildSlot(a, child, sa) && ResolveDirectChildSlot(b, child, sb)) {
        return sa == sb;
    }
    return false;
}

struct OrderedDistinctAnalysis {
    bool eligible;
    size_t non_key_count;
    size_t non_key_order_idx[2];
    bool is_desc[2];
    bool nulls_first[2];

    OrderedDistinctAnalysis() : eligible(false), non_key_count(0u) {
        non_key_order_idx[0] = 0u;
        non_key_order_idx[1] = 0u;
        is_desc[0] = false;
        is_desc[1] = false;
        nulls_first[0] = false;
        nulls_first[1] = false;
    }
};

void ResolveOrderDirAndNulls(ClientContext &client, const ExecOrderSpec &ord,
                             bool &is_desc_out, bool &nulls_first_out) {
    const OrderType eff_order = (ord.type == OrderType::ORDER_DEFAULT)
                                    ? DBConfig::GetConfig(client).options.default_order_type
                                    : ord.type;
    is_desc_out = (eff_order == OrderType::DESCENDING);
    if (ord.null_order == OrderByNullType::NULLS_FIRST) {
        nulls_first_out = true;
    } else if (ord.null_order == OrderByNullType::NULLS_LAST) {
        nulls_first_out = false;
    } else {
        const auto def_null = DBConfig::GetConfig(client).options.default_null_order;
        if (def_null == DefaultOrderByNullType::NULLS_FIRST) {
            nulls_first_out = true;
        } else if (def_null == DefaultOrderByNullType::NULLS_LAST) {
            nulls_first_out = false;
        } else if (def_null == DefaultOrderByNullType::NULLS_FIRST_ON_ASC_LAST_ON_DESC) {
            nulls_first_out = !is_desc_out;
        } else {
            nulls_first_out = is_desc_out;
        }
    }
}

bool AnalyzeOrderedDistinctNode(ExecRuntimeState &state, const ExecNode &node,
                                OrderedDistinctAnalysis &out) {
    out = OrderedDistinctAnalysis();
    if (state.disable_specializations || !state.forced_variant.empty() ||
        node.orders.empty() || node.expressions.empty() ||
        node.expressions.size() > TENZZA_AGG_MAX_KEYS ||
        node.children.size() != 1u || !node.children[0]) {
        return false;
    }
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    if (!api.HasGroupedAggExt()) {
        return false;
    }
    const ExecNode &child = *node.children[0];

    for (size_t k = 0u; k < node.expressions.size(); ++k) {
        if (!node.expressions[k]) {
            return false;
        }
        const Expression &ke = *node.expressions[k];
        CheckNonBinaryCollationOrThrow(ke);
        if (ke.IsVolatile() || ke.HasSubquery() || !IsOrdDistKeyEligibleType(ke.return_type)) {
            return false;
        }
    }

    size_t non_key_count = 0u;
    size_t non_key_idx[2] = {0u, 0u};
    for (size_t o = 0u; o < node.orders.size(); ++o) {
        if (!node.orders[o].expression) {
            return false;
        }
        const Expression &oe = *node.orders[o].expression;
        CheckNonBinaryCollationOrThrow(oe);
        if (oe.IsVolatile() || oe.HasSubquery()) {
            return false;
        }
        bool covered_by_prior = false;
        for (size_t k = 0u; k < node.expressions.size(); ++k) {
            if (ExprsSemanticallyEqualOnChild(oe, *node.expressions[k], child)) {
                covered_by_prior = true;
                break;
            }
        }
        for (size_t prev = 0u; !covered_by_prior && prev < non_key_count; ++prev) {
            if (ExprsSemanticallyEqualOnChild(oe, *node.orders[non_key_idx[prev]].expression,
                                              child)) {
                covered_by_prior = true;
                break;
            }
        }
        if (!covered_by_prior) {
            if (non_key_count >= 2u) {
                // Never drop a 3rd distinct tie-breaking order key.
                return false;
            }
            non_key_idx[non_key_count] = o;
            ++non_key_count;
        }
    }

    for (size_t i = 0u; i < non_key_count; ++i) {
        const ExecOrderSpec &ord = node.orders[non_key_idx[i]];
        if (!IsOrdDistOrderEligibleType(ord.expression->return_type)) {
            return false;
        }
        out.non_key_order_idx[i] = non_key_idx[i];
        ResolveOrderDirAndNulls(state.exec_ctx.client, ord, out.is_desc[i], out.nulls_first[i]);
    }
    out.non_key_count = non_key_count;
    out.eligible = true;
    return true;
}

uint64_t ComputeSafeOrderedDistinctGroupCap(int32_t device_id, uint64_t eff_rows,
                                            uint64_t ndv_hint, uint64_t bytes_per_group) {
    if (eff_rows == 0ULL) {
        return 1ULL;
    }
    const uint64_t bpg = std::max<uint64_t>(8ULL, bytes_per_group);
    const GpuHardwareCostProfile hw = QueryGpuHardwareCostProfile(device_id);
    const uint64_t total_vram =
        (hw.total_vram_bytes > 0ULL) ? hw.total_vram_bytes : (4ULL << 30);
    const uint64_t out_budget = std::max<uint64_t>(64ULL << 20, total_vram / 6ULL);
    const uint64_t vram_cap = std::max<uint64_t>(1024ULL, out_budget / bpg);

    uint64_t target = 0ULL;
    if (ndv_hint > 0ULL) {
        const uint64_t pad = ndv_hint / 4ULL + 64ULL;
        target = (ndv_hint <= std::numeric_limits<uint64_t>::max() - pad)
                     ? (ndv_hint + pad)
                     : eff_rows;
    } else {
        target = std::min<uint64_t>(eff_rows, 1048576ULL);
    }
    target = std::max<uint64_t>(64ULL, target);
    target = std::min<uint64_t>(target, eff_rows);
    target = std::min<uint64_t>(target, vram_cap);
    return std::max<uint64_t>(1ULL, target);
}

DeviceBuffer BuildIsNullBitmaskOnGpu(ExecRuntimeState &state, const DeviceColumn &col) {
    DeviceTable one_tbl;
    one_tbl.row_count = col.row_count;
    one_tbl.device_id = state.device_id;
    one_tbl.columns.push_back(ShareColumn(col));
    unique_ptr<BoundOperatorExpression> isn = make_uniq<BoundOperatorExpression>(
        ExpressionType::OPERATOR_IS_NULL, LogicalType::BOOLEAN);
    isn->children.push_back(make_uniq<BoundReferenceExpression>(col.logical_type, 0u));
    DeviceColumn bool_col =
        EvaluateExprOnGpu(state, one_tbl, *isn, ExprLoweringSite::WHERE_FILTER);
    DeviceBuffer bits = PackBoolColumnToBitmaskOnGpu(bool_col, state.device_id);
    state.RecordKernelLaunch(1ULL);
    return bits;
}

DeviceColumn CoalesceTwoI32ColsOnGpu(ExecRuntimeState &state, const DeviceColumn &primary,
                                     const DeviceColumn &fallback) {
    DeviceTable pair_tbl;
    pair_tbl.row_count = primary.row_count;
    pair_tbl.device_id = state.device_id;
    pair_tbl.columns.push_back(ShareColumn(primary));
    pair_tbl.columns.push_back(ShareColumn(fallback));
    unique_ptr<BoundOperatorExpression> coal = make_uniq<BoundOperatorExpression>(
        ExpressionType::OPERATOR_COALESCE, LogicalType::INTEGER);
    coal->children.push_back(make_uniq<BoundReferenceExpression>(LogicalType::INTEGER, 0u));
    coal->children.push_back(make_uniq<BoundReferenceExpression>(LogicalType::INTEGER, 1u));
    DeviceColumn merged =
        EvaluateExprOnGpu(state, pair_tbl, *coal, ExprLoweringSite::PROJECTION);
    EnsureFlatOnGpu(merged, state.device_id);
    return merged;
}

// Core single-pass GPU winner-row-ID selector shared by StoreScan and general table paths.
// `work_table` holds `num_keys` distinct key columns at slots [0 .. num_keys-1], and if
// `has_ord_col` is true, the single non-key order column at slot `ord_col_idx`.
bool SelectOrderedDistinctWinRowIds(ExecRuntimeState &state, DeviceTable &work_table,
                                    size_t num_keys, bool has_ord_col, size_t ord_col_idx,
                                    bool is_desc, bool nulls_first, uint64_t ndv_hint,
                                    DeviceBuffer &d_win_rids_out, uint64_t &out_groups_out) {
    out_groups_out = 0ULL;
    d_win_rids_out.Reset();
    if (work_table.row_count == 0ULL) {
        return true;
    }
    if (work_table.row_count > static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) ||
        num_keys == 0u || num_keys > TENZZA_AGG_MAX_KEYS || num_keys > work_table.columns.size()) {
        return false;
    }

    const uint64_t eff_rows =
        (work_table.has_filter_bitmask && work_table.has_filter_surviving_count &&
         work_table.filter_surviving_count <= work_table.row_count)
            ? work_table.filter_surviving_count
            : work_table.row_count;
    if (eff_rows == 0ULL) {
        return true;
    }

    // Prepare columns for grouped_agg / grouped_agg_ext (keep non-indexed StoreRefs zero-copy!).
    const size_t total_in_cols = has_ord_col ? (ord_col_idx + 1u) : num_keys;
    if (total_in_cols > work_table.columns.size()) {
        return false;
    }
    for (size_t c = 0u; c < total_in_cols; ++c) {
        DeviceColumn &col = work_table.columns[c];
        if (col.IsNativeNested()) {
            col = EncodeNativeNestedSortKeyOnGpu(col, state.device_id);
        } else if (col.IsTransientDict()) {
            col = MaterializeTransientDictToFlatOnGpu(col, state.device_id);
        } else if (col.IsIndexedStoreRef()) {
            col = MaterializeStoreRefToFlatOnGpu(col, state.device_id);
        } else if (col.IsStoreRef() &&
                   (state.device_id != 0 || col.dtype == TENZZA_DTYPE_I128)) {
            EnsureFlatOnGpu(col, state.device_id);
        }
    }

    // Case 0: All ORDER BY keys were already distinct targets (or order key is SQLNULL).
    // Every row in a group ties on all order keys; run standard grouped agg with rep row IDs!
    if (!has_ord_col || work_table.columns[ord_col_idx].logical_type.id() == LogicalTypeId::SQLNULL) {
        std::vector<TenzzaAggKeySpec> key_specs(num_keys);
        for (size_t k = 0u; k < num_keys; ++k) {
            std::memset(&key_specs[k], 0, sizeof(TenzzaAggKeySpec));
            key_specs[k].col_idx = static_cast<uint32_t>(k);
        }
        std::vector<TenzzaAggSpec> agg_specs(1u);
        std::memset(&agg_specs[0], 0, sizeof(TenzzaAggSpec));
        agg_specs[0].agg_op = TENZZA_AGG_OP_COUNT_STAR;
        std::vector<LogicalType> agg_types(1u, LogicalType::BIGINT);
        std::vector<TenzzaDType> agg_dtypes(1u, TENZZA_DTYPE_I64);
        std::vector<uint64_t> agg_vcaps(1u, 0ULL);

        DeviceBuffer d_rep_ids;
        std::vector<DeviceColumn> out_keys;
        std::vector<DeviceColumn> out_aggs;
        TenzzaAggResultDesc res_desc;
        std::memset(&res_desc, 0, sizeof(res_desc));
        RunGroupedAggWithRetry(state, work_table, key_specs, agg_specs, agg_types, agg_dtypes,
                               agg_vcaps, TENZZA_AGG_VARIANT_AUTO, false, nullptr, d_rep_ids,
                               out_keys, out_aggs, res_desc);
        out_groups_out = res_desc.out_num_groups;
        if (out_groups_out > 0ULL) {
            d_win_rids_out = std::move(d_rep_ids);
        }
        return true;
    }

    // Case 1: Single non-key order expression `v [ASC|DESC] [NULLS FIRST|LAST]`.
    // - NULLS LAST:  1-agg ARG_MIN/MAX(row_idx, v) + free d_rep_row_ids_out fallback for all-NULL groups.
    // - NULLS FIRST: if `v` can contain NULLs, build `v_is_null_mask`; if any NULLs exist, run
    //                2-agg [MIN(row_idx) FILTER (WHERE v IS NULL), ARG_MIN/MAX(row_idx, v)]
    //                in ONE single tenzza_agg_eval_ext call, then COALESCE on the G-row output!
    const DeviceColumn &ord_col = work_table.columns[ord_col_idx];
    DeviceBuffer v_is_null_mask;
    bool need_nulls_first_agg = false;
    if (nulls_first && (!ord_col.IsFlat() || ord_col.has_nulls)) {
        v_is_null_mask = BuildIsNullBitmaskOnGpu(state, ord_col);
        uint64_t null_cnt = 0ULL;
        if (!TryCountBitmaskSetBitsOnGpu(state, v_is_null_mask, work_table.row_count, null_cnt) ||
            null_cnt > 0ULL) {
            need_nulls_first_agg = true;
        } else {
            v_is_null_mask.Reset();
        }
    }

    const uint32_t row_idx_slot = static_cast<uint32_t>(work_table.columns.size());
    {
        DeviceColumn row_idx_col;
        row_idx_col.logical_type = LogicalType::INTEGER;
        row_idx_col.dtype = TENZZA_DTYPE_I32;
        row_idx_col.row_count = work_table.row_count;
        row_idx_col.device_id = state.device_id;
        row_idx_col.has_nulls = false;
        row_idx_col.data = MakeArangeI32OnGpu(0LL, work_table.row_count, state.device_id);
        work_table.columns.push_back(std::move(row_idx_col));
    }

    std::vector<TenzzaAggKeySpec> key_specs(num_keys);
    for (size_t k = 0u; k < num_keys; ++k) {
        std::memset(&key_specs[k], 0, sizeof(TenzzaAggKeySpec));
        key_specs[k].col_idx = static_cast<uint32_t>(k);
    }

    const TenzzaAggOpKind arg_op = is_desc ? TENZZA_AGG_OP_ARG_MAX : TENZZA_AGG_OP_ARG_MIN;
    std::vector<TenzzaAggSpec> agg_specs;
    std::vector<TenzzaAggExtSpec> ext_specs;
    const bool need_rep_ids = !need_nulls_first_agg && !nulls_first;
    if (need_nulls_first_agg) {
        agg_specs.resize(2u);
        ext_specs.resize(2u);
        std::memset(&agg_specs[0], 0, 2u * sizeof(TenzzaAggSpec));
        std::memset(&ext_specs[0], 0, 2u * sizeof(TenzzaAggExtSpec));

        agg_specs[0].agg_op = static_cast<int32_t>(TENZZA_AGG_OP_MIN);
        agg_specs[0].value_col_idx = row_idx_slot;
        agg_specs[0].has_filter_mask = 1u;
        agg_specs[0].d_filter_bitmask_or_null = v_is_null_mask.As<uint64_t>();

        agg_specs[1].agg_op = static_cast<int32_t>(arg_op);
        agg_specs[1].value_col_idx = row_idx_slot;
        ext_specs[1].order_col_idx = static_cast<uint32_t>(ord_col_idx);
    } else {
        agg_specs.resize(1u);
        ext_specs.resize(1u);
        std::memset(&agg_specs[0], 0, sizeof(TenzzaAggSpec));
        std::memset(&ext_specs[0], 0, sizeof(TenzzaAggExtSpec));

        agg_specs[0].agg_op = static_cast<int32_t>(arg_op);
        agg_specs[0].value_col_idx = row_idx_slot;
        ext_specs[0].order_col_idx = static_cast<uint32_t>(ord_col_idx);
    }

    std::vector<TenzzaColumnView> work_views;
    work_views.reserve(work_table.columns.size());
    for (size_t c = 0u; c < work_table.columns.size(); ++c) {
        work_views.push_back(work_table.columns[c].MakeViewAllowIndexed());
    }
    TenzzaTableDesc work_desc;
    std::memset(&work_desc, 0, sizeof(work_desc));
    work_desc.num_cols = static_cast<uint32_t>(work_views.size());
    work_desc.row_count = work_table.row_count;
    work_desc.cols = &work_views[0];

    TenzzaAggPlanDesc plan;
    std::memset(&plan, 0, sizeof(plan));
    plan.variant_hint = TENZZA_AGG_VARIANT_AUTO;
    plan.num_keys = static_cast<uint32_t>(key_specs.size());
    plan.num_aggs = static_cast<uint32_t>(agg_specs.size());
    plan.order_by_agg_idx = std::numeric_limits<uint32_t>::max();
    plan.keys = &key_specs[0];
    plan.aggs = &agg_specs[0];
    plan.d_global_filter_bitmask_or_null =
        work_table.has_filter_bitmask ? work_table.filter_bitmask.As<uint64_t>() : nullptr;

    const uint64_t out_bpg = static_cast<uint64_t>(agg_specs.size()) * 5ULL +
                             (need_rep_ids ? 4ULL : 0ULL);
    uint64_t cap_groups =
        ComputeSafeOrderedDistinctGroupCap(state.device_id, eff_rows, ndv_hint, out_bpg);

    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    DeviceBuffer d_rep_ids;
    std::vector<DeviceColumn> out_agg_cols;
    TenzzaAggResultDesc res_desc;
    std::memset(&res_desc, 0, sizeof(res_desc));

    bool ok = false;
    for (int attempt = 0; attempt < 20; ++attempt) {
        plan.ndv_hint = (attempt > 0)
                            ? cap_groups
                            : ((ndv_hint > 0ULL) ? std::min<uint64_t>(eff_rows, ndv_hint) : 0ULL);
        if (need_rep_ids) {
            d_rep_ids.Allocate(cap_groups * sizeof(uint32_t), state.device_id);
        } else {
            d_rep_ids.Reset();
        }
        out_agg_cols.clear();
        out_agg_cols.reserve(agg_specs.size());
        std::vector<TenzzaColumnView> out_agg_views(agg_specs.size());
        for (size_t a = 0u; a < agg_specs.size(); ++a) {
            out_agg_cols.push_back(AllocateDeviceColumn(
                LogicalType::INTEGER, TENZZA_DTYPE_I32, cap_groups, 0ULL, true, state.device_id));
            out_agg_views[a] = out_agg_cols[a].MakeMutableView();
        }
        std::memset(&res_desc, 0, sizeof(res_desc));
        res_desc.capacity_groups = cap_groups;
        res_desc.d_rep_row_ids_out = need_rep_ids ? d_rep_ids.As<uint32_t>() : nullptr;
        res_desc.out_key_cols = nullptr;
        res_desc.out_agg_cols = &out_agg_views[0];

        const int32_t rc = api.agg_eval_ext(&work_desc, &plan, &ext_specs[0], &res_desc,
                                            state.device_id);
        if (rc == TENZZA_AGG_ERR_BUFFER_TOO_SMALL) {
            if (res_desc.out_num_groups > cap_groups) {
                cap_groups = res_desc.out_num_groups;
            } else {
                const uint64_t next_cap =
                    std::min<uint64_t>(eff_rows, std::max<uint64_t>(cap_groups * 2ULL, 64ULL));
                if (next_cap <= cap_groups) {
                    return false;
                }
                cap_groups = next_cap;
            }
            continue;
        }
        if (rc == TENZZA_ERR_CANCELLED) {
            throw InterruptException();
        }
        if (rc == TENZZA_AGG_ERR_NON_BINARY_COLLATION) {
            ThrowOnAggStatus(rc);
        }
        if (rc == TENZZA_AGG_ERR_UNSUPPORTED || rc == TENZZA_AGG_ERR_DEVICE_ALLOC ||
            rc == TENZZA_AGG_ERR_OVERFLOW) {
            return false;
        }
        ThrowOnAggStatus(rc);

        for (size_t a = 0u; a < out_agg_cols.size(); ++a) {
            out_agg_cols[a].row_count = res_desc.out_num_groups;
            out_agg_cols[a].byte_count = out_agg_views[a].byte_count;
            out_agg_cols[a].has_nulls = (out_agg_views[a].has_nulls != 0u);
        }
        ok = true;
        break;
    }
    if (!ok) {
        return false;
    }

    state.RecordVariant("agg.a4_global_hash", "distinct_on_arg_minmax");
    state.RecordKernelLaunch(1ULL);

    const uint64_t out_groups = res_desc.out_num_groups;
    out_groups_out = out_groups;
    if (out_groups == 0ULL) {
        return true;
    }

    if (need_nulls_first_agg) {
        DeviceColumn merged = CoalesceTwoI32ColsOnGpu(state, out_agg_cols[0], out_agg_cols[1]);
        d_win_rids_out = std::move(merged.data);
    } else if (need_rep_ids && out_agg_cols[0].has_nulls) {
        DeviceColumn rep_col;
        rep_col.logical_type = LogicalType::INTEGER;
        rep_col.dtype = TENZZA_DTYPE_I32;
        rep_col.row_count = out_groups;
        rep_col.device_id = state.device_id;
        rep_col.has_nulls = false;
        rep_col.data = d_rep_ids.Share();
        DeviceColumn merged = CoalesceTwoI32ColsOnGpu(state, out_agg_cols[0], rep_col);
        d_win_rids_out = std::move(merged.data);
    } else {
        d_win_rids_out = std::move(out_agg_cols[0].data);
    }
    return true;
}

bool GetPackableOrderBitInfo(const DeviceColumn &col, uint32_t &bits_out, bool &is_signed_out,
                             int64_t &bias_out) {
    bits_out = 0u;
    is_signed_out = false;
    bias_out = 0LL;
    switch (col.dtype) {
    case TENZZA_DTYPE_BOOL:
        bits_out = 1u;
        return true;
    case TENZZA_DTYPE_I8:
        bits_out = 8u;
        is_signed_out = true;
        bias_out = 128LL;
        return true;
    case TENZZA_DTYPE_U8:
        bits_out = 8u;
        return true;
    case TENZZA_DTYPE_I16:
        bits_out = 16u;
        is_signed_out = true;
        bias_out = 32768LL;
        return true;
    case TENZZA_DTYPE_U16:
        bits_out = 16u;
        return true;
    case TENZZA_DTYPE_I32:
        bits_out = 32u;
        is_signed_out = true;
        bias_out = 2147483648LL;
        return true;
    case TENZZA_DTYPE_U32:
        bits_out = 32u;
        return true;
    default:
        return false;
    }
}

// Case A (Single-Pass Packed 64-bit Composite Key): packs two `<= 32`-bit integral/date/bool
// order columns (including direction and NULLS FIRST/LAST bits when nulls may exist) into a
// single non-null U64 column whose ascending order matches `(v0, v1)` lexicographically!
bool TryPackTwoOrderColsToU64OnGpu(ExecRuntimeState &state, const DeviceColumn &v0,
                                   const DeviceColumn &v1, const bool is_desc[2],
                                   const bool nulls_first[2], DeviceColumn &packed_out) {
    uint32_t w0 = 0u;
    uint32_t w1 = 0u;
    bool s0 = false;
    bool s1 = false;
    int64_t b0 = 0LL;
    int64_t b1 = 0LL;
    if (!GetPackableOrderBitInfo(v0, w0, s0, b0) || !GetPackableOrderBitInfo(v1, w1, s1, b1) ||
        w0 + w1 > 64u) {
        return false;
    }
    bool need_null0 = (!v0.IsFlat() || v0.has_nulls);
    bool need_null1 = (!v1.IsFlat() || v1.has_nulls);
    if (w0 + (need_null0 ? 1u : 0u) + w1 + (need_null1 ? 1u : 0u) > 64u) {
        // Check exact column null counts on tight 63/64-bit pairs (e.g., I32 + I32) so non-null
        // StoreRef or flat columns still qualify for single-pass packed U64 ARG_MIN!
        if (need_null0) {
            DeviceBuffer bm = BuildIsNullBitmaskOnGpu(state, v0);
            uint64_t nc = 0ULL;
            if (TryCountBitmaskSetBitsOnGpu(state, bm, v0.row_count, nc) && nc == 0ULL) {
                need_null0 = false;
            }
        }
        if (need_null1 && (w0 + (need_null0 ? 1u : 0u) + w1 + 1u > 64u)) {
            DeviceBuffer bm = BuildIsNullBitmaskOnGpu(state, v1);
            uint64_t nc = 0ULL;
            if (TryCountBitmaskSetBitsOnGpu(state, bm, v1.row_count, nc) && nc == 0ULL) {
                need_null1 = false;
            }
        }
        if (w0 + (need_null0 ? 1u : 0u) + w1 + (need_null1 ? 1u : 0u) > 64u) {
            return false;
        }
    }

    const uint32_t total_bits1 = w1 + (need_null1 ? 1u : 0u);
    TenzzaExprProgramDesc prog;
    std::memset(&prog, 0, sizeof(prog));
    uint16_t pc = 0u;

    auto emit_encode = [&](uint8_t in_slot, TenzzaDType dt, uint32_t w, bool is_signed,
                           int64_t bias, bool desc, bool nf, bool need_null, uint8_t dst_reg) {
        const uint8_t r_raw = 2u;
        const uint8_t r_i64 = 3u;
        const uint8_t r_u = (!desc && !need_null) ? dst_reg : 4u;
        const uint8_t r_tmp = 5u;

        SetJoinInstr(prog.instructions[pc++], TENZZA_EOP_COLUMN, r_raw, in_slot, 0u, 0u,
                     static_cast<uint8_t>(dt));
        if (is_signed) {
            SetJoinInstr(prog.instructions[pc++], TENZZA_EOP_CAST, r_i64, r_raw, 0u, 0u,
                         TENZZA_DTYPE_I64);
            SetJoinInstr(prog.instructions[pc++], TENZZA_EOP_CONSTANT, r_tmp, 0u, 0u, 0u,
                         TENZZA_DTYPE_I64, bias);
            SetJoinInstr(prog.instructions[pc++], TENZZA_EOP_ADD, r_i64, r_i64, r_tmp, 0u,
                         TENZZA_DTYPE_I64);
            SetJoinInstr(prog.instructions[pc++], TENZZA_EOP_CAST, r_u, r_i64, 0u, 0u,
                         TENZZA_DTYPE_U64);
        } else {
            SetJoinInstr(prog.instructions[pc++], TENZZA_EOP_CAST, r_u, r_raw, 0u, 0u,
                         TENZZA_DTYPE_U64);
        }
        if (desc) {
            const uint64_t mask = (w == 64u) ? ~0ULL : ((1ULL << w) - 1ULL);
            const uint8_t xor_dst = need_null ? 4u : dst_reg;
            SetJoinInstr(prog.instructions[pc++], TENZZA_EOP_CONSTANT, r_tmp, 0u, 0u, 0u,
                         TENZZA_DTYPE_U64, static_cast<int64_t>(mask));
            SetJoinInstr(prog.instructions[pc++], TENZZA_EOP_BIT_XOR, xor_dst, r_u, r_tmp, 0u,
                         TENZZA_DTYPE_U64);
        }
        if (need_null) {
            const uint64_t flag = 1ULL << w;
            if (nf) {
                SetJoinInstr(prog.instructions[pc++], TENZZA_EOP_CONSTANT, r_tmp, 0u, 0u, 0u,
                             TENZZA_DTYPE_U64, static_cast<int64_t>(flag));
                SetJoinInstr(prog.instructions[pc++], TENZZA_EOP_BIT_OR, 4u, 4u, r_tmp, 0u,
                             TENZZA_DTYPE_U64);
                SetJoinInstr(prog.instructions[pc++], TENZZA_EOP_CONSTANT, r_tmp, 0u, 0u, 0u,
                             TENZZA_DTYPE_U64, 0LL);
                SetJoinInstr(prog.instructions[pc++], TENZZA_EOP_COALESCE, dst_reg, 4u, r_tmp, 0u,
                             TENZZA_DTYPE_U64);
            } else {
                SetJoinInstr(prog.instructions[pc++], TENZZA_EOP_CONSTANT, r_tmp, 0u, 0u, 0u,
                             TENZZA_DTYPE_U64, static_cast<int64_t>(flag));
                SetJoinInstr(prog.instructions[pc++], TENZZA_EOP_COALESCE, dst_reg, 4u, r_tmp, 0u,
                             TENZZA_DTYPE_U64);
            }
        }
    };

    emit_encode(0u, v0.dtype, w0, s0, b0, is_desc[0], nulls_first[0], need_null0, 0u);
    emit_encode(1u, v1.dtype, w1, s1, b1, is_desc[1], nulls_first[1], need_null1, 1u);

    SetJoinInstr(prog.instructions[pc++], TENZZA_EOP_CONSTANT, 5u, 0u, 0u, 0u, TENZZA_DTYPE_U64,
                 static_cast<int64_t>(total_bits1));
    SetJoinInstr(prog.instructions[pc++], TENZZA_EOP_BIT_SHL, 4u, 0u, 5u, 0u, TENZZA_DTYPE_U64);
    SetJoinInstr(prog.instructions[pc++], TENZZA_EOP_BIT_OR, 0u, 4u, 1u, 0u, TENZZA_DTYPE_U64);

    prog.num_instructions = pc;
    prog.output_reg = 0u;
    prog.output_dtype = TENZZA_DTYPE_U64;
    prog.num_inputs = 2u;
    prog.max_live_regs = 6u;

    std::vector<const DeviceColumn *> inputs(2u);
    inputs[0] = &v0;
    inputs[1] = &v1;
    packed_out = RunCompiledProgramOnGpu(state, prog, inputs, LogicalType::UBIGINT);
    EnsureFlatOnGpu(packed_out, state.device_id);
    return true;
}

// Case B (General 2-Step Tie-Break): supports arbitrary 64-bit / FLOAT / DOUBLE / I128 /
// DECIMAL / VARCHAR / nullable 32b+32b pairs `(v0, v1)` without full-table sorting:
//   Pass 1: GPU GROUP BY (k...) -> winning `v0_win` (with exact NULLS FIRST/LAST).
//   Filter: pure-equi IS NOT DISTINCT FROM SEMI join -> compact tie bitmask (`tie_count` rows).
//           If `tie_count == G` (zero ties), select winning row IDs immediately!
//   Pass 2: single-pass ARG_MIN/ARG_MAX on `v1` over ONLY the surviving tied rows!
bool SelectTwoKeyTieBreakWinRowIds(ExecRuntimeState &state, DeviceTable &work_table,
                                   size_t num_keys, const bool is_desc[2],
                                   const bool nulls_first[2], uint64_t ndv_hint,
                                   DeviceBuffer &d_win_rids_out, uint64_t &out_groups_out) {
    out_groups_out = 0ULL;
    d_win_rids_out.Reset();
    if (work_table.row_count == 0ULL) {
        return true;
    }
    if (work_table.row_count > static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) ||
        num_keys == 0u || num_keys > TENZZA_AGG_MAX_KEYS ||
        num_keys + 1u > TENZZA_JOIN_MAX_KEYS || num_keys + 2u > work_table.columns.size()) {
        return false;
    }
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    if (!api.HasHashJoin()) {
        return false;
    }

    const uint64_t eff_rows =
        (work_table.has_filter_bitmask && work_table.has_filter_surviving_count &&
         work_table.filter_surviving_count <= work_table.row_count)
            ? work_table.filter_surviving_count
            : work_table.row_count;
    if (eff_rows == 0ULL) {
        return true;
    }

    for (size_t c = 0u; c < num_keys + 2u; ++c) {
        DeviceColumn &col = work_table.columns[c];
        if (c < num_keys && col.logical_type.id() == LogicalTypeId::SQLNULL) {
            return false;
        }
        if (col.IsNativeNested()) {
            col = EncodeNativeNestedSortKeyOnGpu(col, state.device_id);
        } else if (col.IsTransientDict()) {
            col = MaterializeTransientDictToFlatOnGpu(col, state.device_id);
        } else if (col.IsIndexedStoreRef()) {
            col = MaterializeStoreRefToFlatOnGpu(col, state.device_id);
        } else if (col.IsStoreRef() &&
                   (state.device_id != 0 || col.dtype == TENZZA_DTYPE_I128)) {
            EnsureFlatOnGpu(col, state.device_id);
        }
    }

    const DeviceColumn &v0_col = work_table.columns[num_keys];
    const bool v0_may_have_nulls = (!v0_col.IsFlat() || v0_col.has_nulls);
    const bool track_nf0 = nulls_first[0] && v0_may_have_nulls;

    std::vector<TenzzaAggKeySpec> p1_keys(num_keys);
    for (size_t k = 0u; k < num_keys; ++k) {
        std::memset(&p1_keys[k], 0, sizeof(TenzzaAggKeySpec));
        p1_keys[k].col_idx = static_cast<uint32_t>(k);
    }

    std::vector<TenzzaAggSpec> p1_aggs;
    std::vector<LogicalType> p1_types;
    std::vector<TenzzaDType> p1_dtypes;
    std::vector<uint64_t> p1_vcaps;

    TenzzaAggSpec ext_spec;
    std::memset(&ext_spec, 0, sizeof(ext_spec));
    ext_spec.agg_op = static_cast<int32_t>(is_desc[0] ? TENZZA_AGG_OP_MAX : TENZZA_AGG_OP_MIN);
    ext_spec.value_col_idx = static_cast<uint32_t>(num_keys);
    p1_aggs.push_back(ext_spec);
    p1_types.push_back(v0_col.logical_type);
    p1_dtypes.push_back(v0_col.dtype);
    p1_vcaps.push_back((v0_col.dtype == TENZZA_DTYPE_VARCHAR) ? 4096ULL : 0ULL);

    if (track_nf0) {
        TenzzaAggSpec cs;
        std::memset(&cs, 0, sizeof(cs));
        cs.agg_op = static_cast<int32_t>(TENZZA_AGG_OP_COUNT_STAR);
        p1_aggs.push_back(cs);
        p1_types.push_back(LogicalType::BIGINT);
        p1_dtypes.push_back(TENZZA_DTYPE_I64);
        p1_vcaps.push_back(0ULL);

        TenzzaAggSpec cv;
        std::memset(&cv, 0, sizeof(cv));
        cv.agg_op = static_cast<int32_t>(TENZZA_AGG_OP_COUNT);
        cv.value_col_idx = static_cast<uint32_t>(num_keys);
        p1_aggs.push_back(cv);
        p1_types.push_back(LogicalType::BIGINT);
        p1_dtypes.push_back(TENZZA_DTYPE_I64);
        p1_vcaps.push_back(0ULL);
    }

    GroupedAggExecOptions gopts;
    gopts.estimated_ndv = ndv_hint;
    DeviceBuffer d_rep_ids;
    std::vector<DeviceColumn> p1_out_keys;
    std::vector<DeviceColumn> p1_out_aggs;
    TenzzaAggResultDesc p1_res;
    std::memset(&p1_res, 0, sizeof(p1_res));
    RunGroupedAggWithRetry(state, work_table, p1_keys, p1_aggs, p1_types, p1_dtypes, p1_vcaps,
                           TENZZA_AGG_VARIANT_AUTO, true, &gopts, d_rep_ids, p1_out_keys,
                           p1_out_aggs, p1_res);

    const uint64_t g_cnt = p1_res.out_num_groups;
    if (g_cnt == 0ULL) {
        out_groups_out = 0ULL;
        return true;
    }

    DeviceColumn v0_win = std::move(p1_out_aggs[0]);
    if (track_nf0) {
        // Under NULLS FIRST, any group containing >= 1 NULL on v0 (`cnt_star != cnt_v0`) has
        // winning v0 = NULL! Intersecting `valid_bits` works zero-copy for all flat types.
        TenzzaExprProgramDesc eq_prog;
        std::memset(&eq_prog, 0, sizeof(eq_prog));
        SetJoinInstr(eq_prog.instructions[0], TENZZA_EOP_COLUMN, 0u, 0u, 0u, 0u, TENZZA_DTYPE_I64);
        SetJoinInstr(eq_prog.instructions[1], TENZZA_EOP_COLUMN, 1u, 1u, 0u, 0u, TENZZA_DTYPE_I64);
        SetJoinInstr(eq_prog.instructions[2], TENZZA_EOP_EQUAL, 2u, 0u, 1u, 0u, TENZZA_DTYPE_BOOL);
        eq_prog.num_instructions = 3u;
        eq_prog.output_reg = 2u;
        eq_prog.output_dtype = TENZZA_DTYPE_BOOL;
        eq_prog.num_inputs = 2u;
        eq_prog.max_live_regs = 3u;

        std::vector<const DeviceColumn *> eq_in(2u);
        eq_in[0] = &p1_out_aggs[1];
        eq_in[1] = &p1_out_aggs[2];
        DeviceColumn all_nn = RunCompiledProgramOnGpu(state, eq_prog, eq_in, LogicalType::BOOLEAN);
        DeviceBuffer d_nn_mask = PackBoolColumnToBitmaskOnGpu(all_nn, state.device_id);
        state.RecordKernelLaunch(1ULL);

        uint64_t nn_groups = 0ULL;
        if (!TryCountBitmaskSetBitsOnGpu(state, d_nn_mask, g_cnt, nn_groups) ||
            nn_groups < g_cnt) {
            EnsureFlatOnGpu(v0_win, state.device_id);
            if (v0_win.has_nulls && !v0_win.valid_bits.Empty()) {
                v0_win.valid_bits =
                    IntersectBitmasksOnGpu(v0_win.valid_bits, d_nn_mask, g_cnt, state.device_id);
            } else {
                v0_win.valid_bits = std::move(d_nn_mask);
            }
            v0_win.has_nulls = true;
        }
    }

    // Step 2: Filter to rows matching `(k_0..k_{m-1}, v0) IS NOT DISTINCT FROM (group_k, v0_win)`.
    const uint32_t j_nkeys = static_cast<uint32_t>(num_keys + 1u);
    std::vector<DeviceColumn> b_cols;
    std::vector<DeviceColumn> p_cols;
    b_cols.reserve(j_nkeys);
    p_cols.reserve(j_nkeys);
    for (size_t k = 0u; k < num_keys; ++k) {
        b_cols.push_back(std::move(p1_out_keys[k]));
        p_cols.push_back(ShareColumn(work_table.columns[k]));
    }
    b_cols.push_back(std::move(v0_win));
    p_cols.push_back(ShareColumn(work_table.columns[num_keys]));

    std::vector<TenzzaColumnView> b_views(j_nkeys);
    std::vector<TenzzaColumnView> p_views(j_nkeys);
    std::vector<TenzzaJoinKeySpec> j_keys(j_nkeys);
    for (uint32_t c = 0u; c < j_nkeys; ++c) {
        if (b_cols[c].dtype != p_cols[c].dtype) {
            return false;
        }
        if (JoinNeedsFlatKey(b_cols[c], state.device_id, false)) {
            EnsureFlatOnGpu(b_cols[c], state.device_id);
        }
        if (JoinNeedsFlatKey(p_cols[c], state.device_id, false)) {
            EnsureFlatOnGpu(p_cols[c], state.device_id);
        }
        b_views[c] = b_cols[c].MakeViewAllowIndexed();
        p_views[c] = p_cols[c].MakeViewAllowIndexed();
        std::memset(&j_keys[c], 0, sizeof(TenzzaJoinKeySpec));
        j_keys[c].build_col_idx = c;
        j_keys[c].probe_col_idx = c;
        j_keys[c].is_not_distinct_from = 1u;
        j_keys[c].cmp_op = static_cast<uint8_t>(TENZZA_JOIN_CMP_EQ);
    }

    TenzzaTableDesc b_desc;
    std::memset(&b_desc, 0, sizeof(b_desc));
    b_desc.num_cols = j_nkeys;
    b_desc.row_count = g_cnt;
    b_desc.cols = &b_views[0];

    TenzzaTableDesc p_desc;
    std::memset(&p_desc, 0, sizeof(p_desc));
    p_desc.num_cols = j_nkeys;
    p_desc.row_count = work_table.row_count;
    p_desc.cols = &p_views[0];

    DeviceBuffer d_tie_bitmask;
    if (work_table.has_filter_bitmask) {
        d_tie_bitmask = IntersectBitmasksOnGpu(work_table.filter_bitmask, work_table.filter_bitmask,
                                               work_table.row_count, state.device_id);
    } else {
        d_tie_bitmask.Allocate(BitmaskWordCount(work_table.row_count) * sizeof(uint64_t),
                               state.device_id);
    }

    TenzzaJoinPlanDesc jplan;
    std::memset(&jplan, 0, sizeof(jplan));
    jplan.join_kind = static_cast<int32_t>(TENZZA_JOIN_SEMI);
    jplan.variant_hint = TENZZA_JOIN_VARIANT_AUTO;
    jplan.num_keys = j_nkeys;
    jplan.is_not_distinct_from_mask = (j_nkeys < 32u) ? ((1u << j_nkeys) - 1u) : ~0u;
    jplan.keys = &j_keys[0];
    jplan.plan_flags = TENZZA_JOIN_PLAN_FLAG_BITMASK_OUT;
    if (work_table.has_filter_bitmask) {
        jplan.plan_flags |= TENZZA_JOIN_PLAN_FLAG_PROBE_FILTER_MASK;
    }

    TenzzaJoinResultDesc jres;
    std::memset(&jres, 0, sizeof(jres));
    jres.d_mark_valid_bits_out = d_tie_bitmask.As<uint64_t>();

    const int32_t jrc = api.join_core_eval(&b_desc, &p_desc, &jplan, &jres, state.device_id);
    if (jrc == TENZZA_ERR_CANCELLED) {
        throw InterruptException();
    }
    if (jrc != TENZZA_JOIN_OK) {
        return false;
    }
    RecordExecutedJoinVariant(state, jres.executed_variant);
    state.RecordKernelLaunch(1ULL);

    const uint64_t tie_count = jres.out_match_count;
    if (tie_count == 0ULL) {
        out_groups_out = 0ULL;
        return true;
    }

    const PrimitivesApiTable &papi = GetPrimitivesApi();
    if (tie_count == g_cnt) {
        // Early exit: every group already has a unique winning row on `v0`!
        d_win_rids_out.Allocate(tie_count * sizeof(uint32_t), state.device_id);
        uint64_t sel_n = 0ULL;
        CheckPrimStatus(papi.select_nonzero(nullptr, d_tie_bitmask.As<uint64_t>(),
                                            work_table.row_count, d_win_rids_out.As<uint32_t>(),
                                            &sel_n, state.device_id),
                        "SelectTwoKeyTieBreakWinRowIds:unique_select");
        state.RecordKernelLaunch(1ULL);
        out_groups_out = sel_n;
        return true;
    }

    // Step 3 (Pass 2): Break ties using `v1` over ONLY the surviving tied rows.
    if (tie_count * 8ULL < work_table.row_count) {
        DeviceBuffer d_tie_rids(tie_count * sizeof(uint32_t), state.device_id);
        uint64_t sel_n = 0ULL;
        CheckPrimStatus(papi.select_nonzero(nullptr, d_tie_bitmask.As<uint64_t>(),
                                            work_table.row_count, d_tie_rids.As<uint32_t>(),
                                            &sel_n, state.device_id),
                        "SelectTwoKeyTieBreakWinRowIds:compact_ties");
        state.RecordKernelLaunch(1ULL);
        if (sel_n == 0ULL) {
            out_groups_out = 0ULL;
            return true;
        }
        DeviceTable tie_work;
        tie_work.row_count = sel_n;
        tie_work.device_id = state.device_id;
        tie_work.columns.reserve(num_keys + 2u);
        for (size_t k = 0u; k < num_keys; ++k) {
            tie_work.columns.push_back(GatherColumn(work_table.columns[k],
                                                    d_tie_rids.As<int32_t>(), sel_n, false,
                                                    state.device_id));
        }
        tie_work.columns.push_back(GatherColumn(work_table.columns[num_keys + 1u],
                                                d_tie_rids.As<int32_t>(), sel_n, false,
                                                state.device_id));

        DeviceBuffer d_local_win_rids;
        if (!SelectOrderedDistinctWinRowIds(state, tie_work, num_keys, true, num_keys, is_desc[1],
                                            nulls_first[1], g_cnt, d_local_win_rids,
                                            out_groups_out)) {
            return false;
        }
        if (out_groups_out == 0ULL) {
            return true;
        }
        d_win_rids_out.Allocate(out_groups_out * sizeof(uint32_t), state.device_id);
        TenzzaColumnView src_v;
        std::memset(&src_v, 0, sizeof(src_v));
        src_v.d_data = d_tie_rids.Data();
        src_v.row_count = sel_n;
        src_v.dtype = TENZZA_DTYPE_U32;
        src_v.storage_kind = TENZZA_STORAGE_FLAT;
        TenzzaColumnView dst_v;
        std::memset(&dst_v, 0, sizeof(dst_v));
        dst_v.d_data = d_win_rids_out.Data();
        dst_v.row_count = out_groups_out;
        dst_v.dtype = TENZZA_DTYPE_U32;
        dst_v.storage_kind = TENZZA_STORAGE_FLAT;
        CheckPrimStatus(papi.gather(&src_v, d_local_win_rids.As<int32_t>(), out_groups_out, 0u,
                                    &dst_v, state.device_id),
                        "SelectTwoKeyTieBreakWinRowIds:map_local_win_rids");
        state.RecordKernelLaunch(1ULL);
        return true;
    }

    DeviceTable pass2_work;
    pass2_work.row_count = work_table.row_count;
    pass2_work.device_id = state.device_id;
    pass2_work.has_filter_bitmask = true;
    pass2_work.filter_bitmask = std::move(d_tie_bitmask);
    pass2_work.has_filter_surviving_count = true;
    pass2_work.filter_surviving_count = tie_count;
    pass2_work.columns.reserve(num_keys + 2u);
    for (size_t k = 0u; k < num_keys; ++k) {
        pass2_work.columns.push_back(ShareColumn(work_table.columns[k]));
    }
    pass2_work.columns.push_back(ShareColumn(work_table.columns[num_keys + 1u]));
    return SelectOrderedDistinctWinRowIds(state, pass2_work, num_keys, true, num_keys, is_desc[1],
                                          nulls_first[1], g_cnt, d_win_rids_out, out_groups_out);
}

// Unified dispatcher for 0, 1, or 2 non-key order columns (handling SQLNULL folding,
// Case A packed 64-bit single-pass ARG_MIN, and Case B 2-step tie-break cleanly).
bool SelectOrderedDistinctWinRowIdsMulti(ExecRuntimeState &state, DeviceTable &work_table,
                                         size_t num_keys, size_t num_ord_cols,
                                         const bool is_desc[2], const bool nulls_first[2],
                                         uint64_t ndv_hint, DeviceBuffer &d_win_rids_out,
                                         uint64_t &out_groups_out) {
    if (num_ord_cols == 0u) {
        return SelectOrderedDistinctWinRowIds(state, work_table, num_keys, false, num_keys, false,
                                              false, ndv_hint, d_win_rids_out, out_groups_out);
    }
    if (num_ord_cols == 1u) {
        return SelectOrderedDistinctWinRowIds(state, work_table, num_keys, true, num_keys,
                                              is_desc[0], nulls_first[0], ndv_hint, d_win_rids_out,
                                              out_groups_out);
    }
    if (num_ord_cols != 2u || num_keys + 2u > work_table.columns.size()) {
        return false;
    }

    const bool n0 = (work_table.columns[num_keys].logical_type.id() == LogicalTypeId::SQLNULL);
    const bool n1 = (work_table.columns[num_keys + 1u].logical_type.id() == LogicalTypeId::SQLNULL);
    if (n0 && n1) {
        return SelectOrderedDistinctWinRowIds(state, work_table, num_keys, false, num_keys, false,
                                              false, ndv_hint, d_win_rids_out, out_groups_out);
    }
    if (n0) {
        work_table.columns[num_keys] = std::move(work_table.columns[num_keys + 1u]);
        work_table.columns.pop_back();
        return SelectOrderedDistinctWinRowIds(state, work_table, num_keys, true, num_keys,
                                              is_desc[1], nulls_first[1], ndv_hint, d_win_rids_out,
                                              out_groups_out);
    }
    if (n1) {
        work_table.columns.pop_back();
        return SelectOrderedDistinctWinRowIds(state, work_table, num_keys, true, num_keys,
                                              is_desc[0], nulls_first[0], ndv_hint, d_win_rids_out,
                                              out_groups_out);
    }

    DeviceColumn packed_u64;
    if (TryPackTwoOrderColsToU64OnGpu(state, work_table.columns[num_keys],
                                      work_table.columns[num_keys + 1u], is_desc, nulls_first,
                                      packed_u64)) {
        DeviceTable packed_work;
        packed_work.row_count = work_table.row_count;
        packed_work.device_id = state.device_id;
        ShareFilterBitmaskMeta(work_table, packed_work);
        packed_work.columns.reserve(num_keys + 2u);
        for (size_t k = 0u; k < num_keys; ++k) {
            packed_work.columns.push_back(ShareColumn(work_table.columns[k]));
        }
        packed_work.columns.push_back(std::move(packed_u64));
        return SelectOrderedDistinctWinRowIds(state, packed_work, num_keys, true, num_keys, false,
                                              false, ndv_hint, d_win_rids_out, out_groups_out);
    }

    return SelectTwoKeyTieBreakWinRowIds(state, work_table, num_keys, is_desc, nulls_first,
                                         ndv_hint, d_win_rids_out, out_groups_out);
}

#ifdef TENZZA_PACKED_VARCHAR_130

void MarkUncondOrdDistProjRefs(const Expression &expr,
                               const std::unordered_map<uint64_t, size_t> &layer_bmap,
                               std::vector<uint8_t> &strict_used_out) {
    const ExpressionClass cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COLUMN_REF) {
        const BoundColumnRefExpression &cr = expr.Cast<BoundColumnRefExpression>();
        if (cr.depth == 0) {
            std::unordered_map<uint64_t, size_t>::const_iterator it =
                layer_bmap.find(PackBindingKey(cr.binding));
            if (it != layer_bmap.end() && it->second < strict_used_out.size()) {
                strict_used_out[it->second] = 1u;
            }
        }
        return;
    }
    if (cls == ExpressionClass::BOUND_REF) {
        const idx_t idx = expr.Cast<BoundReferenceExpression>().index;
        if (idx < strict_used_out.size()) {
            strict_used_out[static_cast<size_t>(idx)] = 1u;
        }
        return;
    }
    if (cls == ExpressionClass::BOUND_CASE || cls == ExpressionClass::BOUND_CONJUNCTION) {
        return;
    }
    if (cls == ExpressionClass::BOUND_OPERATOR &&
        expr.Cast<BoundOperatorExpression>().GetExpressionType() ==
            ExpressionType::OPERATOR_COALESCE) {
        return;
    }
    if (cls == ExpressionClass::BOUND_FUNCTION &&
        StringUtil::Lower(expr.Cast<BoundFunctionExpression>().function.name) == "nullif") {
        return;
    }
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) {
        MarkUncondOrdDistProjRefs(child, layer_bmap, strict_used_out);
    });
}

bool InlineSingleOrdDistProjLayer(unique_ptr<Expression> &expr_ptr, const ExecNode &proj_node,
                                  const std::unordered_map<uint64_t, size_t> &proj_bmap,
                                  size_t &budget) {
    if (!expr_ptr || budget == 0u) {
        return false;
    }
    --budget;
    const ExpressionClass cls = expr_ptr->GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COLUMN_REF) {
        const BoundColumnRefExpression &cr = expr_ptr->Cast<BoundColumnRefExpression>();
        if (cr.depth != 0) {
            return false;
        }
        std::unordered_map<uint64_t, size_t>::const_iterator it =
            proj_bmap.find(PackBindingKey(cr.binding));
        if (it == proj_bmap.end() || it->second >= proj_node.expressions.size() ||
            !proj_node.expressions[it->second]) {
            return false;
        }
        expr_ptr = proj_node.expressions[it->second]->Copy();
        return true;
    }
    if (cls == ExpressionClass::BOUND_REF) {
        const idx_t idx = expr_ptr->Cast<BoundReferenceExpression>().index;
        if (idx >= proj_node.expressions.size() || !proj_node.expressions[idx]) {
            return false;
        }
        expr_ptr = proj_node.expressions[idx]->Copy();
        return true;
    }
    bool ok = true;
    ExpressionIterator::EnumerateChildren(*expr_ptr, [&](unique_ptr<Expression> &child) {
        if (ok && !InlineSingleOrdDistProjLayer(child, proj_node, proj_bmap, budget)) {
            ok = false;
        }
    });
    return ok;
}

bool NormalizeOrdDistBaseBoundRefs(unique_ptr<Expression> &expr_ptr,
                                   const std::vector<StoreColSpec> &base_specs,
                                   const vector<ColumnBinding> &base_bindings) {
    if (!expr_ptr) {
        return false;
    }
    if (expr_ptr->GetExpressionClass() == ExpressionClass::BOUND_REF) {
        const idx_t idx = expr_ptr->Cast<BoundReferenceExpression>().index;
        if (idx >= base_specs.size() || idx >= base_bindings.size()) {
            return false;
        }
        expr_ptr = make_uniq<BoundColumnRefExpression>(
            base_specs[static_cast<size_t>(idx)].logical_type,
            base_bindings[static_cast<size_t>(idx)]);
        return true;
    }
    bool ok = true;
    ExpressionIterator::EnumerateChildren(*expr_ptr, [&](unique_ptr<Expression> &child) {
        if (ok && !NormalizeOrdDistBaseBoundRefs(child, base_specs, base_bindings)) {
            ok = false;
        }
    });
    return ok;
}

#endif // TENZZA_PACKED_VARCHAR_130

} // namespace

#ifdef TENZZA_PACKED_VARCHAR_130

// Late-materialization Ordered `DISTINCT ON` over `[PROJ*] -> [FILTER] -> SEQ_SCAN`:
// materializes ONLY the key + single order columns, runs single-pass GPU ARG_MIN/ARG_MAX
// to compute the `G` winning row IDs, then late-decodes wide payload columns ONLY for `G` rows!
bool TryExecuteOrderedDistinctOnOverStoreScan(ExecRuntimeState &state, const ExecNode &node,
                                              DeviceTable &out_table) {
    OrderedDistinctAnalysis analysis;
    if (!AnalyzeOrderedDistinctNode(state, node, analysis)) {
        return false;
    }

    std::vector<const ExecNode *> mid_projs;
    const ExecNode *mid_filter = nullptr;
    const ExecNode *cur_child = node.children[0].get();
    while (cur_child != nullptr && cur_child->kind == ExecNodeKind::PROJECTION &&
           mid_projs.size() < kMaxOrdDistProjDepth) {
        if (cur_child->children.size() != 1u || !cur_child->children[0] ||
            cur_child->expressions.size() != cur_child->output_bindings.size() ||
            IsNodeCteCachedOrdDist(state, *cur_child)) {
            return false;
        }
        mid_projs.push_back(cur_child);
        cur_child = cur_child->children[0].get();
    }
    if (cur_child != nullptr && cur_child->kind == ExecNodeKind::FILTER) {
        if (cur_child->children.size() != 1u || !cur_child->children[0] ||
            IsNodeCteCachedOrdDist(state, *cur_child)) {
            return false;
        }
        mid_filter = cur_child;
        cur_child = cur_child->children[0].get();
    }
    const ExecNode *scan_node = cur_child;
    if (!scan_node || scan_node->kind != ExecNodeKind::SEQ_SCAN ||
        IsNodeCteCachedOrdDist(state, *scan_node)) {
        return false;
    }

    StoreScanSource src;
    if (!TryResolveStoreScanSource(state, *scan_node, src)) {
        return false;
    }
    if (src.total_rows > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
        return false;
    }
    std::vector<StoreColSpec> scan_out_specs;
    if (!ResolveScanOutputSpecs(src, *scan_node, scan_out_specs)) {
        return false;
    }

    std::vector<StoreColSpec> base_specs;
    const vector<ColumnBinding> *base_binds_ptr =
        mid_filter ? &mid_filter->output_bindings : &scan_node->output_bindings;
    if (mid_filter && !mid_filter->projection_map.empty()) {
        base_specs.reserve(mid_filter->projection_map.size());
        for (size_t i = 0u; i < mid_filter->projection_map.size(); ++i) {
            const idx_t idx = mid_filter->projection_map[i];
            if (idx >= scan_out_specs.size()) {
                return false;
            }
            base_specs.push_back(scan_out_specs[idx]);
        }
    } else {
        base_specs = scan_out_specs;
    }
    if (base_specs.size() != base_binds_ptr->size()) {
        return false;
    }
    const vector<ColumnBinding> base_bindings = *base_binds_ptr;

    std::vector<std::unordered_map<uint64_t, size_t>> mid_bmaps(mid_projs.size());
    std::vector<std::vector<uint8_t>> mid_strict_used(mid_projs.size());
    for (size_t p = 0u; p < mid_projs.size(); ++p) {
        const ExecNode *mp = mid_projs[p];
        mid_bmaps[p].reserve(mp->output_bindings.size());
        for (size_t i = 0u; i < mp->output_bindings.size(); ++i) {
            mid_bmaps[p][PackBindingKey(mp->output_bindings[i])] = i;
        }
        mid_strict_used[p].assign(mp->expressions.size(), 0u);
    }
    if (!mid_projs.empty()) {
        for (size_t k = 0u; k < node.expressions.size(); ++k) {
            MarkUncondOrdDistProjRefs(*node.expressions[k], mid_bmaps[0], mid_strict_used[0]);
        }
        for (size_t o = 0u; o < analysis.non_key_count; ++o) {
            MarkUncondOrdDistProjRefs(*node.orders[analysis.non_key_order_idx[o]].expression,
                                      mid_bmaps[0], mid_strict_used[0]);
        }
        for (size_t p = 0u; p + 1u < mid_projs.size(); ++p) {
            for (size_t i = 0u; i < mid_projs[p]->expressions.size(); ++i) {
                if (mid_strict_used[p][i] != 0u && mid_projs[p]->expressions[i]) {
                    MarkUncondOrdDistProjRefs(*mid_projs[p]->expressions[i], mid_bmaps[p + 1u],
                                              mid_strict_used[p + 1u]);
                }
            }
        }
        for (size_t p = 0u; p < mid_projs.size(); ++p) {
            for (size_t i = 0u; i < mid_projs[p]->expressions.size(); ++i) {
                if (!mid_projs[p]->expressions[i]) {
                    return false;
                }
                const Expression &pe = *mid_projs[p]->expressions[i];
                CheckNonBinaryCollationOrThrow(pe);
                if (pe.IsVolatile() || pe.HasSubquery() || ExprContainsErrorFunction(pe)) {
                    return false;
                }
                if (!pruner_helpers::IsNonThrowingPayloadExpr(pe) && mid_strict_used[p][i] == 0u) {
                    return false;
                }
            }
        }
    }

    std::unordered_map<uint64_t, size_t> base_bind_to_slot;
    base_bind_to_slot.reserve(base_bindings.size());
    for (size_t i = 0u; i < base_bindings.size(); ++i) {
        base_bind_to_slot[PackBindingKey(base_bindings[i])] = i;
    }

    std::unordered_set<uint64_t> needed_binds;
    std::unordered_set<idx_t> needed_refs;
    bool bad_ref = false;

    vector<unique_ptr<Expression>> inlined_keys;
    inlined_keys.reserve(node.expressions.size());
    for (size_t k = 0u; k < node.expressions.size(); ++k) {
        unique_ptr<Expression> cp = node.expressions[k]->Copy();
        size_t budget = kMaxOrdDistInlinedNodes;
        for (size_t p = 0u; p < mid_projs.size(); ++p) {
            if (!InlineSingleOrdDistProjLayer(cp, *mid_projs[p], mid_bmaps[p], budget)) {
                return false;
            }
        }
        if (!NormalizeOrdDistBaseBoundRefs(cp, base_specs, base_bindings) || cp->IsVolatile() ||
            cp->HasSubquery() || ExprContainsErrorFunction(*cp) ||
            !IsOrdDistKeyEligibleType(cp->return_type)) {
            return false;
        }
        CheckNonBinaryCollationOrThrow(*cp);
        if (!CollectExprRefsRecursive(*cp, needed_binds, needed_refs, bad_ref) || bad_ref ||
            !needed_refs.empty()) {
            return false;
        }
        inlined_keys.push_back(std::move(cp));
    }

    unique_ptr<Expression> inlined_ords[2];
    bool eff_is_desc[2] = {false, false};
    bool eff_nulls_first[2] = {false, false};
    size_t eff_ord_count = 0u;
    for (size_t o = 0u; o < analysis.non_key_count; ++o) {
        unique_ptr<Expression> cur_ord =
            node.orders[analysis.non_key_order_idx[o]].expression->Copy();
        size_t budget = kMaxOrdDistInlinedNodes;
        for (size_t p = 0u; p < mid_projs.size(); ++p) {
            if (!InlineSingleOrdDistProjLayer(cur_ord, *mid_projs[p], mid_bmaps[p], budget)) {
                return false;
            }
        }
        if (!NormalizeOrdDistBaseBoundRefs(cur_ord, base_specs, base_bindings) ||
            cur_ord->IsVolatile() || cur_ord->HasSubquery() ||
            ExprContainsErrorFunction(*cur_ord) ||
            !IsOrdDistOrderEligibleType(cur_ord->return_type)) {
            return false;
        }
        CheckNonBinaryCollationOrThrow(*cur_ord);
        // If after inlining `cur_ord` matches a distinct key or earlier order key, skip it.
        bool redundant_after_inline = false;
        for (size_t k = 0u; k < inlined_keys.size(); ++k) {
            if (cur_ord->return_type == inlined_keys[k]->return_type &&
                cur_ord->Equals(*inlined_keys[k])) {
                redundant_after_inline = true;
                break;
            }
        }
        for (size_t prev = 0u; !redundant_after_inline && prev < eff_ord_count; ++prev) {
            if (cur_ord->return_type == inlined_ords[prev]->return_type &&
                cur_ord->Equals(*inlined_ords[prev])) {
                redundant_after_inline = true;
                break;
            }
        }
        if (!redundant_after_inline) {
            if (!CollectExprRefsRecursive(*cur_ord, needed_binds, needed_refs, bad_ref) ||
                bad_ref || !needed_refs.empty()) {
                return false;
            }
            inlined_ords[eff_ord_count] = std::move(cur_ord);
            eff_is_desc[eff_ord_count] = analysis.is_desc[o];
            eff_nulls_first[eff_ord_count] = analysis.nulls_first[o];
            ++eff_ord_count;
        }
    }

    std::vector<StoreColSpec> work_col_specs;
    vector<ColumnBinding> work_col_bindings;
    work_col_specs.reserve(needed_binds.size());
    work_col_bindings.reserve(needed_binds.size());
    for (std::unordered_set<uint64_t>::const_iterator it = needed_binds.begin();
         it != needed_binds.end(); ++it) {
        std::unordered_map<uint64_t, size_t>::const_iterator bit = base_bind_to_slot.find(*it);
        if (bit == base_bind_to_slot.end()) {
            return false;
        }
        work_col_specs.push_back(base_specs[bit->second]);
        work_col_bindings.push_back(base_bindings[bit->second]);
    }

    if (src.total_rows == 0ULL) {
        out_table = MakeEmptyTableFromSchema(node.output_types, node.output_bindings,
                                             state.device_id);
        return true;
    }

    std::unordered_map<uint32_t, DeviceColumn> resident_refs;
    bool has_sel = false;
    DeviceBuffer d_surv_ids;
    uint64_t surviving = src.total_rows;
    DeviceColumn pred_col;
    DeviceBuffer direct_bitmask;
    const bool has_any_filter =
        (scan_node->table_filters && !scan_node->table_filters->filters.empty()) ||
        !scan_node->expressions.empty() ||
        (mid_filter != nullptr && !mid_filter->expressions.empty());
    if (!TryEvalStoreScanFiltersToSelection(
            state, src, *scan_node, mid_filter, scan_out_specs, resident_refs, has_sel, d_surv_ids,
            surviving, &pred_col, has_any_filter, true, false, &direct_bitmask)) {
        return false;
    }

    DeviceBuffer d_filter_bits;
    bool use_lazy_filter_mask = false;
    uint64_t eff_rows = surviving;
    if (has_sel) {
        if (!direct_bitmask.Empty()) {
            d_filter_bits = std::move(direct_bitmask);
            use_lazy_filter_mask = true;
        } else if (pred_col.row_count == src.total_rows && pred_col.dtype == TENZZA_DTYPE_BOOL &&
                   d_surv_ids.Empty()) {
            d_filter_bits = PackBoolColumnToBitmaskOnGpu(pred_col, state.device_id);
            state.RecordKernelLaunch(1ULL);
            use_lazy_filter_mask = true;
        }
        if (use_lazy_filter_mask) {
            uint64_t pop_surv = 0ULL;
            if (TryCountBitmaskSetBitsOnGpu(state, d_filter_bits, src.total_rows, pop_surv)) {
                eff_rows = pop_surv;
                if (pop_surv == 0ULL) {
                    out_table = MakeEmptyTableFromSchema(node.output_types, node.output_bindings,
                                                         state.device_id);
                    return true;
                }
            } else {
                eff_rows = src.total_rows;
            }
        } else if (surviving == 0ULL) {
            out_table = MakeEmptyTableFromSchema(node.output_types, node.output_bindings,
                                                 state.device_id);
            return true;
        }
    }

    auto materialize_work_base = [&](bool compact_now, DeviceTable &base_out) -> bool {
        if (compact_now && use_lazy_filter_mask) {
            d_surv_ids.Allocate(std::max<uint64_t>(1ULL, eff_rows) * sizeof(uint32_t),
                                state.device_id);
            const PrimitivesApiTable &papi = GetPrimitivesApi();
            CheckPrimStatus(papi.select_nonzero(nullptr, d_filter_bits.As<uint64_t>(),
                                                src.total_rows, d_surv_ids.As<uint32_t>(),
                                                &surviving, state.device_id),
                            "TryExecuteOrderedDistinctOnOverStoreScan:compact_mask");
            state.RecordKernelLaunch(1ULL);
            use_lazy_filter_mask = false;
            eff_rows = surviving;
            if (surviving == 0ULL) {
                return true;
            }
        }
        const bool use_rids = has_sel && !use_lazy_filter_mask;
        std::vector<DeviceColumn> wcols;
        if (!work_col_specs.empty()) {
            if (!MaterializeSelectedStoreColsOnGpu(
                    state, src, work_col_specs, use_rids ? d_surv_ids.As<int32_t>() : nullptr,
                    use_rids ? surviving : src.total_rows, resident_refs, wcols,
                    use_rids ? &d_surv_ids : nullptr)) {
                return false;
            }
        }
        base_out = DeviceTable();
        base_out.row_count = use_rids ? surviving : src.total_rows;
        base_out.device_id = state.device_id;
        base_out.bindings = work_col_bindings;
        base_out.columns = std::move(wcols);
        if (use_lazy_filter_mask) {
            base_out.has_filter_bitmask = true;
            base_out.filter_bitmask = d_filter_bits.Share();
            base_out.has_filter_surviving_count = (eff_rows <= src.total_rows);
            base_out.filter_surviving_count = eff_rows;
        }
        return true;
    };

    DeviceTable work_base;
    if (!materialize_work_base(false, work_base)) {
        return false;
    }

    DeviceTable work_table;
    for (int eval_pass = 0; eval_pass < 2; ++eval_pass) {
        try {
            work_table = DeviceTable();
            work_table.row_count = work_base.row_count;
            work_table.device_id = state.device_id;
            ShareFilterBitmaskMeta(work_base, work_table);
            work_table.columns.reserve(inlined_keys.size() + eff_ord_count + 1u);
            for (size_t k = 0u; k < inlined_keys.size(); ++k) {
                work_table.columns.push_back(EvaluateExprOnGpu(
                    state, work_base, *inlined_keys[k], ExprLoweringSite::GROUP_BY_KEY));
            }
            for (size_t o = 0u; o < eff_ord_count; ++o) {
                work_table.columns.push_back(EvaluateExprOnGpu(
                    state, work_base, *inlined_ords[o], ExprLoweringSite::AGG_INPUT));
            }
            break;
        } catch (const OutOfRangeException &) {
            if (eval_pass == 0 && use_lazy_filter_mask) {
                if (!materialize_work_base(true, work_base)) {
                    return false;
                }
                if (surviving == 0ULL) {
                    out_table = MakeEmptyTableFromSchema(node.output_types, node.output_bindings,
                                                         state.device_id);
                    return true;
                }
                continue;
            }
            throw;
        } catch (const ConversionException &) {
            if (eval_pass == 0 && use_lazy_filter_mask) {
                if (!materialize_work_base(true, work_base)) {
                    return false;
                }
                if (surviving == 0ULL) {
                    out_table = MakeEmptyTableFromSchema(node.output_types, node.output_bindings,
                                                         state.device_id);
                    return true;
                }
                continue;
            }
            throw;
        }
    }

    std::vector<const Expression *> key_ptrs;
    key_ptrs.reserve(node.expressions.size());
    for (size_t k = 0u; k < node.expressions.size(); ++k) {
        key_ptrs.push_back(node.expressions[k].get());
    }
    const uint64_t opt_card =
        node.has_estimated_cardinality ? node.estimated_cardinality : 0ULL;
    const uint64_t ndv_hint =
        EstimateKeyExprsNdv(state, node.children[0].get(), key_ptrs, eff_rows, opt_card);

    DeviceBuffer d_win_rids;
    uint64_t out_groups = 0ULL;
    if (!SelectOrderedDistinctWinRowIdsMulti(state, work_table, inlined_keys.size(), eff_ord_count,
                                             eff_is_desc, eff_nulls_first, ndv_hint, d_win_rids,
                                             out_groups)) {
        return false;
    }

    if (out_groups == 0ULL) {
        out_table = MakeEmptyTableFromSchema(node.output_types, node.output_bindings,
                                             state.device_id);
        return true;
    }

    DeviceBuffer d_base_rids;
    const int32_t *base_rid_ptr = d_win_rids.As<int32_t>();
    const DeviceBuffer *base_rid_buf = &d_win_rids;
    if (has_sel && !use_lazy_filter_mask) {
        d_base_rids.Allocate(out_groups * sizeof(uint32_t), state.device_id);
        TenzzaColumnView surv_v;
        std::memset(&surv_v, 0, sizeof(surv_v));
        surv_v.d_data = d_surv_ids.Data();
        surv_v.row_count = surviving;
        surv_v.dtype = TENZZA_DTYPE_U32;
        surv_v.storage_kind = TENZZA_STORAGE_FLAT;
        TenzzaColumnView map_v;
        std::memset(&map_v, 0, sizeof(map_v));
        map_v.d_data = d_base_rids.Data();
        map_v.row_count = out_groups;
        map_v.dtype = TENZZA_DTYPE_U32;
        map_v.storage_kind = TENZZA_STORAGE_FLAT;
        const PrimitivesApiTable &papi = GetPrimitivesApi();
        CheckPrimStatus(papi.gather(&surv_v, d_win_rids.As<int32_t>(), out_groups, 0u, &map_v,
                                    state.device_id),
                        "TryExecuteOrderedDistinctOnOverStoreScan:map_win_rids");
        state.RecordKernelLaunch(1ULL);
        base_rid_ptr = d_base_rids.As<int32_t>();
        base_rid_buf = &d_base_rids;
    }

    if (mid_projs.empty()) {
        if (TryMaterializeTinyTzdbRowsToHostTable(
                state, src, base_specs, node.output_types, node.output_bindings, base_rid_ptr,
                out_groups, "TryExecuteOrderedDistinctOnOverStoreScan:host_direct_d2h",
                out_table)) {
            return true;
        }
    }
    std::vector<DeviceColumn> final_base_cols;
    if (!MaterializeSelectedStoreColsOnGpu(state, src, base_specs, base_rid_ptr, out_groups,
                                           resident_refs, final_base_cols, base_rid_buf)) {
        return false;
    }
    DeviceTable stage;
    stage.row_count = out_groups;
    stage.device_id = state.device_id;
    stage.bindings = base_bindings;
    stage.columns = std::move(final_base_cols);
    for (size_t p = mid_projs.size(); p > 0u; --p) {
        stage = ExecuteProjectionNodeWithInput(state, *mid_projs[p - 1u], std::move(stage));
    }
    stage.bindings = node.output_bindings;
    out_table = std::move(stage);
    return true;
}

#endif // TENZZA_PACKED_VARCHAR_130

// General Single-Pass GPU ARG_MIN / ARG_MAX for Ordered `DISTINCT ON` over any child DeviceTable:
// preserves lazy `input.has_filter_bitmask` and `StoreRef` zero-copy without eager compaction or
// full-table sorting, then gathers payload columns ONLY for the `G` surviving winning rows!
bool TryExecuteOrderedDistinctOnAsArgMinMax(ExecRuntimeState &state, const ExecNode &node,
                                            DeviceTable &input, DeviceTable &out_table) {
    OrderedDistinctAnalysis analysis;
    if (!AnalyzeOrderedDistinctNode(state, node, analysis)) {
        return false;
    }
    if (input.row_count == 0ULL) {
        out_table = MakeEmptyTableFromSchema(node.output_types, node.output_bindings,
                                             state.device_id);
        return true;
    }
    if (input.row_count > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
        return false;
    }

    if (input.has_filter_bitmask) {
        bool need_pre_compact = false;
        for (size_t k = 0u; k < node.expressions.size(); ++k) {
            if (node.expressions[k] && ExprContainsErrorFunction(*node.expressions[k])) {
                need_pre_compact = true;
                break;
            }
        }
        for (size_t o = 0u; !need_pre_compact && o < analysis.non_key_count; ++o) {
            if (ExprContainsErrorFunction(*node.orders[analysis.non_key_order_idx[o]].expression)) {
                need_pre_compact = true;
            }
        }
        if (need_pre_compact) {
            EnsureCompactedOnGpu(input, state.device_id);
            if (input.row_count == 0ULL) {
                out_table = MakeEmptyTableFromSchema(node.output_types, node.output_bindings,
                                                     state.device_id);
                return true;
            }
        }
    }

    DeviceTable work_table;
    for (int eval_pass = 0; eval_pass < 2; ++eval_pass) {
        try {
            work_table = DeviceTable();
            work_table.row_count = input.row_count;
            work_table.device_id = state.device_id;
            ShareFilterBitmaskMeta(input, work_table);
            work_table.columns.reserve(node.expressions.size() + analysis.non_key_count + 1u);
            for (size_t k = 0u; k < node.expressions.size(); ++k) {
                work_table.columns.push_back(EvaluateExprOnGpu(
                    state, input, *node.expressions[k], ExprLoweringSite::GROUP_BY_KEY));
            }
            for (size_t o = 0u; o < analysis.non_key_count; ++o) {
                work_table.columns.push_back(EvaluateExprOnGpu(
                    state, input, *node.orders[analysis.non_key_order_idx[o]].expression,
                    ExprLoweringSite::AGG_INPUT));
            }
            break;
        } catch (const OutOfRangeException &) {
            if (eval_pass == 0 && input.has_filter_bitmask) {
                EnsureCompactedOnGpu(input, state.device_id);
                if (input.row_count == 0ULL) {
                    out_table = MakeEmptyTableFromSchema(node.output_types, node.output_bindings,
                                                         state.device_id);
                    return true;
                }
                continue;
            }
            throw;
        } catch (const ConversionException &) {
            if (eval_pass == 0 && input.has_filter_bitmask) {
                EnsureCompactedOnGpu(input, state.device_id);
                if (input.row_count == 0ULL) {
                    out_table = MakeEmptyTableFromSchema(node.output_types, node.output_bindings,
                                                         state.device_id);
                    return true;
                }
                continue;
            }
            throw;
        }
    }

    uint64_t eff_rows = input.row_count;
    if (input.has_filter_bitmask) {
        if (input.has_filter_surviving_count && input.filter_surviving_count <= input.row_count) {
            eff_rows = input.filter_surviving_count;
        } else if (input.row_count >= 65536ULL && !input.filter_bitmask.Empty()) {
            uint64_t pop = 0ULL;
            if (TryCountBitmaskSetBitsOnGpu(state, input.filter_bitmask, input.row_count, pop)) {
                eff_rows = std::min<uint64_t>(pop, input.row_count);
            }
        }
    }
    if (eff_rows == 0ULL) {
        out_table = MakeEmptyTableFromSchema(node.output_types, node.output_bindings,
                                             state.device_id);
        return true;
    }

    std::vector<const Expression *> key_ptrs;
    key_ptrs.reserve(node.expressions.size());
    for (size_t k = 0u; k < node.expressions.size(); ++k) {
        key_ptrs.push_back(node.expressions[k].get());
    }
    const uint64_t opt_card =
        node.has_estimated_cardinality ? node.estimated_cardinality : 0ULL;
    const uint64_t ndv_hint =
        EstimateKeyExprsNdv(state, node.children[0].get(), key_ptrs, eff_rows, opt_card);

    DeviceBuffer d_win_rids;
    uint64_t out_groups = 0ULL;
    if (!SelectOrderedDistinctWinRowIdsMulti(state, work_table, node.expressions.size(),
                                             analysis.non_key_count, analysis.is_desc,
                                             analysis.nulls_first, ndv_hint, d_win_rids,
                                             out_groups)) {
        return false;
    }

    if (out_groups == 0ULL) {
        out_table = MakeEmptyTableFromSchema(node.output_types, node.output_bindings,
                                             state.device_id);
        return true;
    }

    DeviceTable out =
        GatherTable(input, d_win_rids.As<int32_t>(), out_groups, false, state.device_id);
    out.bindings = node.output_bindings;
    out_table = std::move(out);
    return true;
}

} // namespace ops_detail
} // namespace tenzza
} // namespace duckdb
