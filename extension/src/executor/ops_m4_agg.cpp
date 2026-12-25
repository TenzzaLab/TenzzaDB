// SPDX-License-Identifier: Apache-2.0
// M4 Tier-1 General Aggregate GPU Executor (strict -std=c++11).
// Implements STRING_AGG / LIST_AGG / ARRAY_AGG (ORDER BY / DISTINCT) and
// Multi-Point QUANTILE / MODE over the frozen M4 C11 Engine ABI.

#include "executor/ops_m4_general.hpp"
#include "executor/ops_m4_internal.hpp"

#include "abi/column_bridge.hpp"
#include "abi/nested_column_bridge.hpp"
#include "abi/ops_dispatch.hpp"
#include "abi/primitives_loader.hpp"
#include "executor/cancel_bridge.hpp"
#include "executor/composite_keys.hpp"
#include "executor/ops_agg_ext.hpp"
#include "executor/ops_agg_hll_ext.hpp"
#include "executor/ops_internal.hpp"
#include "executor/ops_m4_temporal_helpers.hpp"
#include "planner/column_type.hpp"

#include "duckdb/common/exception.hpp"
#include "duckdb/common/serializer/binary_deserializer.hpp"
#include "duckdb/common/serializer/binary_serializer.hpp"
#include "duckdb/common/serializer/memory_stream.hpp"
#include "duckdb/common/types/value.hpp"
#include "duckdb/planner/expression/bound_aggregate_expression.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace duckdb {
namespace tenzza {

namespace {

DeviceColumn MakeSingleNullColumnForType(const LogicalType &ltype, int32_t device_id) {
    if (m4_detail::IsNativeNestedOrArrayType(ltype)) {
        return MakeAllNullNativeNestedColumnOnGpu(ltype, 1ULL, device_id);
    }
    return MakeAllNullColumnOnGpu(ltype, 1ULL, device_id);
}

// Computes exact per-row group_ids[0..N-1] mapping each input row to its matching row index
// [0..G-1] inside `unique_key_cols` via Tier-1 GPU hash join (J2, IS NOT DISTINCT FROM) +
// radix sort by probe_row_id.
DeviceBuffer ComputePerRowGroupIdsOnGpu(ExecRuntimeState &state,
                                        const std::vector<DeviceColumn> &input_key_cols,
                                        const std::vector<DeviceColumn> &unique_key_cols,
                                        uint64_t input_rows, uint64_t num_groups) {
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    if (!api.HasHashJoin() || papi.radix_sort == nullptr) {
        throw NotImplementedException(
            "GPU hash join and radix_sort primitives required for grouped M4 aggregates");
    }
    const size_t num_keys = input_key_cols.size();
    if (num_keys == 0u || num_keys != unique_key_cols.size() ||
        num_keys > TENZZA_JOIN_MAX_KEYS) {
        throw NotImplementedException("Grouped M4 aggregate key count out of supported [1..16] range");
    }

    std::vector<DeviceColumn> flat_probe;
    std::vector<DeviceColumn> flat_build;
    flat_probe.reserve(num_keys);
    flat_build.reserve(num_keys);
    std::vector<TenzzaColumnView> probe_views;
    std::vector<TenzzaColumnView> build_views;
    probe_views.reserve(num_keys);
    build_views.reserve(num_keys);
    std::vector<TenzzaJoinKeySpec> jkeys(num_keys);
    uint32_t ndf_mask = 0u;

    for (size_t k = 0u; k < num_keys; ++k) {
        DeviceColumn pk = ShareColumn(input_key_cols[k]);
        DeviceColumn bk = ShareColumn(unique_key_cols[k]);
        if (pk.IsNativeNested()) {
            pk = EncodeNativeNestedSortKeyOnGpu(pk, state.device_id);
        } else if (pk.logical_type.id() == LogicalTypeId::INTERVAL ||
                   pk.logical_type.id() == LogicalTypeId::TIME_TZ) {
            pk = MakeTemporalComparisonKey(state, pk);
        } else if (pk.IsStoreRef() || pk.IsTransientDict()) {
            EnsureFlatOnGpu(pk, state.device_id);
        }
        if (bk.IsNativeNested()) {
            bk = EncodeNativeNestedSortKeyOnGpu(bk, state.device_id);
        } else if (bk.logical_type.id() == LogicalTypeId::INTERVAL ||
                   bk.logical_type.id() == LogicalTypeId::TIME_TZ) {
            bk = MakeTemporalComparisonKey(state, bk);
        } else if (bk.IsStoreRef() || bk.IsTransientDict()) {
            EnsureFlatOnGpu(bk, state.device_id);
        }
        if (pk.dtype != bk.dtype) {
            bk = CastColumnOnGpu(state, bk, pk.logical_type);
        }
        flat_probe.push_back(std::move(pk));
        flat_build.push_back(std::move(bk));
        probe_views.push_back(flat_probe.back().MakeView());
        build_views.push_back(flat_build.back().MakeView());

        std::memset(&jkeys[k], 0, sizeof(TenzzaJoinKeySpec));
        jkeys[k].build_col_idx = static_cast<uint32_t>(k);
        jkeys[k].probe_col_idx = static_cast<uint32_t>(k);
        jkeys[k].is_not_distinct_from = 1u;
        jkeys[k].cmp_op = static_cast<uint8_t>(TENZZA_JOIN_CMP_EQ);
        ndf_mask |= JoinNullSafeBit(k);
    }

    TenzzaTableDesc build_desc;
    std::memset(&build_desc, 0, sizeof(build_desc));
    build_desc.num_cols = static_cast<uint32_t>(num_keys);
    build_desc.row_count = num_groups;
    build_desc.cols = build_views.data();

    TenzzaTableDesc probe_desc;
    std::memset(&probe_desc, 0, sizeof(probe_desc));
    probe_desc.num_cols = static_cast<uint32_t>(num_keys);
    probe_desc.row_count = input_rows;
    probe_desc.cols = probe_views.data();

    TenzzaJoinPlanDesc jplan;
    std::memset(&jplan, 0, sizeof(jplan));
    jplan.join_kind = static_cast<int32_t>(TENZZA_JOIN_INNER);
    jplan.variant_hint = static_cast<int32_t>(TENZZA_JOIN_VARIANT_J2_CHAINED_PROBE);
    jplan.num_keys = static_cast<uint32_t>(num_keys);
    jplan.is_not_distinct_from_mask = ndf_mask;
    jplan.keys = jkeys.data();

    DeviceBuffer d_probe_ids(std::max<uint64_t>(1ULL, input_rows) * sizeof(int32_t),
                             state.device_id);
    DeviceBuffer d_build_ids(std::max<uint64_t>(1ULL, input_rows) * sizeof(int32_t),
                             state.device_id);
    TenzzaJoinResultDesc jres;
    std::memset(&jres, 0, sizeof(jres));
    jres.capacity_pairs = input_rows;
    jres.d_probe_row_ids_out = d_probe_ids.As<int32_t>();
    jres.d_build_row_ids_out = d_build_ids.As<int32_t>();

    DispatchJoinCore(build_desc, probe_desc, jplan, jres, state.device_id);
    state.RecordKernelLaunch(1ULL);
    if (jres.out_match_count != input_rows) {
        throw InternalException(
            "Grouped M4 aggregate group-ID join cardinality mismatch: expected " +
            std::to_string(input_rows) + ", got " + std::to_string(jres.out_match_count));
    }

    // Sort (probe_row_id -> group_id) by probe_row_id so d_group_ids[r] maps input row r -> group.
    DeviceBuffer d_sorted_probe(std::max<uint64_t>(1ULL, input_rows) * sizeof(int32_t),
                                state.device_id);
    DeviceBuffer d_group_ids(std::max<uint64_t>(1ULL, input_rows) * sizeof(uint32_t),
                             state.device_id);
    TenzzaColumnView k_in;
    std::memset(&k_in, 0, sizeof(k_in));
    k_in.d_data = d_probe_ids.Data();
    k_in.row_count = input_rows;
    k_in.dtype = TENZZA_DTYPE_I32;
    k_in.storage_kind = TENZZA_STORAGE_FLAT;

    TenzzaColumnView k_out;
    std::memset(&k_out, 0, sizeof(k_out));
    k_out.d_data = d_sorted_probe.Data();
    k_out.row_count = input_rows;
    k_out.dtype = TENZZA_DTYPE_I32;
    k_out.storage_kind = TENZZA_STORAGE_FLAT;

    CheckPrimStatus(
        papi.radix_sort(&k_in, reinterpret_cast<const uint32_t *>(d_build_ids.As<int32_t>()),
                        static_cast<uint32_t>(TENZZA_ORDER_ASC), &k_out,
                        d_group_ids.As<uint32_t>(), state.device_id),
        "ComputePerRowGroupIdsOnGpu:radix_sort");
    state.RecordKernelLaunch(1ULL);
    return d_group_ids;
}

} // namespace

// ============================================================================
// 4. STRING_AGG / LIST_AGG / ARRAY_AGG & Multi-Point QUANTILE / MODE
// ============================================================================

bool TryExtractStringAggSeparator(const BoundAggregateExpression &agg_expr,
                                  std::string &sep_out, bool &sep_is_null_out) {
    sep_out = ",";
    sep_is_null_out = false;
    if (agg_expr.bind_info && agg_expr.function.serialize) {
        try {
            MemoryStream stream;
            {
                BinarySerializer serializer(stream);
                serializer.Begin();
                agg_expr.function.serialize(serializer, agg_expr.bind_info, agg_expr.function);
                serializer.End();
            }
            stream.Rewind();
            BinaryDeserializer deserializer(stream);
            deserializer.Begin();
            string sep;
            deserializer.ReadProperty(100, "separator", sep);
            deserializer.End();
            sep_out = sep;
            return true;
        } catch (...) {
            // Fall through to children[1] check or default ",".
        }
    }
    if (agg_expr.children.size() == 2u && agg_expr.children[1]) {
        Value v;
        if (!m4_detail::TryExtractConstValueNoClient(*agg_expr.children[1], v)) {
            return false;
        }
        if (v.IsNull()) {
            sep_is_null_out = true;
            sep_out.clear();
            return true;
        }
        if (v.type().id() != LogicalTypeId::VARCHAR) {
            return false;
        }
        sep_out = StringValue::Get(v);
        return true;
    }
    return agg_expr.children.size() == 1u;
}

bool TryExtractMultiQuantileParams(const BoundAggregateExpression &agg_expr,
                                   std::vector<double> &quantiles_out, bool &desc_out,
                                   std::string &fail_reason_out) {
    quantiles_out.clear();
    desc_out = false;
    fail_reason_out.clear();

    if (agg_expr.return_type.id() != LogicalTypeId::LIST) {
        fail_reason_out = "multi-quantile requires LIST return type";
        return false;
    }
    if (!agg_expr.bind_info || !agg_expr.function.serialize) {
        fail_reason_out = "missing QuantileBindData metadata for multi-quantile";
        return false;
    }
    try {
        MemoryStream stream;
        {
            BinarySerializer serializer(stream);
            serializer.Begin();
            agg_expr.function.serialize(serializer, agg_expr.bind_info, agg_expr.function);
            serializer.End();
        }
        stream.Rewind();
        BinaryDeserializer deserializer(stream);
        deserializer.Begin();
        vector<Value> raw_quantiles;
        vector<idx_t> order;
        bool desc = false;
        deserializer.ReadProperty(100, "quantiles", raw_quantiles);
        deserializer.ReadProperty(101, "order", order);
        deserializer.ReadProperty(102, "desc", desc);
        deserializer.End();

        if (raw_quantiles.empty()) {
            fail_reason_out = "empty quantile list is unsupported on GPU";
            return false;
        }
        quantiles_out.reserve(raw_quantiles.size());
        for (size_t i = 0u; i < raw_quantiles.size(); ++i) {
            if (raw_quantiles[i].IsNull()) {
                quantiles_out.push_back(std::numeric_limits<double>::quiet_NaN());
                continue;
            }
            const double q =
                raw_quantiles[i].DefaultCastAs(LogicalType::DOUBLE).GetValue<double>();
            if (!std::isfinite(q) || q < 0.0 || q > 1.0) {
                fail_reason_out = "multi-quantile fraction out of [0.0, 1.0] bounds";
                return false;
            }
            quantiles_out.push_back(q);
        }
        desc_out = desc;
        return true;
    } catch (...) {
        fail_reason_out = "failed to deserialize multi-quantile bind_info";
        return false;
    }
}

bool IsM4GeneralAggOp(TenzzaAggOpKind op) {
    return op == TENZZA_AGG_OP_STRING_AGG || op == TENZZA_AGG_OP_LIST_AGG ||
           op == TENZZA_AGG_OP_MULTI_QUANTILE_CONT || op == TENZZA_AGG_OP_MULTI_QUANTILE_DISC ||
           op == TENZZA_AGG_OP_MODE;
}

bool NodeHasM4GeneralAggregates(const ExecNode &node) {
    for (size_t i = 0u; i < node.extended_agg_specs.size(); ++i) {
        if (!IsM4GeneralAggOp(node.extended_agg_specs[i].agg_op)) {
            continue;
        }
        if (i < node.expressions.size() && node.expressions[i] &&
            node.expressions[i]->GetExpressionClass() == ExpressionClass::BOUND_AGGREGATE) {
            const BoundAggregateExpression &ba =
                node.expressions[i]->Cast<BoundAggregateExpression>();
            if (IsNonDoubleMultiQuantileCont(ba) || IsHllExtAggregate(ba)) {
                continue;
            }
        }
        return true;
    }
    return false;
}

DeviceTable ExecuteM4GeneralAggregateNode(ExecRuntimeState &state, const ExecNode &node,
                                          DeviceTable *precomputed_input_or_null) {
    CheckQueryCancelled(state.exec_ctx.client);
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();

    // Evaluate and compact input table once.
    DeviceTable input;
    if (precomputed_input_or_null != nullptr) {
        input = std::move(*precomputed_input_or_null);
    } else {
        input = ExecuteExecNode(state, *node.children[0]);
    }
    EnsureHostTableUploadedToGpu(state, input);
    EnsureCompactedOnGpu(input, state.device_id);

    const size_t num_keys = node.groups.size();
    const size_t num_aggs = node.expressions.size();

    // Handle 0-row input cleanly.
    if (input.row_count == 0ULL) {
        if (num_keys > 0u) {
            return m4_detail::MakeEmptyM4SchemaTable(node.output_types, node.output_bindings,
                                          state.device_id);
        }
        DeviceTable one_row;
        one_row.row_count = 1ULL;
        one_row.device_id = state.device_id;
        one_row.bindings = node.output_bindings;
        one_row.columns.reserve(num_aggs);
        for (size_t a = 0u; a < num_aggs; ++a) {
            const TenzzaAggOpKind aop =
                (a < node.extended_agg_specs.size()) ? node.extended_agg_specs[a].agg_op
                                                     : TENZZA_AGG_OP_COUNT_STAR;
            if (aop == TENZZA_AGG_OP_COUNT_STAR || aop == TENZZA_AGG_OP_COUNT ||
                aop == TENZZA_AGG_OP_COUNT_DISTINCT) {
                one_row.columns.push_back(MakeConstantColumnOnGpu(
                    Value::BIGINT(0), node.output_types[a], 1ULL, state.device_id));
            } else {
                one_row.columns.push_back(
                    MakeSingleNullColumnForType(node.output_types[a], state.device_id));
            }
        }
        return one_row;
    }

    // Partition aggregates into non-M4 (standard/extended) vs M4 general.
    std::vector<size_t> non_m4_indices;
    std::vector<size_t> m4_indices;
    for (size_t a = 0u; a < num_aggs; ++a) {
        if (a < node.extended_agg_specs.size() &&
            IsM4GeneralAggOp(node.extended_agg_specs[a].agg_op)) {
            m4_indices.push_back(a);
        } else {
            non_m4_indices.push_back(a);
        }
    }

    std::vector<DeviceColumn> out_key_cols;
    std::vector<DeviceColumn> out_agg_cols(num_aggs);
    uint64_t num_groups = 1ULL;
    DeviceBuffer d_group_ids;

    // Step 1: For grouped queries, deduplicate group keys + compute any non-M4 aggregates,
    //         then assign exact per-row d_group_ids[0..N-1] via GPU hash join + radix sort.
    if (num_keys > 0u || !non_m4_indices.empty()) {
        ExecNode base_node;
        base_node.kind = ExecNodeKind::AGGREGATE;
        base_node.group_index = node.group_index;
        base_node.aggregate_index = node.aggregate_index;
        base_node.groups.reserve(num_keys);
        for (size_t k = 0u; k < num_keys; ++k) {
            base_node.groups.push_back(node.groups[k]->Copy());
            base_node.output_bindings.push_back(node.output_bindings[k]);
            base_node.output_types.push_back(node.output_types[k]);
        }
        bool any_ext = false;
        bool any_filter = false;
        for (size_t i = 0u; i < non_m4_indices.size(); ++i) {
            const size_t a = non_m4_indices[i];
            base_node.expressions.push_back(node.expressions[a]->Copy());
            base_node.output_bindings.push_back(node.output_bindings[num_keys + a]);
            base_node.output_types.push_back(node.output_types[num_keys + a]);
            if (a < node.extended_agg_specs.size()) {
                base_node.extended_agg_specs.push_back(node.extended_agg_specs[a]);
                if (node.extended_agg_specs[a].is_extended_op) any_ext = true;
                if (node.extended_agg_specs[a].has_filter) any_filter = true;
            }
        }
        base_node.has_extended_aggs = any_ext || any_filter;
        base_node.has_agg_filters = any_filter;
        base_node.has_grouping_sets = false;
        base_node.has_estimated_cardinality = node.has_estimated_cardinality;
        base_node.estimated_cardinality = node.estimated_cardinality;

        DeviceTable input_share = ShareTable(input);
        DeviceTable base_out;
        if (base_node.has_extended_aggs) {
            if (!TryExecuteExtendedOrGroupingSetsAggregate(state, base_node, base_out,
                                                           &input_share)) {
                throw NotImplementedException(
                    "Mixed extended + M4 aggregate base execution failed");
            }
        } else {
            base_out = ops_detail::ExecuteAggregateNodeImpl(state, base_node, nullptr, nullptr,
                                                            &input_share);
        }
        EnsureHostTableUploadedToGpu(state, base_out);
        num_groups = base_out.row_count;

        out_key_cols.reserve(num_keys);
        for (size_t k = 0u; k < num_keys; ++k) {
            out_key_cols.push_back(std::move(base_out.columns[k]));
        }
        for (size_t i = 0u; i < non_m4_indices.size(); ++i) {
            out_agg_cols[non_m4_indices[i]] = std::move(base_out.columns[num_keys + i]);
        }

        if (num_keys > 0u) {
            if (num_groups == 0ULL) {
                return m4_detail::MakeEmptyM4SchemaTable(node.output_types, node.output_bindings,
                                              state.device_id);
            }
            std::vector<DeviceColumn> input_key_cols;
            input_key_cols.reserve(num_keys);
            for (size_t k = 0u; k < num_keys; ++k) {
                input_key_cols.push_back(EvaluateExprOnGpu(
                    state, input, *node.groups[k], ExprLoweringSite::GROUP_BY_KEY));
            }
            d_group_ids = ComputePerRowGroupIdsOnGpu(state, input_key_cols, out_key_cols,
                                                     input.row_count, num_groups);
        }
    }

    // Step 2: Evaluate each M4 Tier-1 general aggregate on GPU.
    for (size_t mi = 0u; mi < m4_indices.size(); ++mi) {
        const size_t a = m4_indices[mi];
        const ExecExtendedAggSpec &espec = node.extended_agg_specs[a];
        const BoundAggregateExpression &ba =
            node.expressions[a]->Cast<BoundAggregateExpression>();
        const LogicalType &ret_type = node.output_types[num_keys + a];
        CheckNonBinaryCollationOrThrow(ba);

        DeviceBuffer filter_bits;
        const uint64_t *filter_ptr = nullptr;
        if (ba.filter != nullptr) {
            filter_bits = m4_detail::PackFilterExprToBitmaskOnGpu(state, input, *ba.filter,
                                                       ExprLoweringSite::AGG_FILTER);
            filter_ptr = filter_bits.As<uint64_t>();
        }

        if (ba.children.empty() || !ba.children[0]) {
            throw InternalException("M4 aggregate missing required argument expression");
        }
        DeviceColumn val_col =
            EvaluateExprOnGpu(state, input, *ba.children[0], ExprLoweringSite::AGG_INPUT);
        if (espec.agg_op == TENZZA_AGG_OP_STRING_AGG &&
            val_col.logical_type.id() != LogicalTypeId::VARCHAR) {
            val_col = CastColumnOnGpu(state, val_col, LogicalType::VARCHAR);
        }
        if (val_col.IsStoreRef() || val_col.IsTransientDict()) {
            EnsureFlatOnGpu(val_col, state.device_id);
        }
        const TenzzaColumnView val_view = val_col.MakeView();

        if (espec.agg_op == TENZZA_AGG_OP_STRING_AGG || espec.agg_op == TENZZA_AGG_OP_LIST_AGG) {
            if (!api.HasAggStringList()) {
                throw NotImplementedException(
                    "tenzza_agg_string_list_eval unavailable in libtenzza_engine");
            }
            std::vector<DeviceColumn> order_cols_owned;
            std::vector<TenzzaColumnView> order_views;
            TenzzaStringListAggSpec sspec;
            std::memset(&sspec, 0, sizeof(sspec));
            sspec.row_count = input.row_count;
            sspec.num_groups = num_groups;
            sspec.d_group_ids_or_null = (num_keys > 0u) ? d_group_ids.As<uint32_t>() : nullptr;
            sspec.d_filter_bits_or_null = filter_ptr;
            sspec.value_col = &val_view;
            sspec.is_distinct = ba.IsDistinct() ? 1u : 0u;
            sspec.is_list_output = (espec.agg_op == TENZZA_AGG_OP_LIST_AGG) ? 1u : 0u;
            sspec.sep_is_null = espec.string_agg_sep_is_null ? 1u : 0u;
            sspec.preserve_null_elements = espec.preserve_null_elements ? 1u : 0u;
            sspec.h_sep_or_null =
                espec.string_agg_sep.empty() ? "" : espec.string_agg_sep.data();
            sspec.sep_len = static_cast<uint32_t>(espec.string_agg_sep.size());

            if (ba.order_bys && !ba.order_bys->orders.empty()) {
                const size_t n_ord = ba.order_bys->orders.size();
                if (n_ord > TENZZA_AGG_MAX_ORDER_KEYS) {
                    throw NotImplementedException(
                        "STRING_AGG / LIST_AGG ORDER BY exceeds 4 sort keys");
                }
                order_cols_owned.reserve(n_ord);
                order_views.reserve(n_ord);
                for (size_t o = 0u; o < n_ord; ++o) {
                    const BoundOrderByNode &ob = ba.order_bys->orders[o];
                    CheckNonBinaryCollationOrThrow(*ob.expression);
                    DeviceColumn ocol = EvaluateExprOnGpu(state, input, *ob.expression,
                                                          ExprLoweringSite::PROJECTION);
                    if (ocol.IsNativeNested()) {
                        ocol = EncodeNativeNestedSortKeyOnGpu(ocol, state.device_id);
                    } else if (ocol.logical_type.id() == LogicalTypeId::INTERVAL ||
                               ocol.logical_type.id() == LogicalTypeId::TIME_TZ) {
                        ocol = MakeTemporalComparisonKey(state, ocol);
                    } else if (ocol.IsStoreRef() || ocol.IsTransientDict()) {
                        EnsureFlatOnGpu(ocol, state.device_id);
                    }
                    order_cols_owned.push_back(std::move(ocol));
                    order_views.push_back(order_cols_owned.back().MakeView());
                    sspec.order_flags[o] = m4_detail::EncodeOrderFlagsM4(ob.type, ob.null_order);
                }
                sspec.num_order_cols = static_cast<uint32_t>(n_ord);
                sspec.order_cols = order_views.data();
            }

            TenzzaColumnView raw_out;
            std::memset(&raw_out, 0, sizeof(raw_out));
            DispatchAggStringList(sspec, raw_out, state.device_id);
            out_agg_cols[a] = AdoptNativeNestedColumn(raw_out, ret_type, state.device_id,
                                                      api.agg_free_nested_output);
            state.RecordVariant("agg.string_list_t1", "grouped_agg_string_list");
            state.RecordKernelLaunch(1ULL);
        } else {
            if (!api.HasAggMultiQuantileMode()) {
                throw NotImplementedException(
                    "tenzza_agg_multi_quantile_mode_eval unavailable in libtenzza_engine");
            }
            TenzzaMultiQuantileModeSpec mspec;
            std::memset(&mspec, 0, sizeof(mspec));
            mspec.row_count = input.row_count;
            mspec.num_groups = num_groups;
            mspec.d_group_ids_or_null = (num_keys > 0u) ? d_group_ids.As<uint32_t>() : nullptr;
            mspec.d_filter_bits_or_null = filter_ptr;
            mspec.value_col = &val_view;
            if (espec.agg_op == TENZZA_AGG_OP_MULTI_QUANTILE_CONT) {
                if (ret_type.id() != LogicalTypeId::LIST ||
                    ListType::GetChildType(ret_type).id() != LogicalTypeId::DOUBLE ||
                    val_col.logical_type.id() == LogicalTypeId::DECIMAL ||
                    val_col.logical_type.id() == LogicalTypeId::DATE ||
                    val_col.logical_type.id() == LogicalTypeId::TIMESTAMP ||
                    val_col.logical_type.id() == LogicalTypeId::TIMESTAMP_TZ ||
                    val_col.logical_type.id() == LogicalTypeId::TIME ||
                    val_col.logical_type.id() == LogicalTypeId::FLOAT) {
                    throw NotImplementedException(
                        "NATIVE_PLAN_UNAVAILABLE: QUANTILE_CONT list requires DOUBLE output child type");
                }
                mspec.mode_kind = static_cast<int32_t>(TENZZA_MQM_QUANTILE_CONT_LIST);
                mspec.num_quantiles = static_cast<uint32_t>(espec.multi_quantiles.size());
                mspec.h_quantiles_or_null =
                    espec.multi_quantiles.empty() ? nullptr : espec.multi_quantiles.data();
            } else if (espec.agg_op == TENZZA_AGG_OP_MULTI_QUANTILE_DISC) {
                if (ret_type.id() != LogicalTypeId::LIST ||
                    ListType::GetChildType(ret_type) != val_col.logical_type) {
                    throw NotImplementedException(
                        "NATIVE_PLAN_UNAVAILABLE: QUANTILE_DISC list output child type mismatch");
                }
                // DuckDB 1.3.0 QUANTILE_DISC(INTERVAL) compares normalized intervals while
                // preserving original calendar components; QUANTILE_DISC(TIME_TZ) dispatches
                // on raw PhysicalType::UINT64 bits (handled natively by TENZZA_MQM_QUANTILE_DISC_LIST).
                if (val_col.logical_type.id() == LogicalTypeId::INTERVAL) {
                    out_agg_cols[a] = m4_temporal_detail::RunTemporalMultiQuantileDisc(
                        state, val_col, (num_keys > 0u) ? &d_group_ids : nullptr, num_groups,
                        (filter_ptr != nullptr) ? &filter_bits : nullptr, espec.multi_quantiles,
                        ret_type);
                    state.RecordVariant("agg.multi_quantile_mode_t1",
                                        "grouped_agg_multi_quantile_mode");
                    state.RecordKernelLaunch(1ULL);
                    continue;
                }
                mspec.mode_kind = static_cast<int32_t>(TENZZA_MQM_QUANTILE_DISC_LIST);
                mspec.num_quantiles = static_cast<uint32_t>(espec.multi_quantiles.size());
                mspec.h_quantiles_or_null =
                    espec.multi_quantiles.empty() ? nullptr : espec.multi_quantiles.data();
            } else {
                mspec.mode_kind = static_cast<int32_t>(TENZZA_MQM_MODE);
                mspec.num_quantiles = 0u;
                mspec.h_quantiles_or_null = nullptr;
            }

            TenzzaColumnView raw_out;
            std::memset(&raw_out, 0, sizeof(raw_out));
            DispatchAggMultiQuantileMode(mspec, raw_out, state.device_id);
            DeviceColumn adopted = AdoptNativeNestedColumn(raw_out, ret_type, state.device_id,
                                                           api.agg_free_nested_output);
            if (!m4_detail::IsNativeNestedOrArrayType(ret_type)) {
                TenzzaDType want_dt = adopted.dtype;
                if (TryMapLogicalTypeToBridgeDType(ret_type, want_dt) &&
                    adopted.dtype != want_dt) {
                    adopted = CastColumnOnGpu(state, adopted, ret_type);
                } else {
                    adopted.logical_type = ret_type;
                }
            }
            out_agg_cols[a] = std::move(adopted);
            state.RecordVariant("agg.multi_quantile_mode_t1", "grouped_agg_multi_quantile_mode");
            state.RecordKernelLaunch(1ULL);
        }
    }

    DeviceTable out;
    out.row_count = num_groups;
    out.device_id = state.device_id;
    out.bindings = node.output_bindings;
    out.columns.reserve(num_keys + num_aggs);
    for (size_t k = 0u; k < num_keys; ++k) {
        out.columns.push_back(std::move(out_key_cols[k]));
    }
    for (size_t a = 0u; a < num_aggs; ++a) {
        out.columns.push_back(std::move(out_agg_cols[a]));
    }
    return out;
}

} // namespace tenzza
} // namespace duckdb
