// SPDX-License-Identifier: Apache-2.0
// Partition mask changes are licensed under LicenseRef-MITNAR-1.0.
// Floating quantile list changes are licensed under LicenseRef-MITNAR-1.0.
// M4 Tier-1 General Aggregate GPU Executor (strict -std=c++11).
// Implements STRING_AGG / LIST_AGG / ARRAY_AGG (ORDER BY / DISTINCT) and
// Multi-Point QUANTILE / MODE over the frozen M4 C11 Engine ABI.

#include "executor/ops_m4_general.hpp"
#include "../../../engine/common/semantics/quantile_list.hpp"
#include "executor/ops_m4_internal.hpp"

#include "abi/column_bridge.hpp"
#include "abi/nested_column_bridge.hpp"
#include "abi/ops_dispatch.hpp"
#include "abi/primitives_loader.hpp"
#include "executor/aqe_runtime.hpp"
#include "executor/cancel_bridge.hpp"
#include "executor/composite_keys.hpp"
#include "executor/ops_agg_ext.hpp"
#include "executor/ops_agg_hll_ext.hpp"
#include "executor/ops_internal.hpp"
#include "executor/ops_m4_temporal_helpers.hpp"
#include "executor/ops_window_partitioned.hpp"
#include "plan/memory_bounded_policy.hpp"
#include "planner/column_type.hpp"
#include "planner/extended_op_classifiers.hpp"

#include "duckdb/common/exception.hpp"
#include "duckdb/common/types/value.hpp"
#include "duckdb/planner/expression/bound_aggregate_expression.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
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
    if (!api.HasHashJoin() || (papi.histogram_scatter == nullptr && papi.radix_sort == nullptr)) {
        throw NotImplementedException(
            "GPU hash join and scatter/sort primitives required for grouped M4 aggregates");
    }
    const size_t num_keys = input_key_cols.size();
    if (num_keys == 0u || num_keys != unique_key_cols.size() ||
        num_keys > TENZZA_JOIN_MAX_KEYS) {
        throw NotImplementedException("Grouped M4 aggregate key count out of supported [1..16] range");
    }

    std::vector<DeviceColumn> flat_probe, flat_build; flat_probe.reserve(num_keys); flat_build.reserve(num_keys);
    std::vector<TenzzaColumnView> probe_views, build_views; probe_views.reserve(num_keys); build_views.reserve(num_keys);
    std::vector<TenzzaJoinKeySpec> jkeys(num_keys); uint32_t ndf_mask = 0u;
    auto norm_jk = [&](const DeviceColumn &src) -> DeviceColumn {
        DeviceColumn c = ShareColumn(src);
        if (c.IsNativeNested()) return EncodeNativeNestedSortKeyOnGpu(c, state.device_id);
        if (c.logical_type.id() == LogicalTypeId::INTERVAL || c.logical_type.id() == LogicalTypeId::TIME_TZ) return MakeTemporalComparisonKey(state, c);
        if (c.IsStoreRef() || c.IsTransientDict()) EnsureFlatOnGpu(c, state.device_id);
        return c;
    };
    for (size_t k = 0u; k < num_keys; ++k) {
        DeviceColumn pk = norm_jk(input_key_cols[k]), bk = norm_jk(unique_key_cols[k]);
        if (pk.dtype != bk.dtype) bk = CastColumnOnGpu(state, bk, pk.logical_type);
        flat_probe.push_back(std::move(pk)); flat_build.push_back(std::move(bk));
        probe_views.push_back(flat_probe.back().MakeView()); build_views.push_back(flat_build.back().MakeView());
        jkeys[k] = TenzzaJoinKeySpec{}; jkeys[k].build_col_idx = jkeys[k].probe_col_idx = static_cast<uint32_t>(k);
        jkeys[k].is_not_distinct_from = 1u; jkeys[k].cmp_op = static_cast<uint8_t>(TENZZA_JOIN_CMP_EQ);
        ndf_mask |= JoinNullSafeBit(k);
    }
    TenzzaTableDesc build_desc{}, probe_desc{};
    build_desc.num_cols = probe_desc.num_cols = static_cast<uint32_t>(num_keys);
    build_desc.row_count = num_groups; build_desc.cols = build_views.data();
    probe_desc.row_count = input_rows; probe_desc.cols = probe_views.data();
    TenzzaJoinPlanDesc jplan{};
    jplan.join_kind = static_cast<int32_t>(TENZZA_JOIN_INNER);
    jplan.variant_hint = static_cast<int32_t>(TENZZA_JOIN_VARIANT_J2_CHAINED_PROBE);
    jplan.num_keys = static_cast<uint32_t>(num_keys); jplan.is_not_distinct_from_mask = ndf_mask; jplan.keys = jkeys.data();
    DeviceBuffer d_probe_ids(std::max<uint64_t>(1ULL, input_rows) * sizeof(int32_t), state.device_id);
    DeviceBuffer d_build_ids(std::max<uint64_t>(1ULL, input_rows) * sizeof(int32_t), state.device_id);
    TenzzaJoinResultDesc jres{}; jres.capacity_pairs = input_rows;
    jres.d_probe_row_ids_out = d_probe_ids.As<int32_t>(); jres.d_build_row_ids_out = d_build_ids.As<int32_t>();
    DispatchJoinCore(build_desc, probe_desc, jplan, jres, state.device_id); state.RecordKernelLaunch(1ULL);
    if (jres.out_match_count != input_rows)
        throw InternalException("Grouped M4 aggregate group-ID join cardinality mismatch: expected " + std::to_string(input_rows) + ", got " + std::to_string(jres.out_match_count));

    // Map (probe_row_id -> group_id) directly via O(N) scatter (zero 1.2 GiB radix sort scratch).
    DeviceBuffer d_group_ids(std::max<uint64_t>(1ULL, input_rows) * sizeof(uint32_t), state.device_id);
    if (papi.histogram_scatter && input_rows > 0ULL && input_rows <= static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        DeviceColumn b_col, g_col;
        b_col.logical_type = g_col.logical_type = LogicalType::UINTEGER; b_col.dtype = g_col.dtype = TENZZA_DTYPE_U32;
        b_col.row_count = g_col.row_count = input_rows; b_col.device_id = g_col.device_id = state.device_id;
        b_col.data = std::move(d_build_ids); g_col.data = std::move(d_group_ids);
        const TenzzaColumnView bv = b_col.MakeView(); TenzzaColumnView gv = g_col.MakeMutableView();
        CheckPrimStatus(papi.histogram_scatter(d_probe_ids.As<uint32_t>(), &bv, input_rows, static_cast<uint32_t>(input_rows), &gv, state.device_id),
                        "ComputePerRowGroupIdsOnGpu:histogram_scatter");
        state.RecordKernelLaunch(1ULL); return std::move(g_col.data);
    }
    DeviceBuffer d_sorted_probe(std::max<uint64_t>(1ULL, input_rows) * sizeof(int32_t), state.device_id);
    TenzzaColumnView k_in{}, k_out{};
    k_in.d_data = d_probe_ids.Data(); k_out.d_data = d_sorted_probe.Data();
    k_in.row_count = k_out.row_count = input_rows; k_in.dtype = k_out.dtype = TENZZA_DTYPE_I32;
    k_in.storage_kind = k_out.storage_kind = TENZZA_STORAGE_FLAT;
    CheckPrimStatus(papi.radix_sort(&k_in, reinterpret_cast<const uint32_t *>(d_build_ids.As<int32_t>()),
                                    static_cast<uint32_t>(TENZZA_ORDER_ASC), &k_out, d_group_ids.As<uint32_t>(), state.device_id),
                    "ComputePerRowGroupIdsOnGpu:radix_sort");
    state.RecordKernelLaunch(1ULL); return d_group_ids;
}

DeviceTable ExecuteM4GeneralAggregateOnInputAtDepth(ExecRuntimeState &state, const ExecNode &node, DeviceTable &input, int partition_depth);

bool ExecutePartitionedM4GeneralAggregate(ExecRuntimeState &state, const ExecNode &node, DeviceTable &input, DeviceTable &out_table) {
    const size_t nk = node.groups.size(); const PrimitivesApiTable &papi = GetPrimitivesApi();
    const uint64_t hr = QueryLiveArbitratorHeadroomBytes(state.device_id);
    if (!nk || nk > 32u || input.row_count < 4096ULL || input.row_count > static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) ||
        !state.forced_variant.empty() || !papi.library_loaded || !papi.select_nonzero || hr == plan::MemoryBoundedPolicy::kHeadroomUnknown) return false;
    std::vector<const Expression *> kexprs; kexprs.reserve(nk); bool any_v = false;
    for (size_t k = 0u; k < nk; ++k) {
        if (!node.groups[k] || node.groups[k]->IsVolatile() || node.groups[k]->HasSubquery() || ExprContainsErrorFunction(*node.groups[k])) return false;
        CheckNonBinaryCollationOrThrow(*node.groups[k]); if (ops_detail::ExprTouchesVarcharWin(*node.groups[k])) any_v = true;
        kexprs.push_back(node.groups[k].get());
    }
    for (size_t a = 0u; !any_v && a < node.expressions.size(); ++a) if (node.expressions[a] && ops_detail::ExprTouchesVarcharWin(*node.expressions[a])) any_v = true;
    const uint64_t est = input.row_count * ((any_v ? 176ULL : 80ULL) + static_cast<uint64_t>(node.expressions.size()) * 24ULL);
    const AqeAggModeDecision part_dec = AqeRuntimeDriver::SelectAqeAggMode(
        input.row_count, 0ULL, hr, true, est, node.phys_plan.pipeline_stage_id,
        state.profiler, "M4GeneralAgg", "PartitionedM4Agg");
    if (!part_dec.use_hash_partition_slices) return false;
    const uint32_t num_parts = part_dec.num_partitions;
    std::vector<uint8_t> used(input.columns.size(), 0u);
    for (size_t k = 0u; k < nk; ++k) ops_detail::CollectWinInputColsLocal(input, *node.groups[k], used);
    for (size_t a = 0u; a < node.expressions.size(); ++a) if (node.expressions[a]) ops_detail::CollectWinInputColsLocal(input, *node.expressions[a], used);
    ops_detail::ScopedStoreRefPinGuard pin_g(input, used); ops_detail::ScopedSuppressDagCseGuard no_cse(state);
    DeviceColumn part_u8;
    if (!ops_detail::ComputeChunkedPartitionIdsU8OnGpu(state, input, kexprs, num_parts, part_u8)) return false;
    DeviceBuffer d_rids;
    std::vector<DeviceTable> parts; parts.reserve(num_parts);
    for (uint32_t p = 0u; p < num_parts; ++p) {
        CheckQueryCancelled(state.exec_ctx.client);
        const uint64_t pn = ops_detail::SelectPartitionRowIdsReuseOnGpu(state, part_u8, p, input.row_count, d_rids, "PartitionedM4Agg:part_select");
        if (!pn) continue;
        DeviceTable sl = ops_detail::GatherPartitionSliceTableOnGpu(input, used, d_rids.As<int32_t>(), pn, state.device_id);
        d_rids.Reset();
        DeviceTable pout = ExecuteM4GeneralAggregateOnInputAtDepth(state, node, sl, 1); sl = DeviceTable();
        if (pout.row_count > 0ULL) ops_detail::RetainPartitionResult(state, parts, std::move(pout));
    }
    part_u8 = DeviceColumn();
    out_table = ConcatDeviceTablesOnGpu(state, parts, node.output_types, node.output_bindings); return true;
}

} // namespace

// ============================================================================
// 4. STRING_AGG / LIST_AGG / ARRAY_AGG & Multi-Point QUANTILE / MODE
// ============================================================================

DeviceTable ExecuteM4GeneralAggregateOnInput(ExecRuntimeState &state, const ExecNode &node,
                                             DeviceTable &input) {
    return ExecuteM4GeneralAggregateOnInputAtDepth(state, node, input, 0);
}

namespace {

DeviceTable ExecuteM4GeneralAggregateOnInputAtDepth(ExecRuntimeState &state, const ExecNode &node,
                                                    DeviceTable &input, int partition_depth) {
    CheckQueryCancelled(state.exec_ctx.client);
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    EnsureHostTableUploadedToGpu(state, input);
    EnsureCompactedOnGpu(input, state.device_id);
    ops_detail::ScopedStoreRefPinGuard pin_guard(input, nullptr);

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

    if (partition_depth == 0) {
        DeviceTable part_out;
        if (ExecutePartitionedM4GeneralAggregate(state, node, input, part_out)) return part_out;
    }

    // Partition aggregates into non-M4 (standard/extended) vs M4 general.
    std::vector<size_t> non_m4_indices;
    std::vector<size_t> m4_indices;
    PartitionM4GeneralAggIndices(node, non_m4_indices, m4_indices);

    std::vector<DeviceColumn> out_key_cols;
    std::vector<DeviceColumn> out_agg_cols(num_aggs);
    uint64_t num_groups = 1ULL;
    DeviceBuffer d_group_ids;

    // Step 1: For grouped queries, deduplicate group keys + compute any non-M4 aggregates,
    //         then assign exact per-row d_group_ids[0..N-1] via GPU hash join + radix sort.
    if (num_keys > 0u || !non_m4_indices.empty()) {
        ExecNode base_node = BuildM4BaseAggregateNode(node, non_m4_indices);

        DeviceTable input_share = ShareTable(input);
        DeviceTable base_out;
        if (base_node.has_extended_aggs) {
            if (!ExecuteExtendedOrGroupingSetsAggregate(state, base_node, base_out,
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
        bool keep_native = false;
#ifndef __APPLE__
        keep_native = espec.agg_op == TENZZA_AGG_OP_STRING_AGG && ba.IsDistinct() &&
                      num_keys == 0u && (!ba.order_bys || ba.order_bys->orders.empty()) &&
                      val_col.storage_kind == TENZZA_STORAGE_VARCHAR_NATIVE_REF && !val_col.IsIndexedStoreRef();
#endif
        if (!keep_native && (val_col.IsStoreRef() || val_col.IsTransientDict())) {
            EnsureFlatOnGpu(val_col, state.device_id);
        }
        const TenzzaColumnView val_view = val_col.MakeView();

        if (espec.agg_op == TENZZA_AGG_OP_STRING_AGG || espec.agg_op == TENZZA_AGG_OP_LIST_AGG) {
            if (!api.HasAggStringList()) throw NotImplementedException("tenzza_agg_string_list_eval unavailable in libtenzza_engine");
            std::vector<DeviceColumn> order_cols_owned; std::vector<TenzzaColumnView> order_views;
            TenzzaStringListAggSpec sspec{};
            sspec.row_count = input.row_count; sspec.num_groups = num_groups;
            sspec.d_group_ids_or_null = (num_keys > 0u) ? d_group_ids.As<uint32_t>() : nullptr;
            sspec.d_filter_bits_or_null = filter_ptr; sspec.value_col = &val_view;
            sspec.is_distinct = ba.IsDistinct() ? 1u : 0u;
            sspec.is_list_output = (espec.agg_op == TENZZA_AGG_OP_LIST_AGG) ? 1u : 0u;
            sspec.sep_is_null = espec.string_agg_sep_is_null ? 1u : 0u;
            sspec.preserve_null_elements = espec.preserve_null_elements ? 1u : 0u;
            sspec.h_sep_or_null = espec.string_agg_sep.empty() ? "" : espec.string_agg_sep.data();
            sspec.sep_len = static_cast<uint32_t>(espec.string_agg_sep.size());

            if (ba.order_bys && !ba.order_bys->orders.empty()) {
                const size_t n_ord = ba.order_bys->orders.size();
                if (n_ord > TENZZA_AGG_MAX_ORDER_KEYS) throw NotImplementedException("STRING_AGG / LIST_AGG ORDER BY exceeds 4 sort keys");
                order_cols_owned.reserve(n_ord); order_views.reserve(n_ord);
                for (size_t o = 0u; o < n_ord; ++o) {
                    const BoundOrderByNode &ob = ba.order_bys->orders[o]; CheckNonBinaryCollationOrThrow(*ob.expression);
                    DeviceColumn ocol = EvaluateExprOnGpu(state, input, *ob.expression, ExprLoweringSite::PROJECTION);
                    if (ocol.IsNativeNested()) ocol = EncodeNativeNestedSortKeyOnGpu(ocol, state.device_id);
                    else if (ocol.logical_type.id() == LogicalTypeId::INTERVAL || ocol.logical_type.id() == LogicalTypeId::TIME_TZ) ocol = MakeTemporalComparisonKey(state, ocol);
                    else if (ocol.IsStoreRef() || ocol.IsTransientDict()) EnsureFlatOnGpu(ocol, state.device_id);
                    order_cols_owned.push_back(std::move(ocol)); order_views.push_back(order_cols_owned.back().MakeView());
                    sspec.order_flags[o] = m4_detail::EncodeOrderFlagsM4(ob.type, ob.null_order);
                }
                sspec.num_order_cols = static_cast<uint32_t>(n_ord); sspec.order_cols = order_views.data();
            }

            TenzzaColumnView raw_out{};
            DispatchAggStringList(sspec, raw_out, state.device_id);
            out_agg_cols[a] = AdoptNativeNestedColumn(raw_out, ret_type, state.device_id, api.agg_free_nested_output);
            state.RecordVariant("agg.string_list_t1", "grouped_agg_string_list"); state.RecordKernelLaunch(1ULL);
        } else {
            if (!api.HasAggMultiQuantileMode()) throw NotImplementedException("tenzza_agg_multi_quantile_mode_eval unavailable in libtenzza_engine");
            TenzzaMultiQuantileModeSpec mspec{};
            mspec.row_count = input.row_count; mspec.num_groups = num_groups;
            mspec.d_group_ids_or_null = (num_keys > 0u) ? d_group_ids.As<uint32_t>() : nullptr;
            mspec.d_filter_bits_or_null = filter_ptr; mspec.value_col = &val_view;
            if (espec.agg_op == TENZZA_AGG_OP_MULTI_QUANTILE_CONT) {
                if (IsUnsupportedM4QuantileContTypes(ret_type, val_col.logical_type))
                    throw NotImplementedException("NATIVE_PLAN_UNAVAILABLE: unsupported QUANTILE_CONT list child type");
                mspec.mode_kind = static_cast<int32_t>(TENZZA_MQM_QUANTILE_CONT_LIST);
                mspec.num_quantiles = static_cast<uint32_t>(espec.multi_quantiles.size());
                mspec.h_quantiles_or_null = espec.multi_quantiles.empty() ? nullptr : espec.multi_quantiles.data();
            } else if (espec.agg_op == TENZZA_AGG_OP_MULTI_QUANTILE_DISC) {
                if (ret_type.id() != LogicalTypeId::LIST || ListType::GetChildType(ret_type) != val_col.logical_type)
                    throw NotImplementedException("NATIVE_PLAN_UNAVAILABLE: QUANTILE_DISC list output child type mismatch");
                if (val_col.logical_type.id() == LogicalTypeId::INTERVAL) {
                    out_agg_cols[a] = m4_temporal_detail::RunTemporalMultiQuantileDisc(
                        state, val_col, (num_keys > 0u) ? &d_group_ids : nullptr, num_groups,
                        (filter_ptr != nullptr) ? &filter_bits : nullptr, espec.multi_quantiles, ret_type);
                    state.RecordVariant("agg.multi_quantile_mode_t1", "grouped_agg_multi_quantile_mode"); state.RecordKernelLaunch(1ULL);
                    continue;
                }
                mspec.mode_kind = static_cast<int32_t>(TENZZA_MQM_QUANTILE_DISC_LIST);
                mspec.num_quantiles = static_cast<uint32_t>(espec.multi_quantiles.size());
                mspec.h_quantiles_or_null = espec.multi_quantiles.empty() ? nullptr : espec.multi_quantiles.data();
            } else {
                mspec.mode_kind = static_cast<int32_t>(TENZZA_MQM_MODE);
            }
            TenzzaColumnView raw_out{};
            if (mspec.mode_kind != TENZZA_MQM_MODE && (val_view.dtype == TENZZA_DTYPE_F32 || val_view.dtype == TENZZA_DTYPE_F64))
                mspec.mode_kind = ::tenzza::common::quantile::BoundListKind(mspec.mode_kind, espec.multi_quantile_desc, espec.ext_spec);
            DispatchAggMultiQuantileMode(mspec, raw_out, state.device_id);
            DeviceColumn adopted = AdoptNativeNestedColumn(raw_out, ret_type, state.device_id, api.agg_free_nested_output);
            if (!m4_detail::IsNativeNestedOrArrayType(ret_type)) {
                TenzzaDType want_dt = adopted.dtype;
                if (TryMapLogicalTypeToBridgeDType(ret_type, want_dt) && adopted.dtype != want_dt) adopted = CastColumnOnGpu(state, adopted, ret_type);
                else adopted.logical_type = ret_type;
            }
            out_agg_cols[a] = std::move(adopted);
            state.RecordVariant("agg.multi_quantile_mode_t1", "grouped_agg_multi_quantile_mode"); state.RecordKernelLaunch(1ULL);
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

} // namespace

DeviceTable ExecuteM4GeneralAggregateNode(ExecRuntimeState &state, const ExecNode &node,
                                          DeviceTable *precomputed_input_or_null) {
    CheckQueryCancelled(state.exec_ctx.client);
    DeviceTable input;
    if (precomputed_input_or_null != nullptr) {
        input = std::move(*precomputed_input_or_null);
    } else {
        input = ExecuteExecNode(state, *node.children[0]);
    }
    EnsureHostTableUploadedToGpu(state, input);
    EnsureCompactedOnGpu(input, state.device_id);
    return ExecuteM4GeneralAggregateOnInput(state, node, input);
}

} // namespace tenzza
} // namespace duckdb
