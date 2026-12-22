// SPDX-License-Identifier: Apache-2.0
// E5 whole-stage JIT SIP Bloom pushdown, checked-I128 routing, interleaved
// (PROJECTION | FILTER)* peeling, and zero-copy TransientDict key output helpers.
// Strict -std=c++11.
#pragma once

#include "executor/ops_agg_dict_lift.hpp"
#include "executor/ops_internal.hpp"

#include <cstdint>
#include <vector>

struct TenzzaJoinBloomFilterHandle;

namespace duckdb {
namespace tenzza {
namespace ops_detail {

// Returns true iff `lt` requires checked wide (INT128) accumulation (HUGEINT or DECIMAL(w>28,s)).
bool IsCheckedWideAggInputType(const LogicalType &lt);

// Returns true iff `node` is an extended-agg node whose ONLY extended aggregates are
// SUM_CHECKED_I128 / AVG_CHECKED_I128 (no GROUPING SETS, FILTER clauses, DISTINCT, or
// STRING_AGG/LIST/QUANTILE/MEDIAN/ARG_MIN/ARG_MAX/CORR/etc.), so E5 JIT may run first.
bool IsPureCheckedWideSumAvgExtAggNode(const ExecNode &node);

// Zero-copy wraps a lifted U32 group-key column + canonical `LiftedDictKeyRestore`
// dictionary into a `TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT` output column when downstream
// operators demand dictionary-encoded output (`opt_dict_output_mask`).
DeviceColumn WrapLiftedDictKeyAsTransientDictOnGpu(ExecRuntimeState &state,
                                                   DeviceColumn key_u32_col,
                                                   const LiftedDictKeyRestore &restore,
                                                   uint64_t out_num_groups);

struct PeeledProjFilterChain {
    const ExecNode *base_node;
    std::vector<const ExecNode *> proj_chain;
    std::vector<const ExecNode *> mid_filters;
    vector<unique_ptr<Expression>> inlined_keys;
    vector<unique_ptr<Expression>> inlined_aggs;
    vector<unique_ptr<Expression>> peeled_preds;
    bool has_proj_below_filter;

    PeeledProjFilterChain() : base_node(nullptr), has_proj_below_filter(false) {}
};

// Peels arbitrary interleaved `(PROJECTION | FILTER)*` chains below `agg_node` (<= 64 total,
// <= 4 non-trivial projections, <= 8 filters), inlining projections into keys, agg inputs,
// and higher filter predicates while preserving `FILTER::projection_map` remapping and
// fail-closed `CanThrow()` SQL error semantics.
bool PeelInterleavedProjFilterChain(const ExecNode &agg_node,
                                    const std::vector<PreparedAggItem> &items,
                                    bool synthetic_count,
                                    PeeledProjFilterChain &out);

// Matches an unapplied live Join SIP Bloom binding in `state.active_sip_blooms` against a
// plain scalar non-VARCHAR group key binding with exact dtype equality.
// When `work_table_or_null == nullptr`, performs a static pre-materialization eligibility check.
bool TryFindMatchingActiveSipBloom(const ExecRuntimeState &state,
                                   const ExecNode &agg_node,
                                   const ExecNode *base_node,
                                   bool use_store_scan,
                                   const std::vector<size_t> &generic_base_col_indices,
                                   const std::vector<uint8_t> &key_is_plain,
                                   const std::vector<idx_t> &plain_key_slots,
                                   const std::vector<LogicalType> &base_types,
                                   const std::vector<TenzzaAggKeySpec> *key_specs_or_null,
                                   const DeviceTable *work_table_or_null,
                                   size_t &matched_bloom_idx_out,
                                   uint32_t &sip_work_col_idx_out);

struct E5FusedSipDispatchOptions {
    const ::TenzzaJoinBloomFilterHandle *sip_bloom_or_null;
    uint32_t sip_key_col_idx;
    bool sip_only_entry;
    bool prefer_e5_fused_api;

    E5FusedSipDispatchOptions()
        : sip_bloom_or_null(nullptr),
          sip_key_col_idx(0u),
          sip_only_entry(false),
          prefer_e5_fused_api(false) {}
};

// Dedicated E5 fused aggregation retry runner for `ops_agg_fused_e3.cpp`.
// Preserves `VARCHAR_DICT_REF` and canonical `VARCHAR_DICT_TRANSIENT` group keys zero-copy
// for E5 `DictCodeU32`, dispatches `DispatchAggEvalFusedSip` when an active SIP bloom is
// supplied, sets `*sip_applied_out = true` strictly when E5 handled the SIP bloom, and
// falls back cleanly on `TENZZA_AGG_ERR_UNSUPPORTED`.
bool RunFusedE5AggWithRetry(ExecRuntimeState &state,
                            const DeviceTable &work_table,
                            const std::vector<TenzzaAggKeySpec> &key_specs,
                            const std::vector<TenzzaAggSpec> &agg_specs,
                            const std::vector<LogicalType> &out_agg_types,
                            const std::vector<TenzzaDType> &out_agg_dtypes,
                            const std::vector<uint64_t> &out_agg_varchar_caps,
                            int32_t variant_hint,
                            const GroupedAggExecOptions *opts_or_null,
                            const TenzzaAggFusedExprInput *fused_expr_or_null,
                            const std::vector<LogicalType> *fused_key_types_or_null,
                            const std::vector<TenzzaDType> *fused_key_dtypes_or_null,
                            const E5FusedSipDispatchOptions &e5_opts,
                            std::vector<DeviceColumn> &out_key_cols,
                            std::vector<DeviceColumn> &out_agg_cols,
                            TenzzaAggResultDesc &final_res,
                            bool *sip_applied_out,
                            bool *unsupported_out);

} // namespace ops_detail
} // namespace tenzza
} // namespace duckdb
