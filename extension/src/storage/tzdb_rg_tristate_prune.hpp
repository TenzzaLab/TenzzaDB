// SPDX-License-Identifier: Apache-2.0
// Pure-storage tri-state per-RG ZoneMap classifier (PRUNED / ALL_MATCH / PARTIAL),
// zero-chunk-read ungrouped metadata aggregate evaluator, and merged tri-state bitmask
// builder for `.tzdb` tables.
// Strict -std=c++11; ZERO executor/, optimizer/, or planner/ includes (SC-12).
#pragma once

#include "abi/column_bridge.hpp"
#include "storage/tzdb_cpu_plan.hpp"
#include "storage/tzdb_gpu_rg_loader.hpp"
#include "storage/tzdb_scan_helpers.hpp"
#include "storage/tzdb_store.hpp"
#include "tenzza_agg_api.h"
#include "tenzza_storage_api.h"

#include "duckdb/common/types.hpp"
#include "duckdb/common/types/column/column_data_collection.hpp"
#include "duckdb/common/types/value.hpp"
#include "duckdb/common/unique_ptr.hpp"
#include "duckdb/common/vector.hpp"
#include "duckdb/planner/column_binding.hpp"
#include "duckdb/planner/expression.hpp"

#include <cstdint>
#include <utility>
#include <vector>

namespace duckdb {
namespace tenzza {

enum class TzdbRgTriState : uint8_t {
    PRUNED = 0u,
    ALL_MATCH = 1u,
    PARTIAL = 2u
};

struct TzdbRgTriStateResult {
    std::vector<TzdbRgTriState> rg_states;
    std::vector<uint32_t> all_match_rgs;
    std::vector<uint32_t> partial_rgs;
    uint32_t total_rgs;
    uint32_t pruned_rgs;
    uint64_t total_rows;
    uint64_t all_match_rows;
    uint64_t partial_rows;
    bool classified;

    TzdbRgTriStateResult()
        : total_rgs(0u),
          pruned_rgs(0u),
          total_rows(0ULL),
          all_match_rows(0ULL),
          partial_rows(0ULL),
          classified(false) {}

    void Clear() {
        rg_states.clear();
        all_match_rgs.clear();
        partial_rgs.clear();
        total_rgs = 0u;
        pruned_rgs = 0u;
        total_rows = 0ULL;
        all_match_rows = 0ULL;
        partial_rows = 0ULL;
        classified = false;
    }

    bool all_pruned() const {
        return classified && all_match_rgs.empty() && partial_rgs.empty();
    }
    bool all_surviving_match() const {
        return classified && partial_rgs.empty();
    }
    bool has_all_match() const {
        return classified && !all_match_rgs.empty();
    }
    uint64_t surviving_rows() const {
        return all_match_rows + partial_rows;
    }
};

struct TzdbMetaAggReq {
    int32_t agg_op;
    uint32_t cidx;
    uint8_t decimal_post_scale;
    LogicalType input_type;
    LogicalType return_type;

    TzdbMetaAggReq()
        : agg_op(TENZZA_AGG_OP_COUNT_STAR),
          cidx(0u),
          decimal_post_scale(0u),
          input_type(LogicalType::INVALID),
          return_type(LogicalType::BIGINT) {}
};

// Tri-state per-RG classifier over DuckDB Expressions using `.tzdb` ZoneMaps.
// Fail-closed: returns false (leaving caller to treat all RGs as PARTIAL) whenever any
// predicate may throw, is volatile, has a subquery, or has non-binary collation.
// Any unsupported/float/NaN leaf conservatively evaluates to PARTIAL.
bool ClassifyTzdbRgsTriStateExprs(const TzdbTableHandle &tz,
                                  const std::vector<TzdbGpuColSpec> &col_specs,
                                  const vector<ColumnBinding> &col_bindings,
                                  const vector<unique_ptr<Expression>> &preds,
                                  TzdbRgTriStateResult &out);

// Overload accepting StoreColSpec (identical fields to TzdbGpuColSpec).
bool ClassifyTzdbRgsTriStateStoreExprs(const TzdbTableHandle &tz,
                                       const std::vector<StoreColSpec> &col_specs,
                                       const vector<ColumnBinding> &col_bindings,
                                       const vector<unique_ptr<Expression>> &preds,
                                       TzdbRgTriStateResult &out);

// Tri-state per-RG classifier over pre-extracted fixed TzdbCpuPredItem conjunctions.
bool ClassifyTzdbRgsTriStatePreds(const TzdbTableHandle &tz,
                                  const std::vector<TzdbCpuPredItem> &preds,
                                  const std::vector<uint32_t> &pred_cids,
                                  TzdbRgTriStateResult &out);

// Zero-chunk-read ungrouped metadata aggregator over `.tzdb` ZoneMaps (default files:
// COUNT(*), COUNT(col), MIN(col), MAX(col)) and opt-in AGG_STATS (SUM(col), AVG(col)).
// Pass `all_match_rgs_or_null == nullptr` for unfiltered full-table evaluation, or a
// verified `ALL_MATCH` RG subset when `ts.all_surviving_match()` is true.
bool EvalTzdbMetadataAggsToValues(const TzdbTableHandle &tz,
                                  const std::vector<uint32_t> *all_match_rgs_or_null,
                                  const std::vector<TzdbMetaAggReq> &reqs,
                                  vector<Value> &out_values);

// Coalesces sorted RG IDs into contiguous [row_start, row_count] spans.
void BuildTzdbRgSpansFromIds(const TzdbTableHandle &tz, const std::vector<uint32_t> &rg_ids,
                             std::vector<std::pair<uint64_t, uint64_t>> &spans_out);

// Builds a global table filter bitmask on GPU setting ALL_MATCH RG bit spans directly to 1
// and merging surviving local row IDs from PARTIAL RGs (ascending order).
bool BuildTzdbMergedTriStateBitmaskOnGpu(const TzdbTableHandle &tz, const TzdbRgTriStateResult &ts,
                                         const uint32_t *d_partial_surv_local_ids_or_null,
                                         uint64_t partial_surv_count, int32_t device_id,
                                         DeviceBuffer &merged_bits_out, uint64_t &total_surv_out);

// Loads ONLY PARTIAL RGs for active filter columns (skipping interior ALL_MATCH RGs;
// slices already-resident columns or reads partial RGs cold from `.tzdb`).
bool LoadTzdbPartialFilterRgsStorage(const TzdbTableHandle &tz, const TenzzaColumnStoreAPI *store,
                                     uint64_t table_hash, uint64_t table_rows,
                                     const std::vector<StoreColSpec> &filter_specs,
                                     const std::vector<uint8_t> &filter_used,
                                     const std::vector<uint32_t> &partial_rgs,
                                     uint64_t partial_rows, int32_t device_id,
                                     std::vector<DeviceColumn> &cols_out);

// Pure-storage verified bitmask-distinct hint builder using TryExtractVerifiedColMinMaxMetadata.
// Populates `hints_out` for every COUNT(DISTINCT col) aggregate in `agg_node` whose verified
// storage domain fits in 64 or 256 bits; returns true only when at least one hint is built and
// every COUNT(DISTINCT) aggregate in `agg_node` is verified eligible.
bool BuildTzdbVerifiedBitmaskDistinctHints(ClientContext &client, const ExecNode &agg_node,
                                           std::vector<TenzzaBitmaskDistinctHint> &hints_out);

// Zero-chunk-read 1-row ColumnDataCollection builder over EvalTzdbMetadataAggsToValues.
bool BuildTzdbMetadataOneRowCollection(ClientContext &client, const TzdbTableHandle &tz,
                                       const std::vector<uint32_t> *all_match_rgs_or_null,
                                       const std::vector<TzdbMetaAggReq> &reqs,
                                       const vector<LogicalType> &out_types,
                                       shared_ptr<ColumnDataCollection> &coll_out);

// Pure-ABI retry loop dispatching tenzza_agg_l2_radix_bitmask_eval with verified hints.
bool DispatchBitmaskDistinctAbi(const std::vector<TenzzaColumnView> &wv, uint64_t row_count,
                                const uint64_t *d_filter_bm_or_null,
                                const std::vector<TenzzaAggKeySpec> &ks,
                                const std::vector<TenzzaAggSpec> &as,
                                const std::vector<LogicalType> &okt,
                                const std::vector<LogicalType> &oat,
                                const std::vector<TenzzaDType> &oad,
                                const std::vector<TenzzaBitmaskDistinctHint> &hints,
                                uint64_t est_ndv, int32_t device_id,
                                std::vector<DeviceColumn> &okc, std::vector<DeviceColumn> &oac,
                                TenzzaAggResultDesc &res);

} // namespace tenzza
} // namespace duckdb
