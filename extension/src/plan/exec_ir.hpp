// SPDX-License-Identifier: Apache-2.0 AND LicenseRef-MITNAR-1.0
// Original code: Apache-2.0. Relational key, representative, scalar dictionary, and composite distinct changes: MITNAR-1.0, TenzzaLab 2026.
// Canonical Execution IR (`ExecNode`, `PhysicalNodePlan`, DAG-CTE plan summary,
// direct storage scan spec, window lowering descriptor, leaf subtree multi-agg
// spec, and plan-time lowering declarations).
// Strict -std=c++11 compliant; ZERO includes of planner/, optimizer/, or executor/.
#pragma once

#include "common/config_flags.hpp"
#include "common/telemetry_and_profile.hpp"
#include "plan/expr_exec_plan.hpp"
#include "storage/compressed_storage_source.hpp"
#include "tenzza_agg_api.h"
#include "tenzza_primitives_api.h"
#include "tenzza_setop_api.h"
#include "tenzza_storage_api.h"
#include "tenzza_types.h"
#include "tenzza_window_api.h"

#include "duckdb/common/enums/expression_type.hpp"
#include "duckdb/common/enums/join_type.hpp"
#include "duckdb/common/enums/logical_operator_type.hpp"
#include "duckdb/common/enums/order_type.hpp"
#include "duckdb/common/types/column/column_data_collection.hpp"
#include "duckdb/common/types/value.hpp"
#include "duckdb/common/unique_ptr.hpp"
#include "duckdb/common/vector.hpp"
#include "duckdb/function/function.hpp"
#include "duckdb/function/table_function.hpp"
#include "duckdb/parser/group_by_node.hpp"
#include "duckdb/planner/bound_query_node.hpp"
#include "duckdb/planner/column_binding.hpp"
#include "duckdb/planner/expression.hpp"
#include "duckdb/planner/joinside.hpp"
#include "duckdb/planner/logical_operator.hpp"
#include "duckdb/planner/operator/logical_limit.hpp"
#include "duckdb/planner/table_filter.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace duckdb {

class ClientContext;
class ExecutionContext;

namespace tenzza {

struct DirectStorageScanSpec {
    string function_name;
    unique_ptr<FunctionData> bind_data;
    vector<ColumnIndex> column_ids;
    vector<idx_t> projection_ids;
    vector<LogicalType> returned_types;
    vector<LogicalType> output_types;
    vector<string> names;
    unique_ptr<TableFilterSet> table_filters;
    StorageBackendKind expected_backend;

    DirectStorageScanSpec() : expected_backend(StorageBackendKind::DUCKDB) {}
};

// Scan/filter/window lowering metadata and AQE scan-policy changes are licensed under LicenseRef-MITNAR-1.0.
// Static plan-time SEQ_SCAN lowering facts computed once by planner/ (zero runtime AST inspection).
struct ScanLoweringDesc {
    bool populated;
    bool has_scan_filters;
    bool has_bound_pushed_predicates;
    bool scan_filters_gpu_eligible;
    bool has_virtual_or_rowid_output;
    bool has_non_rowid_virtual_output;
    bool has_virtual_or_rowid_filter;
    bool has_outputs;
    bool scan_filters_need_active_rows;
    uint32_t est_output_row_bytes;
    std::vector<ColumnIndex> filter_column_ids;

    ScanLoweringDesc()
        : populated(false),
          has_scan_filters(false),
          has_bound_pushed_predicates(false),
          scan_filters_gpu_eligible(false),
          has_virtual_or_rowid_output(false),
          has_non_rowid_virtual_output(false),
          has_virtual_or_rowid_filter(false),
          has_outputs(false),
          scan_filters_need_active_rows(true),
          est_output_row_bytes(8u) {}

    bool CanPassThroughResidentRefs() const {
        return populated && !has_scan_filters && !has_virtual_or_rowid_output && has_outputs;
    }

    bool CanWholeCompressedStoreColdLoad() const {
        return populated && !has_scan_filters && !has_virtual_or_rowid_output && has_outputs;
    }

    bool CanWholeFilteredCompressedScan() const {
        return populated && has_scan_filters && has_bound_pushed_predicates &&
               scan_filters_gpu_eligible && !has_non_rowid_virtual_output &&
               !has_virtual_or_rowid_filter && has_outputs;
    }

    bool CanSplitHotColdScanFilters() const {
        return populated && !scan_filters_need_active_rows;
    }
};

// Static plan-time FILTER lowering facts computed once by planner/ (zero runtime AST inspection).
struct FilterLoweringDesc {
    bool populated;
    bool predicates_need_active_rows;

    FilterLoweringDesc()
        : populated(false),
          predicates_need_active_rows(true) {}

    bool CanSplitHotColdFilterPredicates() const {
        return populated && !predicates_need_active_rows;
    }
};

enum class WindowHashPartKeyRole : uint8_t {
    NONE = 0,
    FIXED_FAST = 1,
    SINGLE_VARCHAR_COL_REF = 2,
    SINGLE_VARCHAR_BOUND_REF = 3,
};

// Static per-window-expression width/role facts computed once by planner/ (zero runtime AST walk).
struct WindowExprScratchFacts {
    bool valid_window;
    bool return_is_i128;
    bool touches_varchar_key;
    bool touches_varchar_val;
    bool is_heavy_frame;
    bool is_unord_fast_agg_shape;
    bool qualify_top1_shape_ok;
    bool is_fixed_width_output;
    uint32_t fixed_output_elem_bytes;
    WindowHashPartKeyRole hash_part_key_role;
    ColumnBinding hash_part_varchar_binding;
    idx_t hash_part_varchar_ref_idx;

    WindowExprScratchFacts()
        : valid_window(false),
          return_is_i128(false),
          touches_varchar_key(false),
          touches_varchar_val(false),
          is_heavy_frame(false),
          is_unord_fast_agg_shape(false),
          qualify_top1_shape_ok(false),
          is_fixed_width_output(false),
          fixed_output_elem_bytes(0u),
          hash_part_key_role(WindowHashPartKeyRole::NONE),
          hash_part_varchar_binding(0, 0),
          hash_part_varchar_ref_idx(0) {}
};

struct WindowLoweringDesc {
    idx_t window_index;
    std::vector<TenzzaWindowSpec> window_specs;
    std::vector<TenzzaWindowFrameKind> frame_kinds;
    std::vector<TenzzaWindowBoundedFrameSpec> bounded_frame_specs;
    std::vector<uint8_t> has_bounded_frames;
    std::vector<TenzzaWindowExtFrameSpec> ext_frame_specs;
    std::vector<uint8_t> has_ext_frames;
    std::vector<WindowExprScratchFacts> expr_scratch_facts;
    bool has_scratch_facts;
    bool has_bounded_frame;
    TenzzaWindowBoundKind start_kind;
    TenzzaWindowBoundKind end_kind;
    int64_t start_offset;
    int64_t end_offset;
    bool all_frames_supported;
    bool collation_is_non_binary;
    int32_t window_status;
    std::string fail_reason;

    WindowLoweringDesc()
        : window_index(0),
          has_scratch_facts(false),
          has_bounded_frame(false),
          start_kind(TENZZA_WIN_BOUND_UNBOUNDED_PRECEDING),
          end_kind(TENZZA_WIN_BOUND_CURRENT_ROW),
          start_offset(0),
          end_offset(0),
          all_frames_supported(false),
          collation_is_non_binary(false),
          window_status(TENZZA_WIN_OK) {}

    const TenzzaWindowBoundedFrameSpec *BoundedFrameSpecFor(size_t idx) const {
        if (idx >= bounded_frame_specs.size() || idx >= has_bounded_frames.size() ||
            has_bounded_frames[idx] == 0u) {
            return nullptr;
        }
        return &bounded_frame_specs[idx];
    }
};

enum class ExecNodeKind : uint8_t {
    SEQ_SCAN = 0,
    DIRECT_STORAGE_SCAN = 1,
    CHUNK_GET = 2,
    DUMMY_SCAN = 3,
    EMPTY_RESULT = 4,
    FILTER = 5,
    PROJECTION = 6,
    AGGREGATE = 7,
    COMPARISON_JOIN = 8,
    ANY_JOIN = 9,
    CROSS_PRODUCT = 10,
    DELIM_JOIN = 11,
    DELIM_GET = 12,
    MATERIALIZED_CTE = 13,
    CTE_REF = 14,
    ORDER_BY = 15,
    TOP_N = 16,
    LIMIT = 17,
    DISTINCT = 18,
    WINDOW = 19,
    SET_OP = 20,
    EXPRESSION_GET = 21,
    ASOF_JOIN = 22,
};

struct ExecOrderSpec {
    OrderType type;
    OrderByNullType null_order;
    unique_ptr<Expression> expression;

    ExecOrderSpec()
        : type(OrderType::ASCENDING), null_order(OrderByNullType::NULLS_LAST) {}
};

struct ExecJoinCondSpec {
    ExpressionType comparison;
    unique_ptr<Expression> left;
    unique_ptr<Expression> right;

    ExecJoinCondSpec() : comparison(ExpressionType::COMPARE_EQUAL) {}
};

// Per-aggregate extended metadata lowered from BoundAggregateExpression (ops 0..22).
struct ExecExtendedAggSpec {
    TenzzaAggOpKind agg_op;
    bool is_extended_op;
    bool is_distinct;
    bool is_first_any_value;
    bool has_filter;
    bool has_order_arg;
    bool is_quantile;
    bool order_col_is_non_binary_collation;
    uint32_t order_col_idx;
    double quantile_q;
    bool quantile_desc;
    bool is_m4_general_agg;
    bool string_agg_sep_is_null;
    bool preserve_null_elements;
    bool multi_quantile_desc;
    std::string string_agg_sep;
    std::vector<double> multi_quantiles;
    TenzzaAggExtSpec ext_spec;

    ExecExtendedAggSpec()
        : agg_op(TENZZA_AGG_OP_COUNT_STAR),
          is_extended_op(false),
          is_distinct(false),
          is_first_any_value(false),
          has_filter(false),
          has_order_arg(false),
          is_quantile(false),
          order_col_is_non_binary_collation(false),
          order_col_idx(std::numeric_limits<uint32_t>::max()),
          quantile_q(0.5),
          quantile_desc(false),
          is_m4_general_agg(false),
          string_agg_sep_is_null(false),
          preserve_null_elements(false),
          multi_quantile_desc(false),
          string_agg_sep(",") {
        std::memset(&ext_spec, 0, sizeof(ext_spec));
        ext_spec.order_col_idx = std::numeric_limits<uint32_t>::max();
        ext_spec.quantile_q = 0.5;
    }
};

// Unified GPU pipeline fusion boundary decision stamped by GpuFusionBoundaryPlanner.
enum class GpuFusionBoundaryKind : uint8_t {
    FUSION_NONE = 0,
    FUSION_LEAN_AOT = 1,
    FUSION_JOIN_PROBE_EXPR_AGG = 2,
    FUSION_WHOLE_STAGE_E5_JIT = 3,
    FUSION_SCAN_EXPR_TOPN = 4
};

struct ExecNode;

// ============================================================================
// Law 3 & Law 4: AOT Gate Classification, Data-Feature Trust, 6-Layer Component
// Attribution, & Concrete Per-Operator Physical Dispatch Enums
// ============================================================================

enum class AotGateClass : uint8_t {
    None = 0,
    ShapeOrEncodingOnly = 1,
    DataFeatureDependent = 2,
};

enum class DataFeatureTrust : uint8_t {
    UnverifiedEstimate = 0,
    HardDomainBound = 1,
    StorageMetadataExact = 2,
    BuildSideMeasured = 3,
};

enum class OwnerComponent : uint8_t {
    PlanAdmit = 0,
    OptimizerRoute = 1,
    PlannerLower = 2,
    AqeRuntime = 3,
    ExecutorExec = 4,
    EngineKernel = 5,
};

enum class ScanDispatchKind : uint8_t {
    StandardScan = 0,
    FusedStoreScanFilterProj = 1,
    EarlyStopLimit = 2,
    DistinctLimitStream = 3,
    TopNStoreScan = 4,
    DirectResidentScan = 5,
};

enum class AggDispatchKind : uint8_t {
    StandardAgg = 0,
    StarJoinAgg = 1,
    CaseEnumAgg = 2,
    FdStrippedAgg = 3,
    TzdbMetadataCountStar = 4,
    StoreFilteredCountStar = 5,
    CompositeCountDistinct = 6,
    ExtendedOrGroupingSets = 7,
    FusedExprAgg = 8,
    MorselAgg = 9,
    LocalDictPreAgg = 10,
    DictLiftedAgg = 11,
    SubtreeMultiAgg = 12,
    TopNAgg = 13,
};

enum class JoinDispatchKind : uint8_t {
    StandardHashJoin = 0,
    RowIdPointLookup = 1,
    DisjunctiveEqui = 2,
    SemiAntiExtremal = 3,
    ZeroMatStar = 4,
    SipHash = 5,
    PartitionedHash = 6,
    ResidualRewrite = 7,
    RangeSortMerge = 8,
    AsofJoin = 9,
    DelimJoin = 10,
};

enum class WindowDispatchKind : uint8_t {
    StandardWindow = 0,
    HashFastWindow = 1,
    QualifyTopK = 2,
    PartitionedWindow = 3,
    FramedDistinctWindow = 4,
};

enum class SortTopNDispatchKind : uint8_t {
    StandardSort = 0,
    RadixTopK = 1,
    FusedExprSortTopN = 2,
    StreamingChunkedTopK = 3,
};

enum class DistinctDispatchKind : uint8_t {
    StandardDistinct = 0,
    OrderedDistinctOn = 1,
    ArgMaxDistinctOn = 2,
    DistinctLimitStream = 3,
};

enum class SetOpDispatchKind : uint8_t {
    StandardSetOp = 0,
    ZeroUnpackVNativeSetOp = 1,
    PartitionedSetOp = 2,
    UnionAllIndexedPreserve = 3,
};

enum class GpuSchedulerRouteKind : uint8_t {
    CpuOnly = 0,
    GpuScanAgg = 1,
    GpuSipProbe = 2,
    GpuSpillAgg = 3,
};

static_assert(static_cast<uint8_t>(GpuSchedulerRouteKind::CpuOnly) == 0u,
              "GpuSchedulerRouteKind::CpuOnly must have value 0");

inline const char *GpuSchedulerRouteKindName(GpuSchedulerRouteKind kind) {
    switch (kind) {
    case GpuSchedulerRouteKind::CpuOnly:
        return "CpuOnly";
    case GpuSchedulerRouteKind::GpuScanAgg:
        return "GpuScanAgg";
    case GpuSchedulerRouteKind::GpuSipProbe:
        return "GpuSipProbe";
    case GpuSchedulerRouteKind::GpuSpillAgg:
        return "GpuSpillAgg";
    }
    return "CpuOnly";
}

inline const char *OwnerTag(OwnerComponent c) {
    switch (c) {
    case OwnerComponent::PlanAdmit: return "[OWNER:PLAN_ADMIT]";
    case OwnerComponent::OptimizerRoute: return "[OWNER:OPTIMIZER_ROUTE]";
    case OwnerComponent::PlannerLower: return "[OWNER:PLANNER_LOWER]";
    case OwnerComponent::AqeRuntime: return "[OWNER:AQE_RUNTIME]";
    case OwnerComponent::ExecutorExec: return "[OWNER:EXECUTOR_EXEC]";
    case OwnerComponent::EngineKernel: return "[OWNER:ENGINE_KERNEL]";
    }
    return "[OWNER:OPTIMIZER_ROUTE]";
}

inline const char *ToString(AotGateClass g) {
    switch (g) {
    case AotGateClass::None: return "None";
    case AotGateClass::ShapeOrEncodingOnly: return "ShapeOrEncodingOnly";
    case AotGateClass::DataFeatureDependent: return "DataFeatureDependent";
    }
    return "None";
}

inline const char *ToString(DataFeatureTrust t) {
    switch (t) {
    case DataFeatureTrust::UnverifiedEstimate: return "UnverifiedEstimate";
    case DataFeatureTrust::HardDomainBound: return "HardDomainBound";
    case DataFeatureTrust::StorageMetadataExact: return "StorageMetadataExact";
    case DataFeatureTrust::BuildSideMeasured: return "BuildSideMeasured";
    }
    return "UnverifiedEstimate";
}

inline const char *ToString(OwnerComponent c) {
    return OwnerTag(c);
}

inline const char *ToString(ScanDispatchKind d) {
    switch (d) {
    case ScanDispatchKind::StandardScan: return "StandardScan";
    case ScanDispatchKind::FusedStoreScanFilterProj: return "FusedStoreScanFilterProj";
    case ScanDispatchKind::EarlyStopLimit: return "EarlyStopLimit";
    case ScanDispatchKind::DistinctLimitStream: return "DistinctLimitStream";
    case ScanDispatchKind::TopNStoreScan: return "TopNStoreScan";
    case ScanDispatchKind::DirectResidentScan: return "DirectResidentScan";
    }
    return "StandardScan";
}

inline const char *ToString(AggDispatchKind d) {
    switch (d) {
    case AggDispatchKind::StandardAgg: return "StandardAgg";
    case AggDispatchKind::StarJoinAgg: return "StarJoinAgg";
    case AggDispatchKind::CaseEnumAgg: return "CaseEnumAgg";
    case AggDispatchKind::FdStrippedAgg: return "FdStrippedAgg";
    case AggDispatchKind::TzdbMetadataCountStar: return "TzdbMetadataCountStar";
    case AggDispatchKind::StoreFilteredCountStar: return "StoreFilteredCountStar";
    case AggDispatchKind::CompositeCountDistinct: return "CompositeCountDistinct";
    case AggDispatchKind::ExtendedOrGroupingSets: return "ExtendedOrGroupingSets";
    case AggDispatchKind::FusedExprAgg: return "FusedExprAgg";
    case AggDispatchKind::MorselAgg: return "MorselAgg";
    case AggDispatchKind::LocalDictPreAgg: return "LocalDictPreAgg";
    case AggDispatchKind::DictLiftedAgg: return "DictLiftedAgg";
    case AggDispatchKind::SubtreeMultiAgg: return "SubtreeMultiAgg";
    case AggDispatchKind::TopNAgg: return "TopNAgg";
    }
    return "StandardAgg";
}

inline const char *ToString(JoinDispatchKind d) {
    switch (d) {
    case JoinDispatchKind::StandardHashJoin: return "StandardHashJoin";
    case JoinDispatchKind::RowIdPointLookup: return "RowIdPointLookup";
    case JoinDispatchKind::DisjunctiveEqui: return "DisjunctiveEqui";
    case JoinDispatchKind::SemiAntiExtremal: return "SemiAntiExtremal";
    case JoinDispatchKind::ZeroMatStar: return "ZeroMatStar";
    case JoinDispatchKind::SipHash: return "SipHash";
    case JoinDispatchKind::PartitionedHash: return "PartitionedHash";
    case JoinDispatchKind::ResidualRewrite: return "ResidualRewrite";
    case JoinDispatchKind::RangeSortMerge: return "RangeSortMerge";
    case JoinDispatchKind::AsofJoin: return "AsofJoin";
    case JoinDispatchKind::DelimJoin: return "DelimJoin";
    }
    return "StandardHashJoin";
}

inline const char *ToString(WindowDispatchKind d) {
    switch (d) {
    case WindowDispatchKind::StandardWindow: return "StandardWindow";
    case WindowDispatchKind::HashFastWindow: return "HashFastWindow";
    case WindowDispatchKind::QualifyTopK: return "QualifyTopK";
    case WindowDispatchKind::PartitionedWindow: return "PartitionedWindow";
    case WindowDispatchKind::FramedDistinctWindow: return "FramedDistinctWindow";
    }
    return "StandardWindow";
}

inline const char *ToString(SortTopNDispatchKind d) {
    switch (d) {
    case SortTopNDispatchKind::StandardSort: return "StandardSort";
    case SortTopNDispatchKind::RadixTopK: return "RadixTopK";
    case SortTopNDispatchKind::FusedExprSortTopN: return "FusedExprSortTopN";
    case SortTopNDispatchKind::StreamingChunkedTopK: return "StreamingChunkedTopK";
    }
    return "StandardSort";
}

inline const char *ToString(DistinctDispatchKind d) {
    switch (d) {
    case DistinctDispatchKind::StandardDistinct: return "StandardDistinct";
    case DistinctDispatchKind::OrderedDistinctOn: return "OrderedDistinctOn";
    case DistinctDispatchKind::ArgMaxDistinctOn: return "ArgMaxDistinctOn";
    case DistinctDispatchKind::DistinctLimitStream: return "DistinctLimitStream";
    }
    return "StandardDistinct";
}

inline const char *ToString(SetOpDispatchKind d) {
    switch (d) {
    case SetOpDispatchKind::StandardSetOp: return "StandardSetOp";
    case SetOpDispatchKind::ZeroUnpackVNativeSetOp: return "ZeroUnpackVNativeSetOp";
    case SetOpDispatchKind::PartitionedSetOp: return "PartitionedSetOp";
    case SetOpDispatchKind::UnionAllIndexedPreserve: return "UnionAllIndexedPreserve";
    }
    return "StandardSetOp";
}

// ============================================================================
// Cost-Model Column/Node Statistics & Executor-Decoupled Runtime Stats Sink
// ============================================================================

struct ColumnStatSummary {
    bool has_stats;
    bool can_have_null;
    bool can_have_no_null;
    bool has_min_max;
    bool is_floating_min_max;
    bool is_unsigned_min_max;
    bool has_distinct_count;
    bool has_max_str_len;
    bool is_dict_encoded_hint;
    bool is_all_ascii_hint;
    bool has_exact_storage_dict_bound;
    bool is_rle_encoded_verified;
    DataFeatureTrust ndv_trust;
    int64_t min_i64;
    int64_t max_i64;
    double min_f64;
    double max_f64;
    double null_ratio;
    uint64_t distinct_count;
    uint64_t exact_storage_dict_size;
    uint64_t exact_ndv_upper_bound;
    uint32_t avg_str_len;
    uint32_t max_str_len;
    uint64_t compressed_bytes;

    ColumnStatSummary()
        : has_stats(false),
          can_have_null(true),
          can_have_no_null(true),
          has_min_max(false),
          is_floating_min_max(false),
          is_unsigned_min_max(false),
          has_distinct_count(false),
          has_max_str_len(false),
          is_dict_encoded_hint(false),
          is_all_ascii_hint(false),
          has_exact_storage_dict_bound(false),
          is_rle_encoded_verified(false),
          ndv_trust(DataFeatureTrust::UnverifiedEstimate),
          min_i64(0),
          max_i64(0),
          min_f64(0.0),
          max_f64(0.0),
          null_ratio(0.05),
          distinct_count(0ULL),
          exact_storage_dict_size(0ULL),
          exact_ndv_upper_bound(0ULL),
          avg_str_len(16u),
          max_str_len(64u),
          compressed_bytes(0ULL) {}
};

struct EstimatedNodeStats {
    bool populated;
    bool from_runtime_aqe;
    DataFeatureTrust row_count_trust;
    uint64_t exact_row_upper_bound;
    uint64_t est_rows;
    uint64_t est_ndv;
    uint32_t est_row_bytes;
    uint64_t est_vram_bytes;
    uint64_t source_table_hash;
    uint64_t source_committed_epoch;
    uint64_t stage_fingerprint;
    std::vector<ColumnStatSummary> col_stats;

    EstimatedNodeStats()
        : populated(false),
          from_runtime_aqe(false),
          row_count_trust(DataFeatureTrust::UnverifiedEstimate),
          exact_row_upper_bound(0ULL),
          est_rows(0ULL),
          est_ndv(0ULL),
          est_row_bytes(0u),
          est_vram_bytes(0ULL),
          source_table_hash(0ULL),
          source_committed_epoch(0ULL),
          stage_fingerprint(0ULL) {}
};

struct BreakerStatsKey {
    uint64_t table_hash;
    uint64_t committed_epoch;
    uint64_t stage_fingerprint;

    BreakerStatsKey()
        : table_hash(0ULL), committed_epoch(0ULL), stage_fingerprint(0ULL) {}

    BreakerStatsKey(uint64_t table_hash_p,
                    uint64_t committed_epoch_p,
                    uint64_t stage_fingerprint_p)
        : table_hash(table_hash_p),
          committed_epoch(committed_epoch_p),
          stage_fingerprint(stage_fingerprint_p) {}

    bool operator==(const BreakerStatsKey &other) const {
        return table_hash == other.table_hash &&
               committed_epoch == other.committed_epoch &&
               stage_fingerprint == other.stage_fingerprint;
    }
};

struct BreakerStatsKeyHash {
    size_t operator()(const BreakerStatsKey &k) const {
        uint64_t h = 14695981039346656037ULL;
        const uint64_t fields[3] = {k.table_hash, k.committed_epoch, k.stage_fingerprint};
        for (size_t i = 0u; i < 3u; ++i) {
            uint64_t v = fields[i];
            for (unsigned b = 0u; b < 8u; ++b) {
                h ^= (v & 0xFFULL);
                h *= 1099511628211ULL;
                v >>= 8u;
            }
        }
        return static_cast<size_t>(h);
    }
};

struct ObservedBreakerStats {
    uint64_t actual_rows;
    uint64_t actual_ndv;
    uint64_t actual_vram_bytes;
    double actual_gpu_time_ms;
    uint64_t observation_count;

    ObservedBreakerStats()
        : actual_rows(0ULL),
          actual_ndv(0ULL),
          actual_vram_bytes(0ULL),
          actual_gpu_time_ms(0.0),
          observation_count(0ULL) {}
};

// Pure-plan abstract sink implemented by optimizer::RuntimeStatsCache so executor/
// can record observed pipeline-breaker actuals with ZERO includes of optimizer/.
class IRuntimeStatsSink {
public:
    virtual ~IRuntimeStatsSink() {}
    virtual void RecordObservedBreakerStats(const BreakerStatsKey &key,
                                            const ObservedBreakerStats &stats) = 0;
};

// ============================================================================
// v2 Physical Plan IR (decoupled from executor/ runtime state)
// ============================================================================

enum class ExprExecTier : uint8_t {
    AotCompiled = 0,
    E5WholeStageJit = 1,
    E3BytecodeVM = 2,
};

enum class AotTemplateId : uint8_t {
    None = 0,
    TinyAlu = 1,
    SortTinyAluTopN = 2,
    AggTinyAlu = 3,
    StringDictLift = 4,
    CondAffineSum = 5,
    ExtractYear = 6,
    DateTruncMin = 7,
    DecimalDiscountRevenue = 8,
    LinearSumLift = 9,
    RleEvalLift = 10,
    DictDomainLift = 11,
};

// All 11 expression/encoding AOT templates depend solely on AST shape or verified
// physical encoding (Class A: ShapeOrEncodingOnly); None maps to AotGateClass::None.
inline AotGateClass ClassifyAotTemplateGateClass(AotTemplateId id) {
    switch (id) {
    case AotTemplateId::None:
        return AotGateClass::None;
    case AotTemplateId::TinyAlu:
    case AotTemplateId::SortTinyAluTopN:
    case AotTemplateId::AggTinyAlu:
    case AotTemplateId::StringDictLift:
    case AotTemplateId::CondAffineSum:
    case AotTemplateId::ExtractYear:
    case AotTemplateId::DateTruncMin:
    case AotTemplateId::DecimalDiscountRevenue:
    case AotTemplateId::LinearSumLift:
    case AotTemplateId::RleEvalLift:
    case AotTemplateId::DictDomainLift:
        return AotGateClass::ShapeOrEncodingOnly;
    }
    return AotGateClass::None;
}

enum class ScanStrategy : uint8_t {
    DuckDbChunkUpload = 0,
    DuckDbResidentCompressed = 1,
    DirectStorageGpuResident = 2,
    DirectStorageCpuDecode = 3,
    TzdbNativeCpuOrGpu = 4,
};

enum class AggStrategy : uint8_t {
    UngroupedFast = 0,
    HashGroupedGlobal = 1,
    HashGroupedPartitioned = 2,
    DictLiftedGrouped = 3,
    SubtreeMultiAgg = 4,
    TwoStageCompressed = 5,
    RollupFromCachedProducer = 6,
    ChunkedVarcharGrouped = 7,
};

enum class JoinStrategy : uint8_t {
    HashJoinMaterialized = 0,
    HashJoinZeroMatStar = 1,
    HashJoinPartitioned = 2,
    HashJoinSipPushdown = 3,
    NestedLoopOrRangeJoin = 4,
    AsofJoin = 5,
    DelimJoin = 6,
};

enum class SortStrategy : uint8_t {
    FullRadixOrMergeSort = 0,
    TopNHeapOrPartial = 1,
    TinyAluFusedTopN = 2,
    ChunkedVarcharTopN = 3,
};

enum class WindowStrategy : uint8_t {
    GeneralPartitioned = 0,
    QualifyTopK = 1,
    BoundedRowsFrame = 2,
    ScratchPartitioned = 3,
};

enum class StringStrategy : uint8_t {
    FlatMaterialized = 0,
    DictCodePropagated = 1,
    ShortStrKey128 = 2,
    ChunkedVarchar = 3,
    CompressedNative = 4,
};

enum class FusionBoundaryPlanKind : uint8_t {
    None = 0,
    LeanAot = 1,
    JoinProbeExprAgg = 2,
    WholeStageE5Jit = 3,
    ScanExprTopN = 4,
};

struct AqeFallbackPolicy {
    bool allow_hash_partition_fallback;
    bool allow_spill_to_host;
    bool allow_morsel_chunking;
    bool allow_tier1_downgrade;
    bool allow_side_swap;
    bool allow_runtime_sip;
    bool allow_whole_resident_passthrough;
    bool allow_whole_compressed_store_cold_load;
    bool allow_whole_filtered_compressed_scan;
    uint64_t vram_trigger_bytes;
    uint64_t row_count_trigger;
    std::vector<JoinStrategy> allowed_join_strategies;
    std::vector<AggStrategy> allowed_agg_strategies;

    AqeFallbackPolicy()
        : allow_hash_partition_fallback(true),
          allow_spill_to_host(true),
          allow_morsel_chunking(true),
          allow_tier1_downgrade(true),
          allow_side_swap(true),
          allow_runtime_sip(true),
          allow_whole_resident_passthrough(false),
          allow_whole_compressed_store_cold_load(false),
          allow_whole_filtered_compressed_scan(false),
          vram_trigger_bytes(0ULL),
          row_count_trigger(0ULL) {}
};

struct DictPropagationMeta {
    uint64_t dict_input_mask;
    uint64_t dict_output_mask;
    bool can_lift_agg_on_codes;
    bool can_lift_join_on_codes;
    bool can_lift_filter_on_codes;

    DictPropagationMeta()
        : dict_input_mask(0ULL),
          dict_output_mask(0ULL),
          can_lift_agg_on_codes(false),
          can_lift_join_on_codes(false),
          can_lift_filter_on_codes(false) {}
};

struct RowIdLookupPlan {
    idx_t condition_index = 0;
    uint8_t probe_side = 0;
    bool projected = false;
};

struct PhysicalNodePlan {
    const ExecNode *exec_node;
    ExecutionTier execution_tier;
    ExprExecTier expr_tier;
    ExprExecTier fallback_expr_tier;
    AotTemplateId aot_template;
    AotGateClass aot_gate_class;
    DataFeatureTrust data_feature_trust;
    OwnerComponent owner_component;
    ScanDispatchKind scan_dispatch;
    AggDispatchKind agg_dispatch;
    JoinDispatchKind join_dispatch;
    RowIdLookupPlan row_id_lookup;
    WindowDispatchKind window_dispatch;
    SortTopNDispatchKind sort_dispatch;
    DistinctDispatchKind distinct_dispatch;
    SetOpDispatchKind setop_dispatch;
    std::shared_ptr<PhysicalExprPlan> expr_plan;
    ScanStrategy scan_strategy;
    AggStrategy agg_strategy;
    JoinStrategy join_strategy;
    SortStrategy sort_strategy;
    WindowStrategy window_strategy;
    StringStrategy string_strategy;
    GpuFusionBoundaryKind fusion_boundary;
    FusionBoundaryPlanKind fusion_kind;
    uint32_t pipeline_stage_id;
    bool is_pipeline_breaker;
    uint64_t estimated_rows;
    uint64_t estimated_vram_bytes;
    uint64_t dag_cte_key;
    bool use_sip_bloom;
    bool swap_join_sides;
    uint32_t residual_build_group_id;
    uint64_t initial_morsel_rows;
    bool use_morsel_streaming;
    bool skip_gpu_over_vram;
    bool set_disable_spec_expr_flag;
    bool subtree_multi_agg_matched;
    bool cost_selected;
    GpuSchedulerRouteKind gpu_sched_route;
    bool gpu_sched_supports_spill;
    std::string gpu_sched_ineligible_reason;
    std::vector<uint32_t> fd_stripped_group_indices;
    std::vector<uint32_t> fd_passthrough_agg_indices;
    // Retired opaque rewrite payload slots (kept always-null for IR/test
    // compatibility; reset unconditionally in planner/gpu_post_optimizer.cpp).
    std::shared_ptr<void> prebuilt_case_enum_plan;
    std::shared_ptr<void> prebuilt_fd_stripped_plan;
    // Retired opaque scalar-dictionary pre-agg slot (always null).
    std::shared_ptr<const void> prebuilt_scalar_dict_plan;
    // Retired opaque composite COUNT(DISTINCT ...) route slot (always null).
    std::shared_ptr<const void> prebuilt_composite_distinct_plan;
    DictPropagationMeta dict_meta;
    AqeFallbackPolicy aqe_fallback;
    std::string selected_variant;
    // Explicit two-layer taxonomy (shape/encoding vs distribution policy)
    // and unified end-to-end latency-cost comparison (ms) for white-box EXPLAIN.
    std::string shape_encoding_policy;
    std::string distribution_policy;
    double unified_cost_selected_ms;
    double unified_cost_alt_ms;
    std::string unified_cost_alt_strategy;
    std::vector<PhysicalNodePlan> children;

    PhysicalNodePlan()
        : exec_node(nullptr),
          execution_tier(ExecutionTier::Tier2Spec),
          expr_tier(ExprExecTier::E3BytecodeVM),
          fallback_expr_tier(ExprExecTier::E3BytecodeVM),
          aot_template(AotTemplateId::None),
          aot_gate_class(AotGateClass::None),
          data_feature_trust(DataFeatureTrust::UnverifiedEstimate),
          owner_component(OwnerComponent::OptimizerRoute),
          scan_dispatch(ScanDispatchKind::StandardScan),
          agg_dispatch(AggDispatchKind::StandardAgg),
          join_dispatch(JoinDispatchKind::StandardHashJoin),
          window_dispatch(WindowDispatchKind::StandardWindow),
          sort_dispatch(SortTopNDispatchKind::StandardSort),
          distinct_dispatch(DistinctDispatchKind::StandardDistinct),
          setop_dispatch(SetOpDispatchKind::StandardSetOp),
          scan_strategy(ScanStrategy::DuckDbChunkUpload),
          agg_strategy(AggStrategy::HashGroupedGlobal),
          join_strategy(JoinStrategy::HashJoinMaterialized),
          sort_strategy(SortStrategy::FullRadixOrMergeSort),
          window_strategy(WindowStrategy::GeneralPartitioned),
          string_strategy(StringStrategy::FlatMaterialized),
          fusion_boundary(GpuFusionBoundaryKind::FUSION_NONE),
          fusion_kind(FusionBoundaryPlanKind::None),
          pipeline_stage_id(0u),
          is_pipeline_breaker(false),
          estimated_rows(0ULL),
          estimated_vram_bytes(0ULL),
          dag_cte_key(0ULL),
          use_sip_bloom(false),
          swap_join_sides(false),
          residual_build_group_id(0u),
          initial_morsel_rows(0ULL),
          use_morsel_streaming(false),
          skip_gpu_over_vram(false),
          set_disable_spec_expr_flag(false),
          subtree_multi_agg_matched(false),
          cost_selected(false),
          gpu_sched_route(GpuSchedulerRouteKind::CpuOnly),
          gpu_sched_supports_spill(false),
          unified_cost_selected_ms(0.0),
          unified_cost_alt_ms(0.0) {}
};

// Self-contained executable relational node cloned from DuckDB's post-optimizer LogicalOperator.
struct ExecNode {
    ExecNodeKind kind;
    LogicalOperatorType original_type;
    idx_t table_index;
    idx_t group_index;
    idx_t aggregate_index;
    idx_t groupings_index;
    idx_t window_index;
    idx_t cte_index;
    vector<ColumnBinding> output_bindings;
    vector<LogicalType> output_types;
    vector<shared_ptr<ExecNode>> children;

    // SEQ_SCAN payload
    TableFunction table_function;
    unique_ptr<FunctionData> bind_data;
    vector<ColumnIndex> column_ids;
    vector<idx_t> projection_ids;
    vector<LogicalType> scan_returned_types;
    unique_ptr<TableFilterSet> table_filters;
    ScanLoweringDesc scan_lowering;
    FilterLoweringDesc filter_lowering;

    // DIRECT_STORAGE_SCAN payload (Parquet / Vortex via gpu_codec.hip)
    DirectStorageScanSpec direct_storage;

    // CHUNK_GET / EXPRESSION_GET payload
    shared_ptr<ColumnDataCollection> inline_collection;
    vector<vector<unique_ptr<Expression>>> expression_rows;

    // FILTER / PROJECTION / AGGREGATE / WINDOW / DISTINCT expressions
    vector<unique_ptr<Expression>> expressions;
    vector<unique_ptr<Expression>> groups;
    vector<idx_t> projection_map;

    // Extended AGGREGATE / GROUPING SETS / ROLLUP / CUBE / GROUPING(...) payload
    vector<GroupingSet> grouping_sets;
    vector<unsafe_vector<idx_t>> grouping_functions;
    bool has_extended_aggs;
    bool has_agg_filters;
    bool has_grouping_sets;
    std::vector<ExecExtendedAggSpec> extended_agg_specs;

    // WINDOW bounded frame & FILTER QUALIFY Top-K payload
    WindowLoweringDesc window_lowering;
    bool has_qualify_topk;
    idx_t qualify_window_expr_idx;
    idx_t qualify_filter_expr_idx;
    TenzzaWindowFunc qualify_func_kind;
    int64_t qualify_k;
    bool qualify_strict_lt;

    // Scalar-subquery & two-stage GPU aggregation metadata
    bool is_scalar_subquery_error_guard;
    idx_t scalar_guard_first_agg_idx;
    idx_t scalar_guard_count_agg_idx;
    idx_t scalar_guard_output_expr_idx;
    std::string scalar_guard_error_message;
    bool has_scalar_subquery_rhs;
    uint32_t scalar_subquery_child_idx;
    bool is_two_stage_gpu_agg;
    bool two_stage_has_compressed_materialization;

    // JOIN / DELIM_JOIN payload
    JoinType join_type;
    vector<ExecJoinCondSpec> join_conditions;
    unique_ptr<Expression> join_predicate;
    vector<unique_ptr<Expression>> duplicate_eliminated_columns;
    bool delim_flipped;
    vector<idx_t> left_projection_map;
    vector<idx_t> right_projection_map;
    idx_t mark_index;
    vector<LogicalType> delim_chunk_types;

    // ORDER_BY / TOP_N / LIMIT payload
    vector<ExecOrderSpec> orders;
    int64_t limit_val;
    int64_t offset_val;
    bool has_limit;
    bool has_offset;

    // SET_OP payload
    bool setop_all;

    // Optimizer cardinality estimate (used to size grouped-agg hash tables without retries)
    uint64_t estimated_cardinality;
    bool has_estimated_cardinality;

    // Post-optimizer / CostModel / DagCteCache metadata hints (zero-cost defaults)
    uint64_t opt_dag_cte_key;
    uint64_t opt_estimated_vram_bytes;
    bool opt_prefer_zeromat_star;
    bool opt_prefer_sip_pushdown;
    uint32_t opt_pipeline_stage_id;
    GpuFusionBoundaryKind opt_fusion_boundary;
    bool opt_is_pipeline_breaker;
    uint64_t opt_dict_output_mask;

    // Phase-2 cost-model statistics & physical plan selection payload
    EstimatedNodeStats est_stats;
    PhysicalNodePlan phys_plan;
    bool post_opt_completed = false;
    uint64_t post_opt_signature = 0ULL;
    uint32_t post_opt_invocations = 0u;
    PlanningTelemetry post_opt_telemetry;

    ExecNode()
        : kind(ExecNodeKind::EMPTY_RESULT),
          original_type(LogicalOperatorType::LOGICAL_EMPTY_RESULT),
          table_index(0),
          group_index(0),
          aggregate_index(0),
          groupings_index(0),
          window_index(0),
          cte_index(0),
          has_extended_aggs(false),
          has_agg_filters(false),
          has_grouping_sets(false),
          has_qualify_topk(false),
          qualify_window_expr_idx(0),
          qualify_filter_expr_idx(0),
          qualify_func_kind(TENZZA_WIN_ROW_NUMBER),
          qualify_k(0),
          qualify_strict_lt(false),
          is_scalar_subquery_error_guard(false),
          scalar_guard_first_agg_idx(0),
          scalar_guard_count_agg_idx(0),
          scalar_guard_output_expr_idx(0),
          has_scalar_subquery_rhs(false),
          scalar_subquery_child_idx(1u),
          is_two_stage_gpu_agg(false),
          two_stage_has_compressed_materialization(false),
          join_type(JoinType::INNER),
          delim_flipped(false),
          mark_index(0),
          limit_val(-1),
          offset_val(0),
          has_limit(false),
          has_offset(false),
          setop_all(false),
          estimated_cardinality(0ULL),
          has_estimated_cardinality(false),
          opt_dag_cte_key(0ULL),
          opt_estimated_vram_bytes(0ULL),
          opt_prefer_zeromat_star(false),
          opt_prefer_sip_pushdown(false),
          opt_pipeline_stage_id(0u),
          opt_fusion_boundary(GpuFusionBoundaryKind::FUSION_NONE),
          opt_is_pipeline_breaker(false),
          opt_dict_output_mask(0ULL) {}
};

inline void CopyDuckDbLogicalOpCardinality(ExecNode &node, const LogicalOperator &op) {
    node.has_estimated_cardinality = op.has_estimated_cardinality;
    node.estimated_cardinality = static_cast<uint64_t>(op.estimated_cardinality);
}

inline void InitDuckDbLogicalOpCardinality(LogicalOperator &op, idx_t rows) {
    op.has_estimated_cardinality = true;
    op.estimated_cardinality = rows;
}

struct ExecutionStats {
    std::string primary_variant;
    std::string primary_operator_family;
    std::vector<std::string> executed_variants;
    uint64_t gpu_kernel_launches;
    // Rows processed by host operators, distinct from source decoding and
    // final result transfer. A query can invoke more than one such operator.
    uint64_t host_scalar_rows = 0;
    uint64_t host_projection_rows = 0;
    uint64_t host_sort_rows = 0;
    bool executed_on_gpu;
    StorageBackendKind storage_backend;
    uint64_t peak_scratch_bytes;
    uint64_t spill_bytes;
    std::string profile_json;
    std::string profile_text;
    std::string profile_compact_tree;

    ExecutionStats()
        : gpu_kernel_launches(0),
          executed_on_gpu(false),
          storage_backend(StorageBackendKind::DUCKDB),
          peak_scratch_bytes(0ULL),
          spill_bytes(0ULL) {}
};

enum class RollupAggKind : uint8_t {
    SUM_OF_COUNT = 0,
    SUM = 1,
    MIN = 2,
    MAX = 3,
    AVG_FROM_SUM_COUNT = 4
};

struct RollupAggSpec {
    RollupAggKind kind;
    size_t src_col_idx;
    size_t src_count_col_idx;

    RollupAggSpec()
        : kind(RollupAggKind::SUM_OF_COUNT), src_col_idx(0u), src_count_col_idx(0u) {}
};

// Identifies a canonical shared subtree group (exact match, aggregate-superset, or rollup).
struct DagSubtreeBinding {
    uint64_t group_key;
    // Maps each output column of this ExecNode to the column index in the shared cached table.
    // Empty means 1:1 identity mapping (exact structural match).
    std::vector<idx_t> output_col_map;
    // Non-null only on the canonical superset/producer template node when aggregate subsumption
    // merged multiple branches sharing identical (source + filter + group_keys).
    const ExecNode *superset_template;
    // Rollup aggregate subsumption metadata (coarser consumer rolling up finer cached producer).
    bool is_rollup_consumer;
    std::vector<size_t> rollup_group_cols;
    std::vector<RollupAggSpec> rollup_agg_ops;
    const ExecNode *rollup_producer;

    DagSubtreeBinding()
        : group_key(0ULL),
          superset_template(nullptr),
          is_rollup_consumer(false),
          rollup_producer(nullptr) {}
};

struct DagCtePlanSummary {
    uint32_t shared_groups;
    uint32_t shared_consumers;
    uint32_t subsumed_agg_groups;
    uint32_t rollup_agg_consumers;
    std::unordered_map<const ExecNode *, DagSubtreeBinding> bindings;

    DagCtePlanSummary()
        : shared_groups(0u),
          shared_consumers(0u),
          subsumed_agg_groups(0u),
          rollup_agg_consumers(0u) {}
};

struct SubtreeMultiAggColRef {
    uint32_t storage_oid;
    LogicalType logical_type;

    SubtreeMultiAggColRef() : storage_oid(0) {}
};

enum class SubtreeMultiAggKeyWrapperKind : uint8_t {
    NONE = 0,
    COMPRESS_INTEGRAL = 1,
    CASE_MAP = 2,
};

struct SubtreeMultiAggKeyOutput {
    TenzzaResAggKey gpu_key;
    LogicalType col_type;
    LogicalType output_type;
    SubtreeMultiAggKeyWrapperKind wrapper_kind;
    int64_t compress_min_val;
    Value case_true_val;
    Value case_false_val;

    SubtreeMultiAggKeyOutput()
        : gpu_key(),
          wrapper_kind(SubtreeMultiAggKeyWrapperKind::NONE),
          compress_min_val(0) {}
};

struct SubtreeMultiAggAggOutput {
    TenzzaResAggSpec gpu_agg;
    LogicalType col_type;
    LogicalType output_type;
    bool null_on_empty;
    bool compress_integral;
    int64_t compress_min_val;

    SubtreeMultiAggAggOutput()
        : gpu_agg(),
          null_on_empty(true),
          compress_integral(false),
          compress_min_val(0) {}
};

struct SubtreeMultiAggTopNSlot {
    bool is_count;
    LogicalType output_type;
    bool compress_integral;
    int64_t compress_min_val;

    SubtreeMultiAggTopNSlot()
        : is_count(false), compress_integral(false), compress_min_val(0) {}
};

struct FragmentSubtreeMultiAggSpec {
    unique_ptr<FunctionData> bind_data;
    string table_name;
    uint64_t expected_row_count;

    // Pattern B (TOP_N over single-key COUNT(*)) vs Pattern A (general grouped fixed multi-agg)
    bool is_topn_count;
    uint32_t topn_limit;
    uint32_t topn_offset;
    bool topn_has_filter_ne;
    int64_t topn_filter_ne_val;
    uint32_t topn_key_storage_oid;
    LogicalType topn_key_col_type;
    vector<SubtreeMultiAggTopNSlot> topn_outputs;

    // Deduplicated fixed columns required from the read-only base table
    vector<SubtreeMultiAggColRef> required_cols;

    // Pattern A specs (also populated for Pattern B so multi-agg / CPU fallback is unified)
    vector<TenzzaResAggFilter> filters;
    vector<LogicalType> filter_col_types;
    vector<SubtreeMultiAggKeyOutput> keys;
    vector<SubtreeMultiAggAggOutput> aggs;

    FragmentSubtreeMultiAggSpec()
        : expected_row_count(0),
          is_topn_count(false),
          topn_limit(0),
          topn_offset(0),
          topn_has_filter_ne(false),
          topn_filter_ne_val(0),
          topn_key_storage_oid(0) {}
};

// ============================================================================
// Plan-time lowering & analysis entrypoints
// ============================================================================

bool CanLowerLogicalPlanToExec(ClientContext &context, const LogicalOperator &root,
                               std::string &fail_reason);

shared_ptr<ExecNode> LowerLogicalPlanToExecTree(ClientContext &context,
                                                const LogicalOperator &root,
                                                std::string &fail_reason);

void PopulateScanLoweringDesc(ExecNode &node);
void PopulateFilterLoweringDesc(ExecNode &node);
void PopulateWindowScratchFacts(ExecNode &node);

bool IsForcedVariantEligibleForExecTree(const ExecNode &root,
                                        const std::string &forced_variant);

DagCtePlanSummary AnalyzeExecTreeForDagCte(const ExecNode &root);

uint64_t ComputePlanScopedExprCseKey(const Expression &expr);

// ============================================================================
// Pure-IR Dispatch & Attribution JSON Helpers (0 executor/ LOC cost)
// ============================================================================

inline const char *ActiveDispatchName(ExecNodeKind kind, const PhysicalNodePlan &plan) {
    switch (kind) {
    case ExecNodeKind::SEQ_SCAN:
    case ExecNodeKind::DIRECT_STORAGE_SCAN:
    case ExecNodeKind::CHUNK_GET:
    case ExecNodeKind::DUMMY_SCAN:
    case ExecNodeKind::EMPTY_RESULT:
    case ExecNodeKind::EXPRESSION_GET:
    case ExecNodeKind::LIMIT:
        return ToString(plan.scan_dispatch);
    case ExecNodeKind::AGGREGATE:
        return ToString(plan.agg_dispatch);
    case ExecNodeKind::COMPARISON_JOIN:
    case ExecNodeKind::ANY_JOIN:
    case ExecNodeKind::CROSS_PRODUCT:
    case ExecNodeKind::DELIM_JOIN:
    case ExecNodeKind::ASOF_JOIN:
        return ToString(plan.join_dispatch);
    case ExecNodeKind::WINDOW:
        return ToString(plan.window_dispatch);
    case ExecNodeKind::ORDER_BY:
    case ExecNodeKind::TOP_N:
        return ToString(plan.sort_dispatch);
    case ExecNodeKind::DISTINCT:
        return ToString(plan.distinct_dispatch);
    case ExecNodeKind::SET_OP:
        return ToString(plan.setop_dispatch);
    default:
        return "Standard";
    }
}

inline const char *ActiveDispatchFieldKey(ExecNodeKind kind) {
    switch (kind) {
    case ExecNodeKind::SEQ_SCAN:
    case ExecNodeKind::DIRECT_STORAGE_SCAN:
    case ExecNodeKind::CHUNK_GET:
    case ExecNodeKind::DUMMY_SCAN:
    case ExecNodeKind::EMPTY_RESULT:
    case ExecNodeKind::EXPRESSION_GET:
    case ExecNodeKind::LIMIT:
        return "scan_dispatch";
    case ExecNodeKind::AGGREGATE:
        return "agg_dispatch";
    case ExecNodeKind::COMPARISON_JOIN:
    case ExecNodeKind::ANY_JOIN:
    case ExecNodeKind::CROSS_PRODUCT:
    case ExecNodeKind::DELIM_JOIN:
    case ExecNodeKind::ASOF_JOIN:
        return "join_dispatch";
    case ExecNodeKind::WINDOW:
        return "window_dispatch";
    case ExecNodeKind::ORDER_BY:
    case ExecNodeKind::TOP_N:
        return "sort_dispatch";
    case ExecNodeKind::DISTINCT:
        return "distinct_dispatch";
    case ExecNodeKind::SET_OP:
        return "setop_dispatch";
    default:
        return "dispatch";
    }
}

inline int PrimaryExecNodeScore(const ExecNode &n) {
    const PhysicalNodePlan &p = n.phys_plan;
    const bool hc = p.unified_cost_selected_ms > 0.0 || p.unified_cost_alt_ms > 0.0 ||
                    !p.unified_cost_alt_strategy.empty();
    const bool br =
        (n.kind == ExecNodeKind::AGGREGATE || n.kind == ExecNodeKind::COMPARISON_JOIN ||
         n.kind == ExecNodeKind::ANY_JOIN || n.kind == ExecNodeKind::CROSS_PRODUCT ||
         n.kind == ExecNodeKind::DELIM_JOIN || n.kind == ExecNodeKind::ASOF_JOIN ||
         n.kind == ExecNodeKind::TOP_N || n.kind == ExecNodeKind::ORDER_BY ||
         n.kind == ExecNodeKind::WINDOW || n.kind == ExecNodeKind::DISTINCT ||
         n.kind == ExecNodeKind::SET_OP);
    return (hc ? 100 : 0) + (br ? 20 : 0) + (n.kind == ExecNodeKind::AGGREGATE ? 4 : 0) +
           (static_cast<int>(p.aot_gate_class) * 4) +
           (!p.distribution_policy.empty() ? 5 : 0) +
           (!p.shape_encoding_policy.empty() ? 3 : 0);
}

inline void SelectPrimaryExecNodeInTreeImpl(const ExecNode &n, int depth,
                                            const ExecNode *&best, int &best_score) {
    if (depth > 64) {
        return;
    }
    if (n.phys_plan.cost_selected) {
        const int sc = PrimaryExecNodeScore(n);
        if (sc > best_score) {
            best_score = sc;
            best = &n;
        }
    }
    for (size_t i = 0u; i < n.children.size(); ++i) {
        if (n.children[i]) {
            SelectPrimaryExecNodeInTreeImpl(*n.children[i], depth + 1, best, best_score);
        }
    }
}

inline const ExecNode *SelectPrimaryExecNodeInTree(const ExecNode &root) {
    const ExecNode *best = nullptr;
    int best_score = -1;
    SelectPrimaryExecNodeInTreeImpl(root, 0, best, best_score);
    return (best != nullptr) ? best : &root;
}

struct PlanAttributionMeta {
    AotGateClass aot_gate_class;
    DataFeatureTrust data_feature_trust;
    OwnerComponent owner_component;
    const char *dispatch_name;
    const char *dispatch_field_key;
    int primary_score;
    bool populated;

    PlanAttributionMeta()
        : aot_gate_class(AotGateClass::None),
          data_feature_trust(DataFeatureTrust::UnverifiedEstimate),
          owner_component(OwnerComponent::OptimizerRoute),
          dispatch_name("Standard"),
          dispatch_field_key("dispatch"),
          primary_score(-2),
          populated(false) {}
};

inline void MergePlanAttributionFromNode(PlanAttributionMeta &dst, const ExecNode &node) {
    const PhysicalNodePlan &p = node.phys_plan;
    const int sc = p.cost_selected ? PrimaryExecNodeScore(node) : -1;
    if (!dst.populated || sc > dst.primary_score) {
        dst.aot_gate_class = p.aot_gate_class;
        dst.data_feature_trust = p.data_feature_trust;
        dst.owner_component = p.owner_component;
        dst.dispatch_name = ActiveDispatchName(node.kind, p);
        dst.dispatch_field_key = ActiveDispatchFieldKey(node.kind);
        dst.primary_score = sc;
        dst.populated = true;
    }
}

inline void AppendJsonEscapedInline(std::string &out, const char *s) {
    if (s == nullptr) {
        return;
    }
    for (const unsigned char *p = reinterpret_cast<const unsigned char *>(s); *p != '\0'; ++p) {
        const unsigned char c = *p;
        if (c == '"') {
            out.append("\\\"");
        } else if (c == '\\') {
            out.append("\\\\");
        } else if (c == '\n') {
            out.append("\\n");
        } else if (c == '\r') {
            out.append("\\r");
        } else if (c == '\t') {
            out.append("\\t");
        } else if (c < 0x20u) {
            static const char kHex[] = "0123456789abcdef";
            out.append("\\u00");
            out.push_back(kHex[(c >> 4u) & 0x0Fu]);
            out.push_back(kHex[c & 0x0Fu]);
        } else {
            out.push_back(static_cast<char>(c));
        }
    }
}

// Idempotently appends additive Law 3 & Law 4 attribution fields into a top-level profile
// JSON object without altering any existing AC-M2.3 / white-box keys.
inline std::string AugmentProfileJsonWithAttribution(std::string json,
                                                     const PlanAttributionMeta &meta) {
    const size_t close_pos = json.rfind('}');
    if (close_pos == std::string::npos ||
        json.find("\"aot_gate_class\"") != std::string::npos) {
        return json;
    }
    size_t prev = close_pos;
    while (prev > 0u && (json[prev - 1u] == ' ' || json[prev - 1u] == '\t' ||
                         json[prev - 1u] == '\n' || json[prev - 1u] == '\r')) {
        --prev;
    }
    const bool is_empty_obj = (prev > 0u && json[prev - 1u] == '{');
    std::string extra;
    extra.reserve(200u);
    if (!is_empty_obj) {
        extra.push_back(',');
    }
    const char *dname = meta.dispatch_name != nullptr ? meta.dispatch_name : "Standard";
    extra.append("\"aot_gate_class\":\"");
    extra.append(ToString(meta.aot_gate_class));
    extra.append("\",\"data_feature_trust\":\"");
    extra.append(ToString(meta.data_feature_trust));
    extra.append("\",\"owner_component\":\"");
    extra.append(OwnerTag(meta.owner_component));
    extra.append("\",\"dispatch\":\"");
    AppendJsonEscapedInline(extra, dname);
    extra.push_back('"');
    if (meta.dispatch_field_key != nullptr &&
        std::strcmp(meta.dispatch_field_key, "dispatch") != 0) {
        extra.append(",\"");
        AppendJsonEscapedInline(extra, meta.dispatch_field_key);
        extra.append("\":\"");
        AppendJsonEscapedInline(extra, dname);
        extra.push_back('"');
    }
    if (json.find("\"aqe_triggers\"") == std::string::npos) {
        extra.append(",\"aqe_triggers\":[]");
    }
    json.insert(close_pos, extra);
    return json;
}

// Serializes an ExecNode + PhysicalNodePlan tree with concrete <op>_dispatch,
// aot_gate_class, data_feature_trust, and [OWNER:*] attribution fields.
std::string SerializeExecNodePlanJson(const ExecNode &root);

inline uint64_t ComputeExecPostOptSignature(int32_t dev, ExecutionTier tier, TenzzaSchedulerPolicy sched, uint64_t morsel_rows,
                                            uint64_t vram_budget, uint32_t flags, const std::string &forced, const std::vector<std::string> &rules) {
    uint64_t h = 14695981039346656037ULL;
    auto mix = [&](uint64_t v) { h = (h ^ v) * 1099511628211ULL; };
    mix(static_cast<uint32_t>(dev)); mix(static_cast<uint64_t>(tier)); mix(static_cast<uint64_t>(sched)); mix(morsel_rows); mix(vram_budget); mix(flags);
    for (size_t i = 0u; i < forced.size(); ++i) mix(static_cast<unsigned char>(forced[i]));
    mix(0xFFULL); for (size_t i = 0u; i < rules.size(); ++i) { for (size_t j = 0u; j < rules[i].size(); ++j) mix(static_cast<unsigned char>(rules[i][j])); mix(0xFEULL); }
    return h ? h : 1ULL;
}

inline bool IsStampedExecPipelineBreaker(ExecNodeKind kind) {
    switch (kind) {
    case ExecNodeKind::AGGREGATE:
    case ExecNodeKind::COMPARISON_JOIN:
    case ExecNodeKind::ANY_JOIN:
    case ExecNodeKind::CROSS_PRODUCT:
    case ExecNodeKind::DELIM_JOIN:
    case ExecNodeKind::ASOF_JOIN:
    case ExecNodeKind::DISTINCT:
    case ExecNodeKind::ORDER_BY:
    case ExecNodeKind::TOP_N:
    case ExecNodeKind::WINDOW:
    case ExecNodeKind::MATERIALIZED_CTE:
    case ExecNodeKind::SET_OP:
        return true;
    default:
        return false;
    }
}

inline void CollectStampedWorkingSetBytesRec(const ExecNode &n, uint64_t &acc, int d) {
    if (d > 128) return;
    auto sat_add = [](uint64_t a, uint64_t b) -> uint64_t {
        return (a > std::numeric_limits<uint64_t>::max() - b) ? std::numeric_limits<uint64_t>::max() : (a + b);
    };
    bool rowid_point_fetch_only = false;
    uint64_t point_fetch_vram = 0ULL;
    const bool is_rowid_lookup =
        n.kind == ExecNodeKind::COMPARISON_JOIN &&
        n.phys_plan.join_dispatch == JoinDispatchKind::RowIdPointLookup &&
        n.children.size() == 2u && n.children[0] && n.children[1] &&
        n.phys_plan.row_id_lookup.probe_side <= 1u;
    if (is_rowid_lookup) {
        const size_t probe_idx = static_cast<size_t>(n.phys_plan.row_id_lookup.probe_side);
        const size_t build_idx = 1u - probe_idx;
        const ExecNode &build_child = *n.children[build_idx];
        CollectStampedWorkingSetBytesRec(build_child, acc, d + 1);
        const uint64_t build_rows = build_child.est_stats.populated
            ? build_child.est_stats.est_rows
            : (build_child.has_estimated_cardinality
                   ? build_child.estimated_cardinality
                   : (build_child.kind == ExecNodeKind::EMPTY_RESULT ? 0ULL
                      : (build_child.kind == ExecNodeKind::DUMMY_SCAN ? 1ULL : 65536ULL)));
        if (build_rows <= 65536ULL) {
            rowid_point_fetch_only = true;
            point_fetch_vram = n.children[probe_idx]->phys_plan.estimated_vram_bytes;
        } else {
            CollectStampedWorkingSetBytesRec(*n.children[probe_idx], acc, d + 1);
        }
    } else {
        for (size_t i = 0u; i < n.children.size(); ++i) {
            if (n.children[i]) CollectStampedWorkingSetBytesRec(*n.children[i], acc, d + 1);
        }
    }
    const uint64_t node_vram = n.phys_plan.estimated_vram_bytes;
    if (IsStampedExecPipelineBreaker(n.kind)) {
        acc = sat_add(acc, rowid_point_fetch_only ? sat_add(node_vram, point_fetch_vram) : node_vram);
    } else {
        acc = std::max<uint64_t>(acc, node_vram);
    }
}

inline uint64_t CollectStampedWorkingSetBytes(const ExecNode &n) {
    uint64_t acc = 0ULL;
    CollectStampedWorkingSetBytesRec(n, acc, 0);
    return acc;
}
} // namespace tenzza
} // namespace duckdb
