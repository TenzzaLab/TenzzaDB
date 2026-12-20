// SPDX-License-Identifier: Apache-2.0
// Unified logical/physical GPU fragment operators:
//   - LogicalGpuFragment (DuckDB LogicalExtensionOperator)
//   - PhysicalGpuFragmentSource (childless source, native_physical_children == 0)
//   - PhysicalGpuFragmentOperator (non-leaf sink/source ingesting DuckDB DataChunks)
// Strict -std=c++11.
#pragma once

#include "planner/fragment_ir.hpp"
#include "tenzza_optimizer_hook.hpp"

#include "duckdb/common/types/column/column_data_collection.hpp"
#include "duckdb/execution/physical_operator.hpp"
#include "duckdb/function/table_function.hpp"
#include "duckdb/planner/bound_result_modifier.hpp"
#include "duckdb/planner/column_binding.hpp"
#include "duckdb/planner/expression.hpp"
#include "duckdb/planner/operator/logical_extension_operator.hpp"
#include "duckdb/planner/table_filter.hpp"

#include <cstdint>
#include <memory>
#include <mutex>
#include <string>

namespace duckdb {

class PhysicalPlan;

namespace tenzza {

struct GpuFragmentRuntimeTelemetry {
    bool executed;
    bool oom_cpu_fallback;
    bool used_cpu_fallback;
    uint64_t gpu_kernels;
    double gpu_time_ms;
    int64_t rg_pruned;
    int64_t rg_loaded;
    uint64_t peak_scratch_bytes;
    uint64_t spill_bytes;
    string executed_variant;
    string executed_family;
    string storage_backend;
    string profile_compact_tree;

    GpuFragmentRuntimeTelemetry()
        : executed(false),
          oom_cpu_fallback(false),
          used_cpu_fallback(false),
          gpu_kernels(0ULL),
          gpu_time_ms(0.0),
          rg_pruned(0),
          rg_loaded(0),
          peak_scratch_bytes(0ULL),
          spill_bytes(0ULL) {}
};

enum class StreamingStageKind : uint8_t {
    PASSTHROUGH = 0,
    FILTER = 1,
    PROJECTION = 2,
    AGGREGATE = 3,
    ORDER = 4,
    TOP_N = 5,
    LIMIT = 6,
    DISTINCT = 7,
};

enum class StreamingAggKind : uint8_t {
    COUNT_STAR = 0,
    COUNT_COL = 1,
    SUM = 2,
    AVG = 3,
    MIN = 4,
    MAX = 5,
    COUNT_DISTINCT = 6,
};

struct StreamingAggSpec {
    StreamingAggKind kind;
    unique_ptr<Expression> input_expr;
    LogicalType output_type;

    StreamingAggSpec() : kind(StreamingAggKind::COUNT_STAR) {}
};

// One unary relational stage executed over columnar DataChunks.
struct FragmentStreamingStage {
    StreamingStageKind kind;
    vector<LogicalType> output_types;

    // FILTER
    vector<unique_ptr<Expression>> predicates;
    vector<idx_t> projection_map;

    // PROJECTION
    vector<unique_ptr<Expression>> projections;

    // AGGREGATE
    vector<unique_ptr<Expression>> group_exprs;
    vector<StreamingAggSpec> aggregates;

    // ORDER / TOP_N
    vector<BoundOrderByNode> orders;
    vector<idx_t> order_projections;

    // LIMIT / TOP_N
    int64_t limit;
    int64_t offset;

    // DISTINCT
    vector<unique_ptr<Expression>> distinct_targets;

    FragmentStreamingStage()
        : kind(StreamingStageKind::PASSTHROUGH), limit(-1), offset(0) {}
};

// Childless leaf source execution descriptor backed by a DuckDB table scan plus
// zero or more resolved unary relational stages.
struct FragmentLeafSourceSpec {
    TableFunction table_function;
    unique_ptr<FunctionData> bind_data;
    vector<ColumnIndex> column_ids;
    vector<idx_t> projection_ids;
    vector<LogicalType> scan_types;
    vector<LogicalType> returned_types;
    unique_ptr<TableFilterSet> table_filters;
    StorageBackendKind storage_backend;
    string table_name;
    uint64_t estimated_rows;
    vector<FragmentStreamingStage> stages;

    FragmentLeafSourceSpec()
        : storage_backend(StorageBackendKind::DUCKDB), estimated_rows(0) {}
};

// Non-leaf streaming operator execution descriptor ingesting child DataChunks
// and applying one or more resolved unary relational stages.
struct FragmentStreamingOpSpec {
    vector<LogicalType> input_types;
    vector<FragmentStreamingStage> stages;
};

// Checks FORCE_CPU_FALLBACK / TENZZA_GPU_SUBTREE_FORCE_CPU_FALLBACK environment overrides.
bool IsFragmentForceCpuFallbackEnabled();

// Unified DuckDB LogicalExtensionOperator representing whole-query root,
// childless leaf source, or non-leaf streaming GPU fragment pushdown.
class LogicalGpuFragment : public LogicalExtensionOperator {
public:
    // Childless constructor for WHOLE_QUERY_ROOT or LEAF_SOURCE.
    LogicalGpuFragment(vector<ColumnBinding> output_bindings_p,
                       vector<LogicalType> output_types_p,
                       idx_t estimated_rows_p,
                       shared_ptr<FragmentPlan> fragment_plan_p,
                       shared_ptr<FragmentLeafSourceSpec> leaf_spec_p,
                       shared_ptr<TenzzaClientContextState> hook_state_p);

    // Non-leaf constructor for STREAMING_OPERATOR ingesting child operator(s).
    LogicalGpuFragment(vector<ColumnBinding> output_bindings_p,
                       vector<LogicalType> output_types_p,
                       idx_t estimated_rows_p,
                       shared_ptr<FragmentPlan> fragment_plan_p,
                       shared_ptr<FragmentStreamingOpSpec> streaming_spec_p,
                       unique_ptr<LogicalOperator> child_p,
                       shared_ptr<TenzzaClientContextState> hook_state_p);

    PhysicalOperator &CreatePlan(ClientContext &context,
                                 PhysicalPlanGenerator &planner) override;

    vector<ColumnBinding> GetColumnBindings() override;
    void ResolveColumnBindings(ColumnBindingResolver &res,
                               vector<ColumnBinding> &bindings) override;
    vector<idx_t> GetTableIndex() const override;
    idx_t EstimateCardinality(ClientContext &context) override;
    string GetName() const override;
    string GetExtensionName() const override;
    InsertionOrderPreservingMap<string> ParamsToString() const override;
    bool SupportSerialization() const override {
        return false;
    }

    const shared_ptr<FragmentPlan> &GetFragmentPlan() const {
        return fragment_plan;
    }

    idx_t NativePhysicalChildren() const {
        return children.size();
    }

protected:
    void ResolveTypes() override;

private:
    vector<ColumnBinding> output_bindings;
    vector<LogicalType> output_types;
    idx_t estimated_rows;
    shared_ptr<FragmentPlan> fragment_plan;
    shared_ptr<FragmentLeafSourceSpec> leaf_spec;
    shared_ptr<FragmentStreamingOpSpec> streaming_spec;
    shared_ptr<TenzzaClientContextState> hook_state;
};

// Childless physical source operator (IsSource() == true, IsSink() == false,
// native_physical_children == 0). Supersedes PhysicalGpuFragment for LEAF_SOURCE
// and also executes childless WHOLE_QUERY_ROOT plans.
class PhysicalGpuFragmentSource : public PhysicalOperator {
public:
    PhysicalGpuFragmentSource(vector<LogicalType> types_p,
                              idx_t estimated_cardinality_p,
                              shared_ptr<FragmentPlan> fragment_plan_p,
                              shared_ptr<const FragmentLeafSourceSpec> leaf_spec_p,
                              shared_ptr<TenzzaClientContextState> hook_state_p);
    ~PhysicalGpuFragmentSource() override;

    string GetName() const override;
    InsertionOrderPreservingMap<string> ParamsToString() const override;
    InsertionOrderPreservingMap<string> ExtraSourceParams(GlobalSourceState &gstate,
                                                          LocalSourceState &lstate) const override;

    unique_ptr<GlobalSourceState> GetGlobalSourceState(ClientContext &context) const override;
    unique_ptr<LocalSourceState> GetLocalSourceState(ExecutionContext &context,
                                                     GlobalSourceState &global_state) const override;
    SourceResultType GetData(ExecutionContext &context, DataChunk &chunk,
                             OperatorSourceInput &input) const override;

    bool IsSource() const override {
        return true;
    }
    bool IsSink() const override {
        return false;
    }
    bool ParallelSource() const override {
        return false;
    }

    idx_t NativePhysicalChildren() const {
        return 0;
    }

    const shared_ptr<FragmentPlan> &GetFragmentPlan() const {
        return fragment_plan;
    }


private:
    shared_ptr<FragmentPlan> fragment_plan;
    shared_ptr<const FragmentLeafSourceSpec> leaf_spec;
    shared_ptr<TenzzaClientContextState> hook_state;
    mutable std::mutex telemetry_mu;
    mutable GpuFragmentRuntimeTelemetry runtime_telemetry;
    mutable std::mutex fallback_plan_mu;
    mutable unique_ptr<PhysicalPlan> cached_fallback_plan;
};

// Non-leaf physical sink/source operator ingesting DuckDB DataChunks from child
// physical operators (native_physical_children == children.size() >= 1) and
// emitting transformed/aggregated/ordered results downstream.
class PhysicalGpuFragmentOperator : public PhysicalOperator {
public:
    PhysicalGpuFragmentOperator(vector<LogicalType> types_p,
                                idx_t estimated_cardinality_p,
                                shared_ptr<FragmentPlan> fragment_plan_p,
                                shared_ptr<const FragmentStreamingOpSpec> streaming_spec_p,
                                shared_ptr<TenzzaClientContextState> hook_state_p);

    string GetName() const override;
    InsertionOrderPreservingMap<string> ParamsToString() const override;
    InsertionOrderPreservingMap<string> ExtraSourceParams(GlobalSourceState &gstate,
                                                          LocalSourceState &lstate) const override;

    // Sink interface
    unique_ptr<GlobalSinkState> GetGlobalSinkState(ClientContext &context) const override;
    unique_ptr<LocalSinkState> GetLocalSinkState(ExecutionContext &context) const override;
    SinkResultType Sink(ExecutionContext &context, DataChunk &chunk,
                        OperatorSinkInput &input) const override;
    SinkCombineResultType Combine(ExecutionContext &context,
                                  OperatorSinkCombineInput &input) const override;
    SinkFinalizeType Finalize(Pipeline &pipeline, Event &event, ClientContext &context,
                              OperatorSinkFinalizeInput &input) const override;

    bool IsSink() const override {
        return true;
    }
    bool ParallelSink() const override {
        return false;
    }

    // Source interface
    unique_ptr<GlobalSourceState> GetGlobalSourceState(ClientContext &context) const override;
    SourceResultType GetData(ExecutionContext &context, DataChunk &chunk,
                             OperatorSourceInput &input) const override;

    bool IsSource() const override {
        return true;
    }
    bool ParallelSource() const override {
        return false;
    }

    idx_t NativePhysicalChildren() const {
        return children.size();
    }

    const shared_ptr<FragmentPlan> &GetFragmentPlan() const {
        return fragment_plan;
    }

private:
    shared_ptr<FragmentPlan> fragment_plan;
    shared_ptr<const FragmentStreamingOpSpec> streaming_spec;
    shared_ptr<TenzzaClientContextState> hook_state;
};

// Physical plan inspection utilities (traversing PREPARE/EXECUTE wrappers cleanly).
bool PhysicalPlanContainsGpuFragment(const PhysicalOperator &op);
bool PhysicalPlanContainsGpuFragmentSource(const PhysicalOperator &op);
bool PhysicalPlanContainsGpuFragmentOperator(const PhysicalOperator &op);
idx_t CountGpuFragmentPhysicalChildren(const PhysicalOperator &op);

} // namespace tenzza
} // namespace duckdb
