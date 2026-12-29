// SPDX-License-Identifier: Apache-2.0
// Native GPU expression evaluator (E1..E4 + S1..S5) and shared internal
// runtime state / operator dispatch declarations for FragmentExecutor.
// Strict -std=c++11.
#pragma once

#include "plan/expr_exec_plan.hpp"
#include "planner/expr_program_lowerer.hpp"
#include "abi/column_bridge.hpp"
#include "executor/fragment_executor.hpp"

#include "duckdb/common/types.hpp"
#include "duckdb/common/unique_ptr.hpp"
#include "duckdb/common/vector.hpp"
#include "duckdb/execution/execution_context.hpp"
#include "duckdb/planner/expression.hpp"

#include <cstdint>
#include <string>
#include <vector>

struct TenzzaJoinBloomFilterHandle;

namespace duckdb {
namespace tenzza {

class GpuProfileCollector;
class DagCteCache;
class PipelineStreamContext;
class PipelineBufferRegistry;
class AqeRuntimeDriver;
namespace cte_delim_detail {
struct CteRegistryState;
} // namespace cte_delim_detail

// Live Join-build SIP Bloom filter pushed down along the probe spine into Scan / E5 Agg.
struct ActiveSipBloomBinding {
    uint64_t probe_binding_key;
    const ::TenzzaJoinBloomFilterHandle *bloom;
    TenzzaDType key_dtype;
    bool applied;

    ActiveSipBloomBinding()
        : probe_binding_key(0ULL),
          bloom(nullptr),
          key_dtype(TENZZA_DTYPE_I64),
          applied(false) {}
};

// Shared per-execution runtime context passed across modular operator executors.
struct ExecRuntimeState {
    ExecutionContext &exec_ctx;
    int32_t device_id;
    std::string forced_variant;
    ExecutionStats &stats;
    TenzzaClientContextState *hook_state;
    GpuProfileCollector *profiler;
    DagCteCache *dag_cte_cache;
    uint64_t cancel_token_handle;
    uint64_t morsel_rows;
    bool use_morsel_pipeline;
    ExecutionTier execution_tier;
    const PhysicalNodePlan *active_node_plan;
    TenzzaStream active_stream;
    PipelineStreamContext *stream_ctx;
    PipelineBufferRegistry *buffer_registry;
    cte_delim_detail::CteRegistryState *cte_registry;
    AqeRuntimeDriver *aqe_driver;
    uint32_t active_stream_slot;
    std::vector<const DeviceTable *> delim_stack;
    GpuFusionBoundaryKind active_fusion_boundary;
    std::vector<ActiveSipBloomBinding> active_sip_blooms;
    bool in_dict_peel_eval;

    ExecRuntimeState(ExecutionContext &ctx, int32_t dev_id, const std::string &forced,
                        ExecutionStats &st, TenzzaClientContextState *hs)
        : exec_ctx(ctx),
          device_id(dev_id),
          forced_variant(forced),
          stats(st),
          hook_state(hs),
          profiler(nullptr),
          dag_cte_cache(nullptr),
          cancel_token_handle(0ULL),
          morsel_rows(0ULL),
          use_morsel_pipeline(false),
          execution_tier(ExecutionTier::Tier2Spec),
          active_node_plan(nullptr),
          active_stream(nullptr),
          stream_ctx(nullptr),
          buffer_registry(nullptr),
          cte_registry(nullptr),
          aqe_driver(nullptr),
          active_stream_slot(0u),
          active_fusion_boundary(GpuFusionBoundaryKind::FUSION_NONE),
          in_dict_peel_eval(false) {}

    ExecutionTier EffectiveExecutionTier() const {
        if (active_node_plan != nullptr &&
            active_node_plan->execution_tier == ExecutionTier::Tier1Base) {
            return ExecutionTier::Tier1Base;
        }
        return execution_tier;
    }

    void RecordVariant(const std::string &variant_id, const std::string &operator_family);
    void RecordKernelLaunch(uint64_t count = 1ULL);
};

// RAII guard scoping `state.active_node_plan` so child calls never inherit a parent plan.
class ScopedActivePlanGuard {
public:
    ScopedActivePlanGuard(ExecRuntimeState &state, const PhysicalNodePlan *plan_opt)
        : state_(state), prev_(state.active_node_plan) {
        state_.active_node_plan = plan_opt;
    }
    ~ScopedActivePlanGuard() noexcept { state_.active_node_plan = prev_; }
    ScopedActivePlanGuard(const ScopedActivePlanGuard &) = delete;
    ScopedActivePlanGuard &operator=(const ScopedActivePlanGuard &) = delete;

private:
    ExecRuntimeState &state_;
    const PhysicalNodePlan *prev_;
};

class ScopedDictPeelEvalGuard {
public:
    explicit ScopedDictPeelEvalGuard(ExecRuntimeState &st) : st_(st), prev_(st.in_dict_peel_eval) { st_.in_dict_peel_eval = true; }
    ~ScopedDictPeelEvalGuard() noexcept { st_.in_dict_peel_eval = prev_; }
    ScopedDictPeelEvalGuard(const ScopedDictPeelEvalGuard &) = delete;
    ScopedDictPeelEvalGuard &operator=(const ScopedDictPeelEvalGuard &) = delete;
private:
    ExecRuntimeState &st_; bool prev_;
};

// RAII guard suppressing live SIP Bloom pushdown while executing shared/cached producer
// subtrees (DagCteCache producers, subsumed/rollup agg producers, MATERIALIZED_CTE bodies)
// so a single consumer's join Bloom filter cannot poison a table shared with other consumers.
class ScopedSuppressActiveSipBlooms {
public:
    explicit ScopedSuppressActiveSipBlooms(ExecRuntimeState &st, bool suppress = true)
        : state_(st), saved_(), active_(suppress) {
        if (active_) {
            saved_.swap(state_.active_sip_blooms);
        }
    }
    ~ScopedSuppressActiveSipBlooms() {
        if (active_) {
            state_.active_sip_blooms.swap(saved_);
        }
    }
    ScopedSuppressActiveSipBlooms(const ScopedSuppressActiveSipBlooms &) = delete;
    ScopedSuppressActiveSipBlooms &operator=(const ScopedSuppressActiveSipBlooms &) = delete;

private:
    ExecRuntimeState &state_;
    std::vector<ActiveSipBloomBinding> saved_;
    bool active_;
};

// Mandatory fail-closed non-binary VARCHAR collation guards.
void CheckNonBinaryCollationInTypeOrThrow(const LogicalType &type);
void CheckNonBinaryCollationOrThrow(const Expression &expr);

// Returns true iff `expr` contains a DuckDB scalar `error(...)` call anywhere in its subtree.
bool ExprContainsErrorFunction(const Expression &expr);

// Evaluates a single DuckDB bound expression on a GPU DeviceTable via flat table-driven
// `op_table[op.kind]` dispatch over a pre-compiled `PhysicalExprPlan` / `CompiledExprNode`.
DeviceColumn EvaluateExprOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                               const Expression &expr,
                               ExprLoweringSite site = ExprLoweringSite::PROJECTION,
                               const CompiledExprNode *compiled_opt = nullptr);

// Evaluates a conjunction of predicates (empty list -> all-true BOOL column) on GPU.
DeviceColumn EvaluateConjunctionOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                      const vector<unique_ptr<Expression>> &predicates,
                                      ExprLoweringSite site = ExprLoweringSite::WHERE_FILTER);

// Evaluates a WHERE conjunction directly into compacted surviving row IDs on GPU.
bool EvalConjunctionToRowIdsOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                  const vector<unique_ptr<Expression>> &predicates,
                                  ExprLoweringSite site,
                                  const DeviceBuffer *d_init_row_ids_or_null,
                                  uint64_t init_row_count,
                                  DeviceBuffer &d_surv_ids_out,
                                  uint64_t &surviving_out);

// Casts a GPU column to `target_type` (including exact DECIMAL scale rescaling on GPU).
DeviceColumn CastColumnOnGpu(ExecRuntimeState &state, const DeviceColumn &src,
                             const LogicalType &target_type);

// Divides a GPU F64 column by 10.0^scale (used for DECIMAL AVG/SUM_F64 outputs).
DeviceColumn ScaleDecimalF64OnGpu(ExecRuntimeState &state, const DeviceColumn &src_f64,
                                  uint8_t scale);

// Executes a pre-built TenzzaExprProgramDesc on GPU via E3 (VM) or E4 (Microtile).
DeviceColumn RunCompiledProgramOnGpu(ExecRuntimeState &state,
                                     const TenzzaExprProgramDesc &prog,
                                     const std::vector<const DeviceColumn *> &inputs,
                                     const LogicalType &out_logical_type,
                                     TenzzaExprVariantHint hint = TENZZA_EXPR_VARIANT_AUTO);

// Lowers a join residual predicate into an inline TenzzaExprProgramDesc over
// combined inputs [0..B-1] = build_table, [B..B+P-1] = probe_table.
bool LowerJoinResidualProgram(const Expression &predicate, const DeviceTable &build_table,
                              const DeviceTable &probe_table,
                              TenzzaExprProgramDesc &prog_out);

// Recursive tree entrypoint (delegates to unified ExecutePipelineNode in pipeline_executor.cpp).
DeviceTable ExecuteExecNode(ExecRuntimeState &state, const ExecNode &node);

// Aggregate and deduplication entrypoints (implemented in ops_agg_dispatch.cpp and ops_common.cpp).
DeviceTable ExecuteAggregateNode(ExecRuntimeState &state, const ExecNode &node);
DeviceTable DeduplicateTableOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                  const std::vector<idx_t> &key_col_indices);

} // namespace tenzza
} // namespace duckdb
