// SPDX-License-Identifier: Apache-2.0
// Native GPU relational fragment executor runtime entrypoint (`ExecuteExecTreeOnGpu`,
// thin `ExecuteExecNode` forwarder, and host-backed tiny-table bridge).
// Logical-plan lowering & variant capability validation live in `planner/logical_plan_lowerer.cpp`.
// Strict -std=c++11.

#include "executor/fragment_executor.hpp"

#include "abi/column_bridge.hpp"
#include "abi/ops_dispatch.hpp"
#include "abi/primitives_loader.hpp"
#include "common/config_flags.hpp"
#include "common/error_and_cancel.hpp"
#include "abi/cancel_bridge.hpp"
#include "abi/explain_analyze.hpp"
#include "executor/expr_eval.hpp"
#include "executor/operators/scan_source.hpp"
#include "executor/ops_internal.hpp"
#include "executor/operators/join_sink_probe.hpp"
#include "executor/pipeline_executor.hpp"
#include "planner/expr_program_lowerer.hpp"
#include "planner/gpu_cost_model.hpp"
#include "planner/gpu_post_optimizer.hpp"
#include "planner/kernel_registry.hpp"
#include "planner/pipeline_builder/pipeline_builder.hpp"
#include "tenzza_execution_mode.hpp"
#include "tenzza_optimizer_hook.hpp"

#include "duckdb/common/exception.hpp"
#include "duckdb/common/types/column/column_data_collection.hpp"
#include "duckdb/common/types/data_chunk.hpp"
#include "duckdb/execution/execution_context.hpp"
#include "duckdb/main/client_context.hpp"

#include <cstdint>
#include <exception>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace duckdb {
namespace tenzza {

namespace {

int VariantPriorityRank(const std::string &vid) {
    if (vid.compare(0, 7, "window.") == 0 || vid.compare(0, 6, "setop.") == 0) return 6;
    if (vid.compare(0, 4, "agg.") == 0) return 5;
    if (vid.compare(0, 5, "join.") == 0) return 4;
    if (vid.compare(0, 5, "sort.") == 0) return 3;
    if (vid.compare(0, 4, "str.") == 0) return 2;
    if (vid.compare(0, 5, "expr.") == 0) return 1;
    return 0;
}

// ============================================================================
// Tiny host tables retain explicit column ownership through projection, aliasing
// and reordering. There are no process-wide handles or synthetic GPU store keys.
// ============================================================================

static const uint64_t kMaxHostBackedTableRows = 4096ULL;

uint64_t ParsePostOptVramBudgetEnvBytes() {
    const char *raw = std::getenv("TENZZA_VRAM_BUDGET_MB"); char *ep = nullptr;
    const unsigned long long mb = (raw && raw[0] && raw[0] != '-') ? std::strtoull(raw, &ep, 10) : 0ULL;
    return (ep && ep != raw && mb > 0ULL && mb <= (std::numeric_limits<uint64_t>::max() >> 20)) ? (static_cast<uint64_t>(mb) << 20) : 0ULL;
}
} // namespace

bool IsHostBackedTable(const DeviceTable &tbl) {
    return !tbl.columns.empty() && tbl.columns.front().host_source != nullptr;
}

shared_ptr<ColumnDataCollection> GetHostBackedCollection(const ExecRuntimeState &state,
                                                         const DeviceTable &tbl) {
    if (!IsHostBackedTable(tbl)) return nullptr;
    const auto &source = tbl.columns.front().host_source;
    if (source->Count() != tbl.row_count || tbl.has_filter_bitmask)
        throw InternalException("Invalid host column row domain");
    const auto &types = source->Types();
    bool identity = types.size() == tbl.columns.size();
    for (size_t i = 0; i < tbl.columns.size(); ++i) {
        const auto &col = tbl.columns[i];
        if (col.host_source.get() != source.get() || col.ref_col_idx >= types.size() ||
            col.logical_type != types[col.ref_col_idx] || col.row_count != tbl.row_count)
            throw InternalException("Invalid host column reference");
        identity = identity && col.ref_col_idx == i;
    }
    if (identity) return source;
    vector<idx_t> ids;
    vector<LogicalType> projected;
    for (const auto &col : tbl.columns) {
        ids.push_back(col.ref_col_idx);
        projected.push_back(col.logical_type);
    }
    return ProjectHostCollectionByMap(state.exec_ctx.client, source, ids, projected);
}

DeviceTable MakeHostBackedTable(ExecRuntimeState &state,
                                      shared_ptr<ColumnDataCollection> collection,
                                      const vector<ColumnBinding> &bindings) {
    if (!collection || collection->ColumnCount() == 0u) {
        DeviceTable empty;
        empty.row_count = 0ULL;
        empty.device_id = state.device_id;
        empty.bindings = bindings;
        return empty;
    }
    const uint64_t nrows = static_cast<uint64_t>(collection->Count());
    if (nrows > kMaxHostBackedTableRows) {
        return UploadCollectionToTable(*collection, bindings, state.device_id);
    }

    const vector<LogicalType> &types = collection->Types();
    DeviceTable tbl;
    tbl.row_count = nrows;
    tbl.device_id = state.device_id;
    tbl.bindings = bindings;
    tbl.has_filter_bitmask = false;
    tbl.columns.resize(types.size());
    for (size_t c = 0u; c < types.size(); ++c) {
        DeviceColumn &col = tbl.columns[c];
        col.logical_type = types[c];
        TenzzaDType dt = TENZZA_DTYPE_I64;
        if (!TryMapLogicalTypeToBridgeDType(types[c], dt))
            throw NotImplementedException("Unsupported host column: " + types[c].ToString());
        col.dtype = dt;
        col.row_count = nrows;
        col.byte_count = 0ULL;
        col.has_nulls = true;
        col.device_id = state.device_id;
        col.storage_kind = TENZZA_STORAGE_FLAT;
        col.host_source = collection;
        col.ref_col_idx = static_cast<uint32_t>(c);
    }
    return tbl;
}

void EnsureHostTableUploadedToGpu(ExecRuntimeState &state, DeviceTable &tbl) {
    if (!IsHostBackedTable(tbl)) {
        return;
    }
    shared_ptr<ColumnDataCollection> coll = GetHostBackedCollection(state, tbl);
    if (!coll) {
        throw InternalException("Host-backed table projection failed");
    }
    vector<ColumnBinding> saved_bindings = std::move(tbl.bindings);
    {
        ScopedGpuProfileSpan h2d_span(state.profiler, TENZZA_PROF_SPAN_H2D);
        tbl = UploadCollectionToTable(*coll, saved_bindings, state.device_id);
    }
}

bool DrainHostBackedTableToCollection(const ExecRuntimeState &state,
                                      const DeviceTable &tbl,
                                      ColumnDataCollection &dst) {
    if (!IsHostBackedTable(tbl)) {
        return false;
    }
    shared_ptr<ColumnDataCollection> coll = GetHostBackedCollection(state, tbl);
    if (!coll || coll->ColumnCount() != dst.ColumnCount()) {
        return false;
    }
    const vector<LogicalType> &src_types = coll->Types();
    const vector<LogicalType> &dst_types = dst.Types();
    for (size_t c = 0u; c < src_types.size(); ++c) {
        if (src_types[c] != dst_types[c]) {
            return false;
        }
    }
    if (coll->Count() == 0u) {
        return true;
    }
    ColumnDataScanState scan_state;
    coll->InitializeScan(scan_state);
    DataChunk chunk;
    coll->InitializeScanChunk(chunk);
    ColumnDataAppendState append_state;
    dst.InitializeAppend(append_state);
    while (coll->Scan(scan_state, chunk)) {
        dst.Append(append_state, chunk);
    }
    return true;
}

// ============================================================================
// Thin Operator Forwarder & Whole-DAG GpuPipelineExecutor Cutover
// ============================================================================

static bool TreeHasScalarSubqueryErrorGuard(const ExecNode &node, int depth = 0) {
    if (depth > 128) return false;
    if (node.is_scalar_subquery_error_guard) return true;
    for (size_t i = 0u; i < node.children.size(); ++i) {
        if (node.children[i] && TreeHasScalarSubqueryErrorGuard(*node.children[i], depth + 1)) {
            return true;
        }
    }
    return false;
}

static bool NeedsProfiledNodeDispatch(const ExecNode &root) {
    const ExecNode *cur = &root;
    for (int d = 0; d < 2 && cur != nullptr && cur->kind == ExecNodeKind::PROJECTION &&
                    cur->children.size() == 1u && cur->children[0]; ++d) {
        cur = cur->children[0].get();
    }
    if (cur == nullptr || cur->kind != ExecNodeKind::AGGREGATE) return false;
    if (cur->phys_plan.join_strategy == JoinStrategy::HashJoinZeroMatStar ||
        cur->phys_plan.shape_encoding_policy == "zeromat_shape" ||
        (!cur->children.empty() && cur->children[0] &&
         cur->children[0]->phys_plan.join_strategy == JoinStrategy::HashJoinZeroMatStar)) {
        return true;
    }
    if (cur->children.size() != 1u || !cur->children[0]) return false;
    const ExecNode *ch = cur->children[0].get();
    for (int d = 0; d < 8 && ch != nullptr; ++d) {
        if (ch->kind == ExecNodeKind::SEQ_SCAN || ch->kind == ExecNodeKind::DIRECT_STORAGE_SCAN ||
            ch->kind == ExecNodeKind::CHUNK_GET || ch->kind == ExecNodeKind::DUMMY_SCAN ||
            ch->kind == ExecNodeKind::EXPRESSION_GET) {
            return true;
        }
        if ((ch->kind == ExecNodeKind::FILTER || ch->kind == ExecNodeKind::PROJECTION) &&
            ch->children.size() == 1u && ch->children[0]) {
            ch = ch->children[0].get();
            continue;
        }
        break;
    }
    return false;
}

DeviceTable ExecuteExecNode(ExecRuntimeState &state, const ExecNode &node) {
    return ExecutePipelineNode(state, node);
}

void ExecuteExecTreeOnGpu(ExecutionContext &exec_ctx, const ExecNode &root,
                             const std::string &forced_variant, int32_t device_id,
                             ColumnDataCollection &out_collection, ExecutionStats &stats_out,
                             TenzzaClientContextState *hook_state) {
    CheckQueryCancelled(exec_ctx.client);
    stats_out = ExecutionStats();

    KernelRegistry &registry = KernelRegistry::Instance();
    EnsureAnalyticalKernelVariantsRegistered(registry);
    RegisterStringExprEngineVariants();

    PhysicalKernelDescriptor forced_desc;
    if (!forced_variant.empty() && !registry.FindById(forced_variant, forced_desc)) {
        throw NotImplementedException("INELIGIBLE_FORCED_VARIANT: unknown variant '" +
                                      forced_variant + "'");
    }

    const PrimitivesApiTable &prim_api = GetPrimitivesApi();
    const NativeAnalyticalApiTable &ana_api = GetNativeAnalyticalApi();
    if (!prim_api.HasCorePrimitives() || !ana_api.HasAllNativeAnalyticalSymbols()) {
        throw NotImplementedException(
            "Native GPU runtime (libtenzza_engine.so) is unavailable");
    }

    const bool requested_tier1 =
        (ResolveTenzzaExecutionTier(exec_ctx.client) == ExecutionTier::Tier1Base) ||
        (hook_state != nullptr && hook_state->IsCallerTier1BaseActive());
    ScopedMemArbitratorQuery mem_query(device_id);
    ScopedGpuCancelBridge cancel_bridge(exec_ctx.client, device_id);
    ScopedNativeTier1Policy native_tier1_policy(prim_api, requested_tier1);
    const ExecutionTier effective_tier =
        native_tier1_policy.effective_tier1 ? ExecutionTier::Tier1Base : ExecutionTier::Tier2Spec;

    if (!forced_variant.empty() && effective_tier == ExecutionTier::Tier1Base &&
        forced_desc.is_specialization) {
        throw NotImplementedException("INELIGIBLE_FORCED_VARIANT: " + forced_variant +
                                      " (disabled under Tier1Base)");
    }
    if (forced_variant == "sort.tiny_alu_topn" || forced_variant == "agg.a8_unordered_limit") {
        throw NotImplementedException("INELIGIBLE_FORCED_VARIANT: " + forced_variant + " (retired)");
    }

    const std::vector<std::string> disabled_rules = GetCanonicalDisabledRules(exec_ctx.client);
    const uint64_t configured_morsel_rows = GetConfiguredMorselRows(exec_ctx.client);
    const TenzzaSchedulerPolicy sched_policy = ResolveTenzzaSchedulerPolicy(exec_ctx.client);
    const char *dis_po = std::getenv("TENZZA_DISABLE_POST_OPT");
    const uint32_t po_flags = (IsVerifyPlanInvariantsEnabled(exec_ctx.client) ? 1u : 0u) | ((dis_po && dis_po[0] == '1' && !dis_po[1]) ? 2u : 0u);
    const uint64_t current_po_sig = ComputeExecPostOptSignature(device_id, effective_tier, sched_policy, configured_morsel_rows, ParsePostOptVramBudgetEnvBytes(), po_flags, forced_variant, disabled_rules);
    std::unique_ptr<GpuProfileCollector> profiler_owner(ShouldProfileQueryExecution(exec_ctx.client) ? new GpuProfileCollector(device_id) : nullptr);
    PlanningTelemetry plan_tel;
    if (root.post_opt_completed && root.post_opt_signature == current_po_sig) {
        if (profiler_owner) plan_tel = root.post_opt_telemetry;
    } else {
        plan_tel.execution_tier = effective_tier;
        plan_tel.disabled_rules = FormatCanonicalDisabledRules(disabled_rules);
        std::string sel_err; ExecNode &mut_root = const_cast<ExecNode &>(root);
        const bool ok = RunExecTreePostOptimizerWithTelemetry(&exec_ctx.client, mut_root, device_id, effective_tier, forced_variant, disabled_rules, nullptr, &plan_tel, &sel_err);
        mut_root.post_opt_invocations++; mut_root.post_opt_completed = ok; mut_root.post_opt_signature = ok ? current_po_sig : 0ULL;
        if (ok) mut_root.post_opt_telemetry = plan_tel;
        if (!ok && !sel_err.empty()) throw NotImplementedException(sel_err);
    }
    if (profiler_owner) {
        profiler_owner->AttachPlanTelemetry(plan_tel);
        if (const ExecNode *pri = SelectPrimaryExecNodeInTree(root)) profiler_owner->RecordNodeAttribution(*pri);
    }
    uint64_t est_vram_bytes = 0ULL, rec_morsel_rows = 0ULL; bool prefer_morsel = false;
    if (root.phys_plan.cost_selected) {
        if (root.kind != ExecNodeKind::EMPTY_RESULT) {
            est_vram_bytes = std::max<uint64_t>(CollectStampedWorkingSetBytes(root), 4ULL << 20);
            const GpuCostEstimate walk_est = EstimateExecTreeGpuCost(root, device_id);
            est_vram_bytes = std::max<uint64_t>(est_vram_bytes, walk_est.estimated_vram_bytes);
            prefer_morsel = walk_est.prefer_morsel_pipeline;
        }
        const GpuHardwareCostProfile hw = QueryGpuHardwareCostProfile(device_id);
        prefer_morsel = prefer_morsel ||
                        (est_vram_bytes > (((hw.total_vram_bytes ? hw.total_vram_bytes : (8ULL << 30)) * 75ULL) / 100ULL));
        rec_morsel_rows = (root.phys_plan.use_morsel_streaming && root.phys_plan.initial_morsel_rows > 0ULL) ? root.phys_plan.initial_morsel_rows : 1966080ULL;
    } else {
        const GpuCostEstimate cost_est = EstimateExecTreeGpuCost(root, device_id);
        est_vram_bytes = cost_est.estimated_vram_bytes; prefer_morsel = cost_est.prefer_morsel_pipeline; rec_morsel_rows = cost_est.recommended_morsel_rows;
    }
    uint64_t admission_vram_bytes = est_vram_bytes;
    if (root.phys_plan.gpu_sched_route != GpuSchedulerRouteKind::CpuOnly &&
        sched_policy != TenzzaSchedulerPolicy::CPU) {
        uint64_t live_budget = 0ULL;
        if (prim_api.mem_arbitrator_stats != nullptr) {
            TenzzaMemoryArbitratorStats mst{};
            if (prim_api.mem_arbitrator_stats(device_id, &mst) == TENZZA_PRIM_OK) {
                live_budget = mst.effective_budget_bytes;
            }
        }
        const uint64_t transient_cap =
            (live_budget > 0ULL) ? std::max<uint64_t>(16ULL << 20, live_budget / 2ULL)
                                 : (128ULL << 20);
        admission_vram_bytes = std::min<uint64_t>(admission_vram_bytes, transient_cap);
    }
    ScopedGpuAdmission admission(exec_ctx.client, device_id, mem_query.QueryId(),
                                 admission_vram_bytes, cancel_bridge.TokenHandle(), true);

    bool use_morsel = false;
    uint64_t effective_morsel_rows = 0ULL;
    if (configured_morsel_rows > 0ULL) {
        use_morsel = true;
        effective_morsel_rows = configured_morsel_rows;
    } else if (admission.UseMorselPipeline()) {
        use_morsel = true;
        effective_morsel_rows = (admission.RecommendedMorselRows() > 0ULL)
                                    ? admission.RecommendedMorselRows() : 1966080ULL;
    } else if (prefer_morsel) {
        use_morsel = true;
        effective_morsel_rows = (rec_morsel_rows > 0ULL) ? rec_morsel_rows : 1966080ULL;
    }

    PipelineBuildSelectionHints hints;
    hints.execution_tier = effective_tier;
    hints.vram_precheck_skipped = root.phys_plan.skip_gpu_over_vram;
    hints.total_working_set_bytes = est_vram_bytes;
    hints.recommended_initial_morsel_rows = effective_morsel_rows;
    hints.use_morsel_streaming = use_morsel;
    hints.device_id = device_id;
    hints.stats_feedback_sink = GetDefaultRuntimeStatsSink();
    GpuPipelineGraph graph;
    (void)BuildGpuPipelineGraph(root, &hints, graph);

    // Whole-DAG execution runs directly through GpuPipelineExecutor::Execute with
    // explicit PipelineExecOptions (skipping fused stage shortcuts for forced variants,
    // explicit morsel streaming, profiled root-operator spans, and scalar-subquery guards).
    PipelineExecOptions pipe_opts;
    pipe_opts.forced_variant = forced_variant;
    pipe_opts.use_morsel_pipeline = use_morsel;
    pipe_opts.morsel_rows = effective_morsel_rows;
    pipe_opts.query_id = mem_query.QueryId();
    pipe_opts.cancel_token_handle = cancel_bridge.TokenHandle();
    pipe_opts.skip_fast_stage_shortcuts =
        !forced_variant.empty() || use_morsel ||
        (profiler_owner != nullptr && NeedsProfiledNodeDispatch(root)) ||
        TreeHasScalarSubqueryErrorGuard(root);

    GpuPipelineExecOutcome outcome;
    try {
        join_sink_detail::ScopedEagerJoinSetGuard eager_join_guard(root);
        outcome = GpuPipelineExecutor::Execute(
            exec_ctx, graph, &root, TenzzaExecutionMode::GPU, static_cast<DeviceId>(device_id),
            out_collection, stats_out, hook_state, profiler_owner.get(), pipe_opts);
        cancel_bridge.CheckOrThrow();
    } catch (const InterruptException &) {
        throw;
    } catch (const std::exception &) {
        if (cancel_bridge.IsCancelled()) {
            throw InterruptException();
        }
        throw;
    }

    if (outcome.cpu_fallback_requested) {
        throw GpuVramBudgetExceeded(graph.total_estimated_vram_bytes, 0ULL,
                                    "GpuVramBudgetExceeded / GPU_VRAM_OOM: " +
                                        outcome.host_fallback_reason);
    }

    if (hook_state != nullptr &&
        (!outcome.aqe_triggers.empty() || !outcome.host_fallback_reason.empty())) {
        hook_state->AppendRuntimeAqeTelemetry(outcome.aqe_triggers, outcome.host_fallback_reason);
    }

    // Honest forced-variant verification: the forced variant must have genuinely executed.
    if (!forced_variant.empty()) {
        bool executed = false;
        for (size_t i = 0; i < stats_out.executed_variants.size(); ++i) {
            if (stats_out.executed_variants[i] == forced_variant) {
                executed = true;
                break;
            }
        }
        if (!executed) {
            throw NotImplementedException("INELIGIBLE_FORCED_VARIANT: '" + forced_variant +
                                          "' was not eligible for this query plan");
        }
        stats_out.primary_variant = forced_variant;
        stats_out.primary_operator_family = forced_desc.operator_family;
    } else if (!stats_out.executed_variants.empty()) {
        std::string best = stats_out.executed_variants[0];
        int best_rank = VariantPriorityRank(best);
        for (size_t i = 1; i < stats_out.executed_variants.size(); ++i) {
            const int r = VariantPriorityRank(stats_out.executed_variants[i]);
            if (r > best_rank) {
                best = stats_out.executed_variants[i];
                best_rank = r;
            }
        }
        stats_out.primary_variant = best;
        PhysicalKernelDescriptor best_desc;
        if (registry.FindById(best, best_desc)) {
            stats_out.primary_operator_family = best_desc.operator_family;
        }
    } else if (stats_out.primary_variant.empty()) {
        if (stats_out.storage_backend != StorageBackendKind::DUCKDB) {
            stats_out.primary_variant = "scan.compressed_fixed";
            stats_out.primary_operator_family = "point_select_fixed";
        } else {
            stats_out.primary_variant = "scan.filtered";
            stats_out.primary_operator_family = "filtered_scan";
        }
    }

    stats_out.executed_on_gpu = true;
    if (profiler_owner) {
        GpuProfileSnapshot snap = profiler_owner->Finalize();
        const size_t cpos = snap.json.rfind('}');
        if (cpos != std::string::npos && snap.json.find("\"post_opt_invocations\"") == std::string::npos)
            snap.json.insert(cpos, ",\"post_opt_invocations\":" + std::to_string(root.post_opt_invocations));
        stats_out.peak_scratch_bytes = snap.peak_scratch_bytes;
        stats_out.spill_bytes = snap.spill_bytes;
        stats_out.profile_json = snap.json;
        stats_out.profile_text = snap.text;
        stats_out.profile_compact_tree = snap.compact_tree;
        if (hook_state != nullptr) {
            hook_state->SetLastProfile(snap.json, snap.text);
        } else if (exec_ctx.client.registered_state) {
            auto hs =
                exec_ctx.client.registered_state->Get<TenzzaClientContextState>("tenzza_optimizer_hook");
            if (hs) {
                hs->SetLastProfile(snap.json, snap.text);
            }
        }
    }
}

} // namespace tenzza
} // namespace duckdb
