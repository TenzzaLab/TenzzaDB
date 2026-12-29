// SPDX-License-Identifier: Apache-2.0
// Post-order `ExecNode` -> `GpuPipelineGraph` builder implementation.
// Strict -std=c++11; ZERO includes of executor/ or optimizer/.

#include "planner/pipeline_builder/pipeline_builder.hpp"

#include "planner/expr_compiler/physical_expr_planner.hpp"

#include <algorithm>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace duckdb {
namespace tenzza {

namespace {

static const int kMaxPipelineBuildDepth = 128;

const char *ExecKindLabel(ExecNodeKind kind) {
    switch (kind) {
    case ExecNodeKind::SEQ_SCAN:
        return "SEQ_SCAN";
    case ExecNodeKind::DIRECT_STORAGE_SCAN:
        return "DIRECT_STORAGE_SCAN";
    case ExecNodeKind::CHUNK_GET:
        return "CHUNK_GET";
    case ExecNodeKind::DUMMY_SCAN:
        return "DUMMY_SCAN";
    case ExecNodeKind::EMPTY_RESULT:
        return "EMPTY_RESULT";
    case ExecNodeKind::FILTER:
        return "FILTER";
    case ExecNodeKind::PROJECTION:
        return "PROJECTION";
    case ExecNodeKind::AGGREGATE:
        return "AGGREGATE";
    case ExecNodeKind::COMPARISON_JOIN:
        return "COMPARISON_JOIN";
    case ExecNodeKind::ANY_JOIN:
        return "ANY_JOIN";
    case ExecNodeKind::CROSS_PRODUCT:
        return "CROSS_PRODUCT";
    case ExecNodeKind::DELIM_JOIN:
        return "DELIM_JOIN";
    case ExecNodeKind::DELIM_GET:
        return "DELIM_GET";
    case ExecNodeKind::MATERIALIZED_CTE:
        return "MATERIALIZED_CTE";
    case ExecNodeKind::CTE_REF:
        return "CTE_REF";
    case ExecNodeKind::ORDER_BY:
        return "ORDER_BY";
    case ExecNodeKind::TOP_N:
        return "TOP_N";
    case ExecNodeKind::LIMIT:
        return "LIMIT";
    case ExecNodeKind::DISTINCT:
        return "DISTINCT";
    case ExecNodeKind::WINDOW:
        return "WINDOW";
    case ExecNodeKind::SET_OP:
        return "SET_OP";
    case ExecNodeKind::EXPRESSION_GET:
        return "EXPRESSION_GET";
    case ExecNodeKind::ASOF_JOIN:
        return "ASOF_JOIN";
    }
    return "UNKNOWN";
}

uint64_t ComputeFallbackStageFingerprint(const ExecNode &node, uint32_t stage_id) {
    if (node.est_stats.populated && node.est_stats.stage_fingerprint != 0ULL) {
        return node.est_stats.stage_fingerprint;
    }
    uint64_t h = 14695981039346656037ULL;
    const uint64_t fields[4] = {
        static_cast<uint64_t>(node.kind),
        static_cast<uint64_t>(stage_id),
        static_cast<uint64_t>(node.output_types.size()),
        static_cast<uint64_t>(node.children.size()),
    };
    for (size_t i = 0u; i < 4u; ++i) {
        uint64_t v = fields[i];
        for (unsigned b = 0u; b < 8u; ++b) {
            h ^= (v & 0xFFULL);
            h *= 1099511628211ULL;
            v >>= 8u;
        }
    }
    return h;
}

bool IsGenericJoinNodeKind(ExecNodeKind kind) {
    return kind == ExecNodeKind::COMPARISON_JOIN || kind == ExecNodeKind::ANY_JOIN ||
           kind == ExecNodeKind::CROSS_PRODUCT || kind == ExecNodeKind::ASOF_JOIN;
}

uint64_t EffectiveDagKey(const ExecNode &node) {
    return (node.phys_plan.dag_cte_key != 0ULL) ? node.phys_plan.dag_cte_key
                                                : node.opt_dag_cte_key;
}

uint64_t NodeEstRows(const ExecNode &node) {
    if (node.phys_plan.estimated_rows > 0ULL) {
        return node.phys_plan.estimated_rows;
    }
    if (node.est_stats.populated && node.est_stats.est_rows > 0ULL) {
        return node.est_stats.est_rows;
    }
    return node.has_estimated_cardinality ? node.estimated_cardinality : 0ULL;
}

uint64_t NodeEstNdv(const ExecNode &node) {
    if (node.est_stats.populated && node.est_stats.est_ndv > 0ULL) {
        return node.est_stats.est_ndv;
    }
    return NodeEstRows(node);
}

uint64_t NodeEstBytes(const ExecNode &node) {
    if (node.phys_plan.estimated_vram_bytes > 0ULL) {
        return node.phys_plan.estimated_vram_bytes;
    }
    if (node.est_stats.populated && node.est_stats.est_vram_bytes > 0ULL) {
        return node.est_stats.est_vram_bytes;
    }
    return node.opt_estimated_vram_bytes;
}

void AppendUniqueU32(std::vector<uint32_t> &vec, uint32_t val) {
    for (size_t i = 0u; i < vec.size(); ++i) {
        if (vec[i] == val) {
            return;
        }
    }
    vec.push_back(val);
}

struct BuildState {
    const PipelineBuildSelectionHints *hints;
    GpuPipelineGraph *graph;
    PipelineBuildMetadata *meta;
    uint32_t next_stage_id;
    uint32_t next_breaker_id;
    int32_t device_id;
    uint64_t max_stage_vram;
    bool any_skip_over_vram;

    std::unordered_map<uint32_t, size_t> stage_index;
    std::unordered_map<uint32_t, const ExecNode *> stage_sink_node;
    std::unordered_map<idx_t, uint32_t> cte_producer_stage;
    std::unordered_map<idx_t, std::vector<uint32_t>> cte_consumers;
    // Keyed by delim producer stage_id -> owning DELIM_JOIN table_index
    std::unordered_map<uint32_t, idx_t> delim_producer_stage_table_idx;
    // Scoped accumulator for DELIM_GET stages belonging to the innermost DELIM_JOIN RHS
    std::vector<uint32_t> active_delim_consumer_stages;
    // DAG-CTE shared key -> producer stage_id & consumer stage_ids
    std::unordered_map<uint64_t, uint32_t> dag_key_producer_stage;
    std::unordered_map<uint64_t, std::vector<uint32_t>> dag_key_consumers;
    // Reverse map: stage_id -> dag_cte_key owned by this stage as producer
    std::unordered_map<uint32_t, uint64_t> stage_owned_dag_key;
    // producer_stage_id -> consumer stage IDs
    std::unordered_map<uint32_t, std::vector<uint32_t>> stage_consumers;

    BuildState()
        : hints(nullptr),
          graph(nullptr),
          meta(nullptr),
          next_stage_id(0u),
          next_breaker_id(0u),
          device_id(0),
          max_stage_vram(0ULL),
          any_skip_over_vram(false) {}

    uint32_t CreateStage(const ExecNode &initial_node) {
        GpuPipelineStage st;
        st.stage_id = ++next_stage_id;
        st.sink_breaker = PipelineBreakerKind::None;
        st.estimated_rows = NodeEstRows(initial_node);
        st.estimated_vram_bytes = NodeEstBytes(initial_node);
        st.supports_morsel_streaming = initial_node.phys_plan.use_morsel_streaming ||
                                       (hints != nullptr && hints->use_morsel_streaming);
        const size_t idx = graph->stages.size();
        graph->stages.push_back(std::move(st));
        stage_index[next_stage_id] = idx;
        return next_stage_id;
    }

    GpuPipelineStage &StageById(uint32_t sid) {
        return graph->stages[stage_index[sid]];
    }

    void RegisterDagKeyNode(const ExecNode &node, uint32_t sid) {
        const uint64_t key = EffectiveDagKey(node);
        if (key == 0ULL || sid == 0u) {
            return;
        }
        const std::unordered_map<uint64_t, uint32_t>::const_iterator it =
            dag_key_producer_stage.find(key);
        if (it == dag_key_producer_stage.end()) {
            dag_key_producer_stage[key] = sid;
            stage_owned_dag_key[sid] = key;
        } else if (it->second != sid) {
            AppendUniqueU32(dag_key_consumers[key], sid);
        }
    }

    void AttachNodeToStage(uint32_t sid, const ExecNode &node) {
        // Ensure PhysicalExprPlan & node back-pointer are stamped even when invoked
        // directly (e.g., via OptimizerPipeline::RunPhysicalStage).
        if (!node.phys_plan.expr_plan) {
            (void)CompilePhysicalExprPlanForNode(const_cast<ExecNode &>(node));
        }
        if (node.phys_plan.exec_node == nullptr) {
            const_cast<ExecNode &>(node).phys_plan.exec_node = &node;
        }
        if (node.phys_plan.pipeline_stage_id == 0u) {
            const_cast<ExecNode &>(node).phys_plan.pipeline_stage_id = sid;
        }
        GpuPipelineStage &st = StageById(sid);
        st.nodes.push_back(&node);
        st.physical_nodes.push_back(&node.phys_plan);
        const uint64_t er = NodeEstRows(node);
        const uint64_t eb = NodeEstBytes(node);
        if (er > st.estimated_rows) {
            st.estimated_rows = er;
        }
        if (eb > st.estimated_vram_bytes) {
            st.estimated_vram_bytes = eb;
        }
        if (eb > max_stage_vram) {
            max_stage_vram = eb;
        }
        if (node.phys_plan.use_morsel_streaming) {
            st.supports_morsel_streaming = true;
        }
        if (node.phys_plan.gpu_sched_route != GpuSchedulerRouteKind::CpuOnly) {
            st.gpu_sched_route = node.phys_plan.gpu_sched_route;
            st.gpu_sched_supports_spill =
                st.gpu_sched_supports_spill || node.phys_plan.gpu_sched_supports_spill;
            st.gpu_sched_ineligible_reason.clear();
        } else if (st.gpu_sched_route == GpuSchedulerRouteKind::CpuOnly &&
                   st.gpu_sched_ineligible_reason.empty() &&
                   !node.phys_plan.gpu_sched_ineligible_reason.empty()) {
            st.gpu_sched_ineligible_reason = node.phys_plan.gpu_sched_ineligible_reason;
        }
        if (node.phys_plan.skip_gpu_over_vram) {
            any_skip_over_vram = true;
        }
        stage_sink_node[sid] = &node;
        RegisterDagKeyNode(node, sid);
    }

    void AddBreakerEdge(uint32_t producer_sid,
                        uint32_t consumer_sid,
                        PipelineBreakerKind kind,
                        const ExecNode &breaker_node) {
        if (producer_sid == 0u || consumer_sid == 0u || producer_sid == consumer_sid) {
            return;
        }
        GpuPipelineStage &consumer = StageById(consumer_sid);
        AppendUniqueU32(consumer.upstream_stage_ids, producer_sid);
        AppendUniqueU32(stage_consumers[producer_sid], consumer_sid);

        PipelineBreaker br;
        br.breaker_id = ++next_breaker_id;
        br.producer_stage_id = producer_sid;
        br.consumer_stage_id = consumer_sid;
        br.kind = kind;
        br.estimated_rows = NodeEstRows(breaker_node);
        br.estimated_bytes = NodeEstBytes(breaker_node);
        const AqeFallbackPolicy &aqe = breaker_node.phys_plan.aqe_fallback;
        br.aqe_checkpoint_enabled = aqe.allow_hash_partition_fallback || aqe.allow_side_swap ||
                                    aqe.allow_runtime_sip || aqe.allow_morsel_chunking;
        graph->breakers.push_back(br);

        if (meta != nullptr) {
            PipelineBreakerDescriptor desc;
            desc.breaker_id = br.breaker_id;
            desc.producer_stage_id = producer_sid;
            desc.consumer_stage_id = consumer_sid;
            desc.kind = kind;
            desc.breaker_node = &breaker_node;
            desc.stage_fingerprint = ComputeFallbackStageFingerprint(breaker_node, producer_sid);
            desc.table_hash =
                breaker_node.est_stats.populated ? breaker_node.est_stats.source_table_hash : 0ULL;
            desc.committed_epoch = breaker_node.est_stats.populated
                                       ? breaker_node.est_stats.source_committed_epoch
                                       : 0ULL;
            desc.est_rows = br.estimated_rows;
            desc.est_ndv = NodeEstNdv(breaker_node);
            desc.est_bytes = br.estimated_bytes;
            desc.initial_morsel_rows = (breaker_node.phys_plan.initial_morsel_rows > 0ULL)
                                           ? breaker_node.phys_plan.initial_morsel_rows
                                           : (hints != nullptr
                                                  ? hints->recommended_initial_morsel_rows
                                                  : 0ULL);
            desc.device_id = device_id;
            desc.aqe_policy = aqe;
            meta->breaker_descs.push_back(std::move(desc));
        }
    }

    struct WalkResult {
        uint32_t stage_id;
        bool stage_closed_by_breaker;
        WalkResult() : stage_id(0u), stage_closed_by_breaker(false) {}
        WalkResult(uint32_t sid, bool closed)
            : stage_id(sid), stage_closed_by_breaker(closed) {}
    };

    WalkResult WalkPostOrder(const ExecNode &node, int depth) {
        if (depth > kMaxPipelineBuildDepth) {
            const uint32_t sid = CreateStage(node);
            AttachNodeToStage(sid, node);
            return WalkResult(sid, true);
        }

        // Dedicated DELIM_JOIN branch BEFORE generic recursion so DELIM_GET consumers are
        // strictly scoped to this DELIM_JOIN's correlated child, `delim_flipped` is honored,
        // and the duplicate-eliminated producer stage is ALWAYS closed as a breaker (never
        // fused with DELIM_JOIN -> prevents deadlock cycle).
        if (node.kind == ExecNodeKind::DELIM_JOIN && node.children.size() == 2u &&
            node.children[0] && node.children[1]) {
            const size_t prod_idx = node.delim_flipped ? 1u : 0u;
            const size_t corr_idx = 1u - prod_idx;

            const WalkResult prod_res = WalkPostOrder(*node.children[prod_idx], depth + 1);
            const uint32_t prod_sid = prod_res.stage_id;
            if (StageById(prod_sid).sink_breaker == PipelineBreakerKind::None) {
                StageById(prod_sid).sink_breaker = PipelineBreakerKind::HashJoinBuild;
            }
            delim_producer_stage_table_idx[prod_sid] = node.table_index;

            std::vector<uint32_t> saved_delim_consumers;
            saved_delim_consumers.swap(active_delim_consumer_stages);
            const WalkResult corr_res = WalkPostOrder(*node.children[corr_idx], depth + 1);
            std::vector<uint32_t> scoped_delim_consumers;
            scoped_delim_consumers.swap(active_delim_consumer_stages);
            active_delim_consumer_stages.swap(saved_delim_consumers);

            // Wire duplicate-eliminated producer -> every scoped DELIM_GET stage.
            for (size_t d = 0u; d < scoped_delim_consumers.size(); ++d) {
                const uint32_t dget_sid = scoped_delim_consumers[d];
                if (dget_sid != prod_sid) {
                    AddBreakerEdge(prod_sid, dget_sid, PipelineBreakerKind::HashJoinBuild, node);
                }
            }

            // NEVER fuse DELIM_JOIN into prod_sid: stream correlated output or create new stage.
            uint32_t join_sid = corr_res.stage_id;
            if (corr_res.stage_closed_by_breaker || join_sid == prod_sid) {
                join_sid = CreateStage(node);
                const ExecNode *corr_node = node.children[corr_idx].get();
                const PipelineBreakerKind corr_bk =
                    (corr_node != nullptr &&
                     ClassifyPipelineBreakerKind(corr_node->kind) != PipelineBreakerKind::None)
                        ? ClassifyPipelineBreakerKind(corr_node->kind)
                        : StageById(corr_res.stage_id).sink_breaker;
                AddBreakerEdge(corr_res.stage_id, join_sid, corr_bk,
                               (corr_node != nullptr) ? *corr_node : node);
            }

            AttachNodeToStage(join_sid, node);
            AddBreakerEdge(prod_sid, join_sid, PipelineBreakerKind::HashJoinBuild, node);
            return WalkResult(join_sid, false);
        }

        // Dedicated MATERIALIZED_CTE branch BEFORE generic recursion:
        // child 0 = materialized producer, child 1 = body containing 0..N CTE_REF consumers.
        // Wires breaker edges strictly from `cte_prod_sid` to actual `CTE_REF` consumer stages
        // (zero duplicate edge to the wrapper stage; unreferenced CTE has consumer_ref_count == 0).
        if (node.kind == ExecNodeKind::MATERIALIZED_CTE && node.children.size() == 2u &&
            node.children[0] && node.children[1]) {
            const WalkResult prod_res = WalkPostOrder(*node.children[0], depth + 1);
            const uint32_t cte_prod_sid = prod_res.stage_id;
            StageById(cte_prod_sid).sink_breaker = PipelineBreakerKind::CteMaterialize;
            cte_producer_stage[node.cte_index] = cte_prod_sid;

            std::vector<uint32_t> saved_cte_consumers;
            std::vector<uint32_t> &slot_consumers = cte_consumers[node.cte_index];
            saved_cte_consumers.swap(slot_consumers);

            const WalkResult body_res = WalkPostOrder(*node.children[1], depth + 1);

            std::vector<uint32_t> scoped_cte_consumers;
            scoped_cte_consumers.swap(cte_consumers[node.cte_index]);
            cte_consumers[node.cte_index].swap(saved_cte_consumers);

            for (size_t c = 0u; c < scoped_cte_consumers.size(); ++c) {
                const uint32_t ref_sid = scoped_cte_consumers[c];
                if (ref_sid != cte_prod_sid) {
                    AddBreakerEdge(cte_prod_sid, ref_sid, PipelineBreakerKind::CteMaterialize,
                                   node);
                }
            }

            uint32_t sid = body_res.stage_id;
            if (body_res.stage_closed_by_breaker || sid == cte_prod_sid) {
                sid = CreateStage(node);
                const ExecNode *body_node = node.children[1].get();
                AddBreakerEdge(body_res.stage_id, sid,
                               StageById(body_res.stage_id).sink_breaker !=
                                       PipelineBreakerKind::None
                                   ? StageById(body_res.stage_id).sink_breaker
                                   : PipelineBreakerKind::CteMaterialize,
                               (body_node != nullptr) ? *body_node : node);
            }
            AttachNodeToStage(sid, node);
            return WalkResult(sid, false);
        }

        std::vector<WalkResult> child_results;
        child_results.reserve(node.children.size());
        for (size_t c = 0u; c < node.children.size(); ++c) {
            if (node.children[c]) {
                child_results.push_back(WalkPostOrder(*node.children[c], depth + 1));
            }
        }

        const PipelineBreakerKind node_bk = ClassifyPipelineBreakerKind(node.kind);

        // Case 1: Leaf node (Scan, ChunkGet, DummyScan, CTE_REF, DELIM_GET, etc.)
        if (child_results.empty()) {
            const uint32_t sid = CreateStage(node);
            AttachNodeToStage(sid, node);
            if (node.kind == ExecNodeKind::CTE_REF) {
                AppendUniqueU32(cte_consumers[node.cte_index], sid);
            } else if (node.kind == ExecNodeKind::DELIM_GET) {
                AppendUniqueU32(active_delim_consumer_stages, sid);
            }
            return WalkResult(sid, false);
        }

        // Case 2: Linear non-breaker unary node (FILTER, PROJECTION, LIMIT)
        if (node_bk == PipelineBreakerKind::None && child_results.size() == 1u) {
            const WalkResult &ch = child_results[0];
            uint32_t sid = ch.stage_id;
            if (ch.stage_closed_by_breaker) {
                sid = CreateStage(node);
                const ExecNode *ch_node = node.children[0].get();
                const PipelineBreakerKind ch_bk =
                    (ch_node != nullptr &&
                     ClassifyPipelineBreakerKind(ch_node->kind) != PipelineBreakerKind::None)
                        ? ClassifyPipelineBreakerKind(ch_node->kind)
                        : StageById(ch.stage_id).sink_breaker;
                AddBreakerEdge(ch.stage_id, sid, ch_bk,
                               (ch_node != nullptr) ? *ch_node : node);
            }
            AttachNodeToStage(sid, node);
            return WalkResult(sid, false);
        }

        // Case 3: Generic join nodes (build side terminates in HashJoinBuild; probe streams).
        if (IsGenericJoinNodeKind(node.kind) && child_results.size() == 2u) {
            const size_t build_idx = node.phys_plan.swap_join_sides ? 0u : 1u;
            const size_t probe_idx = 1u - build_idx;
            const WalkResult &build_res = child_results[build_idx];
            const WalkResult &probe_res = child_results[probe_idx];

            GpuPipelineStage &build_stage = StageById(build_res.stage_id);
            if (build_stage.sink_breaker == PipelineBreakerKind::None) {
                build_stage.sink_breaker = PipelineBreakerKind::HashJoinBuild;
            }

            uint32_t join_sid = probe_res.stage_id;
            if (probe_res.stage_closed_by_breaker || probe_res.stage_id == build_res.stage_id) {
                join_sid = CreateStage(node);
                const ExecNode *probe_node = node.children[probe_idx].get();
                const PipelineBreakerKind probe_bk =
                    (probe_node != nullptr &&
                     ClassifyPipelineBreakerKind(probe_node->kind) != PipelineBreakerKind::None)
                        ? ClassifyPipelineBreakerKind(probe_node->kind)
                        : StageById(probe_res.stage_id).sink_breaker;
                AddBreakerEdge(probe_res.stage_id, join_sid, probe_bk,
                               (probe_node != nullptr) ? *probe_node : node);
            }

            AttachNodeToStage(join_sid, node);
            AddBreakerEdge(build_res.stage_id, join_sid, PipelineBreakerKind::HashJoinBuild, node);
            return WalkResult(join_sid, false);
        }

        // Case 4: SET_OP
        if (node.kind == ExecNodeKind::SET_OP) {
            const uint32_t sid = CreateStage(node);
            AttachNodeToStage(sid, node);
            StageById(sid).sink_breaker = PipelineBreakerKind::SetOpMaterialize;
            for (size_t c = 0u; c < child_results.size(); ++c) {
                const uint32_t ch_sid = child_results[c].stage_id;
                if (StageById(ch_sid).sink_breaker == PipelineBreakerKind::None) {
                    StageById(ch_sid).sink_breaker = PipelineBreakerKind::SetOpMaterialize;
                }
                const ExecNode *ch_node = node.children[c].get();
                AddBreakerEdge(ch_sid, sid, PipelineBreakerKind::SetOpMaterialize,
                               (ch_node != nullptr) ? *ch_node : node);
            }
            return WalkResult(sid, true);
        }

        // Case 5: Unary Pipeline Breakers (AGGREGATE, DISTINCT, ORDER_BY, TOP_N, WINDOW)
        uint32_t sid = 0u;
        if (child_results.size() == 1u && !child_results[0].stage_closed_by_breaker) {
            sid = child_results[0].stage_id;
        } else {
            sid = CreateStage(node);
            for (size_t c = 0u; c < child_results.size(); ++c) {
                const uint32_t ch_sid = child_results[c].stage_id;
                const ExecNode *ch_node = node.children[c].get();
                const PipelineBreakerKind ch_bk =
                    (StageById(ch_sid).sink_breaker != PipelineBreakerKind::None)
                        ? StageById(ch_sid).sink_breaker
                        : node_bk;
                AddBreakerEdge(ch_sid, sid, ch_bk, (ch_node != nullptr) ? *ch_node : node);
            }
        }

        AttachNodeToStage(sid, node);
        StageById(sid).sink_breaker =
            (node_bk != PipelineBreakerKind::None) ? node_bk : PipelineBreakerKind::RootResult;
        return WalkResult(sid, true);
    }
};

enum class StageScanSourceKind : uint8_t {
    NONE = 0,
    RESIDENT_STORE = 1,
    DIRECT_LAKEHOUSE = 2,
    DUCKDB_MVCC_STREAM = 3,
    CHUNK_GET = 4,
    EXPRESSION_GET = 5,
    DUMMY_OR_EMPTY = 6
};

struct StageScanSourceDesc {
    StageScanSourceKind kind;
    std::vector<idx_t> projected_col_indices;
    uint32_t pushed_filter_count;
    bool streaming_morsel_mode;
    uint64_t initial_morsel_rows;
    bool allow_sip_bloom;

    StageScanSourceDesc()
        : kind(StageScanSourceKind::NONE),
          pushed_filter_count(0u),
          streaming_morsel_mode(false),
          initial_morsel_rows(0ULL),
          allow_sip_bloom(false) {}
};

const char *StageScanSourceKindLabel(StageScanSourceKind k) {
    switch (k) {
    case StageScanSourceKind::RESIDENT_STORE:
        return "RESIDENT_STORE";
    case StageScanSourceKind::DIRECT_LAKEHOUSE:
        return "DIRECT_LAKEHOUSE";
    case StageScanSourceKind::DUCKDB_MVCC_STREAM:
        return "DUCKDB_MVCC_STREAM";
    case StageScanSourceKind::CHUNK_GET:
        return "CHUNK_GET";
    case StageScanSourceKind::EXPRESSION_GET:
        return "EXPRESSION_GET";
    case StageScanSourceKind::DUMMY_OR_EMPTY:
        return "DUMMY_OR_EMPTY";
    default:
        return "NONE";
    }
}

bool PopulateStageScanSourceDesc(const GpuPipelineStage &stage,
                                 const PipelineBuildSelectionHints *hints_opt,
                                 ExecutionTier exec_tier,
                                 StageScanSourceDesc &out) {
    out = StageScanSourceDesc();
    if (stage.nodes.empty() || stage.nodes[0] == nullptr) {
        return false;
    }
    const ExecNode &leaf = *stage.nodes[0];
    switch (leaf.kind) {
    case ExecNodeKind::SEQ_SCAN:
        if (leaf.phys_plan.scan_strategy == ScanStrategy::DuckDbResidentCompressed ||
            leaf.phys_plan.scan_strategy == ScanStrategy::TzdbNativeCpuOrGpu) {
            out.kind = StageScanSourceKind::RESIDENT_STORE;
        } else {
            out.kind = StageScanSourceKind::DUCKDB_MVCC_STREAM;
        }
        break;
    case ExecNodeKind::DIRECT_STORAGE_SCAN:
        out.kind = StageScanSourceKind::DIRECT_LAKEHOUSE;
        break;
    case ExecNodeKind::CHUNK_GET:
        out.kind = StageScanSourceKind::CHUNK_GET;
        break;
    case ExecNodeKind::EXPRESSION_GET:
        out.kind = StageScanSourceKind::EXPRESSION_GET;
        break;
    case ExecNodeKind::DUMMY_SCAN:
    case ExecNodeKind::EMPTY_RESULT:
        out.kind = StageScanSourceKind::DUMMY_OR_EMPTY;
        break;
    default:
        return false;
    }

    const vector<ColumnIndex> &cids = (leaf.kind == ExecNodeKind::DIRECT_STORAGE_SCAN)
                                          ? leaf.direct_storage.column_ids
                                          : leaf.column_ids;
    const vector<idx_t> &pids = (leaf.kind == ExecNodeKind::DIRECT_STORAGE_SCAN)
                                    ? leaf.direct_storage.projection_ids
                                    : leaf.projection_ids;
    if (!pids.empty()) {
        out.projected_col_indices.reserve(pids.size());
        for (size_t i = 0u; i < pids.size(); ++i) {
            if (pids[i] < cids.size()) {
                out.projected_col_indices.push_back(cids[pids[i]].GetPrimaryIndex());
            }
        }
    } else {
        out.projected_col_indices.reserve(cids.size());
        for (size_t i = 0u; i < cids.size(); ++i) {
            out.projected_col_indices.push_back(cids[i].GetPrimaryIndex());
        }
    }

    uint32_t filter_cnt = 0u;
    if (leaf.kind == ExecNodeKind::DIRECT_STORAGE_SCAN && leaf.direct_storage.table_filters) {
        filter_cnt += static_cast<uint32_t>(leaf.direct_storage.table_filters->filters.size());
    } else if (leaf.table_filters) {
        filter_cnt += static_cast<uint32_t>(leaf.table_filters->filters.size());
    }
    filter_cnt += static_cast<uint32_t>(leaf.expressions.size());
    for (size_t i = 1u; i < stage.nodes.size(); ++i) {
        if (stage.nodes[i] != nullptr && stage.nodes[i]->kind == ExecNodeKind::FILTER) {
            filter_cnt += static_cast<uint32_t>(stage.nodes[i]->expressions.size());
        }
    }
    out.pushed_filter_count = filter_cnt;

    const bool plan_streaming =
        leaf.phys_plan.use_morsel_streaming ||
        (hints_opt != nullptr && hints_opt->use_morsel_streaming);
    out.streaming_morsel_mode =
        plan_streaming && (out.kind == StageScanSourceKind::RESIDENT_STORE ||
                           out.kind == StageScanSourceKind::DIRECT_LAKEHOUSE ||
                           out.kind == StageScanSourceKind::DUCKDB_MVCC_STREAM);
    if (leaf.phys_plan.initial_morsel_rows > 0ULL) {
        out.initial_morsel_rows = leaf.phys_plan.initial_morsel_rows;
    } else if (hints_opt != nullptr && hints_opt->recommended_initial_morsel_rows > 0ULL) {
        out.initial_morsel_rows = hints_opt->recommended_initial_morsel_rows;
    } else {
        out.initial_morsel_rows = stage.estimated_rows;
    }
    out.allow_sip_bloom =
        (exec_tier == ExecutionTier::Tier2Spec) &&
        (leaf.phys_plan.use_sip_bloom || leaf.opt_prefer_sip_pushdown);
    return true;
}

std::string FormatStageDescription(const GpuPipelineStage &stage,
                                   const StageScanSourceDesc *scan_desc_opt) {
    std::string desc;
    desc.reserve(96u);
    for (size_t i = 0u; i < stage.nodes.size(); ++i) {
        if (stage.nodes[i] == nullptr) {
            continue;
        }
        if (!desc.empty()) {
            desc += "->";
        }
        desc += ExecKindLabel(stage.nodes[i]->kind);
    }
    if (desc.empty()) {
        desc = "STAGE";
    }
    if (scan_desc_opt != nullptr && scan_desc_opt->kind != StageScanSourceKind::NONE) {
        desc += "[src=";
        desc += StageScanSourceKindLabel(scan_desc_opt->kind);
        desc += ",morsel=";
        desc += scan_desc_opt->streaming_morsel_mode ? "StreamingRowGroup" : "WholeResident";
        if (scan_desc_opt->initial_morsel_rows > 0ULL) {
            desc += "(" + std::to_string(scan_desc_opt->initial_morsel_rows) + ")";
        }
        desc += ",cols=" + std::to_string(scan_desc_opt->projected_col_indices.size());
        desc += ",filters=" + std::to_string(scan_desc_opt->pushed_filter_count);
        desc += ",sip=";
        desc += scan_desc_opt->allow_sip_bloom ? "1" : "0";
        desc += "]";
    }
    if (!stage.nodes.empty() && !stage.physical_nodes.empty() &&
        stage.nodes.back() != nullptr && stage.physical_nodes.back() != nullptr) {
        const ExecNode &sink = *stage.nodes.back();
        const PhysicalNodePlan &pp = *stage.physical_nodes.back();
        desc += "{dispatch=";
        desc += ActiveDispatchName(sink.kind, pp);
        desc += ",aot=";
        desc += ToString(pp.aot_gate_class);
        desc += ",trust=";
        desc += ToString(pp.data_feature_trust);
        desc += ",owner=";
        desc += OwnerTag(pp.owner_component);
        desc += ",expr=";
        desc += (pp.expr_plan && pp.expr_plan->compiled) ? "1" : "0";
        desc += "}";
    }
    return desc;
}

} // namespace

PipelineBreakerKind ClassifyPipelineBreakerKind(ExecNodeKind kind) {
    switch (kind) {
    case ExecNodeKind::AGGREGATE:
    case ExecNodeKind::DISTINCT:
        return PipelineBreakerKind::HashAggregate;
    case ExecNodeKind::COMPARISON_JOIN:
    case ExecNodeKind::ANY_JOIN:
    case ExecNodeKind::CROSS_PRODUCT:
    case ExecNodeKind::DELIM_JOIN:
    case ExecNodeKind::ASOF_JOIN:
        return PipelineBreakerKind::HashJoinBuild;
    case ExecNodeKind::ORDER_BY:
    case ExecNodeKind::TOP_N:
        return PipelineBreakerKind::SortOrTopN;
    case ExecNodeKind::WINDOW:
        return PipelineBreakerKind::WindowPartition;
    case ExecNodeKind::MATERIALIZED_CTE:
        return PipelineBreakerKind::CteMaterialize;
    case ExecNodeKind::SET_OP:
        return PipelineBreakerKind::SetOpMaterialize;
    default:
        return PipelineBreakerKind::None;
    }
}

bool IsPipelineBreakerExecNode(ExecNodeKind kind) {
    return ClassifyPipelineBreakerKind(kind) != PipelineBreakerKind::None;
}

bool BuildGpuPipelineGraph(const ExecNode &root,
                           const PipelineBuildSelectionHints *hints_opt,
                           GpuPipelineGraph &out_graph,
                           PipelineBuildMetadata *meta_out) {
    out_graph = GpuPipelineGraph();
    if (meta_out != nullptr) {
        *meta_out = PipelineBuildMetadata();
    }

    BuildState st;
    st.hints = hints_opt;
    st.graph = &out_graph;
    st.meta = meta_out;
    st.device_id = (hints_opt != nullptr) ? hints_opt->device_id : 0;

    const BuildState::WalkResult root_res = st.WalkPostOrder(root, 0);
    out_graph.root_stage_id = root_res.stage_id;

    if (root_res.stage_id != 0u &&
        st.StageById(root_res.stage_id).sink_breaker == PipelineBreakerKind::None) {
        st.StageById(root_res.stage_id).sink_breaker = PipelineBreakerKind::RootResult;
    }

    // Wire DAG-CTE shared producer -> consumer edges (`cons_sid != prod_sid`).
    for (std::unordered_map<uint64_t, std::vector<uint32_t>>::const_iterator it =
             st.dag_key_consumers.begin();
         it != st.dag_key_consumers.end(); ++it) {
        const std::unordered_map<uint64_t, uint32_t>::const_iterator prod_it =
            st.dag_key_producer_stage.find(it->first);
        if (prod_it == st.dag_key_producer_stage.end()) {
            continue;
        }
        const uint32_t prod_sid = prod_it->second;
        for (size_t i = 0u; i < it->second.size(); ++i) {
            const uint32_t cons_sid = it->second[i];
            if (cons_sid != prod_sid) {
                AppendUniqueU32(st.StageById(cons_sid).upstream_stage_ids, prod_sid);
                AppendUniqueU32(st.stage_consumers[prod_sid], cons_sid);
            }
        }
    }

    out_graph.execution_tier = (hints_opt != nullptr) ? hints_opt->execution_tier
                                                      : root.phys_plan.execution_tier;
    out_graph.gpu_sched_route = root.phys_plan.gpu_sched_route;
    out_graph.gpu_sched_supports_spill = root.phys_plan.gpu_sched_supports_spill;
    out_graph.gpu_sched_ineligible_reason = root.phys_plan.gpu_sched_ineligible_reason;

    for (size_t i = 0u; i < out_graph.stages.size(); ++i) {
        StageScanSourceDesc scan_desc;
        const bool has_scan = PopulateStageScanSourceDesc(
            out_graph.stages[i], hints_opt, out_graph.execution_tier, scan_desc);
        if (has_scan) {
            out_graph.stages[i].supports_morsel_streaming =
                out_graph.stages[i].supports_morsel_streaming || scan_desc.streaming_morsel_mode;
            out_graph.stages[i].description =
                FormatStageDescription(out_graph.stages[i], &scan_desc);
        } else {
            out_graph.stages[i].description =
                FormatStageDescription(out_graph.stages[i], nullptr);
        }
    }
    out_graph.total_estimated_vram_bytes =
        (hints_opt != nullptr && hints_opt->total_working_set_bytes > 0ULL)
            ? hints_opt->total_working_set_bytes
            : st.max_stage_vram;
    out_graph.stats_feedback_sink =
        (hints_opt != nullptr) ? hints_opt->stats_feedback_sink : nullptr;

    if (meta_out != nullptr) {
        meta_out->device_id = st.device_id;
        meta_out->vram_precheck_skipped =
            (hints_opt != nullptr && hints_opt->vram_precheck_skipped) ||
            st.any_skip_over_vram || root.phys_plan.skip_gpu_over_vram;
        if (hints_opt != nullptr && !hints_opt->host_fallback_reason.empty()) {
            meta_out->host_fallback_reason = hints_opt->host_fallback_reason;
        } else if (meta_out->vram_precheck_skipped) {
            meta_out->host_fallback_reason = "VRAM_PRECHECK_SKIPPED_INDIVISIBLE_BREAKER";
        }

        // Deterministic Kahn's topological ordering over pipeline stages.
        std::unordered_map<uint32_t, uint32_t> indegree;
        std::unordered_map<uint32_t, std::vector<uint32_t>> adj;
        for (size_t i = 0u; i < out_graph.stages.size(); ++i) {
            const uint32_t sid = out_graph.stages[i].stage_id;
            indegree[sid] = static_cast<uint32_t>(out_graph.stages[i].upstream_stage_ids.size());
            for (size_t u = 0u; u < out_graph.stages[i].upstream_stage_ids.size(); ++u) {
                adj[out_graph.stages[i].upstream_stage_ids[u]].push_back(sid);
            }
        }
        std::vector<uint32_t> ready;
        for (size_t i = 0u; i < out_graph.stages.size(); ++i) {
            const uint32_t sid = out_graph.stages[i].stage_id;
            if (indegree[sid] == 0u) {
                ready.push_back(sid);
            }
        }
        size_t head = 0u;
        while (head < ready.size()) {
            const uint32_t cur = ready[head++];
            meta_out->topo_stage_order.push_back(cur);
            const std::vector<uint32_t> &outs = adj[cur];
            for (size_t k = 0u; k < outs.size(); ++k) {
                uint32_t &deg = indegree[outs[k]];
                if (deg > 0u) {
                    --deg;
                    if (deg == 0u) {
                        ready.push_back(outs[k]);
                    }
                }
            }
        }
        if (meta_out->topo_stage_order.size() < out_graph.stages.size()) {
            for (size_t i = 0u; i < out_graph.stages.size(); ++i) {
                AppendUniqueU32(meta_out->topo_stage_order, out_graph.stages[i].stage_id);
            }
        }

        uint32_t next_buf_id = 0u;
        for (size_t i = 0u; i < out_graph.stages.size(); ++i) {
            const GpuPipelineStage &stage = out_graph.stages[i];
            if (stage.stage_id == out_graph.root_stage_id) {
                continue;
            }
            PipelineBufferSlotDesc slot;
            slot.buffer_id = ++next_buf_id;
            slot.producer_stage_id = stage.stage_id;
            slot.device_id = st.device_id;

            const std::unordered_map<uint32_t, std::vector<uint32_t>>::const_iterator cit =
                st.stage_consumers.find(stage.stage_id);
            if (cit != st.stage_consumers.end()) {
                slot.consumer_stage_ids = cit->second;
            }

            for (std::unordered_map<idx_t, uint32_t>::const_iterator it =
                     st.cte_producer_stage.begin();
                 it != st.cte_producer_stage.end(); ++it) {
                if (it->second == stage.stage_id) {
                    slot.is_cte_slot = true;
                    slot.cte_or_delim_index = it->first;
                    break;
                }
            }

            const std::unordered_map<uint32_t, idx_t>::const_iterator dpit =
                st.delim_producer_stage_table_idx.find(stage.stage_id);
            if (dpit != st.delim_producer_stage_table_idx.end()) {
                slot.is_delim_slot = true;
                slot.cte_or_delim_index = dpit->second;
            }

            // ONLY attach DAG-CTE consumers on the stage that PRODUCES `dag_cte_key`
            // (never on consumer stages, preventing self-consumer ref-count inflation).
            const std::unordered_map<uint32_t, uint64_t>::const_iterator okit =
                st.stage_owned_dag_key.find(stage.stage_id);
            if (okit != st.stage_owned_dag_key.end()) {
                const uint64_t owned_key = okit->second;
                const std::unordered_map<uint64_t, uint32_t>::const_iterator pkit =
                    st.dag_key_producer_stage.find(owned_key);
                if (pkit != st.dag_key_producer_stage.end() && pkit->second == stage.stage_id) {
                    slot.dag_cte_key = owned_key;
                    const std::unordered_map<uint64_t, std::vector<uint32_t>>::const_iterator dit =
                        st.dag_key_consumers.find(owned_key);
                    if (dit != st.dag_key_consumers.end()) {
                        for (size_t d = 0u; d < dit->second.size(); ++d) {
                            if (dit->second[d] != stage.stage_id) {
                                AppendUniqueU32(slot.consumer_stage_ids, dit->second[d]);
                            }
                        }
                    }
                }
            }

            slot.consumer_ref_count = static_cast<uint32_t>(slot.consumer_stage_ids.size());
            // Allow consumer_ref_count == 0u for unreferenced CTEs (matches Publish 0-ref discard).
            if (!slot.is_cte_slot && slot.consumer_ref_count == 0u) {
                slot.consumer_ref_count = 1u;
            }
            meta_out->buffer_slots.push_back(std::move(slot));
        }
    }

    return !out_graph.stages.empty();
}

bool BuildGpuPipelineGraph(const ExecNode &root,
                           GpuPipelineGraph &out_graph,
                           PipelineBuildMetadata *meta_out) {
    return BuildGpuPipelineGraph(root, nullptr, out_graph, meta_out);
}

} // namespace tenzza
} // namespace duckdb
