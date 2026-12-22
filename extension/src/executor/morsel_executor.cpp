// SPDX-License-Identifier: Apache-2.0
// RowGroup-aligned MorselPipeline streaming executor (scan/filter/proj and partial-merge agg)
// backed by libtenzza_engine StreamRing + CancellationToken.
// Strict -std=c++11.

#include "executor/morsel_executor.hpp"

#include "abi/primitives_loader.hpp"
#include "executor/chunked_varchar_ops.hpp"
#include "executor/explain_analyze.hpp"
#include "executor/ops_agg_dict_lift.hpp"
#include "executor/ops_agg_ext.hpp"
#include "executor/ops_internal.hpp"

#include "duckdb/common/allocator.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/common/types/column/column_data_collection.hpp"
#include "duckdb/common/types/data_chunk.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/planner/expression/bound_aggregate_expression.hpp"
#include "duckdb/planner/expression/bound_cast_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace duckdb {
namespace tenzza {

using namespace ops_detail;

namespace {

static const uint64_t kDefaultMorselRows = 1966080ULL; // 16 * 122,880 RowGroups (~2M rows)
static const size_t kMaxUnaryChainDepth = 8u;
static const size_t kRollingMergeBatchCount = 8u;

void CheckMorselCancelled(const ExecRuntimeState &state, const PrimitivesApiTable &papi) {
    CheckQueryCancelled(state.exec_ctx.client);
    if (state.cancel_token_handle != 0ULL && papi.cancel_token_is_cancelled != nullptr &&
        papi.cancel_token_is_cancelled(state.cancel_token_handle) != 0) {
        throw InterruptException();
    }
}

class ScopedMorselRecursionGuard {
public:
    explicit ScopedMorselRecursionGuard(ExecRuntimeState &state)
        : state_(state), prev_(state.use_morsel_pipeline), prev_dag_cache_(state.dag_cte_cache) {
        state_.use_morsel_pipeline = false;
        state_.dag_cte_cache = nullptr;
    }
    ~ScopedMorselRecursionGuard() {
        state_.use_morsel_pipeline = prev_;
        state_.dag_cte_cache = prev_dag_cache_;
    }

    ScopedMorselRecursionGuard(const ScopedMorselRecursionGuard &) = delete;
    ScopedMorselRecursionGuard &operator=(const ScopedMorselRecursionGuard &) = delete;

private:
    ExecRuntimeState &state_;
    bool prev_;
    DagCteCache *prev_dag_cache_;
};

class ScopedStreamRing {
public:
    ScopedStreamRing(const PrimitivesApiTable &papi, int32_t device_id, uint32_t num_streams)
        : papi_(papi), handle_(0ULL), num_streams_(num_streams >= 2u ? num_streams : 2u) {
        if (papi_.HasMorselPipelineApi()) {
            uint64_t h = 0ULL;
            if (papi_.stream_ring_create(device_id, num_streams_, &h) == TENZZA_PRIM_OK &&
                h != 0ULL) {
                handle_ = h;
            }
        }
    }

    ~ScopedStreamRing() {
        if (handle_ != 0ULL && papi_.stream_ring_destroy != nullptr) {
            (void)papi_.stream_ring_destroy(handle_);
            handle_ = 0ULL;
        }
    }

    ScopedStreamRing(const ScopedStreamRing &) = delete;
    ScopedStreamRing &operator=(const ScopedStreamRing &) = delete;

    uint32_t NumStreams() const { return num_streams_; }

    void RecordAndWait(uint32_t slot, uint64_t cancel_token_handle) const {
        if (handle_ == 0ULL || papi_.stream_ring_record_and_wait == nullptr) {
            return;
        }
        const int32_t rc =
            papi_.stream_ring_record_and_wait(handle_, slot % num_streams_, cancel_token_handle);
        if (rc == TENZZA_PRIM_ERR_CANCELLED) {
            throw InterruptException();
        }
        CheckPrimStatus(rc, "MorselExecutor:stream_ring_record_and_wait");
    }

    void SyncAll(uint64_t cancel_token_handle) const {
        if (handle_ == 0ULL || papi_.stream_ring_sync_all == nullptr) {
            return;
        }
        const int32_t rc = papi_.stream_ring_sync_all(handle_, cancel_token_handle);
        if (rc == TENZZA_PRIM_ERR_CANCELLED) {
            throw InterruptException();
        }
        CheckPrimStatus(rc, "MorselExecutor:stream_ring_sync_all");
    }

private:
    const PrimitivesApiTable &papi_;
    uint64_t handle_;
    uint32_t num_streams_;
};

uint32_t EstimateScanBytesPerRow(const ExecNode &scan_node) {
    uint32_t bpr = 0u;
    for (size_t i = 0u; i < scan_node.output_types.size(); ++i) {
        TenzzaDType dt = TENZZA_DTYPE_I64;
        if (TryMapLogicalTypeToBridgeDType(scan_node.output_types[i], dt)) {
            bpr += (dt == TENZZA_DTYPE_VARCHAR)
                       ? 32u
                       : static_cast<uint32_t>(DTypeElementBytes(dt));
        } else {
            bpr += 8u;
        }
    }
    return std::max<uint32_t>(8u, std::min<uint32_t>(1024u, bpr));
}

uint64_t ReadExplicitMorselRowsOverride(const ClientContext &client) {
    Value setting_val;
    if (client.TryGetCurrentSetting("tenzza_morsel_rows", setting_val) && !setting_val.IsNull()) {
        const int64_t v = setting_val.GetValue<int64_t>();
        if (v > 0) {
            return static_cast<uint64_t>(v);
        }
    }
    const char *env_val = std::getenv("TENZZA_MORSEL_ROWS");
    if (env_val != nullptr && env_val[0] != '\0') {
        char *end = nullptr;
        const unsigned long long parsed = std::strtoull(env_val, &end, 10);
        if (end != env_val && parsed > 0ULL) {
            return static_cast<uint64_t>(parsed);
        }
    }
    return 0ULL;
}

bool HasExplicitTightVramBudget(const PrimitivesApiTable &papi, int32_t device_id) {
    if (papi.mem_arbitrator_stats == nullptr) {
        return false;
    }
    TenzzaMemoryArbitratorStats st;
    std::memset(&st, 0, sizeof(st));
    if (papi.mem_arbitrator_stats(device_id, &st) == TENZZA_PRIM_OK) {
        return (st.effective_budget_bytes > 0ULL && st.total_vram_bytes > 0ULL &&
                st.effective_budget_bytes < st.total_vram_bytes / 2ULL);
    }
    return false;
}

bool ResolveMorselPlan(ExecRuntimeState &state,
                       const PrimitivesApiTable &papi,
                       const ExecNode &scan_node,
                       uint64_t &morsel_rows_out,
                       uint32_t &num_streams_out) {
    num_streams_out = 2u;
    const uint64_t explicit_override = ReadExplicitMorselRowsOverride(state.exec_ctx.client);
    const bool explicit_target = (explicit_override > 0ULL);

    // Adaptive whole-table resident fast path: never hijack compressed GPU column-store
    // (.tzdb / GpuColumnStore) scans onto CPU TableFunction morsels unless the caller
    // explicitly requested morsel mode (SET tenzza_morsel_rows / TENZZA_MORSEL_ROWS)
    // or configured a tight explicit VRAM budget (TENZZA_VRAM_BUDGET_MB).
    bool is_store_resident = false;
#ifdef TENZZA_PACKED_VARCHAR_130
    if (!explicit_target) {
        StoreScanSource src;
        if (TryResolveStoreScanSource(state, scan_node, src)) {
            is_store_resident = true;
            if (!HasExplicitTightVramBudget(papi, state.device_id)) {
                return false;
            }
        }
    }
#endif

    if (papi.morsel_plan_compute != nullptr) {
        TenzzaMorselPlan plan;
        std::memset(&plan, 0, sizeof(plan));
        const uint64_t est_rows =
            scan_node.has_estimated_cardinality ? scan_node.estimated_cardinality : 0ULL;
        const uint32_t bpr = EstimateScanBytesPerRow(scan_node);
        const int32_t rc = papi.morsel_plan_compute(
            state.device_id, est_rows, bpr,
            /*is_vram_resident=*/is_store_resident ? 1u : 0u,
            /*force_morsel=*/explicit_target ? 1u : 0u, &plan);
        if (rc == TENZZA_PRIM_OK) {
            if (!explicit_target && plan.adaptive_resident_fast_path != 0u) {
                return false;
            }
            if (plan.num_streams >= 2u && plan.num_streams <= 3u) {
                num_streams_out = plan.num_streams;
            }
            if (!explicit_target && plan.morsel_rows > 0ULL) {
                morsel_rows_out = plan.morsel_rows;
                return true;
            }
        }
    }
    morsel_rows_out = explicit_target
                          ? explicit_override
                          : ((state.morsel_rows > 0ULL) ? state.morsel_rows : kDefaultMorselRows);
    return morsel_rows_out > 0ULL;
}

// Unwinds `[PROJECTION | FILTER]* -> SEQ_SCAN` into bottom-up `ops_bottom_up` (excluding leaf).
bool UnwindUnaryChainToSeqScan(const ExecNode &start_node,
                               std::vector<const ExecNode *> &ops_bottom_up,
                               const ExecNode *&leaf_scan_out) {
    ops_bottom_up.clear();
    leaf_scan_out = nullptr;

    std::vector<const ExecNode *> top_down;
    const ExecNode *cur = &start_node;
    while (cur != nullptr && top_down.size() <= kMaxUnaryChainDepth) {
        if (cur->kind == ExecNodeKind::SEQ_SCAN) {
            if (!cur->table_function.function) {
                return false;
            }
            leaf_scan_out = cur;
            ops_bottom_up.assign(top_down.rbegin(), top_down.rend());
            return true;
        }
        if (cur->kind == ExecNodeKind::FILTER) {
            if (cur->has_qualify_topk || cur->children.size() != 1u || !cur->children[0]) {
                return false;
            }
            for (size_t i = 0u; i < cur->expressions.size(); ++i) {
                if (!cur->expressions[i] || cur->expressions[i]->IsVolatile() ||
                    cur->expressions[i]->HasSubquery()) {
                    return false;
                }
            }
            top_down.push_back(cur);
            cur = cur->children[0].get();
            continue;
        }
        if (cur->kind == ExecNodeKind::PROJECTION) {
            if (cur->is_scalar_subquery_error_guard || cur->children.size() != 1u ||
                !cur->children[0]) {
                return false;
            }
            for (size_t i = 0u; i < cur->expressions.size(); ++i) {
                if (!cur->expressions[i] || cur->expressions[i]->IsVolatile() ||
                    cur->expressions[i]->HasSubquery()) {
                    return false;
                }
            }
            top_down.push_back(cur);
            cur = cur->children[0].get();
            continue;
        }
        return false;
    }
    return false;
}

// Streams bounded morsels directly from a DuckDB TableFunction SEQ_SCAN without
// materializing the entire source table in host RAM or GPU VRAM.
class MorselScanStream {
public:
    MorselScanStream(ExecRuntimeState &state, const ExecNode &scan_node,
                     const PrimitivesApiTable &papi)
        : state_(state),
          node_(scan_node),
          papi_(papi),
          pushdown_proj_(scan_node.table_function.projection_pushdown),
          eof_(false) {}

    void Init() {
        if (!pushdown_proj_) {
            scan_types_ = node_.scan_returned_types;
        } else if (!node_.projection_ids.empty()) {
            scan_types_.reserve(node_.projection_ids.size());
            for (size_t i = 0u; i < node_.projection_ids.size(); ++i) {
                const idx_t rel_idx = node_.projection_ids[i];
                const ColumnIndex &ci = node_.column_ids[rel_idx];
                if (ci.IsVirtualColumn()) {
                    scan_types_.push_back(
                        (i < node_.output_types.size()) ? node_.output_types[i]
                                                        : LogicalType::BIGINT);
                } else {
                    scan_types_.push_back(node_.scan_returned_types[ci.GetPrimaryIndex()]);
                }
            }
        } else {
            scan_types_ = node_.output_types;
        }

        if (scan_types_.size() == node_.output_bindings.size()) {
            scan_bindings_ = node_.output_bindings;
        } else {
            scan_bindings_.reserve(scan_types_.size());
            for (idx_t c = 0; c < scan_types_.size(); ++c) {
                scan_bindings_.push_back(ColumnBinding(node_.table_index, c));
            }
        }

        vector<idx_t> proj_for_init = pushdown_proj_ ? node_.projection_ids : vector<idx_t>();
        TableFunctionInitInput init_input(node_.bind_data.get(), node_.column_ids, proj_for_init,
                                          node_.table_filters.get());
        if (node_.table_function.init_global) {
            global_state_ = node_.table_function.init_global(state_.exec_ctx.client, init_input);
        }
        if (node_.table_function.init_local) {
            local_state_ = node_.table_function.init_local(state_.exec_ctx, init_input,
                                                           global_state_.get());
        }
        if (!scan_types_.empty()) {
            scan_chunk_.Initialize(Allocator::Get(state_.exec_ctx.client), scan_types_);
        }
    }

    bool NextMorsel(uint64_t target_rows, DeviceTable &out_morsel) {
        if (eof_) {
            return false;
        }
        TableFunctionInput tf_input(node_.bind_data.get(), local_state_.get(), global_state_.get());
        uint64_t acc_rows = 0ULL;
        uint32_t chunk_iters = 0u;

        if (scan_types_.empty()) {
            while (acc_rows < target_rows) {
                if ((chunk_iters & 15u) == 0u) {
                    CheckMorselCancelled(state_, papi_);
                }
                ++chunk_iters;
                scan_chunk_.Reset();
                node_.table_function.function(state_.exec_ctx.client, tf_input, scan_chunk_);
                if (scan_chunk_.size() == 0) {
                    eof_ = true;
                    break;
                }
                acc_rows += static_cast<uint64_t>(scan_chunk_.size());
            }
            if (acc_rows == 0ULL) {
                return false;
            }
            out_morsel = DeviceTable();
            out_morsel.row_count = acc_rows;
            out_morsel.device_id = state_.device_id;
            out_morsel.bindings = node_.output_bindings;
            return true;
        }

        ColumnDataCollection batch(state_.exec_ctx.client, scan_types_);
        ColumnDataAppendState append_state;
        batch.InitializeAppend(append_state);
        while (acc_rows < target_rows) {
            if ((chunk_iters & 15u) == 0u) {
                CheckMorselCancelled(state_, papi_);
            }
            ++chunk_iters;
            scan_chunk_.Reset();
            node_.table_function.function(state_.exec_ctx.client, tf_input, scan_chunk_);
            if (scan_chunk_.size() == 0) {
                eof_ = true;
                break;
            }
            batch.Append(append_state, scan_chunk_);
            acc_rows += static_cast<uint64_t>(scan_chunk_.size());
        }
        if (acc_rows == 0ULL) {
            return false;
        }

        DeviceTable table;
        {
            ScopedGpuProfileSpan h2d_span(state_.profiler, TENZZA_PROF_SPAN_H2D);
            table = UploadCollectionToTable(batch, scan_bindings_, state_.device_id);
        }

        // Apply any residual table filters that could not be pushed down into the table function.
        if (!node_.expressions.empty() && table.row_count > 0ULL) {
            DeviceColumn pred = EvaluateConjunctionOnGpu(state_, table, node_.expressions,
                                                         ExprLoweringSite::WHERE_FILTER);
            if (pred.IsStoreRef()) {
                EnsureFlatOnGpu(pred, state_.device_id);
            }
            DeviceBuffer d_ids(table.row_count * sizeof(uint32_t), state_.device_id);
            uint64_t out_n = 0ULL;
            const int32_t rc = papi_.select_nonzero(
                pred.data.As<uint8_t>(),
                pred.has_nulls ? pred.valid_bits.As<uint64_t>() : nullptr, table.row_count,
                d_ids.As<uint32_t>(), &out_n, state_.device_id);
            if (rc == TENZZA_PRIM_ERR_CANCELLED) {
                throw InterruptException();
            }
            CheckPrimStatus(rc, "MorselScanStream:select_nonzero");
            state_.RecordKernelLaunch(1ULL);
            table = GatherTable(table, d_ids.As<int32_t>(), out_n, false, state_.device_id);
        }

        if (!pushdown_proj_) {
            DeviceTable projected;
            projected.row_count = table.row_count;
            projected.device_id = state_.device_id;
            projected.bindings = node_.output_bindings;
            projected.columns.reserve(node_.column_ids.size());
            for (size_t i = 0u; i < node_.column_ids.size(); ++i) {
                const idx_t col_id = node_.column_ids[i].GetPrimaryIndex();
                projected.columns.push_back(ShareColumn(table.columns[col_id]));
            }
            out_morsel = std::move(projected);
            return true;
        }
        if (table.columns.size() > node_.output_bindings.size()) {
            table.columns.resize(node_.output_bindings.size());
            table.bindings = node_.output_bindings;
        }
        out_morsel = std::move(table);
        return true;
    }

private:
    ExecRuntimeState &state_;
    const ExecNode &node_;
    const PrimitivesApiTable &papi_;
    bool pushdown_proj_;
    bool eof_;
    vector<LogicalType> scan_types_;
    vector<ColumnBinding> scan_bindings_;
    unique_ptr<GlobalTableFunctionState> global_state_;
    unique_ptr<LocalTableFunctionState> local_state_;
    DataChunk scan_chunk_;
};

DeviceTable ApplyFilterNodeOnMorsel(ExecRuntimeState &state,
                                    const PrimitivesApiTable &papi,
                                    const ExecNode &node,
                                    DeviceTable input) {
    EnsureHostTableUploadedToGpu(state, input);
    EnsureCompactedOnGpu(input, state.device_id);

    auto apply_proj_map = [&](DeviceTable &src) -> DeviceTable {
        if (node.projection_map.empty()) {
            src.bindings = node.output_bindings;
            return std::move(src);
        }
        DeviceTable out;
        out.row_count = src.row_count;
        out.device_id = state.device_id;
        out.bindings = node.output_bindings;
        out.columns.reserve(node.projection_map.size());
        for (size_t i = 0u; i < node.projection_map.size(); ++i) {
            out.columns.push_back(std::move(src.columns[node.projection_map[i]]));
        }
        return out;
    };

    if (input.row_count == 0ULL) {
        return MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id);
    }
    if (node.expressions.empty()) {
        return apply_proj_map(input);
    }

    DeviceColumn pred = EvaluateConjunctionOnGpu(state, input, node.expressions,
                                                 ExprLoweringSite::WHERE_FILTER);
    if (pred.IsStoreRef()) {
        EnsureFlatOnGpu(pred, state.device_id);
    }
    DeviceBuffer d_ids(input.row_count * sizeof(uint32_t), state.device_id);
    uint64_t surviving = 0ULL;
    const int32_t rc = papi.select_nonzero(
        pred.data.As<uint8_t>(), pred.has_nulls ? pred.valid_bits.As<uint64_t>() : nullptr,
        input.row_count, d_ids.As<uint32_t>(), &surviving, state.device_id);
    if (rc == TENZZA_PRIM_ERR_CANCELLED) {
        throw InterruptException();
    }
    CheckPrimStatus(rc, "ApplyFilterNodeOnMorsel:select_nonzero");
    state.RecordKernelLaunch(1ULL);

    if (surviving == 0ULL) {
        return MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id);
    }
    if (surviving == input.row_count) {
        return apply_proj_map(input);
    }

    DeviceTable out;
    out.row_count = surviving;
    out.device_id = state.device_id;
    out.bindings = node.output_bindings;
    if (node.projection_map.empty()) {
        out.columns.reserve(input.columns.size());
        for (size_t c = 0u; c < input.columns.size(); ++c) {
            out.columns.push_back(
                GatherColumn(input.columns[c], d_ids.As<int32_t>(), surviving, false,
                             state.device_id));
        }
    } else {
        out.columns.reserve(node.projection_map.size());
        for (size_t i = 0u; i < node.projection_map.size(); ++i) {
            out.columns.push_back(GatherColumn(input.columns[node.projection_map[i]],
                                               d_ids.As<int32_t>(), surviving, false,
                                               state.device_id));
        }
    }
    return out;
}

DeviceTable ApplyUnaryOpsOnMorsel(ExecRuntimeState &state,
                                  const PrimitivesApiTable &papi,
                                  const std::vector<const ExecNode *> &ops_bottom_up,
                                  DeviceTable morsel) {
    for (size_t i = 0u; i < ops_bottom_up.size(); ++i) {
        const ExecNode &op = *ops_bottom_up[i];
        if (op.kind == ExecNodeKind::FILTER) {
            morsel = ApplyFilterNodeOnMorsel(state, papi, op, std::move(morsel));
        } else if (op.kind == ExecNodeKind::PROJECTION) {
            morsel = ExecuteProjectionNodeWithInput(state, op, std::move(morsel));
            EnsureHostTableUploadedToGpu(state, morsel);
            EnsureCompactedOnGpu(morsel, state.device_id);
        }
        if (morsel.row_count == 0ULL) {
            break;
        }
    }
    return morsel;
}

enum MorselAggDecompKind {
    MORSEL_AGG_COUNT_LIKE = 0,
    MORSEL_AGG_SUM = 1,
    MORSEL_AGG_MIN = 2,
    MORSEL_AGG_MAX = 3,
    MORSEL_AGG_AVG = 4,
};

struct MorselAggSpecInfo {
    MorselAggDecompKind kind;
    size_t partial_col_a;
    size_t partial_col_b;

    MorselAggSpecInfo() : kind(MORSEL_AGG_COUNT_LIKE), partial_col_a(0u), partial_col_b(0u) {}
};

bool AnalyzeMorselDecomposableAggs(const ExecNode &agg_node,
                                   std::vector<MorselAggSpecInfo> &infos_out) {
    infos_out.clear();
    if (agg_node.kind != ExecNodeKind::AGGREGATE || agg_node.has_extended_aggs ||
        agg_node.has_grouping_sets || agg_node.groups.size() > TENZZA_AGG_MAX_KEYS) {
        return false;
    }
    for (size_t k = 0u; k < agg_node.groups.size(); ++k) {
        if (!agg_node.groups[k] || agg_node.groups[k]->IsVolatile() ||
            agg_node.groups[k]->HasSubquery()) {
            return false;
        }
    }
    infos_out.reserve(agg_node.expressions.size());
    for (size_t a = 0u; a < agg_node.expressions.size(); ++a) {
        if (!agg_node.expressions[a] ||
            agg_node.expressions[a]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) {
            return false;
        }
        const BoundAggregateExpression &ba =
            agg_node.expressions[a]->Cast<BoundAggregateExpression>();
        if (ba.IsDistinct() || (ba.order_bys && !ba.order_bys->orders.empty()) ||
            ba.IsVolatile() || ba.HasSubquery()) {
            return false;
        }
        const std::string lname = StringUtil::Lower(ba.function.name);
        MorselAggSpecInfo info;
        if (lname == "count_star" || lname == "count") {
            info.kind = MORSEL_AGG_COUNT_LIKE;
        } else if (lname == "sum" || lname == "sum_no_overflow") {
            info.kind = MORSEL_AGG_SUM;
        } else if (lname == "min") {
            info.kind = MORSEL_AGG_MIN;
        } else if (lname == "max") {
            info.kind = MORSEL_AGG_MAX;
        } else if (lname == "avg" && ba.children.size() == 1u &&
                   ba.return_type.id() == LogicalTypeId::DOUBLE) {
            info.kind = MORSEL_AGG_AVG;
        } else {
            return false;
        }
        infos_out.push_back(info);
    }
    return true;
}

DeviceColumn ComputeAvgDivOnGpu(ExecRuntimeState &state,
                                const DeviceColumn &sum_f64,
                                const DeviceColumn &cnt_i64) {
    DeviceColumn cnt_f64 = CastColumnOnGpu(state, cnt_i64, LogicalType::DOUBLE);
    TenzzaExprProgramDesc prog;
    std::memset(&prog, 0, sizeof(prog));
    prog.num_instructions = 7u;
    prog.output_reg = 6u;
    prog.output_dtype = TENZZA_DTYPE_F64;
    prog.num_inputs = 2u;
    prog.max_live_regs = 7u;

    auto set_ins = [&](uint16_t pc, uint8_t op, uint8_t dst, uint8_t s0, uint8_t s1, uint8_t s2,
                       uint8_t dt) {
        prog.instructions[pc].opcode = op;
        prog.instructions[pc].dst_reg = dst;
        prog.instructions[pc].src0_reg = s0;
        prog.instructions[pc].src1_reg = s1;
        prog.instructions[pc].src2_reg = s2;
        prog.instructions[pc].result_type = dt;
    };
    const double d_zero = 0.0;
    const double d_one = 1.0;
    set_ins(0u, TENZZA_EOP_COLUMN, 0u, 0u, 0u, 0u, TENZZA_DTYPE_F64);
    set_ins(1u, TENZZA_EOP_COLUMN, 1u, 1u, 0u, 0u, TENZZA_DTYPE_F64);
    set_ins(2u, TENZZA_EOP_CONSTANT, 2u, 0u, 0u, 0u, TENZZA_DTYPE_F64);
    std::memcpy(&prog.instructions[2].imm_i64, &d_zero, sizeof(d_zero));
    set_ins(3u, TENZZA_EOP_CONSTANT, 3u, 0u, 0u, 0u, TENZZA_DTYPE_F64);
    std::memcpy(&prog.instructions[3].imm_i64, &d_one, sizeof(d_one));
    set_ins(4u, TENZZA_EOP_GREATER_THAN, 4u, 1u, 2u, 0u, TENZZA_DTYPE_BOOL);
    set_ins(5u, TENZZA_EOP_CASE_WHEN, 5u, 4u, 1u, 3u, TENZZA_DTYPE_F64);
    set_ins(6u, TENZZA_EOP_DIVIDE, 6u, 0u, 5u, 0u, TENZZA_DTYPE_F64);

    std::vector<const DeviceColumn *> ins;
    ins.push_back(&sum_f64);
    ins.push_back(&cnt_f64);
    return RunCompiledProgramOnGpu(state, prog, ins, LogicalType::DOUBLE);
}

} // namespace

uint64_t GetConfiguredMorselRows(ClientContext &context) {
    Value val;
    if (context.TryGetCurrentSetting("tenzza_morsel_rows", val) && !val.IsNull()) {
        const int64_t v = val.GetValue<int64_t>();
        if (v > 0LL) {
            return static_cast<uint64_t>(v);
        }
    }
    const char *env = std::getenv("TENZZA_MORSEL_ROWS");
    if (env != nullptr && env[0] != '\0') {
        char *end = nullptr;
        const unsigned long long parsed = std::strtoull(env, &end, 10);
        if (end != env && end != nullptr && *end == '\0' && parsed > 0ULL) {
            return static_cast<uint64_t>(parsed);
        }
    }
    return 0ULL;
}

bool TryExecuteMorselScanFilterProjPipeline(ExecRuntimeState &state,
                                            const ExecNode &root_node,
                                            DeviceTable &out_table) {
    if (!state.use_morsel_pipeline) {
        return false;
    }
    std::vector<const ExecNode *> ops_bottom_up;
    const ExecNode *leaf_scan = nullptr;
    if (!UnwindUnaryChainToSeqScan(root_node, ops_bottom_up, leaf_scan) || leaf_scan == nullptr) {
        return false;
    }

    const PrimitivesApiTable &papi = GetPrimitivesApi();
    uint64_t morsel_rows = 0ULL;
    uint32_t num_streams = 2u;
    if (!ResolveMorselPlan(state, papi, *leaf_scan, morsel_rows, num_streams)) {
        return false;
    }

    ScopedMorselRecursionGuard rec_guard(state);
    ScopedStreamRing ring(papi, state.device_id, num_streams);
    MorselScanStream stream(state, *leaf_scan, papi);
    stream.Init();

    std::vector<DeviceTable> outputs;
    uint32_t morsel_idx = 0u;
    DeviceTable morsel;
    while (stream.NextMorsel(morsel_rows, morsel)) {
        CheckMorselCancelled(state, papi);
        if (morsel.row_count > 0ULL && !ops_bottom_up.empty()) {
            morsel = ApplyUnaryOpsOnMorsel(state, papi, ops_bottom_up, std::move(morsel));
        }
        ring.RecordAndWait(morsel_idx % ring.NumStreams(), state.cancel_token_handle);
        if (morsel.row_count > 0ULL) {
            outputs.push_back(std::move(morsel));
        }
        morsel = DeviceTable();
        ++morsel_idx;
    }
    ring.SyncAll(state.cancel_token_handle);

    if (outputs.empty()) {
        out_table =
            MakeEmptyTableFromSchema(root_node.output_types, root_node.output_bindings,
                                     state.device_id);
        return true;
    }
    if (outputs.size() == 1u) {
        out_table = std::move(outputs[0]);
        out_table.bindings = root_node.output_bindings;
        return true;
    }
    out_table = ConcatDeviceTablesOnGpu(state, outputs, root_node.output_types,
                                        root_node.output_bindings);
    return true;
}

bool TryExecuteMorselAggregatePipeline(ExecRuntimeState &state,
                                       const ExecNode &agg_node,
                                       DeviceTable &out_table,
                                       const GroupedAggExecOptions *override_opts) {
    if (!state.use_morsel_pipeline || !state.forced_variant.empty()) {
        return false;
    }
    if (agg_node.kind != ExecNodeKind::AGGREGATE || agg_node.children.size() != 1u ||
        !agg_node.children[0]) {
        return false;
    }

    std::vector<MorselAggSpecInfo> infos;
    if (!AnalyzeMorselDecomposableAggs(agg_node, infos)) {
        return false;
    }

    std::vector<const ExecNode *> ops_bottom_up;
    const ExecNode *leaf_scan = nullptr;
    if (!UnwindUnaryChainToSeqScan(*agg_node.children[0], ops_bottom_up, leaf_scan) ||
        leaf_scan == nullptr) {
        return false;
    }

    const PrimitivesApiTable &papi = GetPrimitivesApi();
    uint64_t morsel_rows = 0ULL;
    uint32_t num_streams = 2u;
    if (!ResolveMorselPlan(state, papi, *leaf_scan, morsel_rows, num_streams)) {
        return false;
    }
    if (ReadExplicitMorselRowsOverride(state.exec_ctx.client) == 0ULL &&
        ShouldYieldMorselAggToDictLift(state, agg_node, ops_bottom_up, *leaf_scan,
                                       override_opts)) {
        return false;
    }

    const size_t num_keys = agg_node.groups.size();
    const size_t num_aggs = agg_node.expressions.size();

    // Build partial_node (per-morsel GPU agg) and merge_node (rolling/final GPU merge agg).
    ExecNode partial_node;
    partial_node.kind = ExecNodeKind::AGGREGATE;
    partial_node.has_agg_filters = agg_node.has_agg_filters;
    partial_node.groups.reserve(num_keys);
    for (size_t k = 0u; k < num_keys; ++k) {
        partial_node.groups.push_back(agg_node.groups[k]->Copy());
        partial_node.output_types.push_back(agg_node.output_types[k]);
        partial_node.output_bindings.push_back(ColumnBinding(0, k));
    }

    ExecNode merge_node;
    merge_node.kind = ExecNodeKind::AGGREGATE;
    merge_node.groups.reserve(num_keys);
    for (size_t k = 0u; k < num_keys; ++k) {
        merge_node.groups.push_back(
            make_uniq<BoundReferenceExpression>(agg_node.output_types[k], k));
        merge_node.output_types.push_back(agg_node.output_types[k]);
        merge_node.output_bindings.push_back(ColumnBinding(0, k));
    }

    size_t next_pcol = num_keys;
    std::vector<uint8_t> merge_cast_to_bigint;
    for (size_t a = 0u; a < num_aggs; ++a) {
        const BoundAggregateExpression &orig =
            agg_node.expressions[a]->Cast<BoundAggregateExpression>();
        MorselAggSpecInfo &info = infos[a];
        if (info.kind == MORSEL_AGG_AVG) {
            unique_ptr<Expression> psum_u = orig.Copy();
            BoundAggregateExpression &psum = psum_u->Cast<BoundAggregateExpression>();
            psum.function.name = "sum";
            psum.return_type = LogicalType::DOUBLE;
            if (psum.children[0]->return_type.id() != LogicalTypeId::DOUBLE) {
                psum.children[0] = BoundCastExpression::AddCastToType(
                    state.exec_ctx.client, std::move(psum.children[0]), LogicalType::DOUBLE);
            }
            info.partial_col_a = next_pcol++;
            partial_node.expressions.push_back(std::move(psum_u));
            partial_node.output_types.push_back(LogicalType::DOUBLE);
            partial_node.output_bindings.push_back(ColumnBinding(0, info.partial_col_a));

            unique_ptr<Expression> pcnt_u = orig.Copy();
            BoundAggregateExpression &pcnt = pcnt_u->Cast<BoundAggregateExpression>();
            pcnt.function.name = "count";
            pcnt.return_type = LogicalType::BIGINT;
            info.partial_col_b = next_pcol++;
            partial_node.expressions.push_back(std::move(pcnt_u));
            partial_node.output_types.push_back(LogicalType::BIGINT);
            partial_node.output_bindings.push_back(ColumnBinding(0, info.partial_col_b));

            unique_ptr<Expression> msum_u = orig.Copy();
            BoundAggregateExpression &msum = msum_u->Cast<BoundAggregateExpression>();
            msum.function.name = "sum";
            msum.return_type = LogicalType::DOUBLE;
            msum.filter.reset();
            msum.children.clear();
            msum.children.push_back(
                make_uniq<BoundReferenceExpression>(LogicalType::DOUBLE, info.partial_col_a));
            merge_node.expressions.push_back(std::move(msum_u));
            merge_node.output_types.push_back(LogicalType::DOUBLE);
            merge_node.output_bindings.push_back(ColumnBinding(0, info.partial_col_a));
            merge_cast_to_bigint.push_back(0u);

            unique_ptr<Expression> mcnt_u = orig.Copy();
            BoundAggregateExpression &mcnt = mcnt_u->Cast<BoundAggregateExpression>();
            mcnt.function.name = "sum";
            mcnt.return_type = LogicalType::HUGEINT;
            mcnt.filter.reset();
            mcnt.children.clear();
            mcnt.children.push_back(
                make_uniq<BoundReferenceExpression>(LogicalType::BIGINT, info.partial_col_b));
            merge_node.expressions.push_back(std::move(mcnt_u));
            merge_node.output_types.push_back(LogicalType::HUGEINT);
            merge_node.output_bindings.push_back(ColumnBinding(0, info.partial_col_b));
            merge_cast_to_bigint.push_back(1u);
        } else {
            info.partial_col_a = next_pcol++;
            partial_node.expressions.push_back(orig.Copy());
            partial_node.output_types.push_back(orig.return_type);
            partial_node.output_bindings.push_back(ColumnBinding(0, info.partial_col_a));

            unique_ptr<Expression> m_u = orig.Copy();
            BoundAggregateExpression &m = m_u->Cast<BoundAggregateExpression>();
            m.filter.reset();
            m.children.clear();
            m.children.push_back(
                make_uniq<BoundReferenceExpression>(orig.return_type, info.partial_col_a));
            if (info.kind == MORSEL_AGG_COUNT_LIKE) {
                m.function.name = "sum";
                m.return_type = LogicalType::HUGEINT;
                merge_node.output_types.push_back(LogicalType::HUGEINT);
                merge_cast_to_bigint.push_back(1u);
            } else if (info.kind == MORSEL_AGG_SUM) {
                m.function.name = "sum";
                m.return_type = orig.return_type;
                merge_node.output_types.push_back(orig.return_type);
                merge_cast_to_bigint.push_back(0u);
            } else if (info.kind == MORSEL_AGG_MIN) {
                m.function.name = "min";
                m.return_type = orig.return_type;
                merge_node.output_types.push_back(orig.return_type);
                merge_cast_to_bigint.push_back(0u);
            } else {
                m.function.name = "max";
                m.return_type = orig.return_type;
                merge_node.output_types.push_back(orig.return_type);
                merge_cast_to_bigint.push_back(0u);
            }
            merge_node.expressions.push_back(std::move(m_u));
            merge_node.output_bindings.push_back(ColumnBinding(0, info.partial_col_a));
        }
    }

    auto normalize_merged = [&](DeviceTable &merged) {
        for (size_t i = 0u; i < merge_cast_to_bigint.size(); ++i) {
            if (merge_cast_to_bigint[i] != 0u) {
                const size_t col_i = num_keys + i;
                merged.columns[col_i] =
                    CastColumnOnGpu(state, merged.columns[col_i], LogicalType::BIGINT);
            }
        }
        merged.bindings = partial_node.output_bindings;
    };

    ScopedMorselRecursionGuard rec_guard(state);
    ScopedStreamRing ring(papi, state.device_id, num_streams);
    MorselScanStream stream(state, *leaf_scan, papi);
    stream.Init();

    std::vector<DeviceTable> partials;
    uint64_t partial_rows_acc = 0ULL;
    uint32_t morsel_idx = 0u;
    DeviceTable morsel;

    while (stream.NextMorsel(morsel_rows, morsel)) {
        CheckMorselCancelled(state, papi);
        if (morsel.row_count > 0ULL && !ops_bottom_up.empty()) {
            morsel = ApplyUnaryOpsOnMorsel(state, papi, ops_bottom_up, std::move(morsel));
        }
        if (morsel.row_count > 0ULL) {
            DeviceTable p_tbl = ExecuteAggregateNodeOnTable(state, partial_node, std::move(morsel));
            if (p_tbl.row_count > 0ULL) {
                partial_rows_acc += p_tbl.row_count;
                partials.push_back(std::move(p_tbl));
            }
        }
        morsel = DeviceTable();
        ring.RecordAndWait(morsel_idx % ring.NumStreams(), state.cancel_token_handle);
        ++morsel_idx;

        // Rolling merge keeps active partial state bounded for 1B-row streaming workloads.
        if (partials.size() >= kRollingMergeBatchCount ||
            (partials.size() >= 2u && partial_rows_acc >= morsel_rows)) {
            DeviceTable cat = ConcatDeviceTablesOnGpu(
                state, partials, partial_node.output_types, partial_node.output_bindings);
            partials.clear();
            DeviceTable compacted = ExecuteAggregateNodeOnTable(state, merge_node, std::move(cat));
            normalize_merged(compacted);
            partial_rows_acc = compacted.row_count;
            partials.push_back(std::move(compacted));
        }
    }
    ring.SyncAll(state.cancel_token_handle);

    if (partials.empty()) {
        if (num_keys > 0u ||
            (override_opts != nullptr && override_opts->has_limit &&
             (override_opts->limit_k == 0ULL || override_opts->offset_m >= 1ULL))) {
            out_table =
                MakeEmptyTableFromSchema(agg_node.output_types, agg_node.output_bindings,
                                         state.device_id);
            return true;
        }
        // Ungrouped aggregate over 0 surviving rows: produce exact SQL 1-row empty defaults.
        DeviceTable empty_in = MakeEmptyTableFromSchema(
            agg_node.children[0]->output_types, agg_node.children[0]->output_bindings,
            state.device_id);
        out_table = ExecuteAggregateNodeOnTable(state, agg_node, std::move(empty_in));
        return true;
    }

    DeviceTable merged;
    if (partials.size() == 1u) {
        merged = std::move(partials[0]);
    } else {
        DeviceTable cat = ConcatDeviceTablesOnGpu(
            state, partials, partial_node.output_types, partial_node.output_bindings);
        partials.clear();
        merged = ExecuteAggregateNodeOnTable(state, merge_node, std::move(cat));
        normalize_merged(merged);
    }

    DeviceTable final_tbl;
    final_tbl.row_count = merged.row_count;
    final_tbl.device_id = state.device_id;
    final_tbl.bindings = agg_node.output_bindings;
    final_tbl.columns.reserve(num_keys + num_aggs);
    for (size_t k = 0u; k < num_keys; ++k) {
        final_tbl.columns.push_back(std::move(merged.columns[k]));
    }
    for (size_t a = 0u; a < num_aggs; ++a) {
        const MorselAggSpecInfo &info = infos[a];
        if (info.kind == MORSEL_AGG_AVG) {
            final_tbl.columns.push_back(ComputeAvgDivOnGpu(
                state, merged.columns[info.partial_col_a], merged.columns[info.partial_col_b]));
        } else {
            final_tbl.columns.push_back(std::move(merged.columns[info.partial_col_a]));
        }
    }

    if (override_opts != nullptr && override_opts->has_limit) {
        const uint64_t off_m = override_opts->offset_m;
        const uint64_t lim_k = override_opts->limit_k;
        if (lim_k == 0ULL || off_m >= final_tbl.row_count) {
            out_table = MakeEmptyTableFromSchema(agg_node.output_types, agg_node.output_bindings,
                                                 state.device_id);
            return true;
        }
        if (override_opts->order_by_agg_idx < num_aggs) {
            const size_t ord_col = num_keys + static_cast<size_t>(override_opts->order_by_agg_idx);
            const bool has_sec_tb =
                ((override_opts->sec_tiebreak_flags & 0x01u) != 0u) &&
                (static_cast<size_t>(override_opts->sec_tiebreak_key_idx) < num_keys);
            DeviceTable sort_key_tbl;
            sort_key_tbl.row_count = final_tbl.row_count;
            sort_key_tbl.device_id = state.device_id;
            sort_key_tbl.columns.push_back(ShareColumn(final_tbl.columns[ord_col]));
            if (has_sec_tb) {
                sort_key_tbl.columns.push_back(
                    ShareColumn(final_tbl.columns[override_opts->sec_tiebreak_key_idx]));
            }
            std::vector<TenzzaColumnView> key_views;
            const TenzzaTableDesc key_desc =
                BuildSortOrKeyTableDescFlexSafe(sort_key_tbl, state.device_id, key_views);

            TenzzaSortKeySpec ks[2];
            std::memset(ks, 0, sizeof(ks));
            ks[0].col_idx = 0u;
            ks[0].order_flags =
                (override_opts->order_desc ? TENZZA_ORDER_DESC : TENZZA_ORDER_ASC) |
                TENZZA_ORDER_NULLS_LAST;
            if (has_sec_tb) {
                ks[1].col_idx = 1u;
                ks[1].order_flags =
                    (((override_opts->sec_tiebreak_flags & 0x02u) != 0u) ? TENZZA_ORDER_DESC
                                                                         : TENZZA_ORDER_ASC) |
                    (((override_opts->sec_tiebreak_flags & 0x04u) != 0u) ? TENZZA_ORDER_NULLS_FIRST
                                                                         : TENZZA_ORDER_NULLS_LAST);
            }

            TenzzaSortPlanDesc splan;
            std::memset(&splan, 0, sizeof(splan));
            splan.num_keys = has_sec_tb ? 2u : 1u;
            splan.stable_tiebreak = 1u;
            splan.has_limit = 1u;
            splan.limit_k = lim_k;
            splan.offset_m = off_m;
            splan.keys = ks;

            const uint64_t out_cap = std::min<uint64_t>(lim_k, final_tbl.row_count - off_m);
            DeviceBuffer d_order_ids(out_cap * sizeof(uint32_t), state.device_id);
            uint64_t out_cnt = 0ULL;
            DispatchSortMultiKey(key_desc, splan, d_order_ids.As<uint32_t>(), &out_cnt,
                                 state.device_id);
            state.RecordKernelLaunch(1ULL);
            final_tbl = GatherTable(final_tbl, d_order_ids.As<int32_t>(), out_cnt, false,
                                    state.device_id);
        } else {
            const uint64_t take = std::min<uint64_t>(lim_k, final_tbl.row_count - off_m);
            final_tbl = SliceTable(final_tbl, off_m, take, state.device_id);
        }
    }

    out_table = std::move(final_tbl);
    return true;
}

} // namespace tenzza
} // namespace duckdb
