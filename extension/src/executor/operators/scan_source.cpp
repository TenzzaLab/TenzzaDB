// SPDX-License-Identifier: Apache-2.0
// Unified Push-Based GPU Scan Source & Linear Scan/Filter/Projection Execution (Slice S-4C2).
// Consolidates the 6 scan bridges (RESIDENT_STORE, DIRECT_LAKEHOUSE, DUCKDB_MVCC_STREAM,
// CHUNK_GET, EXPRESSION_GET, DUMMY_SCAN/EMPTY_RESULT), enforces SC-18b minimalist MVCC
// visibility (`CheckTableMvccForResidentCache`), preserves SC-11 1-Morsel Natural Degeneration
// (`MorselMode::WholeResident`), and drives RowGroup-aligned 2M..8M streaming over per-query
// `PipelineStreamContext` (`StreamRing`) with `AqeOverflowRetry` + 65,536-row overflow floor.
// Strict -std=c++11; ZERO optimizer/ includes; ZERO stream-0 syncs; ZERO global mutable statics.

#include "executor/operators/scan_source.hpp"

#include "abi/column_bridge.hpp"
#include "abi/engine_loader.hpp"
#include "abi/ops_dispatch.hpp"
#include "abi/primitives_loader.hpp"
#include "common/error_and_cancel.hpp"
#include "executor/aqe_runtime.hpp"
#include "executor/chunked_varchar_ops.hpp"
#include "executor/dag_cte_cache.hpp"
#include "executor/direct_storage_gpu_scan.hpp"
#include "executor/explain_analyze.hpp"
#include "executor/expr_eval.hpp"
#include "executor/fragment_executor.hpp"
#include "executor/join_runtime_aqe.hpp"
#include "executor/morsel_executor.hpp"
#include "executor/operators/fused_stage_op.hpp"
#include "executor/ops_agg_ext.hpp"
#include "executor/ops_chunked_filter_proj.hpp"
#include "executor/ops_join_sip.hpp"
#include "executor/ops_pruner_helpers.hpp"
#include "executor/ops_window_ext.hpp"
#include "plan/func_alias_canonical.hpp"
#include "planner/column_type.hpp"
#include "storage/duckdb_storage_stats.hpp"
#include "storage/gpu_column_store_loader_internal.hpp"
#include "storage/row_group_pruner.hpp"
#include "storage/table_cache_invalidation.hpp"
#include "storage/tzdb_duck_bridge.hpp"
#include "storage/tzdb_store.hpp"
#include "storage/tzdb_table_function.hpp"
#include "tenzza_storage_api.h"
#include "tenzza_types.h"

#include "duckdb/catalog/catalog_entry/duck_table_entry.hpp"
#include "duckdb/common/allocator.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/common/exception/conversion_exception.hpp"
#include "duckdb/common/types/column/column_data_collection.hpp"
#include "duckdb/common/types/data_chunk.hpp"
#include "duckdb/execution/expression_executor.hpp"
#include "duckdb/function/table/table_scan.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/planner/expression/bound_cast_expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"
#include "duckdb/storage/data_table.hpp"
#include "duckdb/storage/table/scan_state.hpp"
#include "duckdb/transaction/duck_transaction.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace duckdb {
namespace tenzza {

using namespace ops_detail;

namespace ops_detail {
const std::vector<uint8_t> *SwapFilterColEncHintsTls(const std::vector<uint8_t> *next);
} // namespace ops_detail

namespace {

static const uint64_t kDefaultStreamingMorselRows = 1966080ULL; // 16 * 122,880 RGs (~2M)
static const uint64_t kOverflowFloorRows = 65536ULL;
static const uint64_t kOverflowAlignRows = 64ULL;
static const size_t kMaxLinearUnaryDepth = 8u;

enum StoreFilterColEnc : uint8_t {
    STORE_FENC_UNKNOWN = 0u,
    STORE_FENC_FIXED_CONST_RLE = 1u,
    STORE_FENC_FIXED_BITPACKED = 2u,
    STORE_FENC_FIXED_FLAT = 3u,
    STORE_FENC_VARCHAR_DICT = 4u,
    STORE_FENC_VARCHAR_RAW_FSST = 5u
};

class ScopedStoreFilterEncHints {
public:
    explicit ScopedStoreFilterEncHints(const std::vector<uint8_t> *hints)
        : prev_(ops_detail::SwapFilterColEncHintsTls(hints)) {}
    ~ScopedStoreFilterEncHints() { ops_detail::SwapFilterColEncHintsTls(prev_); }
private:
    ScopedStoreFilterEncHints(const ScopedStoreFilterEncHints &) = delete;
    ScopedStoreFilterEncHints &operator=(const ScopedStoreFilterEncHints &) = delete;
    const std::vector<uint8_t> *prev_;
};

class ScopedScanMorselRecursionGuard {
public:
    explicit ScopedScanMorselRecursionGuard(ExecRuntimeState &state)
        : state_(state), prev_morsel_(state.use_morsel_pipeline), prev_dag_(state.dag_cte_cache) {
        state_.use_morsel_pipeline = false;
        state_.dag_cte_cache = nullptr;
    }
    ~ScopedScanMorselRecursionGuard() {
        state_.use_morsel_pipeline = prev_morsel_;
        state_.dag_cte_cache = prev_dag_;
    }
private:
    ScopedScanMorselRecursionGuard(const ScopedScanMorselRecursionGuard &) = delete;
    ScopedScanMorselRecursionGuard &operator=(const ScopedScanMorselRecursionGuard &) = delete;
    ExecRuntimeState &state_;
    bool prev_morsel_;
    DagCteCache *prev_dag_;
};

class ScopedStreamSyncFirstGuard {
public:
    explicit ScopedStreamSyncFirstGuard(PipelineStreamContext &ctx) : ctx_(ctx) {}
    ~ScopedStreamSyncFirstGuard() { ctx_.SyncAllNoThrow(); }
private:
    ScopedStreamSyncFirstGuard(const ScopedStreamSyncFirstGuard &) = delete;
    ScopedStreamSyncFirstGuard &operator=(const ScopedStreamSyncFirstGuard &) = delete;
    PipelineStreamContext &ctx_;
};

bool IsZeroRowTzdbCompanionShell(ExecRuntimeState &state, const ExecNode &scan_node) {
#ifdef TENZZA_PACKED_VARCHAR_130
    if (scan_node.kind != ExecNodeKind::SEQ_SCAN || !scan_node.bind_data) { return false; }
    if (!IsTableFunctionName(scan_node.table_function, "seq_scan")) { return false; }
    TableScanBindData &bind = scan_node.bind_data->Cast<TableScanBindData>();
    if (!bind.table.IsDuckTable()) { return false; }
    DuckTableEntry &dt = bind.table.Cast<DuckTableEntry>();
    if (dt.GetStorage().GetTotalRows() != 0ULL) { return false; }
    StoreScanSource ssrc;
    return scan_source_detail::ResolveStoreScanSourceCore(state, scan_node, ssrc) && ssrc.tz != nullptr;
#else
    (void)state; (void)scan_node;
    return false;
#endif
}

void CheckScanCancelled(const ExecRuntimeState &state, const PrimitivesApiTable &papi) {
    CheckQueryCancelled(state.exec_ctx.client);
    if (state.cancel_token_handle != 0ULL && papi.cancel_token_is_cancelled != nullptr &&
        papi.cancel_token_is_cancelled(state.cancel_token_handle) != 0) {
        throw InterruptException();
    }
}

DeviceTable MakeEmptyNodeTable(const ExecNode &node, int32_t dev) {
    return MakeEmptyTableFromSchema(node.output_types, node.output_bindings, dev);
}

uint64_t SelectNonzeroU32OnGpu(ExecRuntimeState &state, const uint8_t *d_bool,
                               const uint64_t *d_bits, uint64_t total_rows, uint64_t alloc_cap,
                               DeviceBuffer &d_ids_out, const char *tag) {
    const uint64_t cap = (alloc_cap > 0ULL && alloc_cap <= total_rows)
                             ? alloc_cap
                             : std::max<uint64_t>(1ULL, total_rows);
    d_ids_out.Allocate(cap * sizeof(uint32_t), state.device_id);
    uint64_t surv = 0ULL;
    const int32_t rc = GetPrimitivesApi().select_nonzero(
        d_bool, d_bits, total_rows, d_ids_out.As<uint32_t>(), &surv, state.device_id);
    if (rc == TENZZA_PRIM_ERR_CANCELLED) { throw InterruptException(); }
    CheckPrimStatus(rc, tag);
    state.RecordKernelLaunch(1ULL);
    if (surv == 0ULL) { d_ids_out.Reset(); }
    return surv;
}

uint64_t SelectBoolPredU32OnGpu(ExecRuntimeState &state, const DeviceColumn &pred,
                                uint64_t total_rows, uint64_t alloc_cap, DeviceBuffer &d_ids_out,
                                const char *tag) {
    return SelectNonzeroU32OnGpu(state, pred.data.As<uint8_t>(),
                                 pred.has_nulls ? pred.valid_bits.As<uint64_t>() : nullptr,
                                 total_rows, alloc_cap, d_ids_out, tag);
}

bool ScatterRowIdsToBoolMaskOnGpu(ExecRuntimeState &state, const DeviceBuffer &d_ids,
                                  uint64_t surv, uint64_t total_rows, DeviceColumn &bool_out) {
    DeviceColumn all_true =
        MakeConstantColumnOnGpu(Value::BOOLEAN(true), LogicalType::BOOLEAN, surv, state.device_id);
    if (!TryScatterBoolMaskOnGpu(all_true, d_ids.As<uint32_t>(), surv, total_rows, state.device_id,
                                 bool_out)) {
        bool_out = DeviceColumn();
        return false;
    }
    state.RecordKernelLaunch(1ULL);
    return true;
}

void ClearFilterBitmaskMeta(DeviceTable &tbl) {
    tbl.has_filter_bitmask = false;
    tbl.filter_bitmask.Reset();
    tbl.has_filter_surviving_count = false;
    tbl.filter_surviving_count = 0ULL;
    tbl.filter_surviving_row_ids.Reset();
}

void AttachLazyBitmaskMeta(DeviceTable &tbl, DeviceBuffer &&bits, uint64_t surv,
                           DeviceBuffer *opt_ids) {
    tbl.filter_bitmask = std::move(bits);
    tbl.has_filter_bitmask = true;
    tbl.has_filter_surviving_count = true;
    tbl.filter_surviving_count = surv;
    if (opt_ids != nullptr && !opt_ids->Empty() &&
        opt_ids->SizeBytes() <= kMaxCachedFilterRowIdsBytes &&
        surv * sizeof(uint32_t) <= opt_ids->SizeBytes()) {
        tbl.filter_surviving_row_ids = std::move(*opt_ids);
    } else {
        tbl.filter_surviving_row_ids.Reset();
    }
}

bool ResolveDirectInputCol(const DeviceTable &in, const Expression &e, idx_t &col_idx_out) {
    const ExpressionClass cls = e.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COLUMN_REF) {
        const BoundColumnRefExpression &cr = e.Cast<BoundColumnRefExpression>();
        return in.FindColumnByBinding(cr.binding, col_idx_out) &&
               col_idx_out < in.columns.size() &&
               in.columns[col_idx_out].logical_type == cr.return_type;
    }
    if (cls == ExpressionClass::BOUND_REF) {
        const BoundReferenceExpression &br = e.Cast<BoundReferenceExpression>();
        col_idx_out = br.index;
        return col_idx_out < in.columns.size() &&
               in.columns[col_idx_out].logical_type == br.return_type;
    }
    return false;
}

uint32_t EstimateNodeBytesPerRow(const ExecNode &scan_node) {
    uint32_t bpr = 0u;
    for (size_t i = 0u; i < scan_node.output_types.size(); ++i) {
        TenzzaDType dt = TENZZA_DTYPE_I64;
        bpr += TryMapLogicalTypeToBridgeDType(scan_node.output_types[i], dt)
                   ? ((dt == TENZZA_DTYPE_VARCHAR) ? 32u : static_cast<uint32_t>(DTypeElementBytes(dt)))
                   : 8u;
    }
    return std::max<uint32_t>(8u, std::min<uint32_t>(1024u, bpr));
}

bool HasExplicitTightVramBudget(const PrimitivesApiTable &papi, DeviceId device_id) {
    const char *env_b = std::getenv("TENZZA_VRAM_BUDGET_MB");
    if (!env_b || env_b[0] == '\0') { return false; }
    if (papi.mem_arbitrator_stats == nullptr) { return false; }
    TenzzaMemoryArbitratorStats st;
    std::memset(&st, 0, sizeof(st));
    return papi.mem_arbitrator_stats(static_cast<int32_t>(device_id), &st) == TENZZA_PRIM_OK &&
           st.effective_budget_bytes > 0ULL && st.total_vram_bytes > 0ULL &&
           st.effective_budget_bytes < st.total_vram_bytes / 2ULL;
}

GpuVramBudgetExceeded MakeTypedVramBudgetExceeded(DeviceId device_id, const std::string &raw) {
    uint64_t budget = 0ULL, live = 0ULL;
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    if (papi.mem_arbitrator_stats != nullptr) {
        TenzzaMemoryArbitratorStats st;
        std::memset(&st, 0, sizeof(st));
        if (papi.mem_arbitrator_stats(static_cast<int32_t>(device_id), &st) == TENZZA_PRIM_OK) {
            budget = st.effective_budget_bytes;
            live = st.store_live_bytes + st.query_live_bytes + st.scratch_live_bytes;
        }
    }
    return GpuVramBudgetExceeded(std::max<uint64_t>(live + 1ULL, budget + 1ULL), budget,
                                 raw.empty() ? "GpuVramBudgetExceeded / GPU_VRAM_OOM"
                                             : ("GpuVramBudgetExceeded / GPU_VRAM_OOM: " + raw));
}

DeviceTable ApplyFilterProjectionMap(DeviceTable &src, const ExecNode &node, DeviceId device_id) {
    if (node.projection_map.empty()) {
        src.bindings = node.output_bindings;
        return std::move(src);
    }
    DeviceTable out;
    out.row_count = src.row_count;
    out.device_id = static_cast<int32_t>(device_id);
    out.bindings = node.output_bindings;
    if (src.has_filter_bitmask) {
        const bool had_cnt = src.has_filter_surviving_count;
        AttachLazyBitmaskMeta(out, std::move(src.filter_bitmask),
                              had_cnt ? src.filter_surviving_count : src.row_count,
                              &src.filter_surviving_row_ids);
        out.has_filter_surviving_count = had_cnt;
        ClearFilterBitmaskMeta(src);
    }
    out.columns.reserve(node.projection_map.size());
    for (size_t i = 0u; i < node.projection_map.size(); ++i) {
        out.columns.push_back(std::move(src.columns[node.projection_map[i]]));
    }
    return out;
}

bool ExprCanTrapOnDeadRow(const Expression &cur, int depth) {
    if (depth > 32) { return true; }
    const ExpressionClass cls = cur.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_FUNCTION &&
        CanonicalFuncName(cur.Cast<BoundFunctionExpression>()) == "error") { return true; }
    if (cls == ExpressionClass::BOUND_CAST) {
        const BoundCastExpression &ce = cur.Cast<BoundCastExpression>();
        if (!ce.try_cast && ce.child && ce.child->return_type.id() == LogicalTypeId::VARCHAR &&
            ce.return_type.id() != LogicalTypeId::VARCHAR) { return true; }
    }
    bool traps = false;
    ExpressionIterator::EnumerateChildren(cur, [&](const Expression &child) {
        if (!traps && ExprCanTrapOnDeadRow(child, depth + 1)) { traps = true; }
    });
    return traps;
}

uint64_t ComputeTableScopeKey(const DeviceTable &tbl) {
    uint64_t h = 0xCBF29CE484222325ULL;
    auto mix = [&](uint64_t v) { h = (h ^ v) * 0x100000001B3ULL; };
    mix(tbl.row_count);
    mix(tbl.columns.size());
    mix(tbl.has_filter_bitmask ? 1ULL : 0ULL);
    if (tbl.has_filter_bitmask) {
        mix(tbl.filter_bitmask.AllocId());
        mix(tbl.has_filter_surviving_count ? tbl.filter_surviving_count : 0ULL);
    }
    for (size_t c = 0u; c < tbl.columns.size(); ++c) {
        const DeviceColumn &col = tbl.columns[c];
        mix(static_cast<uint64_t>(col.storage_kind));
        if (col.IsStoreRef()) {
            mix(col.ref_table_hash); mix(col.ref_col_idx); mix(col.indexed_row_ids.AllocId());
        } else {
            mix(col.data.AllocId()); mix(col.offsets.AllocId()); mix(col.lengths.AllocId());
        }
        mix(col.dict_codes.AllocId());
        mix(col.valid_bits.AllocId());
        if (col.valid_bits.Empty() && col.borrowed_valid_bits != nullptr) {
            mix(reinterpret_cast<uintptr_t>(col.borrowed_valid_bits));
        }
        if (c < tbl.bindings.size()) { mix(PackBindingKey(tbl.bindings[c])); }
    }
    return (h == 0ULL) ? 1ULL : h;
}

void ConvertDeviceTableToGpuMorsel(DeviceTable &&tbl, uint64_t morsel_id, uint64_t row_offset,
                                   DeviceId device_id, TenzzaStream stream, uint32_t stream_slot,
                                   bool is_single_resident, GpuMorsel &morsel_out) {
    morsel_out = GpuMorsel();
    morsel_out.morsel_id = morsel_id;
    morsel_out.device_id = device_id;
    morsel_out.stream = stream;
    morsel_out.stream_slot = stream_slot;
    morsel_out.row_offset = row_offset;
    morsel_out.row_count = tbl.row_count;
    morsel_out.is_single_resident_morsel = is_single_resident;
    morsel_out.bindings = std::move(tbl.bindings);
    morsel_out.columns.reserve(tbl.columns.size());
    for (size_t c = 0u; c < tbl.columns.size(); ++c) {
        ColumnSlice sl;
        sl.column = std::move(tbl.columns[c]);
        sl.row_count = tbl.row_count;
        sl.device_id = device_id;
        morsel_out.columns.push_back(std::move(sl));
    }
    if (tbl.has_filter_bitmask && !tbl.filter_bitmask.Empty()) {
        morsel_out.filter_bitmask =
            StreamScopedDeviceBuf(std::move(tbl.filter_bitmask), 0ULL, stream_slot, 0ULL, device_id);
        morsel_out.has_filter_bitmask = true;
        morsel_out.surviving_rows =
            tbl.has_filter_surviving_count ? tbl.filter_surviving_count : tbl.row_count;
    } else {
        morsel_out.surviving_rows = tbl.row_count;
    }
    if (!tbl.filter_surviving_row_ids.Empty()) {
        morsel_out.row_ids = StreamScopedDeviceBuf(std::move(tbl.filter_surviving_row_ids), 0ULL,
                                                   stream_slot, 0ULL, device_id);
        morsel_out.has_row_ids = true;
    }
}

#ifdef TENZZA_PACKED_VARCHAR_130
void SetTzdbMeta(const TzdbTableHandle &tz) {
    SetStorageBackend("tzdb");
    SetStorageIoTransport(IoTransportKindToName(tz.transport_kind()));
}

bool IsTzdbDictInnerCodec(uint8_t c) {
    return c == TZDB_INNER_VARCHAR_SORTED_FC_DICT || c == TZDB_INNER_VARCHAR_DICT_SUBSTREAM ||
           c == TZDB_INNER_DICT_BP || c == TZDB_INNER_DICT_BYTE_SPLIT;
}

bool IsStoreColResident(const StoreScanSource &src, const StoreColSpec &sp,
                        const std::unordered_map<uint32_t, DeviceColumn> *refs_opt,
                        TenzzaColumnStorageKind *sk_out = nullptr) {
    if (refs_opt != nullptr && refs_opt->find(sp.cidx) != refs_opt->end()) { return true; }
    if (!src.store) { return false; }
    const TenzzaColKey key{src.table_hash, src.total_rows, sp.cidx, 0u};
    TenzzaColumnStorageKind sk = TENZZA_STORAGE_FLAT;
    if (!MapStoreLayoutToStorageKind(src.store->has_col(key), sp.is_varchar, sk)) { return false; }
    if (sk_out != nullptr) { *sk_out = sk; }
    return true;
}

uint8_t ClassifyTzdbFilterColEncoding(const TzdbTableHandle &tz, const StoreColSpec &sp) {
    if (sp.is_row_id || sp.cidx >= tz.num_cols() || tz.rg_count() == 0u) { return STORE_FENC_UNKNOWN; }
    const uint32_t sample_rgs = std::min<uint32_t>(tz.rg_count(), 16u);
    uint32_t nonempty = 0u, dict_rgs = 0u, const_rle = 0u, bitpacked = 0u;
    for (uint32_t rg = 0u; rg < sample_rgs; ++rg) {
        const TzdbChunkDesc &cd = tz.chunk(sp.cidx, rg);
        if (cd.row_count == 0u) { continue; }
        ++nonempty;
        if (sp.is_varchar) {
            if (cd.validity_mode == TZDB_VAL_ALL_NULL || cd.inner_codec == TZDB_INNER_CONSTANT ||
                IsTzdbDictInnerCodec(cd.inner_codec)) { ++dict_rgs; }
        } else if (cd.validity_mode == TZDB_VAL_ALL_NULL || cd.inner_codec == TZDB_INNER_CONSTANT ||
                   cd.inner_codec == TZDB_INNER_RLE) {
            ++const_rle;
        } else if (cd.inner_codec == TZDB_INNER_BYTE_SPLIT || cd.inner_codec == TZDB_INNER_FOR_BP ||
                   cd.inner_codec == TZDB_INNER_DELTA_FOR_BP || IsTzdbDictInnerCodec(cd.inner_codec)) {
            ++bitpacked;
        }
    }
    if (nonempty == 0u) { return STORE_FENC_UNKNOWN; }
    if (sp.is_varchar) {
        return (dict_rgs == nonempty) ? STORE_FENC_VARCHAR_DICT : STORE_FENC_VARCHAR_RAW_FSST;
    }
    if (const_rle == nonempty) { return STORE_FENC_FIXED_CONST_RLE; }
    return (const_rle + bitpacked == nonempty) ? STORE_FENC_FIXED_BITPACKED : STORE_FENC_FIXED_FLAT;
}

bool BuildStoreTableFromRefs(const StoreScanSource &src, const std::vector<StoreColSpec> &specs,
                             const vector<ColumnBinding> &bindings,
                             const std::vector<uint8_t> &active_mask,
                             const std::unordered_map<uint32_t, DeviceColumn> &refs, int32_t dev,
                             DeviceTable &tbl_out) {
    tbl_out = DeviceTable();
    tbl_out.row_count = src.total_rows;
    tbl_out.device_id = dev;
    tbl_out.bindings = bindings;
    tbl_out.columns.resize(specs.size());
    for (size_t i = 0u; i < specs.size(); ++i) {
        if (active_mask[i] == 0u) {
            tbl_out.columns[i].logical_type = specs[i].logical_type;
            tbl_out.columns[i].dtype = specs[i].dtype;
            tbl_out.columns[i].row_count = src.total_rows;
            tbl_out.columns[i].device_id = dev;
            continue;
        }
        auto rit = refs.find(specs[i].cidx);
        if (rit == refs.end()) { return false; }
        DeviceColumn c = ShareColumn(rit->second);
        c.logical_type = specs[i].logical_type;
        tbl_out.columns[i] = std::move(c);
    }
    return true;
}

bool BuildTzdbZoneMapSelection(ExecRuntimeState &state, const StoreScanSource &src,
                               const std::vector<StoreColSpec> &filter_specs,
                               const vector<ColumnBinding> &filter_bindings,
                               const vector<unique_ptr<Expression>> &all_preds,
                               DeviceBuffer &d_zm_ids, DeviceBuffer &d_zm_bits, uint64_t &zm_surv,
                               bool &has_zm_ids, bool &has_zm_bits, bool &all_pruned_out) {
    all_pruned_out = false;
    RowGroupPruneResult pr;
    if (!src.tz || !TryPruneTzdbRowGroupsFromGpuPreds(*src.tz, filter_specs, filter_bindings,
                                                      all_preds, pr)) {
        return false;
    }
    if (pr.pruned_rgs > 0u) { AddStorageRgPruned(static_cast<int64_t>(pr.pruned_rgs)); }
    if (pr.surviving.empty()) {
        SetTzdbMeta(*src.tz);
        all_pruned_out = true;
        return true;
    }
    if (pr.pruned_rgs == 0u || pr.surviving_rows == 0ULL || src.total_rows < 262144ULL ||
        src.total_rows > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
        return false;
    }
    std::vector<std::pair<uint64_t, uint64_t>> spans;
    for (size_t i = 0u; i < pr.surviving.size(); ++i) {
        const uint64_t rs = pr.surviving[i].row_start, rc = pr.surviving[i].row_count;
        if (!spans.empty() && spans.back().first + spans.back().second == rs) {
            spans.back().second += rc;
        } else {
            spans.push_back(std::make_pair(rs, rc));
        }
    }
    const bool compact_ok =
        !spans.empty() && spans.size() <= 4u && pr.surviving_rows * 4ULL < src.total_rows * 3ULL;
    const bool multi_ok =
        spans.size() > 4u && pr.surviving_rows * 4ULL < src.total_rows && pr.surviving_rows <= 16000000ULL;
    if (spans.size() == 1u &&
        (pr.surviving_rows * 2ULL < src.total_rows || pr.surviving_rows <= 16000000ULL)) {
        d_zm_ids = MakeArangeI32OnGpu(static_cast<int64_t>(spans[0].first), spans[0].second,
                                      state.device_id);
        state.RecordKernelLaunch(1ULL);
        zm_surv = spans[0].second;
        has_zm_ids = true;
    } else if ((compact_ok && pr.surviving_rows <= 16000000ULL) || multi_ok) {
        const PrimitivesApiTable &papi = GetPrimitivesApi();
        if (papi.fill_spans_u32 != nullptr) {
            std::vector<uint32_t> hs(spans.size()), ho(spans.size()), hl(spans.size());
            uint64_t run = 0ULL;
            for (size_t s = 0u; s < spans.size(); ++s) {
                hs[s] = static_cast<uint32_t>(spans[s].first);
                ho[s] = static_cast<uint32_t>(run);
                hl[s] = static_cast<uint32_t>(spans[s].second);
                run += spans[s].second;
            }
            if (run > 0ULL) {
                d_zm_ids.Allocate(run * sizeof(uint32_t), state.device_id);
                CheckPrimStatus(papi.fill_spans_u32(&hs[0], &ho[0], &hl[0],
                                                    static_cast<uint32_t>(spans.size()), run,
                                                    d_zm_ids.As<uint32_t>(), state.device_id),
                                "StoreScanZM:fill_spans_u32");
                state.RecordKernelLaunch(1ULL);
                zm_surv = run;
                has_zm_ids = true;
            }
        }
    } else if (compact_ok) {
        d_zm_bits = pruner_helpers::BuildCompactSpanBitmaskOnGpu(spans, src.total_rows, state.device_id);
        zm_surv = pr.surviving_rows;
        has_zm_bits = !d_zm_bits.Empty();
    }
    return has_zm_ids || has_zm_bits;
}
#endif // TENZZA_PACKED_VARCHAR_130

} // namespace

// ============================================================================
// GpuScanSourceDesc & GpuScanSource Implementation
// ============================================================================

GpuScanSourceDesc BuildGpuScanSourceDesc(ExecRuntimeState &state, const ExecNode &scan_node,
                                         const PhysicalNodePlan *plan_opt) {
    GpuScanSourceDesc desc;
    const PhysicalNodePlan *eff_plan = (plan_opt != nullptr) ? plan_opt : &scan_node.phys_plan;
    desc.allow_sip_bloom = (state.EffectiveExecutionTier() == ExecutionTier::Tier2Spec) &&
                           (eff_plan == nullptr || eff_plan->use_sip_bloom);
    desc.pushed_filter_count = static_cast<uint32_t>(
        scan_node.expressions.size() +
        (scan_node.table_filters ? scan_node.table_filters->filters.size() : 0u));
    for (size_t i = 0u; i < scan_node.column_ids.size(); ++i) {
        if (!scan_node.column_ids[i].IsVirtualColumn()) {
            desc.projected_col_indices.push_back(scan_node.column_ids[i].GetPrimaryIndex());
        }
    }
    switch (scan_node.kind) {
    case ExecNodeKind::EMPTY_RESULT: desc.source_kind = GpuScanSourceKind::EMPTY_RESULT; return desc;
    case ExecNodeKind::DUMMY_SCAN:
        desc.source_kind = GpuScanSourceKind::DUMMY_SCAN; desc.initial_morsel_rows = 1ULL; return desc;
    case ExecNodeKind::CHUNK_GET:
        desc.source_kind = GpuScanSourceKind::CHUNK_GET;
        desc.initial_morsel_rows =
            scan_node.inline_collection ? static_cast<uint64_t>(scan_node.inline_collection->Count()) : 0ULL;
        return desc;
    case ExecNodeKind::EXPRESSION_GET:
        desc.source_kind = GpuScanSourceKind::EXPRESSION_GET;
        desc.initial_morsel_rows = scan_node.expression_rows.size();
        return desc;
    case ExecNodeKind::DIRECT_STORAGE_SCAN:
        desc.source_kind = GpuScanSourceKind::DIRECT_LAKEHOUSE; return desc;
    case ExecNodeKind::SEQ_SCAN: break;
    default: desc.source_kind = GpuScanSourceKind::DUCKDB_MVCC_STREAM; return desc;
    }

    bool is_resident = false;
    uint64_t resident_rows = 0ULL;
#ifdef TENZZA_PACKED_VARCHAR_130
    StoreScanSource ssrc;
    if (scan_source_detail::ResolveStoreScanSourceCore(state, scan_node, ssrc)) {
        desc.mvcc_status = TableMvccCacheStatus::CLEAN_COMMITTED;
        desc.committed_epoch = ssrc.table_hash;
        is_resident = true;
        resident_rows = ssrc.total_rows;
    }
#endif
    desc.source_kind =
        is_resident ? GpuScanSourceKind::RESIDENT_STORE : GpuScanSourceKind::DUCKDB_MVCC_STREAM;
    if (is_resident && !state.use_morsel_pipeline &&
        scan_source_detail::ReadConfiguredMorselRows(state.exec_ctx.client) == 0ULL &&
        !HasExplicitTightVramBudget(GetPrimitivesApi(), static_cast<DeviceId>(state.device_id))) {
        desc.morsel_mode = MorselMode::WholeResident;
        desc.initial_morsel_rows = resident_rows;
        desc.num_streams = 2u;
        return desc;
    }
    MorselMode mode = MorselMode::WholeResident;
    uint64_t mrows = 0ULL;
    uint32_t nstreams = 2u;
    if (scan_source_detail::ResolveUnifiedMorselPlan(state, scan_node, mode, mrows, nstreams)) {
        desc.morsel_mode = mode;
        desc.initial_morsel_rows = mrows;
    }
    desc.num_streams = nstreams;
    return desc;
}

GpuScanSource::GpuScanSource(ExecRuntimeState &state, const ExecNode &scan_node,
                             const ExecNode *stacked_filter_opt, const PhysicalNodePlan *plan_opt,
                             bool allow_lazy_varchar_mask)
    : state_(state), node_(scan_node), stacked_filter_opt_(stacked_filter_opt), plan_opt_(plan_opt),
      allow_lazy_varchar_mask_(allow_lazy_varchar_mask),
      desc_(BuildGpuScanSourceDesc(state, scan_node, plan_opt)), next_morsel_id_(0ULL),
      emitted_rows_(0ULL), initialized_(false), eof_(false),
      mvcc_pushdown_proj_(scan_node.table_function.projection_pushdown),
      has_cached_whole_table_(false), cached_slice_offset_(0ULL) {}

GpuScanSource::~GpuScanSource() {}

void GpuScanSource::InitDuckDbMvccStream() {
    if (initialized_) { return; }
    initialized_ = true;
    mvcc_pushdown_proj_ = node_.table_function.projection_pushdown;
    mvcc_scan_types_.clear();
    mvcc_scan_bindings_.clear();
    if (!mvcc_pushdown_proj_) {
        mvcc_scan_types_ = node_.scan_returned_types;
    } else if (!node_.projection_ids.empty()) {
        for (size_t i = 0u; i < node_.projection_ids.size(); ++i) {
            const ColumnIndex &ci = node_.column_ids[node_.projection_ids[i]];
            mvcc_scan_types_.push_back(
                ci.IsVirtualColumn()
                    ? ((i < node_.output_types.size()) ? node_.output_types[i] : LogicalType::BIGINT)
                    : node_.scan_returned_types[ci.GetPrimaryIndex()]);
        }
    } else {
        mvcc_scan_types_ = node_.output_types;
    }
    if (mvcc_scan_types_.size() == node_.output_bindings.size()) {
        mvcc_scan_bindings_ = node_.output_bindings;
    } else {
        for (idx_t c = 0; c < mvcc_scan_types_.size(); ++c) {
            mvcc_scan_bindings_.push_back(ColumnBinding(node_.table_index, c));
        }
    }
    vector<idx_t> proj_for_init = mvcc_pushdown_proj_ ? node_.projection_ids : vector<idx_t>();
    TableFunctionInitInput init_input(node_.bind_data.get(), node_.column_ids, proj_for_init,
                                      node_.table_filters.get());
    if (node_.table_function.init_global) {
        mvcc_global_state_ = node_.table_function.init_global(state_.exec_ctx.client, init_input);
    }
    if (node_.table_function.init_local) {
        mvcc_local_state_ =
            node_.table_function.init_local(state_.exec_ctx, init_input, mvcc_global_state_.get());
    }
    if (!mvcc_scan_types_.empty()) {
        mvcc_scan_chunk_.Initialize(Allocator::Get(state_.exec_ctx.client), mvcc_scan_types_);
    }
}

bool GpuScanSource::NextDuckDbMvccMorsel(DeviceId device_id, uint64_t target_morsel_rows,
                                         DeviceTable &table_out) {
    if (eof_) { return false; }
    if (!node_.table_function.function) {
        throw NotImplementedException("TableFunction without scan function is unsupported");
    }
    InitDuckDbMvccStream();
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    const uint64_t limit_rows =
        (target_morsel_rows > 0ULL) ? target_morsel_rows : std::numeric_limits<uint64_t>::max();
    TableFunctionInput tf_input(node_.bind_data.get(), mvcc_local_state_.get(),
                                mvcc_global_state_.get());
    uint64_t acc_rows = 0ULL;
    uint32_t iters = 0u;
    unique_ptr<ColumnDataCollection> batch;
    ColumnDataAppendState append_state;
    if (!mvcc_scan_types_.empty()) {
        batch = make_uniq<ColumnDataCollection>(state_.exec_ctx.client, mvcc_scan_types_);
        batch->InitializeAppend(append_state);
    }
    while (acc_rows < limit_rows) {
        if ((iters++ & 15u) == 0u) { CheckScanCancelled(state_, papi); }
        mvcc_scan_chunk_.Reset();
        node_.table_function.function(state_.exec_ctx.client, tf_input, mvcc_scan_chunk_);
        if (mvcc_scan_chunk_.size() == 0) { eof_ = true; break; }
        if (batch) { batch->Append(append_state, mvcc_scan_chunk_); }
        acc_rows += static_cast<uint64_t>(mvcc_scan_chunk_.size());
    }
    if (acc_rows == 0ULL) { return false; }
    const int32_t dev = static_cast<int32_t>(device_id);
    if (!batch) {
        table_out = DeviceTable();
        table_out.row_count = acc_rows;
        table_out.device_id = dev;
        table_out.bindings = node_.output_bindings;
        return true;
    }
    DeviceTable table;
    {
        ScopedGpuProfileSpan h2d_span(state_.profiler, TENZZA_PROF_SPAN_H2D);
        table = UploadCollectionToTable(*batch, mvcc_scan_bindings_, dev);
    }
    if (!node_.expressions.empty() && table.row_count > 0ULL) {
        DeviceColumn pred = EvaluateConjunctionOnGpu(state_, table, node_.expressions,
                                                     ExprLoweringSite::WHERE_FILTER);
        if (pred.IsStoreRef()) { EnsureFlatOnGpu(pred, dev); }
        DeviceBuffer d_ids;
        const uint64_t out_n = SelectBoolPredU32OnGpu(state_, pred, table.row_count, table.row_count,
                                                      d_ids, "GpuScanSource:select_nonzero");
        table = GatherTable(table, d_ids.As<int32_t>(), out_n, false, dev);
    }
    if (!mvcc_pushdown_proj_) {
        DeviceTable projected;
        projected.row_count = table.row_count;
        projected.device_id = dev;
        projected.bindings = node_.output_bindings;
        for (size_t i = 0u; i < node_.column_ids.size(); ++i) {
            projected.columns.push_back(ShareColumn(table.columns[node_.column_ids[i].GetPrimaryIndex()]));
        }
        table_out = std::move(projected);
        return true;
    }
    if (table.columns.size() > node_.output_bindings.size()) {
        table.columns.resize(node_.output_bindings.size());
        table.bindings = node_.output_bindings;
    }
    table_out = std::move(table);
    return true;
}

bool GpuScanSource::NextSingleShotTable(DeviceId device_id, DeviceTable &table_out,
                                        bool &is_resident_out) {
    is_resident_out = false;
    const int32_t dev = static_cast<int32_t>(device_id);
    switch (desc_.source_kind) {
    case GpuScanSourceKind::EMPTY_RESULT:
        table_out = MakeEmptyNodeTable(node_, dev); is_resident_out = true; return true;
    case GpuScanSourceKind::DUMMY_SCAN: {
        DeviceTable tbl;
        tbl.row_count = 1ULL; tbl.device_id = dev; tbl.bindings = node_.output_bindings;
        for (size_t i = 0u; i < node_.output_types.size(); ++i) {
            const LogicalType &lt = node_.output_types[i];
            Value v = (lt.id() == LogicalTypeId::BOOLEAN) ? Value::BOOLEAN(false)
                      : (lt.id() == LogicalTypeId::VARCHAR) ? Value("")
                      : (lt.id() == LogicalTypeId::INTEGER) ? Value::INTEGER(0) : Value(lt);
            tbl.columns.push_back(MakeConstantColumnOnGpu(v, lt, 1ULL, dev));
        }
        table_out = std::move(tbl); is_resident_out = true; return true;
    }
    case GpuScanSourceKind::CHUNK_GET:
        if (!node_.inline_collection) {
            table_out = MakeEmptyNodeTable(node_, dev);
        } else {
            ScopedGpuProfileSpan h2d_span(state_.profiler, TENZZA_PROF_SPAN_H2D);
            table_out = UploadCollectionToTable(*node_.inline_collection, node_.output_bindings, dev);
        }
        is_resident_out = true; return true;
    case GpuScanSourceKind::EXPRESSION_GET: {
        uint64_t reps = 1ULL;
        if (!node_.children.empty()) {
            DeviceTable ch = ExecuteExecNode(state_, *node_.children[0]);
            if (!IsHostBackedTable(ch)) { EnsureCompactedOnGpu(ch, dev); }
            reps = ch.row_count;
            if (reps == 0ULL) { table_out = MakeEmptyNodeTable(node_, dev); is_resident_out = true; return true; }
        }
        ColumnDataCollection coll(state_.exec_ctx.client, node_.output_types);
        ColumnDataAppendState append_state;
        coll.InitializeAppend(append_state);
        DataChunk dummy_in, row_out;
        dummy_in.SetCardinality(1);
        row_out.Initialize(Allocator::Get(state_.exec_ctx.client), node_.output_types);
        for (uint64_t rep = 0ULL; rep < reps; ++rep) {
            for (size_t r = 0u; r < node_.expression_rows.size(); ++r) {
                ExpressionExecutor executor(state_.exec_ctx.client);
                for (size_t c = 0u; c < node_.expression_rows[r].size(); ++c) {
                    CheckNonBinaryCollationOrThrow(*node_.expression_rows[r][c]);
                    executor.AddExpression(*node_.expression_rows[r][c]);
                }
                row_out.Reset(); executor.Execute(dummy_in, row_out); coll.Append(append_state, row_out);
            }
        }
        {
            ScopedGpuProfileSpan h2d_span(state_.profiler, TENZZA_PROF_SPAN_H2D);
            table_out = UploadCollectionToTable(coll, node_.output_bindings, dev);
        }
        is_resident_out = true; return true;
    }
    case GpuScanSourceKind::DIRECT_LAKEHOUSE: {
        DeviceTable gpu_tbl;
        DirectStorageScanTelemetry tel;
        std::string err;
        if (ScanDirectExternalStorageToDeviceTable(state_, node_, gpu_tbl, &tel, &err)) {
            table_out = std::move(gpu_tbl); is_resident_out = true; return true;
        }
        vector<LogicalType> out_types =
            node_.direct_storage.output_types.empty() ? node_.output_types : node_.direct_storage.output_types;
        ColumnDataCollection scanned(state_.exec_ctx.client, out_types);
        if (!ScanDirectExternalStorage(state_.exec_ctx.client, node_.direct_storage, scanned, tel, err)) {
            throw NotImplementedException("Direct storage GPU scan failed: " + err);
        }
        state_.stats.storage_backend = tel.backend;
        state_.RecordKernelLaunch(
            (tel.used_gpu_codec && tel.gpu_decompressed_pages > 0ULL) ? tel.gpu_decompressed_pages : 1ULL);
        state_.RecordVariant("scan.compressed_fixed", "point_select_fixed");
        if (out_types.empty()) {
            table_out = DeviceTable(); table_out.row_count = tel.rows_emitted;
            table_out.device_id = dev; table_out.bindings = node_.output_bindings;
        } else {
            ScopedGpuProfileSpan h2d_span(state_.profiler, TENZZA_PROF_SPAN_H2D);
            table_out = UploadCollectionToTable(scanned, node_.output_bindings, dev);
        }
        is_resident_out = true; return true;
    }
    case GpuScanSourceKind::RESIDENT_STORE: {
#ifdef TENZZA_PACKED_VARCHAR_130
        if (scan_source_detail::TryExecuteStoreScanOrFilterCore(
                state_, node_, stacked_filter_opt_, table_out, allow_lazy_varchar_mask_)) {
            is_resident_out = true; return true;
        }
        StoreScanSource fb_src;
        if (stacked_filter_opt_ == nullptr &&
            scan_source_detail::ResolveStoreScanSourceCore(state_, node_, fb_src) &&
            fb_src.dt != nullptr && !fb_src.tz) {
            for (size_t ci = 0u; ci < node_.column_ids.size(); ++ci) {
                if (!node_.column_ids[ci].IsVirtualColumn()) { AddStorageRgScanFallback(1); break; }
            }
        }
#endif
        desc_.source_kind = GpuScanSourceKind::DUCKDB_MVCC_STREAM;
        return false;
    }
    default: return false;
    }
}

bool GpuScanSource::NextDeviceTableMorsel(DeviceId device_id, TenzzaStream /*stream*/,
                                          uint32_t /*stream_slot*/, uint64_t target_morsel_rows,
                                          DeviceTable &table_out, bool &is_single_resident_out) {
    is_single_resident_out = false;
    if (eof_) { return false; }
    if (has_cached_whole_table_) {
        const uint64_t rem = (cached_slice_offset_ < cached_whole_table_.row_count)
                                 ? (cached_whole_table_.row_count - cached_slice_offset_) : 0ULL;
        if (rem == 0ULL) {
            cached_whole_table_ = DeviceTable(); has_cached_whole_table_ = false; eof_ = true; return false;
        }
        const uint64_t step = (target_morsel_rows > 0ULL) ? std::min<uint64_t>(rem, target_morsel_rows) : rem;
        table_out = SliceTable(cached_whole_table_, cached_slice_offset_, step, static_cast<int32_t>(device_id));
        cached_slice_offset_ += step;
        emitted_rows_ += table_out.row_count;
        ++next_morsel_id_;
        if (cached_slice_offset_ >= cached_whole_table_.row_count) {
            cached_whole_table_ = DeviceTable(); has_cached_whole_table_ = false; eof_ = true;
        }
        return true;
    }
    const bool force_tzdb_single_shot =
        (desc_.source_kind == GpuScanSourceKind::RESIDENT_STORE &&
         IsZeroRowTzdbCompanionShell(state_, node_));
    if (desc_.source_kind != GpuScanSourceKind::DUCKDB_MVCC_STREAM &&
        (desc_.morsel_mode == MorselMode::WholeResident ||
         desc_.source_kind != GpuScanSourceKind::RESIDENT_STORE ||
         force_tzdb_single_shot)) {
        DeviceTable whole;
        bool is_res = false;
        if (NextSingleShotTable(device_id, whole, is_res)) {
            if ((desc_.morsel_mode == MorselMode::WholeResident && !force_tzdb_single_shot) ||
                target_morsel_rows == 0ULL ||
                whole.row_count <= target_morsel_rows || whole.has_filter_bitmask ||
                IsHostBackedTable(whole)) {
                table_out = std::move(whole); is_single_resident_out = is_res;
                emitted_rows_ += table_out.row_count; ++next_morsel_id_; eof_ = true; return true;
            }
            cached_whole_table_ = std::move(whole); has_cached_whole_table_ = true; cached_slice_offset_ = 0ULL;
            return NextDeviceTableMorsel(device_id, nullptr, 0u, target_morsel_rows, table_out,
                                         is_single_resident_out);
        }
    }
    const uint64_t eff_target =
        (desc_.morsel_mode == MorselMode::WholeResident && target_morsel_rows == 0ULL)
            ? 0ULL
            : ((target_morsel_rows > 0ULL) ? target_morsel_rows
                                           : ((desc_.initial_morsel_rows > 0ULL) ? desc_.initial_morsel_rows
                                                                                 : kDefaultStreamingMorselRows));
    DeviceTable mvcc_tbl;
    if (!NextDuckDbMvccMorsel(device_id, eff_target, mvcc_tbl)) {
        eof_ = true;
        if (next_morsel_id_ == 0ULL) {
            table_out = MakeEmptyNodeTable(node_, static_cast<int32_t>(device_id));
            ++next_morsel_id_; return true;
        }
        return false;
    }
    if (stacked_filter_opt_ != nullptr && mvcc_tbl.row_count > 0ULL) {
        mvcc_tbl = scan_source_detail::ApplyFilterNodeOnMorselCore(state_, *stacked_filter_opt_,
                                                                   std::move(mvcc_tbl));
    }
    table_out = std::move(mvcc_tbl);
    emitted_rows_ += table_out.row_count;
    ++next_morsel_id_;
    return true;
}

bool GpuScanSource::NextMorsel(DeviceId device_id, TenzzaStream stream, uint32_t stream_slot,
                               uint64_t target_morsel_rows, GpuMorsel &morsel_out) {
    const uint64_t off_before = emitted_rows_, mid = next_morsel_id_;
    DeviceTable tbl;
    bool is_single_res = false;
    if (!NextDeviceTableMorsel(device_id, stream, stream_slot, target_morsel_rows, tbl,
                               is_single_res)) {
        return false;
    }
    ConvertDeviceTableToGpuMorsel(std::move(tbl), mid, off_before, device_id, stream, stream_slot,
                                  is_single_res, morsel_out);
    return true;
}

// ============================================================================
// Consolidated scan_source_detail Implementation
// ============================================================================

namespace scan_source_detail {

uint64_t ReadConfiguredMorselRows(const ClientContext &client) {
    Value setting_val;
    if (client.TryGetCurrentSetting("tenzza_morsel_rows", setting_val) && !setting_val.IsNull()) {
        const int64_t v = setting_val.GetValue<int64_t>();
        if (v > 0LL) { return static_cast<uint64_t>(v); }
    }
    if (const char *env_val = std::getenv("TENZZA_MORSEL_ROWS")) {
        if (env_val[0] != '\0') {
            char *end = nullptr;
            const unsigned long long parsed = std::strtoull(env_val, &end, 10);
            if (end && end != env_val && *end == '\0' && parsed > 0ULL) {
                return static_cast<uint64_t>(parsed);
            }
        }
    }
    return 0ULL;
}

bool ResolveUnifiedMorselPlan(ExecRuntimeState &state, const ExecNode &scan_node,
                              MorselMode &mode_out, uint64_t &morsel_rows_out,
                              uint32_t &num_streams_out) {
    mode_out = MorselMode::WholeResident;
    morsel_rows_out = 0ULL;
    num_streams_out = 2u;
    if (IsZeroRowTzdbCompanionShell(state, scan_node)) {
        return false;
    }
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    const uint64_t explicit_override = ReadConfiguredMorselRows(state.exec_ctx.client);
    const bool explicit_target = (explicit_override > 0ULL);
    if (!explicit_target && !state.use_morsel_pipeline) {
        return false;
    }
    bool is_store_resident = false;
#ifdef TENZZA_PACKED_VARCHAR_130
    if (!explicit_target) {
        StoreScanSource src;
        if (ResolveStoreScanSourceCore(state, scan_node, src)) {
            is_store_resident = true;
            if (!HasExplicitTightVramBudget(papi, static_cast<DeviceId>(state.device_id))) {
                morsel_rows_out = src.total_rows;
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
        if (papi.morsel_plan_compute(state.device_id, est_rows, EstimateNodeBytesPerRow(scan_node),
                                     is_store_resident ? 1u : 0u, explicit_target ? 1u : 0u,
                                     &plan) == TENZZA_PRIM_OK) {
            if (plan.num_streams >= 2u && plan.num_streams <= 3u) { num_streams_out = plan.num_streams; }
            if (!explicit_target && plan.adaptive_resident_fast_path != 0u) {
                morsel_rows_out = est_rows; return false;
            }
            if (!explicit_target && plan.morsel_rows > 0ULL) {
                mode_out = MorselMode::StreamingRowGroup; morsel_rows_out = plan.morsel_rows; return true;
            }
        }
    }
    const uint64_t chosen = explicit_target ? explicit_override : state.morsel_rows;
    if (chosen > 0ULL && (explicit_target || state.use_morsel_pipeline)) {
        mode_out = MorselMode::StreamingRowGroup; morsel_rows_out = chosen; return true;
    }
    return false;
}

bool UnwindLinearScanFilterProjChain(const ExecNode &start_node,
                                     std::vector<const ExecNode *> &ops_bottom_up,
                                     const ExecNode *&leaf_scan_out) {
    ops_bottom_up.clear();
    leaf_scan_out = nullptr;
    std::vector<const ExecNode *> top_down;
    const ExecNode *cur = &start_node;
    while (cur != nullptr && top_down.size() <= kMaxLinearUnaryDepth) {
        if (cur->kind == ExecNodeKind::SEQ_SCAN || cur->kind == ExecNodeKind::DIRECT_STORAGE_SCAN ||
            cur->kind == ExecNodeKind::CHUNK_GET || cur->kind == ExecNodeKind::EXPRESSION_GET ||
            cur->kind == ExecNodeKind::DUMMY_SCAN || cur->kind == ExecNodeKind::EMPTY_RESULT) {
            if (cur->kind == ExecNodeKind::SEQ_SCAN && !cur->table_function.function) { return false; }
            leaf_scan_out = cur;
            ops_bottom_up.assign(top_down.rbegin(), top_down.rend());
            return true;
        }
        if ((cur->kind == ExecNodeKind::FILTER && !cur->has_qualify_topk) ||
            (cur->kind == ExecNodeKind::PROJECTION && !cur->is_scalar_subquery_error_guard)) {
            if (cur->children.size() != 1u || !cur->children[0]) { return false; }
            for (size_t i = 0u; i < cur->expressions.size(); ++i) {
                if (!cur->expressions[i] || cur->expressions[i]->IsVolatile() ||
                    cur->expressions[i]->HasSubquery()) { return false; }
            }
            top_down.push_back(cur);
            cur = cur->children[0].get();
            continue;
        }
        return false;
    }
    return false;
}

DeviceTable ApplyFilterNodeOnMorselCore(ExecRuntimeState &state, const ExecNode &node,
                                        DeviceTable input) {
    EnsureHostTableUploadedToGpu(state, input);
    const DeviceId dev = static_cast<DeviceId>(state.device_id);
    if (input.row_count == 0ULL) { return MakeEmptyNodeTable(node, state.device_id); }
    if (node.expressions.empty()) { return ApplyFilterProjectionMap(input, node, dev); }

    vector<unique_ptr<Expression>> pruned_preds;
    {
        std::unordered_map<uint64_t, uint64_t> bind_to_slot;
        std::vector<uint64_t> slot_to_key(input.columns.size(), 0ULL);
        std::unordered_set<uint64_t> all_valid;
        for (size_t c = 0u; c < input.columns.size(); ++c) {
            slot_to_key[c] = c;
            if (c < input.bindings.size()) { bind_to_slot[PackBindingKey(input.bindings[c])] = c; }
            if (!input.columns[c].IsStoreRef() && !input.columns[c].has_nulls) { all_valid.insert(c); }
        }
        for (size_t i = 0u; i < node.expressions.size(); ++i) {
            if (node.expressions[i]) { pruned_preds.push_back(node.expressions[i]->Copy()); }
        }
        PruneRedundantIsNotNullPreds(pruned_preds, bind_to_slot, slot_to_key, all_valid);
        if (pruned_preds.empty()) { return ApplyFilterProjectionMap(input, node, dev); }
    }
    if (input.has_filter_bitmask) {
        for (size_t i = 0u; i < pruned_preds.size(); ++i) {
            if (pruned_preds[i] && ExprContainsErrorFunction(*pruned_preds[i])) {
                EnsureCompactedOnGpu(input, state.device_id); break;
            }
        }
        if (input.row_count == 0ULL) { return MakeEmptyNodeTable(node, state.device_id); }
    }

    bool any_store_ref = false, any_varchar_ref = false;
    const size_t check_n = node.projection_map.empty() ? input.columns.size() : node.projection_map.size();
    for (size_t i = 0u; i < check_n; ++i) {
        const DeviceColumn &col =
            node.projection_map.empty() ? input.columns[i] : input.columns[node.projection_map[i]];
        if (col.IsStoreRef()) {
            any_store_ref = true;
            any_varchar_ref = any_varchar_ref || (col.dtype == TENZZA_DTYPE_VARCHAR);
        }
    }

    DeviceBuffer d_row_ids, combined_bits;
    bool have_row_ids = false, have_combined_bits = false, handled = false;
    uint64_t surviving = 0ULL;
    DeviceColumn pred;
    const bool try_popcnt = (any_store_ref || any_varchar_ref) && input.row_count >= 262144ULL;

    auto resolve_bits = [&](const char *tag) {
        have_combined_bits = true;
        if (!try_popcnt || !TryCountBitmaskSetBitsOnGpu(state, combined_bits, input.row_count, surviving)) {
            surviving = SelectNonzeroU32OnGpu(state, nullptr, combined_bits.As<uint64_t>(),
                                              input.row_count, input.row_count, d_row_ids, tag);
            have_row_ids = true;
        }
    };
    auto intersect_and_resolve = [&](DeviceBuffer &&bits, const char *tag) {
        if (input.has_filter_bitmask) {
            combined_bits = IntersectBitmasksOnGpu(input.filter_bitmask, bits, input.row_count, state.device_id);
            state.RecordKernelLaunch(1ULL);
        } else {
            combined_bits = std::move(bits);
        }
        resolve_bits(tag);
    };

    DeviceBuffer direct_bits;
    if (TryEvalDirect2ColVarcharCmpBitmaskOnGpu(state, input, pruned_preds, direct_bits)) {
        handled = true;
        intersect_and_resolve(std::move(direct_bits), "ExecuteFilterNode:select_direct_vcmp");
    }
    if (!handled) {
        std::vector<uint64_t> col_est(input.columns.size(), 0ULL);
        for (size_t c = 0u; c < input.columns.size(); ++c) {
            const DeviceColumn &col = input.columns[c];
            col_est[c] = (col.dtype == TENZZA_DTYPE_VARCHAR)
                             ? (col.IsStoreRef() ? 1073741824ULL : (col.byte_count + col.row_count * 8ULL))
                             : (col.row_count * DTypeElementBytes(col.dtype));
        }
        const bool cached_ids_ok =
            input.has_filter_bitmask && input.has_filter_surviving_count &&
            !input.filter_surviving_row_ids.Empty() && input.filter_surviving_count <= input.row_count &&
            input.filter_surviving_count * sizeof(uint32_t) <= input.filter_surviving_row_ids.SizeBytes();
        CostOrderedConjResult co = TryEvalCostOrderedConjunctionOnGpu(
            state, input, pruned_preds, ExprLoweringSite::WHERE_FILTER, col_est, nullptr, 0ULL,
            input.has_filter_bitmask ? &input.filter_bitmask : nullptr,
            input.has_filter_surviving_count, input.filter_surviving_count,
            cached_ids_ok ? &input.filter_surviving_row_ids : nullptr, false);
        if (co.handled) {
            handled = true;
            if (co.is_row_ids) {
                surviving = co.surviving; d_row_ids = std::move(co.d_row_ids); have_row_ids = true;
                if (surviving == 0ULL) { return MakeEmptyNodeTable(node, state.device_id); }
                if (surviving == input.row_count) {
                    ClearFilterBitmaskMeta(input); return ApplyFilterProjectionMap(input, node, dev);
                }
                if ((any_store_ref && surviving > input.row_count / 4ULL) ||
                    (any_varchar_ref && surviving > kMaxDirectRowIdsCompactVarcharRows)) {
                    DeviceColumn scattered;
                    if (ScatterRowIdsToBoolMaskOnGpu(state, d_row_ids, surviving, input.row_count, scattered)) {
                        combined_bits = PackBoolColumnToBitmaskOnGpu(scattered, state.device_id);
                        state.RecordKernelLaunch(1ULL); have_combined_bits = true;
                    }
                }
            } else {
                combined_bits = std::move(co.bitmask); have_combined_bits = true;
                if (co.has_surviving) { surviving = co.surviving; }
                else { resolve_bits("ExecuteFilterNode:select_co"); }
            }
        }
    }
    if (!handled) {
        if (TryEvalSingleVNativeEmptyPredListToBitmask(state, input, pruned_preds, direct_bits)) {
            intersect_and_resolve(std::move(direct_bits), "ExecuteFilterNode:select_direct_empty");
        } else if (TryEvalChunkedVarcharFilterToBitmask(state, input, pruned_preds, direct_bits)) {
            combined_bits = std::move(direct_bits);
            resolve_bits("ExecuteFilterNode:select_chunked");
        } else {
            const bool single_utf8 = (pruned_preds.size() == 1u && pruned_preds[0] != nullptr);
            if (!(single_utf8 && TryEvalUtf8WildcardLikeOnGpu(state, input, *pruned_preds[0],
                                                              ExprLoweringSite::WHERE_FILTER, pred))) {
                auto eval_conj = [&]() {
                    pred = EvaluateConjunctionOnGpu(state, input, pruned_preds, ExprLoweringSite::WHERE_FILTER);
                };
                if (!input.has_filter_bitmask) {
                    eval_conj();
                } else {
                    try { eval_conj(); }
                    catch (const OutOfRangeException &) {
                        EnsureCompactedOnGpu(input, state.device_id);
                        if (input.row_count == 0ULL) { return MakeEmptyNodeTable(node, state.device_id); }
                        eval_conj();
                    } catch (const ConversionException &) {
                        EnsureCompactedOnGpu(input, state.device_id);
                        if (input.row_count == 0ULL) { return MakeEmptyNodeTable(node, state.device_id); }
                        eval_conj();
                    }
                }
            }
            if (pred.IsStoreRef()) { EnsureFlatOnGpu(pred, state.device_id); }
            if (input.has_filter_bitmask) {
                combined_bits = PackAndIntersectBoolWithBitmaskOnGpu(state, pred, input.filter_bitmask);
                resolve_bits("ExecuteFilterNode:select_masked");
            } else if (try_popcnt) {
                combined_bits = PackBoolColumnToBitmaskOnGpu(pred, state.device_id);
                state.RecordKernelLaunch(1ULL);
                resolve_bits("ExecuteFilterNode:select_packed");
            } else {
                surviving = SelectBoolPredU32OnGpu(state, pred, input.row_count, input.row_count,
                                                   d_row_ids, "ExecuteFilterNode:select_nonzero");
                have_row_ids = true;
            }
        }
    }

    if (surviving == 0ULL) { return MakeEmptyNodeTable(node, state.device_id); }
    if (surviving == input.row_count) {
        ClearFilterBitmaskMeta(input); return ApplyFilterProjectionMap(input, node, dev);
    }
    const bool has_mask =
        have_combined_bits || (pred.row_count == input.row_count && pred.dtype == TENZZA_DTYPE_BOOL);
    const uint64_t v_min = have_row_ids ? kMaxDirectRowIdsCompactVarcharRows : kLazyVarcharBitmaskMinRows;
    if (has_mask && ((any_store_ref && surviving > input.row_count / 4ULL) ||
                     (any_varchar_ref && surviving > v_min))) {
        if (!have_combined_bits) {
            combined_bits = PackBoolColumnToBitmaskOnGpu(pred, state.device_id);
            state.RecordKernelLaunch(1ULL);
        }
        AttachLazyBitmaskMeta(input, std::move(combined_bits), surviving,
                              have_row_ids ? &d_row_ids : nullptr);
        return ApplyFilterProjectionMap(input, node, dev);
    }
    if (!have_row_ids) {
        surviving = have_combined_bits
                        ? SelectNonzeroU32OnGpu(state, nullptr, combined_bits.As<uint64_t>(),
                                                input.row_count, surviving, d_row_ids,
                                                "ExecuteFilterNode:select_compact")
                        : SelectBoolPredU32OnGpu(state, pred, input.row_count, surviving, d_row_ids,
                                                 "ExecuteFilterNode:select_compact");
    }
    DeviceTable out;
    out.row_count = surviving; out.device_id = state.device_id; out.bindings = node.output_bindings;
    const size_t out_n = node.projection_map.empty() ? input.columns.size() : node.projection_map.size();
    out.columns.reserve(out_n);
    for (size_t i = 0u; i < out_n; ++i) {
        const idx_t sc = node.projection_map.empty() ? static_cast<idx_t>(i) : node.projection_map[i];
        out.columns.push_back(GatherColumn(input.columns[sc], d_row_ids.As<int32_t>(), surviving,
                                           false, state.device_id));
    }
    return out;
}

DeviceTable ApplyLinearUnaryOpsOnMorsel(ExecRuntimeState &state,
                                        const std::vector<const ExecNode *> &ops_bottom_up,
                                        DeviceTable morsel) {
    for (size_t i = 0u; i < ops_bottom_up.size() && morsel.row_count > 0ULL; ++i) {
        const ExecNode &op = *ops_bottom_up[i];
        if (op.kind == ExecNodeKind::FILTER) {
            morsel = ApplyFilterNodeOnMorselCore(state, op, std::move(morsel));
        } else if (op.kind == ExecNodeKind::PROJECTION) {
            morsel = ExecuteUnifiedProjectionNodeWithInput(state, op, std::move(morsel));
            EnsureHostTableUploadedToGpu(state, morsel);
            EnsureCompactedOnGpu(morsel, state.device_id);
        }
    }
    return morsel;
}

bool TryExecuteScanFilterProjStageOnPipeline(ExecRuntimeState &state, const ExecNode &root_node,
                                             PipelineStreamContext &stream_ctx,
                                             DeviceTable &out_table) {
    std::vector<const ExecNode *> ops_bottom_up;
    const ExecNode *leaf_scan = nullptr;
    if (!UnwindLinearScanFilterProjChain(root_node, ops_bottom_up, leaf_scan) || !leaf_scan) {
        return false;
    }
    const DeviceId dev = stream_ctx.GetDeviceId();
    const int32_t dev_i32 = static_cast<int32_t>(dev);
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    MorselMode mode = MorselMode::WholeResident;
    uint64_t init_morsel_rows = 0ULL;
    uint32_t num_streams = 2u;
    const bool streaming_requested =
        ResolveUnifiedMorselPlan(state, *leaf_scan, mode, init_morsel_rows, num_streams);
    if (!streaming_requested && state.use_morsel_pipeline) { return false; }

    const ExecNode *fused_filter =
        (!streaming_requested && !ops_bottom_up.empty() &&
         ops_bottom_up[0]->kind == ExecNodeKind::FILTER && leaf_scan->kind == ExecNodeKind::SEQ_SCAN)
            ? ops_bottom_up[0] : nullptr;
    std::vector<const ExecNode *> rem_ops(
        fused_filter ? (ops_bottom_up.begin() + 1) : ops_bottom_up.begin(), ops_bottom_up.end());

    GpuScanSource source(state, *leaf_scan, fused_filter, &leaf_scan->phys_plan, true);
    ScopedScanMorselRecursionGuard rec_guard(state);
    uint64_t cur_morsel_rows =
        (source.Desc().morsel_mode == MorselMode::WholeResident)
            ? 0ULL
            : ((init_morsel_rows > 0ULL) ? init_morsel_rows : kDefaultStreamingMorselRows);
    std::vector<DeviceTable> outputs;
    uint32_t morsel_idx = 0u;
    const fused_stage_op::FusedStageExecContext fctx(state, &root_node.phys_plan);

    try {
        DeviceTable morsel;
        ScopedStreamSyncFirstGuard sync_guard(stream_ctx);
        bool is_single_resident = false;
        while (source.NextDeviceTableMorsel(
            dev, stream_ctx.GetStream(morsel_idx % stream_ctx.NumStreams()),
            morsel_idx % stream_ctx.NumStreams(), cur_morsel_rows, morsel, is_single_resident)) {
            CheckScanCancelled(state, papi);
            const uint32_t slot = morsel_idx % stream_ctx.NumStreams();
            if (is_single_resident && rem_ops.empty()) {
                out_table = std::move(morsel); out_table.bindings = root_node.output_bindings;
                stream_ctx.SyncSlot(slot); return true;
            }
            bool overflow_emitted = false;
            if (morsel.row_count > 0ULL && !rem_ops.empty()) {
                try {
                    DeviceTable next = ApplyLinearUnaryOpsOnMorsel(state, rem_ops, ShareTable(morsel));
                    morsel = std::move(next);
                } catch (const FlatVarcharOverflowException &) {
                    EnsureHostTableUploadedToGpu(state, morsel);
                    EnsureCompactedOnGpu(morsel, dev_i32);
                    const uint64_t total_m = morsel.row_count;
                    const uint64_t init_sub = std::max<uint64_t>(
                        kOverflowFloorRows, ((total_m / 2ULL) / kOverflowAlignRows) * kOverflowAlignRows);
                    fused_stage_op::StreamChunkedRowsWithOverflowRetry(
                        fctx, total_m, init_sub, kOverflowFloorRows, kOverflowAlignRows,
                        "scan_filter_proj_morsel", [&](uint64_t pos, uint64_t chunk_n) {
                            DeviceTable sub = ApplyLinearUnaryOpsOnMorsel(
                                state, rem_ops, SliceTable(morsel, pos, chunk_n, dev_i32));
                            if (sub.row_count > 0ULL) { outputs.push_back(std::move(sub)); }
                        });
                    if (cur_morsel_rows > kOverflowFloorRows) {
                        cur_morsel_rows = std::max<uint64_t>(
                            kOverflowFloorRows,
                            ((cur_morsel_rows / 2ULL) / kOverflowAlignRows) * kOverflowAlignRows);
                    }
                    morsel = DeviceTable();
                    overflow_emitted = true;
                }
            }
            stream_ctx.SyncSlot(slot);
            if (!overflow_emitted && is_single_resident && source.IsExhausted() && outputs.empty()) {
                out_table = std::move(morsel); out_table.bindings = root_node.output_bindings; return true;
            }
            if (!overflow_emitted && morsel.row_count > 0ULL) { outputs.push_back(std::move(morsel)); }
            morsel = DeviceTable();
            ++morsel_idx;
        }
        stream_ctx.SyncAll();
    } catch (const GpuVramBudgetExceeded &) {
        stream_ctx.SyncAllNoThrow(); outputs.clear(); throw;
    } catch (const OutOfMemoryException &oom_ex) {
        stream_ctx.SyncAllNoThrow(); outputs.clear(); throw MakeTypedVramBudgetExceeded(dev, oom_ex.what());
    }

    if (outputs.empty()) {
        out_table = MakeEmptyNodeTable(root_node, dev_i32);
    } else if (outputs.size() == 1u) {
        out_table = std::move(outputs[0]); out_table.bindings = root_node.output_bindings;
    } else {
        out_table = ConcatDeviceTablesOnGpu(state, outputs, root_node.output_types, root_node.output_bindings);
    }
    return true;
}

DeviceTable ExecuteUnifiedScanNode(ExecRuntimeState &state, const ExecNode &node) {
    if (node.kind == ExecNodeKind::SEQ_SCAN) {
        if (!node.table_function.function) {
            throw NotImplementedException("TableFunction without scan function is unsupported");
        }
        DeviceTable fast_out;
        if (state.use_morsel_pipeline && TryExecuteMorselScanFilterProjPipeline(state, node, fast_out)) {
            return fast_out;
        }
#ifdef TENZZA_PACKED_VARCHAR_130
        if (!state.use_morsel_pipeline &&
            TryExecuteStoreScanOrFilterCore(state, node, nullptr, fast_out, true)) {
            return fast_out;
        }
#endif
    }
    GpuScanSource source(state, node, nullptr, &node.phys_plan, true);
    std::vector<DeviceTable> parts;
    DeviceTable part;
    bool is_res = false;
    while (source.NextDeviceTableMorsel(static_cast<DeviceId>(state.device_id), state.active_stream,
                                        0u, 0ULL, part, is_res)) {
        if (is_res && source.IsExhausted() && parts.empty()) { return part; }
        if (part.row_count > 0ULL) { parts.push_back(std::move(part)); }
        part = DeviceTable();
    }
    if (parts.empty()) { return MakeEmptyNodeTable(node, state.device_id); }
    if (parts.size() == 1u) { return std::move(parts[0]); }
    return ConcatDeviceTablesOnGpu(state, parts, node.output_types, node.output_bindings);
}

DeviceTable ExecuteUnifiedFilterNode(ExecRuntimeState &state, const ExecNode &node) {
    CheckQueryCancelled(state.exec_ctx.client);
    DeviceTable out;
    if (state.use_morsel_pipeline && TryExecuteMorselScanFilterProjPipeline(state, node, out)) { return out; }
    if (node.children.size() == 1u && node.children[0] &&
        (node.children[0]->kind == ExecNodeKind::WINDOW ||
         node.children[0]->kind == ExecNodeKind::PROJECTION) &&
        !(state.dag_cte_cache && state.dag_cte_cache->FindBinding(*node.children[0])) &&
        TryExecuteQualifyTopKFilter(state, node, out)) { return out; }
#ifdef TENZZA_PACKED_VARCHAR_130
    if (node.children.size() == 1u && node.children[0] &&
        node.children[0]->kind == ExecNodeKind::SEQ_SCAN &&
        TryExecuteStoreScanOrFilterCore(state, *node.children[0], &node, out, true)) { return out; }
#endif
    DeviceTable input;
    bool ran_having = false;
    if (node.children.size() == 1u && node.children[0] && !node.expressions.empty()) {
        const ExecNode *ch = node.children[0].get();
        const ExecNode *mid_proj = (ch->kind == ExecNodeKind::PROJECTION && ch->children.size() == 1u &&
                                    ch->children[0] && ch->children[0]->kind == ExecNodeKind::AGGREGATE)
                                       ? ch : nullptr;
        const ExecNode *agg_ch = mid_proj ? mid_proj->children[0].get()
                                          : (ch->kind == ExecNodeKind::AGGREGATE ? ch : nullptr);
        if (agg_ch != nullptr) {
            const uint64_t min_cnt = ExtractHavingMinGroupCount(*agg_ch, mid_proj, node.expressions);
            if (min_cnt > 1ULL) {
                GroupedAggExecOptions opts;
                opts.min_group_count = min_cnt;
                ScopedGpuProfileNode agg_prof(
                    state.profiler, "AGGREGATE",
                    agg_ch->has_estimated_cardinality ? agg_ch->estimated_cardinality : 0ULL);
                input = ExecuteAggregateNodeImpl(state, *agg_ch, &opts);
                agg_prof.SetRowsOut(input.row_count);
                if (mid_proj != nullptr) {
                    ScopedGpuProfileNode proj_prof(
                        state.profiler, "PROJECTION",
                        mid_proj->has_estimated_cardinality ? mid_proj->estimated_cardinality : 0ULL);
                    input = ExecuteUnifiedProjectionNodeWithInput(state, *mid_proj, std::move(input));
                    proj_prof.SetRowsOut(input.row_count);
                }
                ran_having = true;
            }
        }
    }
    if (!ran_having) { input = ExecuteExecNode(state, *node.children[0]); }
    return ApplyFilterNodeOnMorselCore(state, node, std::move(input));
}

DeviceTable ExecuteUnifiedProjectionNodeWithInput(ExecRuntimeState &state, const ExecNode &node,
                                                  DeviceTable input) {
    const bool input_is_host = IsHostBackedTable(input);
    if (input_is_host ||
        (!input.has_filter_bitmask && input.row_count > 0ULL &&
         input.row_count <= static_cast<uint64_t>(STANDARD_VECTOR_SIZE) &&
         node.expressions.size() >= 16u)) {
        vector<LogicalType> proj_types;
        bool ok = true;
        for (size_t i = 0u; i < node.expressions.size(); ++i) {
            if (!node.expressions[i]) { ok = false; break; }
            proj_types.push_back(node.expressions[i]->return_type);
        }
        if (ok) {
            auto proj_coll = make_shared_ptr<ColumnDataCollection>(state.exec_ctx.client, proj_types);
            if (TryExecuteTinyHostProjectionToCollection(state, node, input, *proj_coll)) {
                return MakeHostBackedTable(state, proj_coll, node.output_bindings);
            }
        }
    }
    if (input_is_host) { EnsureHostTableUploadedToGpu(state, input); }

    if (input.has_filter_bitmask) {
        bool need_compact = false, has_cv = false, has_cf = false;
        for (size_t i = 0u; i < node.expressions.size(); ++i) {
            if (!node.expressions[i]) { continue; }
            const Expression &e = *node.expressions[i];
            if (ExprContainsErrorFunction(e) || ExprCanTrapOnDeadRow(e, 0)) { need_compact = true; break; }
            if (IsComputedVarcharExpr(e, input) || ExprHasComputedVarcharTransform(e, false)) {
                has_cv = true;
            } else {
                idx_t dummy = 0;
                if (!ResolveDirectInputCol(input, e, dummy) &&
                    e.GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) { has_cf = true; }
            }
        }
        if (!need_compact && (has_cv || has_cf) && input.row_count >= 262144ULL) {
            uint64_t surv = 0ULL;
            bool have_surv = (input.has_filter_surviving_count &&
                              input.filter_surviving_count <= input.row_count);
            if (have_surv) { surv = input.filter_surviving_count; }
            else if (TryCountBitmaskSetBitsOnGpu(state, input.filter_bitmask, input.row_count, surv)) {
                input.has_filter_surviving_count = true; input.filter_surviving_count = surv; have_surv = true;
            }
            if (have_surv && surv * 100ULL < input.row_count * 35ULL) {
                if (has_cv) {
                    need_compact = (surv <= 33554432ULL);
                } else {
                    bool any_v = false;
                    for (size_t c = 0u; c < input.columns.size(); ++c) {
                        if (input.columns[c].dtype == TENZZA_DTYPE_VARCHAR) { any_v = true; break; }
                    }
                    need_compact = (!any_v || surv <= kLazyVarcharBitmaskMinRows);
                }
            }
        }
        if (need_compact) { EnsureCompactedOnGpu(input, state.device_id); }
    }

    auto eval_proj = [&]() -> DeviceTable {
        DeviceTable out;
        out.row_count = input.row_count; out.device_id = state.device_id; out.bindings = node.output_bindings;
        ShareFilterBitmaskMeta(input, out);
        out.columns.reserve(node.expressions.size());
        std::unordered_map<const Expression *, size_t, CseExprKeyHash, CseExprKeyEqual> cse_cache;
        const uint64_t scope = state.dag_cte_cache ? ComputeTableScopeKey(input) : 0ULL;
        for (size_t i = 0u; i < node.expressions.size(); ++i) {
            const Expression &e = *node.expressions[i];
            idx_t col_idx = 0;
            if (ResolveDirectInputCol(input, e, col_idx)) {
                CheckNonBinaryCollationOrThrow(e);
                DeviceColumn shared = ShareColumn(input.columns[col_idx]);
                shared.logical_type = e.return_type;
                out.columns.push_back(std::move(shared));
                continue;
            }
            const bool cse_ok = IsExprEligibleForCse(e);
            uint64_t cse_key = 0ULL;
            if (cse_ok) {
                auto cit = cse_cache.find(&e);
                if (cit != cse_cache.end()) { out.columns.push_back(ShareColumn(out.columns[cit->second])); continue; }
                if (state.dag_cte_cache && scope != 0ULL) {
                    cse_key = ComputePlanScopedExprCseKey(e);
                    DeviceColumn cached_col;
                    if (cse_key != 0ULL &&
                        state.dag_cte_cache->TryFetchCseColumn(scope, cse_key, cached_col, &e) &&
                        cached_col.row_count == input.row_count && cached_col.logical_type == e.return_type) {
                        cse_cache[&e] = out.columns.size();
                        out.columns.push_back(std::move(cached_col));
                        continue;
                    }
                }
            }
            const size_t out_idx = out.columns.size();
            DeviceColumn fast_col;
            if (TryEvalDirect2ColVarcharCmpOnGpu(state, input, e, fast_col) ||
                TryEvalUtf8WildcardLikeOnGpu(state, input, e, ExprLoweringSite::PROJECTION, fast_col)) {
                out.columns.push_back(std::move(fast_col));
            } else {
                out.columns.push_back(EvaluateExprOnGpu(state, input, e, ExprLoweringSite::PROJECTION));
            }
            if (cse_ok) {
                cse_cache[&e] = out_idx;
                if (state.dag_cte_cache && scope != 0ULL && cse_key != 0ULL) {
                    state.dag_cte_cache->StoreCseColumn(scope, cse_key, out.columns[out_idx], &e);
                }
            }
        }
        return out;
    };
    if (!input.has_filter_bitmask) { return eval_proj(); }
    try { return eval_proj(); }
    catch (const OutOfRangeException &) { EnsureCompactedOnGpu(input, state.device_id); return eval_proj(); }
    catch (const ConversionException &) { EnsureCompactedOnGpu(input, state.device_id); return eval_proj(); }
}

DeviceTable ExecuteUnifiedProjectionNode(ExecRuntimeState &state, const ExecNode &node) {
    CheckQueryCancelled(state.exec_ctx.client);
    DeviceTable out;
    if (state.use_morsel_pipeline && TryExecuteMorselScanFilterProjPipeline(state, node, out)) { return out; }
    if (node.is_scalar_subquery_error_guard &&
        TryExecuteScalarSubqueryErrorGuardProjection(state, node, out)) { return out; }
#ifdef TENZZA_PACKED_VARCHAR_130
    if (TryExecuteFusedStoreScanProjection(state, node, out)) { return out; }
    if (node.children.size() == 1u && node.children[0]) {
        bool prefers_compacted = false;
        for (size_t i = 0u; i < node.expressions.size(); ++i) {
            if (!node.expressions[i]) { continue; }
            const Expression &e = *node.expressions[i];
            const ExpressionClass cls = e.GetExpressionClass();
            if (ExprContainsErrorFunction(e) ||
                (e.return_type.id() == LogicalTypeId::VARCHAR &&
                 cls != ExpressionClass::BOUND_COLUMN_REF && cls != ExpressionClass::BOUND_REF)) {
                prefers_compacted = true; break;
            }
        }
        if (prefers_compacted) {
            const ExecNode *ch = node.children[0].get();
            DeviceTable store_in;
            bool got = false;
            if (ch->kind == ExecNodeKind::SEQ_SCAN && ch->table_function.function) {
                got = TryExecuteStoreScanOrFilterCore(state, *ch, nullptr, store_in, false);
            } else if (ch->kind == ExecNodeKind::FILTER && ch->children.size() == 1u &&
                       ch->children[0] && ch->children[0]->kind == ExecNodeKind::SEQ_SCAN &&
                       ch->children[0]->table_function.function) {
                got = TryExecuteStoreScanOrFilterCore(state, *ch->children[0], ch, store_in, false);
            }
            if (got) { return ExecuteUnifiedProjectionNodeWithInput(state, node, std::move(store_in)); }
        }
    }
#endif
    return ExecuteUnifiedProjectionNodeWithInput(state, node, ExecuteExecNode(state, *node.children[0]));
}

#ifdef TENZZA_PACKED_VARCHAR_130

bool ResolveStoreScanSourceCore(ExecRuntimeState &state, const ExecNode &scan_node,
                                StoreScanSource &out) {
    out = StoreScanSource();
    if (state.device_id != 0 || scan_node.kind != ExecNodeKind::SEQ_SCAN || !scan_node.bind_data ||
        !TenzzaGpuStoreEnabled()) { return false; }
    const TenzzaColumnStoreAPI *store = NativeEngineBackend::FastGpuColumnStoreAPI();
    if (!store || !store->has_col) { return false; }
    out.store = store;
    if (auto tz = GetTzdbHandleFromBindData(scan_node.bind_data.get())) {
        out.tz = tz; out.table_hash = tz->table_hash(); out.total_rows = tz->total_rows();
    } else if (IsTableFunctionName(scan_node.table_function, "seq_scan")) {
        TableScanBindData &bind = scan_node.bind_data->Cast<TableScanBindData>();
        if (!bind.table.IsDuckTable()) { return false; }
        DuckTableEntry &dt = bind.table.Cast<DuckTableEntry>();
        const TableMvccSnapshot mvcc = CheckTableMvccForResidentCache(state.exec_ctx.client, dt);
        if (mvcc.status != TableMvccCacheStatus::CLEAN_COMMITTED) { return false; }
        if (auto comp = TzdbRegistry::Instance().FindForDuckTable(state.exec_ctx.client, dt)) {
            out.tz = comp; out.table_hash = comp->table_hash(); out.total_rows = comp->total_rows();
        } else {
            out.dt = &dt; out.table_hash = mvcc.committed_epoch;
            out.total_rows = TenzzaGetTableTotalRows(state.exec_ctx.client, dt);
        }
    } else {
        return false;
    }
    return (out.total_rows > 0ULL && out.total_rows <= (1ULL << 30));
}

bool CollectStoreScanFilterSpecsAndPredsCore(const StoreScanSource &src, const ExecNode &scan_node,
                                             const ExecNode *extra_filter_or_null,
                                             const std::vector<StoreColSpec> &scan_out_specs,
                                             std::vector<StoreColSpec> &filter_specs,
                                             vector<ColumnBinding> &filter_bindings,
                                             vector<unique_ptr<Expression>> &all_preds,
                                             std::vector<uint8_t> &filter_slot_used) {
    filter_specs.clear(); filter_bindings.clear(); all_preds.clear(); filter_slot_used.clear();
    const bool has_tf = (scan_node.table_filters && !scan_node.table_filters->filters.empty());
    const bool has_scan = !scan_node.expressions.empty();
    const bool has_extra = (extra_filter_or_null && !extra_filter_or_null->expressions.empty());
    if (!has_tf && !has_scan && !has_extra) { return true; }

    auto add_col = [&](const StoreColSpec &sp, const ColumnBinding &cb) -> idx_t {
        const idx_t slot = static_cast<idx_t>(filter_specs.size());
        filter_specs.push_back(sp); filter_bindings.push_back(cb); return slot;
    };
    const idx_t kDummyTbl = std::numeric_limits<idx_t>::max();

    if (has_tf) {
        std::unordered_map<idx_t, idx_t> tf_slot;
        for (auto it = scan_node.table_filters->filters.begin();
             it != scan_node.table_filters->filters.end(); ++it) {
            if (!it->second || IsTableFilterNoOpOptional(*it->second, 0)) { continue; }
            if (!IsTableFilterGpuExprSafe(*it->second, 0) || it->first >= scan_node.column_ids.size()) { return false; }
            StoreColSpec sp;
            if (!TryResolveStoreColSpec(src, scan_node.column_ids[it->first], sp) || sp.is_row_id) { return false; }
            auto fit = tf_slot.find(it->first);
            const idx_t slot = (fit != tf_slot.end())
                                   ? fit->second
                                   : (tf_slot[it->first] = add_col(sp, ColumnBinding(kDummyTbl, filter_specs.size())));
            auto ref = make_uniq<BoundReferenceExpression>(sp.logical_type, slot);
            bool noop = false;
            unique_ptr<Expression> fexpr = TableFilterToGpuExpression(*it->second, *ref, 0, noop);
            if (noop) { continue; }
            if (!fexpr) { return false; }
            CheckNonBinaryCollationOrThrow(*fexpr);
            all_preds.push_back(std::move(fexpr));
        }
    }
    if (has_scan) {
        std::unordered_set<uint64_t> dummy_b;
        std::unordered_set<idx_t> ref_idxs;
        bool bad = false;
        for (size_t i = 0u; i < scan_node.expressions.size(); ++i) {
            if (!scan_node.expressions[i] ||
                !CollectExprRefsRecursive(*scan_node.expressions[i], dummy_b, ref_idxs, bad) ||
                bad || !dummy_b.empty()) { return false; }
        }
        std::unordered_map<idx_t, idx_t> ref_to_slot;
        for (auto it = ref_idxs.begin(); it != ref_idxs.end(); ++it) {
            StoreColSpec sp;
            if (!scan_node.table_function.projection_pushdown) {
                if (!TryResolveStoreColByPrimaryIdx(src, *it, sp) || sp.is_row_id) { return false; }
            } else {
                const idx_t rel = scan_node.projection_ids.empty()
                                      ? *it
                                      : ((*it < scan_node.projection_ids.size()) ? scan_node.projection_ids[*it]
                                                                                 : scan_node.column_ids.size());
                if (rel >= scan_node.column_ids.size() ||
                    !TryResolveStoreColSpec(src, scan_node.column_ids[rel], sp) || sp.is_row_id) { return false; }
            }
            ref_to_slot[*it] = add_col(sp, ColumnBinding(kDummyTbl, filter_specs.size()));
        }
        for (size_t i = 0u; i < scan_node.expressions.size(); ++i) {
            unique_ptr<Expression> cp = scan_node.expressions[i]->Copy();
            if (!RemapBoundRefsInPlace(*cp, ref_to_slot)) { return false; }
            all_preds.push_back(std::move(cp));
        }
    }
    if (has_extra) {
        std::unordered_map<uint64_t, size_t> bind_to_out;
        for (size_t i = 0u; i < scan_node.output_bindings.size() && i < scan_out_specs.size(); ++i) {
            bind_to_out[PackBindingKey(scan_node.output_bindings[i])] = i;
        }
        std::unordered_set<uint64_t> extra_b;
        std::unordered_set<idx_t> extra_r;
        bool bad = false;
        for (size_t i = 0u; i < extra_filter_or_null->expressions.size(); ++i) {
            if (!extra_filter_or_null->expressions[i] ||
                !CollectExprRefsRecursive(*extra_filter_or_null->expressions[i], extra_b, extra_r, bad) ||
                bad || !extra_r.empty()) { return false; }
        }
        for (auto it = extra_b.begin(); it != extra_b.end(); ++it) {
            auto oit = bind_to_out.find(*it);
            if (oit == bind_to_out.end() || scan_out_specs[oit->second].is_row_id) { return false; }
            (void)add_col(scan_out_specs[oit->second], scan_node.output_bindings[oit->second]);
        }
        for (size_t i = 0u; i < extra_filter_or_null->expressions.size(); ++i) {
            all_preds.push_back(extra_filter_or_null->expressions[i]->Copy());
        }
    }
    if (all_preds.empty()) { return true; }

    {
        std::unordered_map<uint64_t, uint64_t> b2c;
        std::vector<uint64_t> s2c(filter_specs.size(), 0ULL);
        std::unordered_set<uint64_t> all_valid;
        for (size_t i = 0u; i < filter_specs.size(); ++i) {
            const uint64_t ck = filter_specs[i].cidx;
            s2c[i] = ck;
            if (i < filter_bindings.size()) { b2c[PackBindingKey(filter_bindings[i])] = ck; }
            if (src.tz && filter_specs[i].cidx < src.tz->num_cols() && !all_valid.count(ck)) {
                bool ok = true;
                for (uint32_t rg = 0u; rg < src.tz->rg_count(); ++rg) {
                    const TzdbChunkDesc &cd = src.tz->chunk(filter_specs[i].cidx, rg);
                    if (cd.row_count > 0u && cd.validity_mode != TZDB_VAL_ALL_VALID) { ok = false; break; }
                }
                if (ok) { all_valid.insert(ck); }
            }
        }
        PruneRedundantIsNotNullPreds(all_preds, b2c, s2c, all_valid);
        if (src.tz && !all_preds.empty()) {
            PruneTautologicalTzdbPreds(*src.tz, filter_specs, filter_bindings, all_preds);
        }
        if (all_preds.empty()) { return true; }
    }

    filter_slot_used.assign(filter_specs.size(), 1u);
    std::unordered_map<uint64_t, size_t> fbind_slot;
    for (size_t i = 0u; i < filter_bindings.size() && i < filter_specs.size(); ++i) {
        fbind_slot[PackBindingKey(filter_bindings[i])] = i;
    }
    std::unordered_set<uint64_t> rbinds;
    std::unordered_set<idx_t> ridxs;
    bool bad = false;
    for (size_t i = 0u; i < all_preds.size() && !bad; ++i) {
        if (all_preds[i] && !CollectExprRefsRecursive(*all_preds[i], rbinds, ridxs, bad)) { bad = true; }
    }
    if (!bad) {
        std::vector<uint8_t> used(filter_specs.size(), 0u);
        bool mapped = true;
        for (auto it = rbinds.begin(); it != rbinds.end(); ++it) {
            auto sit = fbind_slot.find(*it);
            if (sit == fbind_slot.end() || sit->second >= used.size()) { mapped = false; break; }
            used[sit->second] = 1u;
        }
        for (auto it = ridxs.begin(); mapped && it != ridxs.end(); ++it) {
            if (*it >= used.size()) { mapped = false; break; }
            used[*it] = 1u;
        }
        if (mapped) { filter_slot_used = std::move(used); }
    }
    return true;
}

bool TryEvalStoreScanFiltersToSelectionCore(ExecRuntimeState &state, const StoreScanSource &src,
                                            const ExecNode &scan_node,
                                            const ExecNode *extra_filter_or_null,
                                            const std::vector<StoreColSpec> &scan_out_specs,
                                            std::unordered_map<uint32_t, DeviceColumn> &resident_refs,
                                            bool &has_selection_out, DeviceBuffer &d_surv_ids_out,
                                            uint64_t &surviving_out, DeviceColumn *pred_out_or_null,
                                            bool skip_select_nonzero, bool allow_varchar_lazy_mask,
                                            bool defer_select_nonzero_for_lazy_mask,
                                            DeviceBuffer *bitmask_out_or_null) {
    has_selection_out = false;
    surviving_out = src.total_rows;
    if (bitmask_out_or_null != nullptr) { bitmask_out_or_null->Reset(); }

    std::vector<StoreColSpec> filter_specs;
    vector<ColumnBinding> filter_bindings;
    vector<unique_ptr<Expression>> all_preds;
    std::vector<uint8_t> filter_slot_used;
    if (!CollectStoreScanFilterSpecsAndPredsCore(src, scan_node, extra_filter_or_null, scan_out_specs,
                                                 filter_specs, filter_bindings, all_preds,
                                                 filter_slot_used)) { return false; }

    const bool allow_sip = (state.EffectiveExecutionTier() == ExecutionTier::Tier2Spec) &&
                           scan_node.phys_plan.use_sip_bloom;
    auto try_live_sip = [&](const DeviceTable &ftbl, const DeviceBuffer *in_bits) -> bool {
        if (state.active_sip_blooms.empty() || !allow_sip || !state.forced_variant.empty() ||
            src.total_rows < 32768ULL || (!bitmask_out_or_null && pred_out_or_null)) { return false; }
        for (size_t bi = state.active_sip_blooms.size(); bi > 0u; --bi) {
            ActiveSipBloomBinding &entry = state.active_sip_blooms[bi - 1u];
            if (entry.applied || !entry.bloom || entry.bloom->device_id != state.device_id) { continue; }
            for (size_t s = 0u; s < scan_node.output_bindings.size() && s < scan_out_specs.size(); ++s) {
                if (PackBindingKey(scan_node.output_bindings[s]) != entry.probe_binding_key ||
                    scan_out_specs[s].is_varchar || scan_out_specs[s].is_row_id ||
                    scan_out_specs[s].dtype != entry.key_dtype) { continue; }
                std::vector<StoreColSpec> one(1u, scan_out_specs[s]);
                if (!EnsureStoreBaseColumnRefs(state, src, one, resident_refs)) { break; }
                auto rit = resident_refs.find(scan_out_specs[s].cidx);
                if (rit == resident_refs.end()) { break; }
                DeviceBuffer bits; uint64_t pop = 0ULL; bool ok = false;
                try {
                    ok = TryEvalBitmaskWithLiveSipOnGpu(state, ftbl, all_preds, rit->second, entry,
                                                        ExprLoweringSite::WHERE_FILTER, in_bits, bits, pop);
                } catch (const OutOfRangeException &) { ok = false; }
                catch (const ConversionException &) { ok = false; }
                if (!ok) { break; }
                FinalizeLiveSipBitmaskSelection(
                    state, src.total_rows, std::move(bits), pop, skip_select_nonzero,
                    allow_varchar_lazy_mask, defer_select_nonzero_for_lazy_mask,
                    kLazyVarcharBitmaskMinRows, has_selection_out, d_surv_ids_out, surviving_out,
                    pred_out_or_null, bitmask_out_or_null);
                return true;
            }
        }
        return false;
    };
    if (all_preds.empty()) {
        if (try_live_sip(DeviceTable(), nullptr)) { return true; }
        d_surv_ids_out.Reset(); return true;
    }

    auto emit_direct_ids = [&](DeviceBuffer &&ids_buf, uint64_t surv) -> bool {
        if (surv == 0ULL) {
            has_selection_out = true; surviving_out = 0ULL; d_surv_ids_out.Reset();
            if (pred_out_or_null) { *pred_out_or_null = DeviceColumn(); }
            return true;
        }
        if (surv == src.total_rows) {
            has_selection_out = false; surviving_out = src.total_rows; d_surv_ids_out.Reset();
            if (pred_out_or_null) {
                *pred_out_or_null = MakeConstantColumnOnGpu(Value::BOOLEAN(true), LogicalType::BOOLEAN,
                                                            src.total_rows, state.device_id);
            }
            return true;
        }
        has_selection_out = true; surviving_out = surv; d_surv_ids_out = std::move(ids_buf);
        if (pred_out_or_null) {
            if (surv > src.total_rows / 4ULL ||
                (allow_varchar_lazy_mask && surv > kMaxDirectRowIdsCompactVarcharRows)) {
                (void)ScatterRowIdsToBoolMaskOnGpu(state, d_surv_ids_out, surv, src.total_rows,
                                                   *pred_out_or_null);
            } else { *pred_out_or_null = DeviceColumn(); }
        }
        return true;
    };

    auto finalize_bits = [&](DeviceBuffer &&bits, bool has_surv, uint64_t known_surv,
                             bool try_pop, const char *tag) -> bool {
        if (skip_select_nonzero && bitmask_out_or_null) {
            has_selection_out = true; surviving_out = has_surv ? known_surv : src.total_rows;
            d_surv_ids_out.Reset(); *bitmask_out_or_null = std::move(bits); return true;
        }
        if (skip_select_nonzero && pred_out_or_null && !bitmask_out_or_null && has_surv) {
            has_selection_out = true; surviving_out = known_surv;
            d_surv_ids_out.Reset(); *pred_out_or_null = DeviceColumn(); return true;
        }
        uint64_t pop = known_surv;
        const bool have_pop = has_surv || (try_pop && TryCountBitmaskSetBitsOnGpu(state, bits, src.total_rows, pop));
        if (have_pop) {
            if (pop == 0ULL) { return emit_direct_ids(DeviceBuffer(), 0ULL); }
            if (pop == src.total_rows) {
                has_selection_out = false; surviving_out = src.total_rows; d_surv_ids_out.Reset(); return true;
            }
            if (defer_select_nonzero_for_lazy_mask && bitmask_out_or_null &&
                (pop > src.total_rows / 16ULL ||
                 (allow_varchar_lazy_mask && pop > kLazyVarcharBitmaskMinRows))) {
                has_selection_out = true; surviving_out = pop; d_surv_ids_out.Reset();
                *bitmask_out_or_null = std::move(bits); return true;
            }
        }
        const uint64_t final_surv = SelectNonzeroU32OnGpu(
            state, nullptr, bits.As<uint64_t>(), src.total_rows, have_pop ? pop : src.total_rows,
            d_surv_ids_out, tag);
        has_selection_out = (final_surv < src.total_rows); surviving_out = final_surv;
        if (bitmask_out_or_null) { *bitmask_out_or_null = std::move(bits); }
        return true;
    };

    DeviceBuffer d_zm_ids, d_zm_bits;
    uint64_t zm_surv = 0ULL;
    bool has_zm_ids = false, has_zm_bits = false, zm_all_pruned = false;
    BuildTzdbZoneMapSelection(state, src, filter_specs, filter_bindings, all_preds,
                              d_zm_ids, d_zm_bits, zm_surv, has_zm_ids, has_zm_bits, zm_all_pruned);
    if (zm_all_pruned) { return emit_direct_ids(DeviceBuffer(), 0ULL); }

    if (state.forced_variant.empty() && src.total_rows >= 100000ULL &&
        src.total_rows <= static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
        const uint64_t budget = EstimateCoordinatedStoreBudgetBytes();
        const uint64_t cur_res = GetStoreResidentBytesSafe(src);
        std::vector<uint8_t> deferred(filter_specs.size(), 0u), s1_mask(filter_specs.size(), 0u);
        std::vector<StoreColSpec> s1_specs;
        bool has_def = false, any_res = false;
        for (size_t i = 0u; i < filter_specs.size(); ++i) {
            if (filter_slot_used[i] == 0u) { continue; }
            if (IsStoreColResident(src, filter_specs[i], &resident_refs)) {
                any_res = true; s1_specs.push_back(filter_specs[i]); s1_mask[i] = 1u;
            } else if (filter_specs[i].is_varchar ||
                       (src.tz && (IsVramTightForColdCol(cur_res, EstimateTzdbFullColGpuBytes(*src.tz, filter_specs[i]), budget) ||
                                   (budget > 0ULL && cur_res >= (budget * 3ULL) / 4ULL)))) {
                deferred[i] = 1u; has_def = true;
            } else {
                s1_specs.push_back(filter_specs[i]); s1_mask[i] = 1u;
            }
        }
        if (has_def && !s1_specs.empty() && (!skip_select_nonzero || any_res)) {
            std::unordered_map<uint64_t, size_t> fb_slot;
            for (size_t i = 0u; i < filter_bindings.size() && i < filter_specs.size(); ++i) {
                fb_slot[PackBindingKey(filter_bindings[i])] = i;
            }
            std::vector<const Expression *> flat_all;
            for (size_t i = 0u; i < all_preds.size(); ++i) {
                if (all_preds[i]) { FlattenAndExprsForPrune(*all_preds[i], flat_all); }
            }
            vector<unique_ptr<Expression>> s1_preds, s2_preds;
            bool split_ok = true;
            for (size_t i = 0u; i < flat_all.size() && split_ok; ++i) {
                const Expression *pe = flat_all[i];
                std::unordered_set<uint64_t> pb; std::unordered_set<idx_t> pr; bool bad = false;
                if (!pe || pe->IsVolatile() || pe->HasSubquery() || ExprContainsErrorFunction(*pe) ||
                    !CollectExprRefsRecursive(*pe, pb, pr, bad) || bad) { split_ok = false; break; }
                bool touches_def = false;
                for (auto it = pb.begin(); it != pb.end(); ++it) {
                    auto sit = fb_slot.find(*it);
                    if (sit == fb_slot.end()) { split_ok = false; break; }
                    if (deferred[sit->second]) { touches_def = true; }
                }
                for (auto it = pr.begin(); split_ok && it != pr.end(); ++it) {
                    if (*it >= filter_specs.size()) { split_ok = false; break; }
                    if (deferred[*it]) { touches_def = true; }
                }
                if (split_ok) { (touches_def ? s2_preds : s1_preds).push_back(pe->Copy()); }
            }
            if (split_ok && !s1_preds.empty() && !s2_preds.empty()) {
                for (size_t i = 0u; i < all_preds.size(); ++i) {
                    if (all_preds[i]) { CheckNonBinaryCollationOrThrow(*all_preds[i]); }
                }
                if (!EnsureStoreBaseColumnRefs(state, src, s1_specs, resident_refs)) { return false; }
                DeviceTable s1_tbl;
                if (!BuildStoreTableFromRefs(src, filter_specs, filter_bindings, s1_mask,
                                             resident_refs, state.device_id, s1_tbl)) { return false; }
                DeviceBuffer d_s1_ids; uint64_t s1_surv = 0ULL;
                if (!TryEvaluateConjunctionToRowIdsOnGpu(state, s1_tbl, s1_preds, ExprLoweringSite::WHERE_FILTER,
                                                         has_zm_ids ? &d_zm_ids : nullptr, zm_surv,
                                                         d_s1_ids, s1_surv)) {
                    DeviceColumn fp = EvaluateConjunctionOnGpu(state, s1_tbl, s1_preds, ExprLoweringSite::WHERE_FILTER);
                    if (fp.IsStoreRef()) { EnsureFlatOnGpu(fp, state.device_id); }
                    s1_surv = SelectBoolPredU32OnGpu(state, fp, src.total_rows, src.total_rows, d_s1_ids, "StoreScanS1:select");
                }
                if (s1_surv == 0ULL) { return emit_direct_ids(DeviceBuffer(), 0ULL); }
                bool use_sel_s2 = false;
                if (src.tz) {
                    const uint64_t post_res = GetStoreResidentBytesSafe(src);
                    for (size_t i = 0u; i < filter_specs.size(); ++i) {
                        uint64_t eb = 0ULL;
                        if (deferred[i] && ShouldSelectiveFetchColdTzdbCol(src, filter_specs[i], s1_surv, post_res, budget, eb)) {
                            use_sel_s2 = true; break;
                        }
                    }
                }
                if (use_sel_s2) {
                    std::vector<DeviceColumn> sub_cols;
                    if (MaterializeSelectedStoreColsOnGpu(state, src, filter_specs, d_s1_ids.As<int32_t>(),
                                                         s1_surv, resident_refs, sub_cols, &d_s1_ids)) {
                        DeviceTable sub_tbl;
                        sub_tbl.row_count = s1_surv; sub_tbl.device_id = state.device_id;
                        sub_tbl.bindings = filter_bindings; sub_tbl.columns = std::move(sub_cols);
                        DeviceColumn vp = EvaluateConjunctionOnGpu(state, sub_tbl, s2_preds, ExprLoweringSite::WHERE_FILTER);
                        if (vp.IsStoreRef()) { EnsureFlatOnGpu(vp, state.device_id); }
                        if (vp.dtype != TENZZA_DTYPE_BOOL) { vp = CastColumnOnGpu(state, vp, LogicalType::BOOLEAN); }
                        DeviceBuffer d_sub_ids;
                        const uint64_t final_surv = SelectBoolPredU32OnGpu(state, vp, s1_surv, s1_surv, d_sub_ids, "StoreScanS2:select");
                        has_selection_out = true; surviving_out = final_surv;
                        if (final_surv == 0ULL) { d_surv_ids_out.Reset(); }
                        else if (final_surv == s1_surv) { d_surv_ids_out = std::move(d_s1_ids); }
                        else {
                            d_surv_ids_out.Allocate(final_surv * sizeof(uint32_t), state.device_id);
                            TenzzaColumnView sv, dv; std::memset(&sv, 0, sizeof(sv)); std::memset(&dv, 0, sizeof(dv));
                            sv.d_data = d_s1_ids.Data(); sv.row_count = s1_surv; sv.dtype = TENZZA_DTYPE_U32; sv.storage_kind = TENZZA_STORAGE_FLAT;
                            dv.d_data = d_surv_ids_out.Data(); dv.row_count = final_surv; dv.dtype = TENZZA_DTYPE_U32; dv.storage_kind = TENZZA_STORAGE_FLAT;
                            CheckPrimStatus(GetPrimitivesApi().gather(&sv, d_sub_ids.As<int32_t>(), final_surv, 0u, &dv, state.device_id), "StoreScanS2:map_ids");
                            state.RecordKernelLaunch(1ULL);
                        }
                        if (pred_out_or_null) { *pred_out_or_null = DeviceColumn(); }
                        return true;
                    }
                }
                if (s1_surv * 2ULL < src.total_rows) {
                    d_zm_ids = std::move(d_s1_ids); zm_surv = s1_surv; has_zm_ids = true; all_preds = std::move(s2_preds);
                }
            }
        }
    }

    std::vector<StoreColSpec> active_specs;
    for (size_t i = 0u; i < filter_specs.size(); ++i) {
        if (filter_slot_used[i]) { active_specs.push_back(filter_specs[i]); }
    }
    if (!EnsureStoreBaseColumnRefs(state, src, active_specs, resident_refs)) { return false; }
    DeviceTable filter_table;
    if (!BuildStoreTableFromRefs(src, filter_specs, filter_bindings, filter_slot_used,
                                 resident_refs, state.device_id, filter_table)) { return false; }
    if (!has_zm_ids && try_live_sip(filter_table, has_zm_bits ? &d_zm_bits : nullptr)) { return true; }

    {
        std::vector<uint64_t> col_est(filter_specs.size(), 0ULL);
        std::vector<uint8_t> col_enc(filter_specs.size(), STORE_FENC_UNKNOWN);
        for (size_t i = 0u; i < filter_specs.size(); ++i) {
            if (src.tz) {
                col_est[i] = EstimateTzdbFullColGpuBytes(*src.tz, filter_specs[i]);
                col_enc[i] = ClassifyTzdbFilterColEncoding(*src.tz, filter_specs[i]);
            } else {
                col_est[i] = filter_specs[i].is_varchar
                                 ? 1073741824ULL : (src.total_rows * DTypeElementBytes(filter_specs[i].dtype));
            }
        }
        ScopedStoreFilterEncHints enc_guard(&col_enc);
        CostOrderedConjResult co = TryEvalCostOrderedConjunctionOnGpu(
            state, filter_table, all_preds, ExprLoweringSite::WHERE_FILTER, col_est,
            has_zm_ids ? &d_zm_ids : nullptr, zm_surv, has_zm_bits ? &d_zm_bits : nullptr,
            has_zm_bits, has_zm_bits ? zm_surv : 0ULL, nullptr,
            skip_select_nonzero && bitmask_out_or_null != nullptr);
        if (co.handled) {
            return co.is_row_ids
                       ? emit_direct_ids(std::move(co.d_row_ids), co.surviving)
                       : finalize_bits(std::move(co.bitmask), co.has_surviving, co.surviving, false,
                                       "StoreScanCO:select");
        }
    }
    {
        DeviceBuffer d_direct_ids; uint64_t direct_surv = 0ULL;
        if (TryEvaluateConjunctionToRowIdsOnGpu(state, filter_table, all_preds, ExprLoweringSite::WHERE_FILTER,
                                                has_zm_ids ? &d_zm_ids : nullptr, zm_surv,
                                                d_direct_ids, direct_surv)) {
            return emit_direct_ids(std::move(d_direct_ids), direct_surv);
        }
    }
    if (bitmask_out_or_null || !pred_out_or_null) {
        DeviceBuffer direct_bits;
        if (TryEvalSingleVNativeEmptyPredListToBitmask(state, filter_table, all_preds, direct_bits) ||
            (!has_zm_ids && !has_zm_bits &&
             TryEvalDirect2ColVarcharCmpBitmaskOnGpu(state, filter_table, all_preds, direct_bits))) {
            return finalize_bits(
                std::move(direct_bits), false, 0ULL,
                defer_select_nonzero_for_lazy_mask && src.total_rows >= 262144ULL && bitmask_out_or_null,
                "StoreScanDirectBits:select");
        }
        if (state.forced_variant.empty() && !has_zm_ids && !has_zm_bits && src.total_rows >= 32768ULL) {
            std::vector<const Expression *> safe_fixed;
            bool all_safe = !all_preds.empty();
            for (size_t i = 0u; i < all_preds.size(); ++i) {
                if (!all_preds[i] || all_preds[i]->CanThrow() || ExprContainsErrorFunction(*all_preds[i]) ||
                    !pruner_helpers::IsSafeDirectBitmaskFixedExpr(*all_preds[i])) { all_safe = false; break; }
                safe_fixed.push_back(all_preds[i].get());
            }
            bool fixed_ok = false;
            if (all_safe) {
                try {
                    fixed_ok = pruner_helpers::TryEvalFixedPredsDirectToBitmaskOnGpu(
                        state, filter_table, safe_fixed, ExprLoweringSite::WHERE_FILTER, direct_bits);
                } catch (const OutOfRangeException &) { fixed_ok = false; }
                catch (const ConversionException &) { fixed_ok = false; }
            }
            if (fixed_ok) {
                return finalize_bits(std::move(direct_bits), false, 0ULL, true, "StoreScanFixedBits:select");
            }
        }
    }

    DeviceColumn pred = EvaluateConjunctionOnGpu(state, filter_table, all_preds, ExprLoweringSite::WHERE_FILTER);
    if (pred.IsStoreRef()) { EnsureFlatOnGpu(pred, state.device_id); }
    if (skip_select_nonzero && pred_out_or_null) {
        has_selection_out = true; surviving_out = src.total_rows; *pred_out_or_null = std::move(pred); return true;
    }
    if (defer_select_nonzero_for_lazy_mask && src.total_rows >= 262144ULL) {
        if (bitmask_out_or_null) {
            DeviceBuffer packed = PackBoolColumnToBitmaskOnGpu(pred, state.device_id);
            state.RecordKernelLaunch(1ULL);
            return finalize_bits(std::move(packed), false, 0ULL, true, "StoreScanLateMat:select_packed");
        }
        if (pred_out_or_null) {
            uint64_t pop = 0ULL;
            if (TryCountBoolTrueOnGpu(state, pred, pop)) {
                if (pop == 0ULL) { return emit_direct_ids(DeviceBuffer(), 0ULL); }
                if (pop == src.total_rows || pop > src.total_rows / 16ULL ||
                    (allow_varchar_lazy_mask && pop > kLazyVarcharBitmaskMinRows)) {
                    has_selection_out = (pop < src.total_rows); surviving_out = pop;
                    d_surv_ids_out.Reset(); *pred_out_or_null = std::move(pred); return true;
                }
            }
        }
    }
    surviving_out = SelectBoolPredU32OnGpu(state, pred, src.total_rows, src.total_rows, d_surv_ids_out,
                                           "StoreScanLateMat:select");
    has_selection_out = (surviving_out < src.total_rows);
    if (pred_out_or_null) { *pred_out_or_null = std::move(pred); }
    return true;
}

bool TryExecuteStoreScanOrFilterCore(ExecRuntimeState &state, const ExecNode &scan_node,
                                     const ExecNode *extra_filter_or_null, DeviceTable &out_table,
                                     bool allow_lazy_varchar_mask) {
    StoreScanSource src;
    if (!ResolveStoreScanSourceCore(state, scan_node, src)) { return false; }
    std::vector<StoreColSpec> scan_out_specs, final_out_specs;
    if (!ResolveScanOutputSpecs(src, scan_node, scan_out_specs)) { return false; }
    const vector<ColumnBinding> &final_bindings =
        extra_filter_or_null ? extra_filter_or_null->output_bindings : scan_node.output_bindings;
    if (extra_filter_or_null && !extra_filter_or_null->projection_map.empty()) {
        for (size_t i = 0u; i < extra_filter_or_null->projection_map.size(); ++i) {
            const idx_t si = extra_filter_or_null->projection_map[i];
            if (si >= scan_out_specs.size()) { return false; }
            final_out_specs.push_back(scan_out_specs[si]);
        }
    } else {
        final_out_specs = scan_out_specs;
    }

    bool any_v = false, any_rid = false;
    for (size_t i = 0u; i < final_out_specs.size(); ++i) {
        any_v = any_v || final_out_specs[i].is_varchar;
        any_rid = any_rid || final_out_specs[i].is_row_id;
    }
    std::unordered_map<uint32_t, DeviceColumn> resident_refs;
    bool has_sel = false;
    DeviceBuffer d_surv_ids, direct_bitmask;
    uint64_t surviving = src.total_rows;
    DeviceColumn pred_col;
    if (!TryEvalStoreScanFiltersToSelectionCore(
            state, src, scan_node, extra_filter_or_null, scan_out_specs, resident_refs, has_sel,
            d_surv_ids, surviving, any_rid ? nullptr : &pred_col, false,
            allow_lazy_varchar_mask && any_v, !any_rid, any_rid ? nullptr : &direct_bitmask)) {
        return false;
    }

    const vector<LogicalType> &final_types =
        extra_filter_or_null ? extra_filter_or_null->output_types : scan_node.output_types;
    if (has_sel && surviving == 0ULL) {
        out_table = MakeEmptyTableFromSchema(final_types, final_bindings, state.device_id); return true;
    }

    bool prefer_sel_cold = false;
    if (has_sel && src.tz && surviving > 0ULL && surviving <= 65536ULL && surviving * 20ULL < src.total_rows) {
        const uint64_t budget = EstimateCoordinatedStoreBudgetBytes();
        const uint64_t cur_res = GetStoreResidentBytesSafe(src);
        for (size_t i = 0u; i < final_out_specs.size(); ++i) {
            uint64_t eb = 0ULL;
            if (!final_out_specs[i].is_row_id &&
                !IsStoreColResident(src, final_out_specs[i], &resident_refs) &&
                ShouldSelectiveFetchColdTzdbCol(src, final_out_specs[i], surviving, cur_res, budget, eb)) {
                prefer_sel_cold = true; break;
            }
        }
    }

    const bool has_mask = !direct_bitmask.Empty() ||
                          (pred_col.row_count == src.total_rows && pred_col.dtype == TENZZA_DTYPE_BOOL) ||
                          (!d_surv_ids.Empty() && surviving > 0ULL);
    const uint64_t v_min = !d_surv_ids.Empty() ? kMaxDirectRowIdsCompactVarcharRows : kLazyVarcharBitmaskMinRows;
    auto emit_lazy = [&]() -> bool {
        std::vector<DeviceColumn> out_cols;
        if (!MaterializeSelectedStoreColsOnGpu(state, src, final_out_specs, nullptr, src.total_rows,
                                              resident_refs, out_cols)) { return false; }
        DeviceBuffer lazy_bits;
        if (!direct_bitmask.Empty()) {
            lazy_bits = std::move(direct_bitmask);
        } else if (pred_col.row_count == src.total_rows && pred_col.dtype == TENZZA_DTYPE_BOOL) {
            lazy_bits = PackBoolColumnToBitmaskOnGpu(pred_col, state.device_id);
            state.RecordKernelLaunch(1ULL);
        } else if (!d_surv_ids.Empty() && surviving > 0ULL) {
            DeviceColumn scattered;
            if (!ScatterRowIdsToBoolMaskOnGpu(state, d_surv_ids, surviving, src.total_rows, scattered)) { return false; }
            lazy_bits = PackBoolColumnToBitmaskOnGpu(scattered, state.device_id);
            state.RecordKernelLaunch(1ULL);
        } else {
            return false;
        }
        out_table = DeviceTable(); out_table.row_count = src.total_rows;
        out_table.device_id = state.device_id; out_table.bindings = final_bindings;
        out_table.columns = std::move(out_cols);
        AttachLazyBitmaskMeta(out_table, std::move(lazy_bits), surviving, &d_surv_ids);
        return true;
    };

    if (has_sel && (!any_rid || (any_v && surviving > v_min)) && !prefer_sel_cold &&
        surviving > 0ULL && has_mask &&
        ((src.total_rows > 4096ULL && surviving > src.total_rows / 16ULL) ||
         (allow_lazy_varchar_mask && any_v && surviving > v_min))) {
        return emit_lazy();
    }
    if (has_sel && d_surv_ids.Empty() && surviving > 0ULL) {
        if (!direct_bitmask.Empty()) {
            surviving = SelectNonzeroU32OnGpu(state, nullptr, direct_bitmask.As<uint64_t>(),
                                              src.total_rows, surviving, d_surv_ids, "StoreScanOrFilter:select_bits");
        } else if (pred_col.row_count == src.total_rows && pred_col.dtype == TENZZA_DTYPE_BOOL) {
            surviving = SelectBoolPredU32OnGpu(state, pred_col, src.total_rows, surviving, d_surv_ids,
                                               "StoreScanOrFilter:select_fb");
        } else {
            return false;
        }
        if (surviving == 0ULL) {
            out_table = MakeEmptyTableFromSchema(final_types, final_bindings, state.device_id); return true;
        }
        has_sel = (surviving < src.total_rows);
    }
    if (has_sel &&
        TryMaterializeTinyTzdbRowsToHostTable(state, src, final_out_specs, final_types,
                                                  final_bindings, d_surv_ids.Data(), surviving,
                                                  "StoreScanOrFilter:host_point_rids", out_table)) {
        return true;
    }

    std::vector<DeviceColumn> out_cols;
    try {
        if (!MaterializeSelectedStoreColsOnGpu(state, src, final_out_specs,
                                              has_sel ? d_surv_ids.As<int32_t>() : nullptr,
                                              has_sel ? surviving : src.total_rows, resident_refs,
                                              out_cols, has_sel ? &d_surv_ids : nullptr)) {
            return false;
        }
    } catch (const OutOfRangeException &) {
        if (has_sel && !any_rid && allow_lazy_varchar_mask && any_v && surviving > 0ULL && emit_lazy()) {
            return true;
        }
        throw;
    }
    out_table = DeviceTable(); out_table.row_count = has_sel ? surviving : src.total_rows;
    out_table.device_id = state.device_id; out_table.bindings = final_bindings;
    out_table.columns = std::move(out_cols);
    return true;
}

#endif // TENZZA_PACKED_VARCHAR_130

} // namespace scan_source_detail

} // namespace tenzza
} // namespace duckdb
