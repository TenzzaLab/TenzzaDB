// SPDX-License-Identifier: Apache-2.0 AND LicenseRef-MITNAR-1.0
// Resident scan and checked-filter-order changes: MITNAR-1.0, TenzzaLab 2026. Original Apache-2.0 terms retained.
// 3-Facet Push-Based GPU Scan Source (`GpuScanSource`) & Single Exhaustive
// `switch (ScanDispatchKind)` Linear Scan/Filter/Projection Execution:
//   - Consolidates all 6 scan bridges (RESIDENT_STORE, DIRECT_LAKEHOUSE, DUCKDB_MVCC_STREAM,
//     CHUNK_GET, EXPRESSION_GET, DUMMY_SCAN/EMPTY_RESULT), SC-18b minimalist MVCC visibility,
//     SC-11 1-Morsel Natural Degeneration, and RowGroup-aligned streaming with AQE overflow retry.
// Strict -std=c++11; ZERO optimizer/ includes; ZERO stream-0 syncs; ZERO mutable statics;
// ZERO static estimates (SC-19b); ZERO non-alias Try* defs (SC-19a).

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
#include "executor/gpu_micro_ops.hpp"
#include "executor/join_runtime_aqe.hpp"
#include "executor/operators/fused_stage_op.hpp"
#include "executor/operators/window_sort_setop_sink.hpp"
#include "executor/ops_agg_ext.hpp"
#include "executor/ops_chunked_filter_proj.hpp"
#include "executor/ops_join_sip.hpp"
#include "executor/ops_pruner_helpers.hpp"
#include "executor/ops_window_ext.hpp"
#include "executor/ops_window_partitioned.hpp"
#include "plan/func_alias_canonical.hpp"
#include "plan/memory_bounded_policy.hpp"
#include "planner/column_type.hpp"
#include "planner/expr_ast_analysis.hpp"
#include "storage/duckdb_storage_stats.hpp"
#include "storage/gpu_column_store_loader_internal.hpp"
#include "storage/row_group_pruner.hpp"
#include "storage/table_cache_invalidation.hpp"
#include "storage/tzdb_duck_bridge.hpp"
#include "storage/tzdb_gpu_rg_loader.hpp"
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

using fused_stage_op::SaturatingAddU64;
using fused_stage_op::SaturatingMulU64;

static const uint64_t kDefaultStreamingMorselRows = 1966080ULL;
static const uint64_t kOverflowFloorRows = 65536ULL;
static const uint64_t kOverflowAlignRows = 64ULL;
static const size_t kMaxLinearUnaryDepth = 8u;

enum StoreFilterColEnc : uint8_t {
    STORE_FENC_UNKNOWN = 0u, STORE_FENC_FIXED_CONST_RLE = 1u, STORE_FENC_FIXED_BITPACKED = 2u,
    STORE_FENC_FIXED_FLAT = 3u, STORE_FENC_VARCHAR_DICT = 4u, STORE_FENC_VARCHAR_RAW_FSST = 5u
};

struct ScopedStoreFilterEncHints {
    const std::vector<uint8_t> *prev_;
    bool active_;
    explicit ScopedStoreFilterEncHints(const std::vector<uint8_t> *h)
        : prev_(h ? ops_detail::SwapFilterColEncHintsTls(h) : nullptr), active_(h != nullptr) {}
    ~ScopedStoreFilterEncHints() { if (active_) ops_detail::SwapFilterColEncHintsTls(prev_); }
    ScopedStoreFilterEncHints(const ScopedStoreFilterEncHints &) = delete;
    ScopedStoreFilterEncHints &operator=(const ScopedStoreFilterEncHints &) = delete;
};

struct ScopedScanMorselRecursionGuard {
    ExecRuntimeState &s_; bool pm_; DagCteCache *pd_;
    explicit ScopedScanMorselRecursionGuard(ExecRuntimeState &s) : s_(s), pm_(s.use_morsel_pipeline), pd_(s.dag_cte_cache) { s_.use_morsel_pipeline = false; s_.dag_cte_cache = nullptr; }
    ~ScopedScanMorselRecursionGuard() { s_.use_morsel_pipeline = pm_; s_.dag_cte_cache = pd_; }
};

bool IsScanTier1Base(const ExecRuntimeState &state, const PhysicalNodePlan *plan) {
    return (plan != nullptr && plan->execution_tier == ExecutionTier::Tier1Base) ||
           (state.EffectiveExecutionTier() == ExecutionTier::Tier1Base);
}

bool IsScanLeafKind(ExecNodeKind k) {
    return k == ExecNodeKind::SEQ_SCAN || k == ExecNodeKind::DIRECT_STORAGE_SCAN || k == ExecNodeKind::CHUNK_GET ||
           k == ExecNodeKind::EXPRESSION_GET || k == ExecNodeKind::DUMMY_SCAN || k == ExecNodeKind::EMPTY_RESULT;
}

uint64_t ResolveExactLeafRows(ExecRuntimeState &state, const ExecNode &sn) {
    switch (sn.kind) {
    case ExecNodeKind::EMPTY_RESULT: return 0ULL;
    case ExecNodeKind::DUMMY_SCAN: return 1ULL;
    case ExecNodeKind::CHUNK_GET: return sn.inline_collection ? static_cast<uint64_t>(sn.inline_collection->Count()) : 0ULL;
    case ExecNodeKind::EXPRESSION_GET: return static_cast<uint64_t>(sn.expression_rows.size());
    case ExecNodeKind::SEQ_SCAN: {
        if (!sn.bind_data) return 0ULL;
        if (auto tz = GetTzdbHandleFromBindData(sn.bind_data.get())) return tz->total_rows();
        if (IsTableFunctionName(sn.table_function, "seq_scan")) {
            auto &b = sn.bind_data->Cast<TableScanBindData>();
            if (b.table.IsDuckTable()) {
                auto &dt = b.table.Cast<DuckTableEntry>();
                if (auto comp = TzdbRegistry::Instance().FindForDuckTable(state.exec_ctx.client, dt)) return comp->total_rows();
                return TenzzaGetTableTotalRows(state.exec_ctx.client, dt);
            }
        }
        return 0ULL;
    }
    default: return 0ULL;
    }
}

bool IsZeroRowTzdbCompanionShell(ExecRuntimeState &state, const ExecNode &sn) {
#ifdef TENZZA_PACKED_VARCHAR_130
    if (sn.kind != ExecNodeKind::SEQ_SCAN || !sn.bind_data || !IsTableFunctionName(sn.table_function, "seq_scan")) return false;
    auto &b = sn.bind_data->Cast<TableScanBindData>();
    if (!b.table.IsDuckTable() || b.table.Cast<DuckTableEntry>().GetStorage().GetTotalRows() != 0ULL) return false;
    StoreScanSource ssrc; return scan_source_detail::ResolveStoreScanSourceCore(state, sn, ssrc) && ssrc.tz != nullptr;
#else
    (void)state; (void)sn; return false;
#endif
}

void CheckScanCancelled(const ExecRuntimeState &state, const PrimitivesApiTable &papi) {
    CheckQueryCancelled(state.exec_ctx.client);
    if (state.cancel_token_handle && papi.cancel_token_is_cancelled && papi.cancel_token_is_cancelled(state.cancel_token_handle)) throw InterruptException();
}

inline DeviceTable MakeEmptyNodeTable(const ExecNode &node, int32_t dev) { return MakeEmptyTableFromSchema(node.output_types, node.output_bindings, dev); }

uint64_t SelectNonzeroU32OnGpu(ExecRuntimeState &state, const uint8_t *db, const uint64_t *bits, uint64_t total,
                               uint64_t cap_hint, DeviceBuffer &d_ids, const char *tag) {
    const uint64_t cap = (cap_hint > 0ULL && cap_hint <= total) ? cap_hint : std::max<uint64_t>(1ULL, total);
    d_ids.Allocate(SaturatingMulU64(cap, sizeof(uint32_t)), state.device_id); uint64_t surv = 0ULL;
    const int32_t rc = GetPrimitivesApi().select_nonzero(db, bits, total, d_ids.As<uint32_t>(), &surv, state.device_id);
    if (rc == TENZZA_PRIM_ERR_CANCELLED) throw InterruptException();
    CheckPrimStatus(rc, tag); state.RecordKernelLaunch(1ULL);
    if (!surv) d_ids.Reset();
    return surv;
}

inline uint64_t SelectBoolPredU32OnGpu(ExecRuntimeState &st, const DeviceColumn &pred, uint64_t tot, uint64_t cap, DeviceBuffer &ids, const char *tag) {
    return SelectNonzeroU32OnGpu(st, pred.data.As<uint8_t>(), pred.has_nulls ? pred.valid_bits.As<uint64_t>() : nullptr, tot, cap, ids, tag);
}

bool ScatterRowIdsToBoolMaskOnGpu(ExecRuntimeState &state, const DeviceBuffer &ids, uint64_t surv, uint64_t tot, DeviceColumn &bout) {
    DeviceColumn tr = MakeConstantColumnOnGpu(Value::BOOLEAN(true), LogicalType::BOOLEAN, surv, state.device_id);
    if (!TryScatterBoolMaskOnGpu(tr, ids.As<uint32_t>(), surv, tot, state.device_id, bout)) { bout = DeviceColumn(); return false; }
    state.RecordKernelLaunch(1ULL); return true;
}

void ClearFilterBitmaskMeta(DeviceTable &t) { t.has_filter_bitmask = t.has_filter_surviving_count = false; t.filter_surviving_count = 0ULL; t.filter_bitmask.Reset(); t.filter_surviving_row_ids.Reset(); }

void AttachLazyBitmaskMeta(DeviceTable &t, DeviceBuffer &&bits, uint64_t surv, DeviceBuffer *opt_ids) {
    t.filter_bitmask = std::move(bits); t.has_filter_bitmask = t.has_filter_surviving_count = true; t.filter_surviving_count = surv;
    if (opt_ids && !opt_ids->Empty() && opt_ids->SizeBytes() <= kMaxCachedFilterRowIdsBytes && SaturatingMulU64(surv, sizeof(uint32_t)) <= opt_ids->SizeBytes()) t.filter_surviving_row_ids = std::move(*opt_ids);
    else t.filter_surviving_row_ids.Reset();
}

bool ResolveDirectInputCol(const DeviceTable &in, const Expression &e, idx_t &out_idx) {
    size_t sl = 0u;
    if (!ast_analysis::ResolveExprColSlotAst(e, in.bindings, in.columns.size(), sl) || in.columns[sl].logical_type != e.return_type) return false;
    out_idx = static_cast<idx_t>(sl); return true;
}

uint32_t EstimateNodeBytesPerRow(const ExecNode &sn) {
    uint32_t bpr = 0u;
    for (size_t i = 0u; i < sn.output_types.size(); ++i) {
        TenzzaDType dt = TENZZA_DTYPE_I64;
        bpr += TryMapLogicalTypeToBridgeDType(sn.output_types[i], dt) ? (dt == TENZZA_DTYPE_VARCHAR ? 32u : static_cast<uint32_t>(DTypeElementBytes(dt))) : 8u;
    }
    return std::max<uint32_t>(8u, std::min<uint32_t>(1024u, bpr));
}

bool HasExplicitTightVramBudget(const PrimitivesApiTable &papi, DeviceId dev) {
    const char *eb = std::getenv("TENZZA_VRAM_BUDGET_MB");
    if (!eb || !eb[0] || !papi.mem_arbitrator_stats) return false;
    TenzzaMemoryArbitratorStats st{};
    return papi.mem_arbitrator_stats(static_cast<int32_t>(dev), &st) == TENZZA_PRIM_OK && st.effective_budget_bytes > 0ULL &&
           st.total_vram_bytes > 0ULL && st.effective_budget_bytes < st.total_vram_bytes / 2ULL;
}

GpuVramBudgetExceeded MakeTypedVramBudgetExceeded(DeviceId dev, const std::string &raw) {
    uint64_t b = 0ULL, l = 0ULL; const auto &papi = GetPrimitivesApi(); TenzzaMemoryArbitratorStats st{};
    if (papi.mem_arbitrator_stats && papi.mem_arbitrator_stats(static_cast<int32_t>(dev), &st) == TENZZA_PRIM_OK) { b = st.effective_budget_bytes; l = SaturatingAddU64(SaturatingAddU64(st.store_live_bytes, st.query_live_bytes), st.scratch_live_bytes); }
    return GpuVramBudgetExceeded(std::max<uint64_t>(SaturatingAddU64(l, 1ULL), SaturatingAddU64(b, 1ULL)), b, raw.empty() ? "GpuVramBudgetExceeded / GPU_VRAM_OOM" : ("GpuVramBudgetExceeded / GPU_VRAM_OOM: " + raw));
}

DeviceTable ApplyFilterProjectionMap(DeviceTable &src, const ExecNode &node, DeviceId dev) {
    if (node.projection_map.empty()) { src.bindings = node.output_bindings; return std::move(src); }
    DeviceTable out; out.row_count = src.row_count; out.device_id = static_cast<int32_t>(dev); out.bindings = node.output_bindings;
    if (src.has_filter_bitmask) {
        const bool hc = src.has_filter_surviving_count;
        AttachLazyBitmaskMeta(out, std::move(src.filter_bitmask), hc ? src.filter_surviving_count : src.row_count, &src.filter_surviving_row_ids);
        out.has_filter_surviving_count = hc; ClearFilterBitmaskMeta(src);
    }
    out.columns.reserve(node.projection_map.size());
    for (size_t i = 0u; i < node.projection_map.size(); ++i) out.columns.push_back(std::move(src.columns[node.projection_map[i]]));
    return out;
}

bool ExprCanTrapOnDeadRow(const Expression &cur, int d) {
    if (d > 32) return true;
    const ExpressionClass cls = cur.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_FUNCTION && CanonicalFuncName(cur.Cast<BoundFunctionExpression>()) == "error") return true;
    if (cls == ExpressionClass::BOUND_CAST) {
        const auto &ce = cur.Cast<BoundCastExpression>();
        if (!ce.try_cast && ce.child && ce.child->return_type.id() == LogicalTypeId::VARCHAR && ce.return_type.id() != LogicalTypeId::VARCHAR) return true;
    }
    bool traps = false; ExpressionIterator::EnumerateChildren(cur, [&](const Expression &ch) { if (!traps && ExprCanTrapOnDeadRow(ch, d + 1)) traps = true; });
    return traps;
}

bool IsInternalCompressStringFunc(const Expression &e) {
    if (e.GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) return false;
    const std::string ln = CanonicalFuncName(e.Cast<BoundFunctionExpression>());
    return ln.rfind("__internal_compress_string_", 0u) == 0u;
}

bool ExprNeedsCompactedVarcharMask(const Expression &cur, int d) {
    if (d > 32) return false;
    if (ExprContainsErrorFunction(cur) || ExprCanTrapOnDeadRow(cur, 0) || IsInternalCompressStringFunc(cur)) return true;
    if (cur.return_type.id() == LogicalTypeId::VARCHAR && !ast_analysis::IsBareColOrBoundRef(cur) &&
        cur.GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) return true;
    bool hit = false;
    ExpressionIterator::EnumerateChildren(cur, [&](const Expression &ch) { if (!hit && ExprNeedsCompactedVarcharMask(ch, d + 1)) hit = true; });
    return hit;
}

bool ExprContainsComputedVarcharOrCompress(const Expression &cur, const DeviceTable &in, int d) {
    if (d > 32) return false;
    if (IsComputedVarcharExpr(cur, in) || IsInternalCompressStringFunc(cur)) return true;
    bool hit = false;
    ExpressionIterator::EnumerateChildren(cur, [&](const Expression &ch) { if (!hit && ExprContainsComputedVarcharOrCompress(ch, in, d + 1)) hit = true; });
    return hit;
}

uint64_t ComputeTableScopeKey(const DeviceTable &t) {
    uint64_t h = 0xCBF29CE484222325ULL; auto mix = [&](uint64_t v) { h = (h ^ v) * 0x100000001B3ULL; };
    mix(t.row_count); mix(t.columns.size()); mix(t.has_filter_bitmask ? 1ULL : 0ULL);
    if (t.has_filter_bitmask) { mix(t.filter_bitmask.AllocId()); mix(t.has_filter_surviving_count ? t.filter_surviving_count : 0ULL); }
    for (size_t c = 0u; c < t.columns.size(); ++c) {
        const DeviceColumn &col = t.columns[c]; mix(static_cast<uint64_t>(col.storage_kind));
        if (col.IsStoreRef()) { mix(col.ref_table_hash); mix(col.ref_col_idx); mix(col.indexed_row_ids.AllocId()); }
        else { mix(col.data.AllocId()); mix(col.offsets.AllocId()); mix(col.lengths.AllocId()); }
        mix(col.dict_codes.AllocId()); mix(col.valid_bits.AllocId());
        if (col.valid_bits.Empty() && col.borrowed_valid_bits) mix(reinterpret_cast<uintptr_t>(col.borrowed_valid_bits));
        if (c < t.bindings.size()) mix(PackBindingKey(t.bindings[c]));
    }
    return h ? h : 1ULL;
}

void ConvertDeviceTableToGpuMorsel(DeviceTable &&tbl, uint64_t mid, uint64_t roff, DeviceId dev, TenzzaStream st, uint32_t slot, bool sres, GpuMorsel &m) {
    m = GpuMorsel(); m.morsel_id = mid; m.device_id = dev; m.stream = st; m.stream_slot = slot; m.row_offset = roff;
    m.row_count = tbl.row_count; m.is_single_resident_morsel = sres; m.bindings = std::move(tbl.bindings); m.columns.reserve(tbl.columns.size());
    for (size_t c = 0u; c < tbl.columns.size(); ++c) { ColumnSlice sl; sl.column = std::move(tbl.columns[c]); sl.row_count = tbl.row_count; sl.device_id = dev; m.columns.push_back(std::move(sl)); }
    if (tbl.has_filter_bitmask && !tbl.filter_bitmask.Empty()) {
        m.filter_bitmask = StreamScopedDeviceBuf(std::move(tbl.filter_bitmask), 0ULL, slot, 0ULL, dev);
        m.has_filter_bitmask = true; m.surviving_rows = tbl.has_filter_surviving_count ? tbl.filter_surviving_count : std::numeric_limits<uint64_t>::max();
    } else m.surviving_rows = tbl.row_count;
    if (!tbl.filter_surviving_row_ids.Empty()) { m.row_ids = StreamScopedDeviceBuf(std::move(tbl.filter_surviving_row_ids), 0ULL, slot, 0ULL, dev); m.has_row_ids = true; }
}

DeviceTable ExecuteChildNodeResetPlan(ExecRuntimeState &state, const ExecNode &child, const PipelineNodeExecCallback *child_cb) {
    ScopedActivePlanGuard cg(state, nullptr);
    return (child_cb != nullptr && static_cast<bool>(*child_cb)) ? (*child_cb)(child) : ExecuteExecNode(state, child);
}

// ============================================================================
// Unified 6-Tier Predicate Cascade
// ============================================================================
struct PredCascadeOpts {
    const std::vector<uint64_t> *col_est;
    const std::vector<uint8_t> *col_enc;
    const vector<unique_ptr<Expression>> *zm_only_preds;
    const DeviceBuffer *d_zm_ids, *d_zm_bits, *in_filter_bits, *cached_row_ids;
    uint64_t zm_surv, in_surv;
    bool has_zm_ids, has_zm_bits, has_in_surv, co_skip_select;
    bool try_vcmp_first, try_direct_row_ids, allow_direct_bits, try_fixed_bits, try_chunked_varchar, try_utf8_like, compact_retry;
    PredCascadeOpts()
        : col_est(nullptr), col_enc(nullptr), zm_only_preds(nullptr), d_zm_ids(nullptr), d_zm_bits(nullptr), in_filter_bits(nullptr), cached_row_ids(nullptr),
          zm_surv(0ULL), in_surv(0ULL), has_zm_ids(false), has_zm_bits(false), has_in_surv(false), co_skip_select(false),
          try_vcmp_first(false), try_direct_row_ids(false), allow_direct_bits(true), try_fixed_bits(false),
          try_chunked_varchar(false), try_utf8_like(false), compact_retry(false) {}
};

enum PredCascadeKind : uint8_t { PC_ROW_IDS = 0u, PC_BITMASK = 1u, PC_BOOL_COL = 2u };

struct PredCascadeOut {
    PredCascadeKind kind;
    DeviceBuffer d_ids, bits;
    DeviceColumn pred;
    uint64_t surviving;
    bool has_surviving, needs_in_intersect, force_popcnt, from_co;
    const char *tag;
    PredCascadeOut() : kind(PC_BOOL_COL), surviving(0ULL), has_surviving(false), needs_in_intersect(false), force_popcnt(false), from_co(false), tag("") {}
};

bool RunUnifiedPredicateCascade(ExecRuntimeState &state, DeviceTable &tbl, const vector<unique_ptr<Expression>> &preds,
                                const PredCascadeOpts &o, PredCascadeOut &out) {
    out = PredCascadeOut();
    const vector<unique_ptr<Expression>> &zm_preds =
        (o.has_zm_ids && o.zm_only_preds && !o.zm_only_preds->empty()) ? *o.zm_only_preds : preds;
    if (o.try_vcmp_first && EvalDirect2ColVarcharCmpBitmaskOnGpu(state, tbl, preds, out.bits)) {
        out.kind = PC_BITMASK; out.needs_in_intersect = true; out.tag = "ExecuteFilterNode:select_direct_vcmp"; return true;
    }
    if (o.col_est) {
        ScopedStoreFilterEncHints enc_guard(o.col_enc);
        CostOrderedConjResult co = EvalCostOrderedConjunctionOnGpu(
            state, tbl, zm_preds, ExprLoweringSite::WHERE_FILTER, *o.col_est,
            o.has_zm_ids ? o.d_zm_ids : nullptr, o.zm_surv,
            o.in_filter_bits ? o.in_filter_bits : (o.has_zm_bits ? o.d_zm_bits : nullptr),
            o.in_filter_bits ? o.has_in_surv : o.has_zm_bits,
            o.in_filter_bits ? o.in_surv : (o.has_zm_bits ? o.zm_surv : 0ULL),
            o.cached_row_ids, o.co_skip_select);
        if (co.handled) {
            out.from_co = true;
            if (co.is_row_ids) { out.kind = PC_ROW_IDS; out.d_ids = std::move(co.d_row_ids); out.surviving = co.surviving; out.has_surviving = true; }
            else { out.kind = PC_BITMASK; out.bits = std::move(co.bitmask); out.surviving = co.surviving; out.has_surviving = co.has_surviving; out.tag = "PredicateCascade:select_co"; }
            return true;
        }
    }
    if (o.try_direct_row_ids && EvalConjunctionToRowIdsOnGpu(state, tbl, zm_preds, ExprLoweringSite::WHERE_FILTER, o.has_zm_ids ? o.d_zm_ids : nullptr, o.zm_surv, out.d_ids, out.surviving)) {
        out.kind = PC_ROW_IDS; out.has_surviving = true; return true;
    }
    if (o.allow_direct_bits) {
        if (EvalSingleVNativeEmptyPredListToBitmask(state, tbl, preds, out.bits)) {
            out.kind = PC_BITMASK; out.needs_in_intersect = true; out.tag = "PredicateCascade:select_direct_empty"; return true;
        }
        if (!o.try_vcmp_first && !o.has_zm_ids && !o.has_zm_bits && EvalDirect2ColVarcharCmpBitmaskOnGpu(state, tbl, preds, out.bits)) {
            out.kind = PC_BITMASK; out.tag = "StoreScanDirectBits:select"; return true;
        }
        if (o.try_chunked_varchar && EvalChunkedVarcharFilterToBitmask(state, tbl, preds, out.bits)) {
            out.kind = PC_BITMASK; out.tag = "ExecuteFilterNode:select_chunked"; return true;
        }
        if (o.try_fixed_bits && state.forced_variant.empty() && !o.has_zm_ids && !o.has_zm_bits && tbl.row_count >= 32768ULL) {
            std::vector<const Expression *> sf; bool all_s = !preds.empty();
            for (size_t i = 0u; i < preds.size(); ++i) {
                if (!preds[i] || preds[i]->CanThrow() || ExprContainsErrorFunction(*preds[i]) || !ast_analysis::IsSafeDirectBitmaskFixedExpr(*preds[i])) { all_s = false; break; }
                sf.push_back(preds[i].get());
            }
            bool fok = false;
            if (all_s) {
                try { fok = pruner_helpers::EvalFixedPredsDirectToBitmaskOnGpu(state, tbl, sf, ExprLoweringSite::WHERE_FILTER, out.bits); }
                catch (const OutOfRangeException &) { fok = false; } catch (const ConversionException &) { fok = false; }
            }
            if (fok) { out.kind = PC_BITMASK; out.force_popcnt = true; out.tag = "StoreScanFixedBits:select"; return true; }
        }
    }
    out.kind = PC_BOOL_COL;
    if (!(o.try_utf8_like && preds.size() == 1u && preds[0] && EvalUtf8WildcardLikeOnGpu(state, tbl, *preds[0], ExprLoweringSite::WHERE_FILTER, out.pred))) {
        auto eval_c = [&]() { out.pred = EvaluateConjunctionOnGpu(state, tbl, preds, ExprLoweringSite::WHERE_FILTER); };
        if (!o.compact_retry || !tbl.has_filter_bitmask) eval_c();
        else {
            try { eval_c(); }
            catch (const OutOfRangeException &) { EnsureCompactedOnGpu(tbl, state.device_id); if (!tbl.row_count) return false; eval_c(); }
            catch (const ConversionException &) { EnsureCompactedOnGpu(tbl, state.device_id); if (!tbl.row_count) return false; eval_c(); }
        }
    }
    if (out.pred.IsStoreRef()) EnsureFlatOnGpu(out.pred, state.device_id);
    return true;
}

#ifdef TENZZA_PACKED_VARCHAR_130
inline bool IsTzdbDictInnerCodec(uint8_t c) { return c == TZDB_INNER_VARCHAR_SORTED_FC_DICT || c == TZDB_INNER_VARCHAR_DICT_SUBSTREAM || c == TZDB_INNER_DICT_BP || c == TZDB_INNER_DICT_BYTE_SPLIT; }

bool IsStoreColResident(const StoreScanSource &src, const StoreColSpec &sp, const std::unordered_map<uint32_t, DeviceColumn> *refs, TenzzaColumnStorageKind *sk_out = nullptr) {
    if (refs && refs->find(sp.cidx) != refs->end()) return true;
    if (!src.store) return false;
    TenzzaColumnStorageKind sk = TENZZA_STORAGE_FLAT;
    if (!MapStoreLayoutToStorageKind(src.store->has_col({src.table_hash, src.total_rows, sp.cidx, 0u}), sp.is_varchar, sk)) return false;
    if (sk_out) *sk_out = sk;
    return true;
}

enum class ScanStorePinStatus : uint8_t {
    Pinned = 0,
    NotResident = 1,
    Failed = 2,
};

// RAII pin guard for active compressed-store scan columns (projected outputs and filter inputs).
// Verifies residency before and after set_table_pinned and unpins only columns whose pinned state
// transitioned from false to true (preserving user pins).
class ScopedScanStorePinGuard {
public:
    explicit ScopedScanStorePinGuard(const TenzzaColumnStoreAPI *store) : store_(store) {}
    ~ScopedScanStorePinGuard() { ReleaseOwnedPins(); }
    ScopedScanStorePinGuard(const ScopedScanStorePinGuard &) = delete;
    ScopedScanStorePinGuard &operator=(const ScopedScanStorePinGuard &) = delete;

    ScanStorePinStatus Pin(const StoreScanSource &src, uint32_t cidx, bool is_varchar) {
        if (!store_ || !store_->has_col || !store_->set_table_pinned || !store_->pinned_bytes) {
            return ScanStorePinStatus::Failed;
        }
        const std::pair<uint64_t, uint32_t> key(src.table_hash, cidx);
        StoreColSpec check_sp;
        check_sp.cidx = cidx;
        check_sp.is_varchar = is_varchar;
        if (HasTracked(key)) {
            return IsStoreColResident(src, check_sp, nullptr)
                       ? ScanStorePinStatus::Pinned
                       : ScanStorePinStatus::NotResident;
        }
        if (!IsStoreColResident(src, check_sp, nullptr)) {
            return ScanStorePinStatus::NotResident;
        }
        const uint64_t before = store_->pinned_bytes();
        uint64_t after = before;
        const int rc = store_->set_table_pinned(src.table_hash, &cidx, 1u, 1, &after);
        if (rc != 0) {
            return ScanStorePinStatus::Failed;
        }
        if (!IsStoreColResident(src, check_sp, nullptr)) {
            return ScanStorePinStatus::NotResident;
        }
        tracked_pins_.push_back(key);
        if (after > before) {
            owned_pins_.push_back(key);
        }
        return ScanStorePinStatus::Pinned;
    }

    bool PinStoreRefColumn(const StoreScanSource &src, const DeviceColumn &col) {
        if (!col.IsStoreRef()) return true;
        if (col.ref_table_hash != src.table_hash || col.ref_table_rows != src.total_rows ||
            col.row_count != src.total_rows) {
            return false;
        }
        return Pin(src, col.ref_col_idx, col.dtype == TENZZA_DTYPE_VARCHAR) ==
               ScanStorePinStatus::Pinned;
    }

    bool PinTableRefs(const StoreScanSource &src, const DeviceTable &tbl) {
        for (size_t c = 0u; c < tbl.columns.size(); ++c) {
            if (!PinStoreRefColumn(src, tbl.columns[c])) {
                return false;
            }
        }
        return true;
    }

    bool PinLoadedRef(const StoreScanSource &src, const DeviceColumn &col,
                      const StoreColSpec &sp) {
        if (col.row_count != src.total_rows || col.dtype != sp.dtype ||
            (col.dtype == TENZZA_DTYPE_VARCHAR) != sp.is_varchar) {
            return false;
        }
        if (!col.IsStoreRef()) {
            if (!col.IsFlat()) return false;
            if (src.total_rows > 0ULL) {
                if (col.dtype == TENZZA_DTYPE_VARCHAR) {
                    const uint64_t off_bytes = SaturatingMulU64(
                        SaturatingAddU64(src.total_rows, 1ULL), sizeof(uint32_t));
                    if (col.offsets.Empty() || col.offsets.SizeBytes() < off_bytes ||
                        (col.byte_count > 0ULL &&
                         (col.data.Empty() || col.data.SizeBytes() < col.byte_count))) {
                        return false;
                    }
                } else {
                    const uint64_t elem_bytes = DTypeElementBytes(col.dtype);
                    if (col.data.Empty() || elem_bytes == 0ULL ||
                        col.data.SizeBytes() < SaturatingMulU64(src.total_rows, elem_bytes)) {
                        return false;
                    }
                }
                if (col.has_nulls &&
                    (col.valid_bits.Empty() ||
                     col.valid_bits.SizeBytes() <
                         SaturatingMulU64(BitmaskWordCount(src.total_rows), sizeof(uint64_t)))) {
                    return false;
                }
            }
            return true;
        }
        if (col.ref_col_idx != sp.cidx) return false;
        return PinStoreRefColumn(src, col);
    }

    void ReleaseOwnedPins() {
        if (!store_ || !store_->set_table_pinned) {
            owned_pins_.clear();
            tracked_pins_.clear();
            return;
        }
        for (size_t i = owned_pins_.size(); i > 0u; --i) {
            const uint32_t cid = owned_pins_[i - 1u].second;
            (void)store_->set_table_pinned(owned_pins_[i - 1u].first, &cid, 1u, 0, nullptr);
        }
        owned_pins_.clear();
        tracked_pins_.clear();
    }

private:
    bool HasTracked(const std::pair<uint64_t, uint32_t> &key) const {
        for (size_t i = 0u; i < tracked_pins_.size(); ++i) {
            if (tracked_pins_[i] == key) return true;
        }
        return false;
    }

    const TenzzaColumnStoreAPI *store_;
    std::vector<std::pair<uint64_t, uint32_t>> tracked_pins_;
    std::vector<std::pair<uint64_t, uint32_t>> owned_pins_;
};

// Saturating live-VRAM bound for mask/predicate evaluation and selected output materialization
// inside ExecuteStoreScanOrFilterCore (above N/16 emit_lazy retains zero-copy StoreRef + bitmask,
// synthesizing only rowid when projected; at or below N/16 MaterializeSelectedStoreColsOnGpu
// compacts at most ceil(N/16) rows).
uint64_t ComputeFilteredCompressedScanEvalBytes(uint64_t total_rows,
                                                const std::vector<StoreColSpec> &out_cols,
                                                const std::vector<StoreColSpec> &flt_cols) {
    if (total_rows == 0ULL) return 0ULL;
    const uint64_t mask_bytes = SaturatingMulU64(BitmaskWordCount(total_rows), sizeof(uint64_t));
    const uint64_t bool_pred_bytes = SaturatingAddU64(total_rows, mask_bytes);
    const uint64_t rids_bytes = SaturatingMulU64(total_rows, sizeof(uint32_t));
    uint64_t eval_bytes =
        SaturatingAddU64(SaturatingAddU64(mask_bytes, bool_pred_bytes), rids_bytes);

    bool any_rowid = false;
    for (size_t i = 0u; i < out_cols.size(); ++i) {
        if (out_cols[i].is_row_id) any_rowid = true;
    }
    const uint64_t compact_rows =
        (total_rows <= 4096ULL) ? total_rows : ((total_rows + 15ULL) / 16ULL);
    const uint64_t compact_valid_bytes =
        SaturatingMulU64(BitmaskWordCount(compact_rows), sizeof(uint64_t));
    uint64_t out_bytes = 0ULL;
    for (size_t i = 0u; i < out_cols.size(); ++i) {
        const uint64_t elem_b =
            out_cols[i].is_varchar ? 32ULL : static_cast<uint64_t>(DTypeElementBytes(out_cols[i].dtype));
        const uint64_t col_out =
            SaturatingAddU64(SaturatingMulU64(compact_rows, elem_b),
                             out_cols[i].is_row_id ? 0ULL : compact_valid_bytes);
        out_bytes = SaturatingAddU64(out_bytes, col_out);
    }
    const uint64_t full_rowid_synth_bytes =
        any_rowid ? SaturatingAddU64(SaturatingMulU64(total_rows, 16ULL), total_rows) : 0ULL;
    eval_bytes = SaturatingAddU64(
        eval_bytes,
        std::max<uint64_t>(mask_bytes, std::max<uint64_t>(out_bytes, full_rowid_synth_bytes)));

    std::unordered_set<uint32_t> seen_vflt;
    const uint64_t vflt_chunk_bytes =
        SaturatingMulU64(std::min<uint64_t>(total_rows, 2097152ULL), 32ULL);
    for (size_t i = 0u; i < flt_cols.size(); ++i) {
        if (flt_cols[i].is_varchar && seen_vflt.insert(flt_cols[i].cidx).second) {
            eval_bytes = SaturatingAddU64(eval_bytes, vflt_chunk_bytes);
        }
    }
    return eval_bytes;
}

uint8_t ClassifyTzdbFilterColEncoding(const TzdbTableHandle &tz, const StoreColSpec &sp) {
    if (sp.is_row_id || sp.cidx >= tz.num_cols() || !tz.rg_count()) return STORE_FENC_UNKNOWN;
    const uint32_t srgs = std::min<uint32_t>(tz.rg_count(), 16u); uint32_t ne = 0u, dr = 0u, cr = 0u, bp = 0u;
    for (uint32_t rg = 0u; rg < srgs; ++rg) {
        const auto &cd = tz.chunk(sp.cidx, rg); if (!cd.row_count) continue; ++ne;
        if (sp.is_varchar) { if (cd.validity_mode == TZDB_VAL_ALL_NULL || cd.inner_codec == TZDB_INNER_CONSTANT || IsTzdbDictInnerCodec(cd.inner_codec)) ++dr; }
        else if (cd.validity_mode == TZDB_VAL_ALL_NULL || cd.inner_codec == TZDB_INNER_CONSTANT || cd.inner_codec == TZDB_INNER_RLE) ++cr;
        else if (cd.inner_codec == TZDB_INNER_BYTE_SPLIT || cd.inner_codec == TZDB_INNER_FOR_BP || cd.inner_codec == TZDB_INNER_DELTA_FOR_BP || IsTzdbDictInnerCodec(cd.inner_codec)) ++bp;
    }
    if (!ne) return STORE_FENC_UNKNOWN;
    if (sp.is_varchar) return (dr == ne) ? STORE_FENC_VARCHAR_DICT : STORE_FENC_VARCHAR_RAW_FSST;
    return (cr == ne) ? STORE_FENC_FIXED_CONST_RLE : ((cr + bp == ne) ? STORE_FENC_FIXED_BITPACKED : STORE_FENC_FIXED_FLAT);
}

bool BuildStoreTableFromRefs(const StoreScanSource &src, const std::vector<StoreColSpec> &specs, const vector<ColumnBinding> &binds,
                             const std::vector<uint8_t> &amask, const std::unordered_map<uint32_t, DeviceColumn> &refs, int32_t dev, DeviceTable &tbl) {
    tbl = DeviceTable(); tbl.row_count = src.total_rows; tbl.device_id = dev; tbl.bindings = binds; tbl.columns.resize(specs.size());
    for (size_t i = 0u; i < specs.size(); ++i) {
        if (!amask[i]) { tbl.columns[i].logical_type = specs[i].logical_type; tbl.columns[i].dtype = specs[i].dtype; tbl.columns[i].row_count = src.total_rows; tbl.columns[i].device_id = dev; continue; }
        auto rit = refs.find(specs[i].cidx); if (rit == refs.end()) return false;
        DeviceColumn c = ShareColumn(rit->second); c.logical_type = specs[i].logical_type; tbl.columns[i] = std::move(c);
    }
    return true;
}

bool BuildTzdbZoneMapSelection(ExecRuntimeState &state, const StoreScanSource &src, const std::vector<StoreColSpec> &fspecs,
                               const vector<ColumnBinding> &fbinds, const vector<unique_ptr<Expression>> &preds,
                               DeviceBuffer &d_ids, DeviceBuffer &d_bits, uint64_t &surv, bool &hids, bool &hbits, bool &all_pruned) {
    all_pruned = false; RowGroupPruneResult pr;
    if (!src.tz || !PruneTzdbRowGroupsFromGpuPreds(*src.tz, fspecs, fbinds, preds, pr)) return false;
    if (pr.pruned_rgs > 0u) AddStorageRgPruned(static_cast<int64_t>(pr.pruned_rgs));
    if (pr.surviving.empty()) { SetTzdbStorageStatsMeta(*src.tz); all_pruned = true; return true; }
    if (!pr.pruned_rgs || !pr.surviving_rows || src.total_rows < 262144ULL || src.total_rows > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) return false;
    std::vector<std::pair<uint64_t, uint64_t>> spans;
    for (size_t i = 0u; i < pr.surviving.size(); ++i) {
        const uint64_t rs = pr.surviving[i].row_start, rc = pr.surviving[i].row_count;
        if (!spans.empty() && spans.back().first + spans.back().second == rs) spans.back().second += rc; else spans.push_back(std::make_pair(rs, rc));
    }
    const bool comp_ok = !spans.empty() && spans.size() <= 4u && SaturatingMulU64(pr.surviving_rows, 4ULL) < SaturatingMulU64(src.total_rows, 3ULL);
    const bool mult_ok = spans.size() > 4u && SaturatingMulU64(pr.surviving_rows, 4ULL) < src.total_rows && pr.surviving_rows <= 16000000ULL;
    if (spans.size() == 1u && (SaturatingMulU64(pr.surviving_rows, 2ULL) < src.total_rows || pr.surviving_rows <= 16000000ULL)) {
        d_ids = MakeArangeI32OnGpu(static_cast<int64_t>(spans[0].first), spans[0].second, state.device_id); state.RecordKernelLaunch(1ULL); surv = spans[0].second; hids = true;
    } else if ((comp_ok && pr.surviving_rows <= 16000000ULL) || mult_ok) {
        if (GetPrimitivesApi().fill_spans_u32) {
            std::vector<uint32_t> hs(spans.size()), ho(spans.size()), hl(spans.size()); uint64_t run = 0ULL;
            for (size_t s = 0u; s < spans.size(); ++s) { hs[s] = static_cast<uint32_t>(spans[s].first); ho[s] = static_cast<uint32_t>(run); hl[s] = static_cast<uint32_t>(spans[s].second); run += spans[s].second; }
            if (run > 0ULL) {
                d_ids.Allocate(SaturatingMulU64(run, sizeof(uint32_t)), state.device_id);
                CheckPrimStatus(GetPrimitivesApi().fill_spans_u32(&hs[0], &ho[0], &hl[0], static_cast<uint32_t>(spans.size()), run, d_ids.As<uint32_t>(), state.device_id), "StoreScanZM:fill_spans_u32");
                state.RecordKernelLaunch(1ULL); surv = run; hids = true;
            }
        }
    } else if (comp_ok) { d_bits = pruner_helpers::BuildCompactSpanBitmaskOnGpu(spans, src.total_rows, state.device_id); surv = pr.surviving_rows; hbits = !d_bits.Empty(); }
    return hids || hbits;
}

bool ExecuteColdTzdbLimitEarlyStop(ExecRuntimeState &state, const ExecNode &root, const ExecNode &leaf,
                                   const std::vector<const ExecNode *> &ops_bu, uint64_t row_limit,
                                   DeviceTable &out) {
    if (!row_limit || leaf.kind != ExecNodeKind::SEQ_SCAN) return false;
    if (!state.forced_variant.empty() && state.forced_variant != "scan.filtered" &&
        state.forced_variant.rfind("expr.", 0u) != 0u && state.forced_variant.rfind("str.", 0u) != 0u) return false;
    StoreScanSource src; std::vector<StoreColSpec> scan_specs;
    if (!scan_source_detail::ResolveStoreScanSourceCore(state, leaf, src) || !src.tz || src.tz->rg_count() <= 1u ||
        !ResolveScanOutputSpecs(src, leaf, scan_specs)) return false;
    const ExecNode *fflt = (!ops_bu.empty() && ops_bu[0]->kind == ExecNodeKind::FILTER) ? ops_bu[0] : nullptr;
    std::vector<StoreColSpec> fspecs; vector<ColumnBinding> fbinds;
    vector<unique_ptr<Expression>> preds; std::vector<uint8_t> fused;
    if (!scan_source_detail::CollectStoreScanFilterSpecsAndPredsCore(src, leaf, fflt, scan_specs, fspecs, fbinds, preds, fused)) return false;
    for (size_t i = 0u; i < preds.size(); ++i) if (preds[i] && ExprContainsErrorFunction(*preds[i])) return false;
    std::vector<StoreColSpec> out_specs;
    if (fflt && !fflt->projection_map.empty()) {
        for (size_t i = 0u; i < fflt->projection_map.size(); ++i) {
            if (fflt->projection_map[i] >= scan_specs.size()) return false;
            out_specs.push_back(scan_specs[fflt->projection_map[i]]);
        }
    } else out_specs = scan_specs;
    const vector<ColumnBinding> &post_binds = fflt ? fflt->output_bindings : leaf.output_bindings;
    if (out_specs.size() != post_binds.size()) return false;
    bool any_cold = false;
    auto col_ok = [&](const StoreColSpec &sp) -> bool {
        if (sp.is_row_id) return true;
        if (sp.cidx >= src.tz->num_cols()) return false;
        if (!IsStoreColResident(src, sp, nullptr)) any_cold = true;
        TenzzaDType rdt = sp.dtype;
        if (!TryMapLogicalTypeToBridgeDType(src.tz->duckdb_types()[sp.cidx], rdt)) return false;
        return sp.is_varchar || (DTypeElementBytes(rdt) > 0ULL && static_cast<uint64_t>(src.tz->col_schema(sp.cidx).type_width) == DTypeElementBytes(rdt));
    };
    for (size_t i = 0u; i < out_specs.size(); ++i) if (!col_ok(out_specs[i])) return false;
    for (size_t i = 0u; i < fspecs.size(); ++i) if (!col_ok(fspecs[i])) return false;
    if (!any_cold) return false;
    for (size_t i = 0u; i < leaf.output_types.size(); ++i) CheckNonBinaryCollationInTypeOrThrow(leaf.output_types[i]);
    for (size_t i = 0u; i < root.output_types.size(); ++i) CheckNonBinaryCollationInTypeOrThrow(root.output_types[i]);
    for (size_t i = 0u; i < preds.size(); ++i) if (preds[i]) CheckNonBinaryCollationOrThrow(*preds[i]);

    std::vector<uint32_t> surv_rgs; uint32_t pruned_rgs = 0u;
    if (!preds.empty()) {
        RowGroupPruneResult pr;
        if (PruneTzdbRowGroupsFromGpuPreds(*src.tz, fspecs, fbinds, preds, pr)) {
            pruned_rgs = pr.pruned_rgs; surv_rgs.reserve(pr.surviving.size());
            for (size_t i = 0u; i < pr.surviving.size(); ++i) surv_rgs.push_back(pr.surviving[i].rg_idx);
        }
    }
    if (surv_rgs.empty() && pruned_rgs == 0u) {
        surv_rgs.reserve(src.tz->rg_count());
        for (uint32_t rg = 0u; rg < src.tz->rg_count(); ++rg) surv_rgs.push_back(rg);
    }
    SetTzdbStorageStatsMeta(*src.tz);
    if (pruned_rgs > 0u) AddStorageRgPruned(static_cast<int64_t>(pruned_rgs));
    state.RecordVariant("scan.filtered", "filtered_scan");
    const int32_t d32 = state.device_id;
    if (surv_rgs.empty()) { state.RecordKernelLaunch(1ULL); out = MakeEmptyNodeTable(root, d32); return true; }

    std::vector<const ExecNode *> rem(fflt ? (ops_bu.begin() + 1) : ops_bu.begin(), ops_bu.end());
    bool rem_proj_safe = true;
    for (size_t i = 0u; rem_proj_safe && i < rem.size(); ++i) {
        if (rem[i]->kind != ExecNodeKind::PROJECTION) { rem_proj_safe = false; break; }
        for (size_t e = 0u; e < rem[i]->expressions.size(); ++e)
            if (rem[i]->expressions[e] && ExprContainsErrorFunction(*rem[i]->expressions[e])) { rem_proj_safe = false; break; }
    }
    ScopedScanMorselRecursionGuard rg_guard(state);
    const auto &papi = GetPrimitivesApi();
    std::vector<DeviceTable> outs; uint64_t collected = 0ULL;
    for (size_t ri = 0u; ri < surv_rgs.size() && collected < row_limit; ++ri) {
        CheckScanCancelled(state, papi);
        const uint32_t rg = surv_rgs[ri], rg_rc = src.tz->row_count(rg);
        if (!rg_rc) continue;
        std::vector<uint32_t> one_rg(1u, rg);
        std::unordered_map<uint64_t, DeviceColumn> loaded;
        auto load_spec = [&](const StoreColSpec &sp, DeviceColumn &dst) -> bool {
            const uint64_t key = sp.is_row_id ? std::numeric_limits<uint64_t>::max() : static_cast<uint64_t>(sp.cidx);
            auto it = loaded.find(key);
            if (it != loaded.end()) { dst = ShareColumn(it->second); if (dst.logical_type != sp.logical_type) dst = CastColumnOnGpu(state, dst, sp.logical_type); return true; }
            LogicalType raw_lt = sp.is_row_id ? sp.logical_type : src.tz->duckdb_types()[sp.cidx];
            TenzzaDType raw_dt = sp.dtype;
            if (!sp.is_row_id) (void)TryMapLogicalTypeToBridgeDType(raw_lt, raw_dt);
            TzdbGpuColSpec tsp(sp.storage_idx, sp.cidx, raw_lt, raw_dt, sp.is_varchar, sp.is_row_id);
            DeviceColumn col;
            if (!LoadTzdbColumnRgsToGpu(*src.tz, tsp, one_rg, static_cast<uint64_t>(rg_rc), d32, col)) return false;
            loaded[key] = ShareColumn(col);
            if (col.logical_type != sp.logical_type) col = CastColumnOnGpu(state, col, sp.logical_type);
            dst = std::move(col); return true;
        };
        DeviceBuffer d_ids; uint64_t surv = static_cast<uint64_t>(rg_rc); bool filtered = false;
        if (!preds.empty()) {
            DeviceTable ftbl; ftbl.row_count = surv; ftbl.device_id = d32; ftbl.bindings = fbinds; ftbl.columns.reserve(fspecs.size());
            for (size_t c = 0u; c < fspecs.size(); ++c) { DeviceColumn col; if (!load_spec(fspecs[c], col)) return false; ftbl.columns.push_back(std::move(col)); }
            ScopedActivePlanGuard fg(state, fflt ? &fflt->phys_plan : &leaf.phys_plan);
            DeviceColumn pcol = EvaluateConjunctionOnGpu(state, ftbl, preds, ExprLoweringSite::WHERE_FILTER);
            if (pcol.IsStoreRef()) EnsureFlatOnGpu(pcol, d32);
            if (pcol.dtype != TENZZA_DTYPE_BOOL) pcol = CastColumnOnGpu(state, pcol, LogicalType::BOOLEAN);
            surv = SelectBoolPredU32OnGpu(state, pcol, ftbl.row_count, ftbl.row_count, d_ids, "ColdTzdbLimit:select");
            filtered = true;
        }
        AddStorageRgLoaded(1);
        if (!surv) continue;
        const uint64_t take = rem_proj_safe ? std::min<uint64_t>(surv, row_limit - collected) : surv;
        DeviceBuffer ar;
        const bool slice_unfilt = (!filtered && take < static_cast<uint64_t>(rg_rc));
        if (slice_unfilt) ar = MakeArangeI32OnGpu(0LL, take, d32);
        const bool gather_filt = (filtered && (surv < static_cast<uint64_t>(rg_rc) || take < surv));
        DeviceTable rtbl; rtbl.row_count = take; rtbl.device_id = d32; rtbl.bindings = post_binds; rtbl.columns.reserve(out_specs.size());
        for (size_t c = 0u; c < out_specs.size(); ++c) {
            DeviceColumn col; if (!load_spec(out_specs[c], col)) return false;
            if (gather_filt) col = GatherColumn(col, d_ids.As<int32_t>(), take, false, d32);
            else if (slice_unfilt) col = GatherColumn(col, ar.As<int32_t>(), take, false, d32);
            rtbl.columns.push_back(std::move(col));
        }
        if (!rem.empty()) rtbl = scan_source_detail::ApplyLinearUnaryOpsOnMorsel(state, rem, std::move(rtbl), false);
        if (rtbl.has_filter_bitmask) EnsureCompactedOnGpu(rtbl, d32);
        if (rtbl.row_count > 0ULL) { collected = SaturatingAddU64(collected, rtbl.row_count); outs.push_back(std::move(rtbl)); }
    }
    if (outs.empty()) out = MakeEmptyNodeTable(root, d32);
    else if (outs.size() == 1u) { out = std::move(outs[0]); out.bindings = root.output_bindings; }
    else out = ConcatDeviceTablesOnGpu(state, outs, root.output_types, root.output_bindings);
    return true;
}
#endif

ScanDispatchKind ResolveEffectiveScanDispatch(const ExecRuntimeState & /*state*/, const ExecNode &node,
                                              const PhysicalNodePlan &plan) {
    const ScanDispatchKind raw = plan.scan_dispatch;
    if (node.kind == ExecNodeKind::FILTER || node.kind == ExecNodeKind::PROJECTION) {
        return (raw == ScanDispatchKind::StandardScan) ? ScanDispatchKind::FusedStoreScanFilterProj : raw;
    }
    if (node.kind == ExecNodeKind::LIMIT) {
        if (raw == ScanDispatchKind::DistinctLimitStream || raw == ScanDispatchKind::EarlyStopLimit)
            return ScanDispatchKind::StandardScan;
        return raw;
    }
    if (node.kind == ExecNodeKind::TOP_N) {
        if (raw == ScanDispatchKind::TopNStoreScan) return ScanDispatchKind::StandardScan;
        return raw;
    }
    if (IsScanLeafKind(node.kind)) {
        if (plan.cost_selected) return raw;
        return (node.kind == ExecNodeKind::SEQ_SCAN) ? ScanDispatchKind::DirectResidentScan : ScanDispatchKind::StandardScan;
    }
    return raw;
}

DeviceTable ExecuteScanLeafViaSource(ExecRuntimeState &state, const ExecNode &node,
                                     const PhysicalNodePlan &plan, bool allow_direct_resident) {
    if (node.kind == ExecNodeKind::SEQ_SCAN) {
        if (!node.table_function.function) throw NotImplementedException("TableFunction without scan function is unsupported");
        DeviceTable fo;
        if (state.use_morsel_pipeline && ExecuteMorselScanFilterProjPipeline(state, node, fo, &plan)) return fo;
#ifdef TENZZA_PACKED_VARCHAR_130
        if (allow_direct_resident && !state.use_morsel_pipeline &&
            scan_source_detail::ExecuteStoreScanOrFilterCore(state, node, nullptr, fo, true, &plan)) return fo;
#else
        (void)allow_direct_resident;
#endif
    }
    GpuScanSource source(state, node, nullptr, &plan, true);
    std::vector<DeviceTable> parts; DeviceTable p; bool sr = false;
    while (source.NextDeviceTableMorsel(static_cast<DeviceId>(state.device_id), state.active_stream, 0u, 0ULL, p, sr)) {
        if (sr && source.IsExhausted() && parts.empty()) return p;
        if (p.row_count > 0ULL) parts.push_back(std::move(p));
        p = DeviceTable();
    }
    if (parts.empty()) return MakeEmptyNodeTable(node, state.device_id);
    return (parts.size() == 1u) ? std::move(parts[0]) : ConcatDeviceTablesOnGpu(state, parts, node.output_types, node.output_bindings);
}

DeviceTable ExecuteFusedFilterDispatch(ExecRuntimeState &state, const ExecNode &node,
                                       const PhysicalNodePlan &plan, const PipelineNodeExecCallback *child_cb) {
    CheckQueryCancelled(state.exec_ctx.client);
    DeviceTable out;
    if (state.use_morsel_pipeline && ExecuteMorselScanFilterProjPipeline(state, node, out, &plan)) return out;
    const bool child_dag_cached =
        (node.children.size() == 1u && node.children[0] && state.dag_cte_cache != nullptr &&
         state.dag_cte_cache->FindBinding(*node.children[0]) != nullptr);
    if (node.children.size() == 1u && node.children[0] &&
        (node.children[0]->kind == ExecNodeKind::WINDOW || node.children[0]->kind == ExecNodeKind::PROJECTION) &&
        !child_dag_cached && ExecutePartitionedQualifyFilterNode(state, node, out, &plan)) return out;
#ifdef TENZZA_PACKED_VARCHAR_130
    if (node.children.size() == 1u && node.children[0] && node.children[0]->kind == ExecNodeKind::SEQ_SCAN &&
        !child_dag_cached && scan_source_detail::ExecuteStoreScanOrFilterCore(state, *node.children[0], &node, out, true, &node.children[0]->phys_plan)) return out;
#endif
    DeviceTable in; bool rh = false;
    if (node.children.size() == 1u && node.children[0] && !node.expressions.empty() && !child_dag_cached) {
        const ExecNode *ch = node.children[0].get();
        const ExecNode *mp = (ch->kind == ExecNodeKind::PROJECTION && ch->children.size() == 1u && ch->children[0] && ch->children[0]->kind == ExecNodeKind::AGGREGATE) ? ch : nullptr;
        const ExecNode *ac = mp ? mp->children[0].get() : (ch->kind == ExecNodeKind::AGGREGATE ? ch : nullptr);
        if (ac && !(state.dag_cte_cache != nullptr && state.dag_cte_cache->FindBinding(*ac) != nullptr)) {
            const uint64_t mc = ExtractHavingMinGroupCount(*ac, mp, node.expressions);
            if (mc > 1ULL) {
                GroupedAggExecOptions opts; opts.min_group_count = mc;
                {
                    ScopedActivePlanGuard ag(state, &ac->phys_plan);
                    ScopedGpuProfileNode ap(state.profiler, "AGGREGATE", 0ULL);
                    in = ExecuteAggregateNodeImpl(state, *ac, &opts);
                    ap.SetRowsOut(in.row_count);
                }
                if (mp) {
                    ScopedActivePlanGuard mg(state, &mp->phys_plan);
                    ScopedGpuProfileNode pp(state.profiler, "PROJECTION", in.row_count);
                    in = scan_source_detail::ExecuteUnifiedProjectionNodeWithInput(state, *mp, std::move(in));
                    pp.SetRowsOut(in.row_count);
                }
                rh = true;
            }
        }
    }
    if (!rh) in = ExecuteChildNodeResetPlan(state, *node.children[0], child_cb);
    return scan_source_detail::ApplyFilterNodeOnMorselCore(state, node, std::move(in));
}

DeviceTable ExecuteFusedProjectionDispatch(ExecRuntimeState &state, const ExecNode &node,
                                           const PhysicalNodePlan &plan, const PipelineNodeExecCallback *child_cb) {
    CheckQueryCancelled(state.exec_ctx.client);
    DeviceTable out;
    if (state.use_morsel_pipeline && ExecuteMorselScanFilterProjPipeline(state, node, out, &plan)) return out;
    if (node.is_scalar_subquery_error_guard && ExecuteScalarSubqueryErrorGuardProjection(state, node, out)) return out;
#ifdef TENZZA_PACKED_VARCHAR_130
    const bool child_dag_cached =
        (node.children.size() == 1u && node.children[0] && state.dag_cte_cache != nullptr &&
         (state.dag_cte_cache->FindBinding(*node.children[0]) != nullptr ||
          (node.children[0]->kind == ExecNodeKind::FILTER &&
           node.children[0]->children.size() == 1u && node.children[0]->children[0] &&
           state.dag_cte_cache->FindBinding(*node.children[0]->children[0]) != nullptr)));
    if (!child_dag_cached && node.children.size() == 1u && node.children[0]) {
        bool pcomp = false;
        for (size_t i = 0u; i < node.expressions.size(); ++i) {
            if (node.expressions[i] && ExprNeedsCompactedVarcharMask(*node.expressions[i], 0)) { pcomp = true; break; }
        }
        if (pcomp) {
            const ExecNode *ch = node.children[0].get(); DeviceTable sin; bool got = false;
            if (ch->kind == ExecNodeKind::SEQ_SCAN && ch->table_function.function) {
                ScopedActivePlanGuard cg(state, &ch->phys_plan);
                got = scan_source_detail::ExecuteStoreScanOrFilterCore(state, *ch, nullptr, sin, false, &ch->phys_plan);
            } else if (ch->kind == ExecNodeKind::FILTER && ch->children.size() == 1u && ch->children[0] &&
                       ch->children[0]->kind == ExecNodeKind::SEQ_SCAN && ch->children[0]->table_function.function &&
                       !(state.dag_cte_cache != nullptr && state.dag_cte_cache->FindBinding(*ch->children[0]) != nullptr)) {
                ScopedActivePlanGuard cg(state, &ch->phys_plan);
                got = scan_source_detail::ExecuteStoreScanOrFilterCore(state, *ch->children[0], ch, sin, false, &ch->children[0]->phys_plan);
            }
            if (got) return scan_source_detail::ExecuteUnifiedProjectionNodeWithInput(state, node, std::move(sin));
        }
    }
#else
    (void)plan;
#endif
    DeviceTable in = ExecuteChildNodeResetPlan(state, *node.children[0], child_cb);
    return scan_source_detail::ExecuteUnifiedProjectionNodeWithInput(state, node, std::move(in));
}

} // namespace

// ============================================================================
// GpuScanSourceDesc & 3-Facet GpuScanSource Implementation
// ============================================================================

GpuScanSourceDesc BuildGpuScanSourceDesc(ExecRuntimeState &state, const ExecNode &sn,
                                         const PhysicalNodePlan *plan_opt,
                                         const AqeScanModeDecision *preselected_mode_opt,
                                         AqeScanModeDecision *resolved_mode_out) {
    GpuScanSourceDesc d;
    if (resolved_mode_out != nullptr) *resolved_mode_out = AqeScanModeDecision();
    const PhysicalNodePlan *ep = plan_opt ? plan_opt : &sn.phys_plan;
    d.allow_sip_bloom = !IsScanTier1Base(state, ep) && (!ep || ep->use_sip_bloom);
    d.pushed_filter_count = static_cast<uint32_t>(sn.expressions.size() + (sn.table_filters ? sn.table_filters->filters.size() : 0u));
    for (size_t i = 0u; i < sn.column_ids.size(); ++i) if (!sn.column_ids[i].IsVirtualColumn()) d.projected_col_indices.push_back(sn.column_ids[i].GetPrimaryIndex());
    switch (sn.kind) {
    case ExecNodeKind::EMPTY_RESULT: d.source_kind = GpuScanSourceKind::EMPTY_RESULT; return d;
    case ExecNodeKind::DUMMY_SCAN: d.source_kind = GpuScanSourceKind::DUMMY_SCAN; d.initial_morsel_rows = 1ULL; return d;
    case ExecNodeKind::CHUNK_GET: d.source_kind = GpuScanSourceKind::CHUNK_GET; d.initial_morsel_rows = sn.inline_collection ? static_cast<uint64_t>(sn.inline_collection->Count()) : 0ULL; return d;
    case ExecNodeKind::EXPRESSION_GET: d.source_kind = GpuScanSourceKind::EXPRESSION_GET; d.initial_morsel_rows = sn.expression_rows.size(); return d;
    case ExecNodeKind::DIRECT_STORAGE_SCAN: d.source_kind = GpuScanSourceKind::DIRECT_LAKEHOUSE; return d;
    case ExecNodeKind::SEQ_SCAN: break;
    default: d.source_kind = GpuScanSourceKind::DUCKDB_MVCC_STREAM; return d;
    }
    bool is_res = false;
#ifdef TENZZA_PACKED_VARCHAR_130
    StoreScanSource ssrc;
    if (scan_source_detail::ResolveStoreScanSourceCore(state, sn, ssrc)) { d.mvcc_status = TableMvccCacheStatus::CLEAN_COMMITTED; d.committed_epoch = ssrc.table_hash; is_res = true; }
#endif
    d.source_kind = is_res ? GpuScanSourceKind::RESIDENT_STORE : GpuScanSourceKind::DUCKDB_MVCC_STREAM;
    const AqeScanModeDecision dec =
        (preselected_mode_opt != nullptr)
            ? *preselected_mode_opt
            : scan_source_detail::SelectScanMorselMode(state, sn, ep, false);
    if (resolved_mode_out != nullptr) *resolved_mode_out = dec;
    d.aqe_planned_choice = dec.mode;
    d.morsel_mode = (dec.mode == AqeScanMorselChoice::StreamingRowGroup)
                        ? MorselMode::StreamingRowGroup
                        : MorselMode::WholeResident;
    d.switched_from_streaming =
        dec.aqe_switched_to_resident_passthrough ||
        dec.aqe_switched_to_compressed_cold_load ||
        dec.aqe_switched_to_filtered_compressed_scan;
    d.filtered_scan_cold_load_authorized = dec.filtered_scan_cold_load_authorized;
    d.initial_morsel_rows = dec.morsel_rows;
    d.num_streams = dec.num_streams;
    return d;
}

ScanOperatorDescriptor GpuScanSource::Describe(const ExecNode &node) {
    ScanOperatorDescriptor d;
    d.dispatch = node.phys_plan.scan_dispatch; d.strategy = node.phys_plan.scan_strategy;
    d.aot_gate_class = node.phys_plan.aot_gate_class; d.data_feature_trust = node.phys_plan.data_feature_trust;
    d.supports_aqe = node.phys_plan.aqe_fallback.allow_morsel_chunking || node.phys_plan.use_morsel_streaming ||
                     node.kind == ExecNodeKind::SEQ_SCAN || node.kind == ExecNodeKind::FILTER || node.kind == ExecNodeKind::PROJECTION;
    return d;
}

DeviceTable GpuScanSource::ExecuteDispatch(ExecRuntimeState &state, const ExecNode &node,
                                           const PipelineNodeExecCallback *child_cb,
                                           const PhysicalNodePlan *plan_opt) {
    const PhysicalNodePlan &plan = (plan_opt != nullptr) ? *plan_opt : node.phys_plan;
    ScopedActivePlanGuard plan_guard(state, &plan);
    auto run_topn_fb = [&]() -> DeviceTable {
        if (node.children.empty() || !node.children[0]) throw InternalException(std::string(OwnerTag(OwnerComponent::PlannerLower)) + " TOP_N node missing child");
        return GpuSortTopNSink::ExecuteSortOrTopN(state, node, child_cb, &plan);
    };
    switch (ResolveEffectiveScanDispatch(state, node, plan)) {
    case ScanDispatchKind::StandardScan:
        if (IsScanLeafKind(node.kind)) return ExecuteScanLeafViaSource(state, node, plan, false);
        if (node.kind == ExecNodeKind::LIMIT) return GpuLimitOp::ExecuteLimit(state, node, child_cb, &plan);
        if (node.kind == ExecNodeKind::TOP_N) return run_topn_fb();
        throw InternalException(std::string(OwnerTag(OwnerComponent::OptimizerRoute)) + " ScanDispatchKind::StandardScan invalid node kind");
    case ScanDispatchKind::DirectResidentScan:
        if (node.kind != ExecNodeKind::SEQ_SCAN && node.kind != ExecNodeKind::DIRECT_STORAGE_SCAN)
            throw InternalException(std::string(OwnerTag(OwnerComponent::OptimizerRoute)) + " ScanDispatchKind::DirectResidentScan requires SEQ_SCAN or DIRECT_STORAGE_SCAN");
        return ExecuteScanLeafViaSource(state, node, plan, true);
    case ScanDispatchKind::FusedStoreScanFilterProj:
        if (node.kind == ExecNodeKind::FILTER) return ExecuteFusedFilterDispatch(state, node, plan, child_cb);
        if (node.kind == ExecNodeKind::PROJECTION) return ExecuteFusedProjectionDispatch(state, node, plan, child_cb);
        if (IsScanLeafKind(node.kind)) return ExecuteScanLeafViaSource(state, node, plan, true);
        throw InternalException(std::string(OwnerTag(OwnerComponent::OptimizerRoute)) + " ScanDispatchKind::FusedStoreScanFilterProj invalid node kind");
    case ScanDispatchKind::EarlyStopLimit:
    case ScanDispatchKind::DistinctLimitStream:
        if (node.kind != ExecNodeKind::LIMIT) throw InternalException(std::string(OwnerTag(OwnerComponent::OptimizerRoute)) + " ScanDispatchKind limit dispatch requires LIMIT node");
        return GpuLimitOp::ExecuteLimit(state, node, child_cb, &plan);
    case ScanDispatchKind::TopNStoreScan:
        if (node.kind != ExecNodeKind::TOP_N) throw InternalException(std::string(OwnerTag(OwnerComponent::OptimizerRoute)) + " ScanDispatchKind::TopNStoreScan requires TOP_N node");
        return run_topn_fb();
    }
    throw InternalException(std::string(OwnerTag(OwnerComponent::ExecutorExec)) + " unreachable ScanDispatchKind in GpuScanSource::ExecuteDispatch");
}

GpuScanSource::GpuScanSource(ExecRuntimeState &state, const ExecNode &sn, const ExecNode *sf,
                             const PhysicalNodePlan *po, bool alvm,
                             const AqeScanModeDecision *preselected_mode_opt)
    : state_(state), node_(sn), stacked_filter_opt_(sf), phys_plan_(po ? *po : sn.phys_plan),
      allow_lazy_varchar_mask_(alvm), has_pending_aqe_trigger_(false),
      next_morsel_id_(0ULL), emitted_rows_(0ULL), initialized_(false), eof_(false),
      mvcc_pushdown_proj_(sn.table_function.projection_pushdown), has_cached_whole_table_(false),
      cached_slice_offset_(0ULL) {
    AqeScanModeDecision resolved_dec;
    desc_ = BuildGpuScanSourceDesc(state, sn, &phys_plan_, preselected_mode_opt, &resolved_dec);
    if (resolved_dec.has_trigger) {
        if (resolved_dec.mode == AqeScanMorselChoice::StreamingRowGroup) {
            AqeRuntimeDriver::RecordScanTrigger(resolved_dec.trigger, state_.profiler, state_.aqe_driver);
        } else {
            has_pending_aqe_trigger_ = true;
            pending_aqe_trigger_ = resolved_dec.trigger;
        }
    }
}
GpuScanSource::~GpuScanSource() {}

void GpuScanSource::InitDuckDbMvccStream() {
    if (initialized_) return;
    initialized_ = true; mvcc_pushdown_proj_ = node_.table_function.projection_pushdown;
    mvcc_scan_types_.clear(); mvcc_scan_bindings_.clear();
    if (!mvcc_pushdown_proj_) mvcc_scan_types_ = node_.scan_returned_types;
    else if (!node_.projection_ids.empty()) {
        for (size_t i = 0u; i < node_.projection_ids.size(); ++i) {
            const ColumnIndex &ci = node_.column_ids[node_.projection_ids[i]];
            mvcc_scan_types_.push_back(ci.IsVirtualColumn() ? (i < node_.output_types.size() ? node_.output_types[i] : LogicalType::BIGINT) : node_.scan_returned_types[ci.GetPrimaryIndex()]);
        }
    } else mvcc_scan_types_ = node_.output_types;
    if (mvcc_scan_types_.size() == node_.output_bindings.size()) mvcc_scan_bindings_ = node_.output_bindings;
    else for (idx_t c = 0; c < mvcc_scan_types_.size(); ++c) mvcc_scan_bindings_.push_back(ColumnBinding(node_.table_index, c));
    vector<idx_t> pinit = mvcc_pushdown_proj_ ? node_.projection_ids : vector<idx_t>();
    TableFunctionInitInput ii(node_.bind_data.get(), node_.column_ids, pinit, node_.table_filters.get());
    if (node_.table_function.init_global) mvcc_global_state_ = node_.table_function.init_global(state_.exec_ctx.client, ii);
    if (node_.table_function.init_local) mvcc_local_state_ = node_.table_function.init_local(state_.exec_ctx, ii, mvcc_global_state_.get());
    if (!mvcc_scan_types_.empty()) mvcc_scan_chunk_.Initialize(Allocator::Get(state_.exec_ctx.client), mvcc_scan_types_);
}

bool GpuScanSource::NextDuckDbMvccMorsel(DeviceId dev_id, uint64_t target_rows, DeviceTable &tout) {
    if (eof_) return false;
    if (!node_.table_function.function) throw NotImplementedException("TableFunction without scan function is unsupported");
    InitDuckDbMvccStream(); const auto &papi = GetPrimitivesApi();
    const uint64_t lim = target_rows ? target_rows : std::numeric_limits<uint64_t>::max();
    TableFunctionInput ti(node_.bind_data.get(), mvcc_local_state_.get(), mvcc_global_state_.get());
    uint64_t acc = 0ULL; uint32_t it = 0u; unique_ptr<ColumnDataCollection> batch; ColumnDataAppendState as;
    if (!mvcc_scan_types_.empty()) { batch = make_uniq<ColumnDataCollection>(state_.exec_ctx.client, mvcc_scan_types_); batch->InitializeAppend(as); }
    while (acc < lim) {
        if ((it++ & 15u) == 0u) CheckScanCancelled(state_, papi);
        mvcc_scan_chunk_.Reset(); node_.table_function.function(state_.exec_ctx.client, ti, mvcc_scan_chunk_);
        if (!mvcc_scan_chunk_.size()) { eof_ = true; break; }
        if (batch) batch->Append(as, mvcc_scan_chunk_);
        acc += static_cast<uint64_t>(mvcc_scan_chunk_.size());
    }
    if (!acc) return false;
    const int32_t dev = static_cast<int32_t>(dev_id);
    if (!batch) { tout = DeviceTable(); tout.row_count = acc; tout.device_id = dev; tout.bindings = node_.output_bindings; return true; }
    DeviceTable tbl; { ScopedGpuProfileSpan hs(state_.profiler, TENZZA_PROF_SPAN_H2D); tbl = UploadCollectionToTable(*batch, mvcc_scan_bindings_, dev); }
    if (!node_.expressions.empty() && tbl.row_count > 0ULL) {
        ScopedActivePlanGuard pg(state_, &phys_plan_);
        DeviceColumn pr = EvaluateConjunctionOnGpu(state_, tbl, node_.expressions, ExprLoweringSite::WHERE_FILTER);
        if (pr.IsStoreRef()) EnsureFlatOnGpu(pr, dev);
        DeviceBuffer ids; const uint64_t on = SelectBoolPredU32OnGpu(state_, pr, tbl.row_count, tbl.row_count, ids, "GpuScanSource:select_nonzero");
        tbl = GatherTable(tbl, ids.As<int32_t>(), on, false, dev);
    }
    if (!mvcc_pushdown_proj_) {
        DeviceTable pj; pj.row_count = tbl.row_count; pj.device_id = dev; pj.bindings = node_.output_bindings;
        for (size_t i = 0u; i < node_.column_ids.size(); ++i) pj.columns.push_back(ShareColumn(tbl.columns[node_.column_ids[i].GetPrimaryIndex()]));
        tout = std::move(pj); return true;
    }
    if (tbl.columns.size() > node_.output_bindings.size()) { tbl.columns.resize(node_.output_bindings.size()); tbl.bindings = node_.output_bindings; }
    tout = std::move(tbl); return true;
}

bool GpuScanSource::NextSingleShotTable(DeviceId dev_id, DeviceTable &tout, bool &is_res,
                                        AqeScanDeclineReason &decline_reason_out,
                                        std::string &decline_detail_out,
                                        bool &scan_work_started_out) {
    is_res = false;
    decline_reason_out = AqeScanDeclineReason::None;
    decline_detail_out.clear();
    scan_work_started_out = false;
    const int32_t dev = static_cast<int32_t>(dev_id);
    switch (desc_.source_kind) {
    case GpuScanSourceKind::EMPTY_RESULT:
        if (std::shared_ptr<TzdbTableHandle> tz = GetTzdbHandleFromBindData(node_.bind_data.get())) {
            SetTzdbStorageStatsMeta(*tz);
        }
        tout = MakeEmptyNodeTable(node_, dev); is_res = true; return true;
    case GpuScanSourceKind::DUMMY_SCAN: {
        DeviceTable t; t.row_count = 1ULL; t.device_id = dev; t.bindings = node_.output_bindings;
        for (size_t i = 0u; i < node_.output_types.size(); ++i) {
            const auto &lt = node_.output_types[i];
            Value v = (lt.id() == LogicalTypeId::BOOLEAN) ? Value::BOOLEAN(false) : (lt.id() == LogicalTypeId::VARCHAR ? Value("") : (lt.id() == LogicalTypeId::INTEGER ? Value::INTEGER(0) : Value(lt)));
            t.columns.push_back(MakeConstantColumnOnGpu(v, lt, 1ULL, dev));
        }
        tout = std::move(t); is_res = true; return true;
    }
    case GpuScanSourceKind::CHUNK_GET:
        if (!node_.inline_collection) tout = MakeEmptyNodeTable(node_, dev);
        else { ScopedGpuProfileSpan hs(state_.profiler, TENZZA_PROF_SPAN_H2D); tout = UploadCollectionToTable(*node_.inline_collection, node_.output_bindings, dev); }
        is_res = true; return true;
    case GpuScanSourceKind::EXPRESSION_GET: {
        uint64_t reps = 1ULL;
        if (!node_.children.empty()) {
            DeviceTable ch = ExecuteChildNodeResetPlan(state_, *node_.children[0], nullptr);
            if (!IsHostBackedTable(ch)) EnsureCompactedOnGpu(ch, dev);
            if (!(reps = ch.row_count)) { tout = MakeEmptyNodeTable(node_, dev); is_res = true; return true; }
        }
        ColumnDataCollection coll(state_.exec_ctx.client, node_.output_types); ColumnDataAppendState as; coll.InitializeAppend(as);
        DataChunk din, rout; din.SetCardinality(1); rout.Initialize(Allocator::Get(state_.exec_ctx.client), node_.output_types);
        for (uint64_t rep = 0ULL; rep < reps; ++rep) {
            for (size_t r = 0u; r < node_.expression_rows.size(); ++r) {
                ExpressionExecutor ex(state_.exec_ctx.client);
                for (size_t c = 0u; c < node_.expression_rows[r].size(); ++c) { CheckNonBinaryCollationOrThrow(*node_.expression_rows[r][c]); ex.AddExpression(*node_.expression_rows[r][c]); }
                rout.Reset(); ex.Execute(din, rout); coll.Append(as, rout);
            }
        }
        { ScopedGpuProfileSpan hs(state_.profiler, TENZZA_PROF_SPAN_H2D); tout = UploadCollectionToTable(coll, node_.output_bindings, dev); }
        is_res = true; return true;
    }
    case GpuScanSourceKind::DIRECT_LAKEHOUSE: {
        DeviceTable gt; DirectStorageScanTelemetry tel; std::string err;
        if (ScanDirectExternalStorageToDeviceTable(state_, node_, gt, &tel, &err)) { tout = std::move(gt); is_res = true; return true; }
        vector<LogicalType> ot = node_.direct_storage.output_types.empty() ? node_.output_types : node_.direct_storage.output_types;
        ColumnDataCollection sc(state_.exec_ctx.client, ot);
        if (!ScanDirectExternalStorage(state_.exec_ctx.client, node_.direct_storage, sc, tel, err)) throw NotImplementedException("Direct storage GPU scan failed: " + err);
        state_.stats.storage_backend = tel.backend;
        state_.RecordKernelLaunch((tel.used_gpu_codec && tel.gpu_decompressed_pages) ? tel.gpu_decompressed_pages : 1ULL);
        state_.RecordVariant("scan.compressed_fixed", "point_select_fixed");
        if (ot.empty()) { tout = DeviceTable(); tout.row_count = tel.rows_emitted; tout.device_id = dev; tout.bindings = node_.output_bindings; }
        else { ScopedGpuProfileSpan hs(state_.profiler, TENZZA_PROF_SPAN_H2D); tout = UploadCollectionToTable(sc, node_.output_bindings, dev); }
        is_res = true; return true;
    }
    case GpuScanSourceKind::RESIDENT_STORE: {
#ifdef TENZZA_PACKED_VARCHAR_130
        bool is_duck_non_tzdb = false;
        const bool whole_filtered_mode =
            (desc_.aqe_planned_choice == AqeScanMorselChoice::WholeFilteredCompressedScan);
        const bool allow_filtered_cold_load =
            whole_filtered_mode && desc_.filtered_scan_cold_load_authorized;
        {
            ScopedActivePlanGuard rg(state_, stacked_filter_opt_ ? &stacked_filter_opt_->phys_plan : &phys_plan_);
            if (scan_source_detail::ExecuteStoreScanOrFilterCore(
                    state_, node_, stacked_filter_opt_, tout, allow_lazy_varchar_mask_, &phys_plan_,
                    &decline_reason_out, &decline_detail_out, &scan_work_started_out,
                    &is_duck_non_tzdb, whole_filtered_mode, allow_filtered_cold_load)) {
                if (has_pending_aqe_trigger_) {
                    AqeRuntimeDriver::RecordScanTrigger(pending_aqe_trigger_, state_.profiler, state_.aqe_driver);
                    has_pending_aqe_trigger_ = false;
                }
                is_res = true;
                return true;
            }
        }
        if (!stacked_filter_opt_ && is_duck_non_tzdb) {
            for (size_t ci = 0u; ci < node_.column_ids.size(); ++ci) {
                if (!node_.column_ids[ci].IsVirtualColumn()) { AddStorageRgScanFallback(1); break; }
            }
        }
#else
        decline_reason_out = AqeScanDeclineReason::StaticPlanViolation;
        decline_detail_out = "resident_store_disabled_at_compile_time";
#endif
        has_pending_aqe_trigger_ = false;
        desc_.source_kind = GpuScanSourceKind::DUCKDB_MVCC_STREAM;
        return false;
    }
    default: return false;
    }
}

bool GpuScanSource::NextDeviceTableMorsel(DeviceId dev_id, TenzzaStream, uint32_t, uint64_t target_rows, DeviceTable &tout, bool &sres) {
    sres = false; if (eof_) return false;
    if (has_cached_whole_table_) {
        const uint64_t rem = (cached_slice_offset_ < cached_whole_table_.row_count) ? (cached_whole_table_.row_count - cached_slice_offset_) : 0ULL;
        if (!rem) { cached_whole_table_ = DeviceTable(); has_cached_whole_table_ = false; eof_ = true; return false; }
        const uint64_t step = target_rows ? std::min<uint64_t>(rem, target_rows) : rem;
        {
            ops_detail::ScopedStoreRefPinGuard slice_pin(cached_whole_table_, nullptr);
            tout = SliceTable(cached_whole_table_, cached_slice_offset_, step, static_cast<int32_t>(dev_id));
        }
        cached_slice_offset_ += step; emitted_rows_ += tout.row_count; ++next_morsel_id_;
        if (cached_slice_offset_ >= cached_whole_table_.row_count) { cached_whole_table_ = DeviceTable(); has_cached_whole_table_ = false; eof_ = true; }
        return true;
    }
    const bool ftz = (desc_.source_kind == GpuScanSourceKind::RESIDENT_STORE && IsZeroRowTzdbCompanionShell(state_, node_));
    if (desc_.source_kind != GpuScanSourceKind::DUCKDB_MVCC_STREAM && (desc_.morsel_mode == MorselMode::WholeResident || desc_.source_kind != GpuScanSourceKind::RESIDENT_STORE || ftz)) {
        DeviceTable w; bool ir = false;
        AqeScanDeclineReason decline_reason = AqeScanDeclineReason::None;
        std::string decline_detail;
        bool scan_work_started = false;
        if (NextSingleShotTable(dev_id, w, ir, decline_reason, decline_detail, scan_work_started)) {
            if ((desc_.morsel_mode == MorselMode::WholeResident && !ftz) || !target_rows || w.row_count <= target_rows || w.has_filter_bitmask || IsHostBackedTable(w)) {
                tout = std::move(w); sres = ir; emitted_rows_ += tout.row_count; ++next_morsel_id_; eof_ = true; return true;
            }
            cached_whole_table_ = std::move(w); has_cached_whole_table_ = true; cached_slice_offset_ = 0ULL;
            return NextDeviceTableMorsel(dev_id, nullptr, 0u, target_rows, tout, sres);
        }
        if (desc_.source_kind == GpuScanSourceKind::DUCKDB_MVCC_STREAM &&
            desc_.morsel_mode == MorselMode::WholeResident && desc_.switched_from_streaming) {
            AqeScanDeclineInput din;
            din.attempted_mode = desc_.aqe_planned_choice;
            din.decline_reason = decline_reason;
            din.switched_from_streaming = desc_.switched_from_streaming;
            din.rows_already_emitted = (emitted_rows_ > 0ULL || next_morsel_id_ > 0ULL);
            din.scan_already_started = scan_work_started;
            din.observed_rows = desc_.initial_morsel_rows;
            din.live_headroom_bytes = QueryLiveArbitratorHeadroomBytes(state_.device_id);
            din.fallback_morsel_rows = state_.morsel_rows;
            din.stage_id = phys_plan_.pipeline_stage_id;
            din.policy = phys_plan_.aqe_fallback;
            din.detail = decline_detail;
            const AqeScanDeclineDecision ddec =
                AqeRuntimeDriver::AuthorizeScanSingleShotDecline(din, state_.profiler, state_.aqe_driver);
            desc_.morsel_mode = (ddec.authorized_mode == AqeScanMorselChoice::StreamingRowGroup)
                                    ? MorselMode::StreamingRowGroup
                                    : MorselMode::WholeResident;
            desc_.aqe_planned_choice = ddec.authorized_mode;
            desc_.initial_morsel_rows = ddec.morsel_rows;
            desc_.switched_from_streaming = false;
        } else if (scan_work_started || decline_reason == AqeScanDeclineReason::FailedAfterScanStarted) {
            throw InternalException(
                "%s scan single-shot declined after scan work started (%s); refusing second scan",
                OwnerTag(OwnerComponent::ExecutorExec),
                decline_detail.empty() ? std::string("unspecified") : decline_detail);
        } else if (decline_reason == AqeScanDeclineReason::StaticPlanViolation &&
                   decline_detail == "filter_projection_map_oob") {
            throw InternalException(
                "%s scan static plan precondition violated (%s)",
                OwnerTag(OwnerComponent::PlannerLower), decline_detail);
        }
    }
    const uint64_t eff_t = (desc_.morsel_mode == MorselMode::WholeResident && !target_rows) ? 0ULL
                         : (target_rows ? target_rows : (desc_.initial_morsel_rows ? desc_.initial_morsel_rows : kDefaultStreamingMorselRows));
    DeviceTable mt;
    if (!NextDuckDbMvccMorsel(dev_id, eff_t, mt)) {
        eof_ = true; if (!next_morsel_id_) { tout = MakeEmptyNodeTable(stacked_filter_opt_ ? *stacked_filter_opt_ : node_, static_cast<int32_t>(dev_id)); ++next_morsel_id_; return true; }
        return false;
    }
    if (stacked_filter_opt_ && mt.row_count > 0ULL) {
        ScopedActivePlanGuard fg(state_, &stacked_filter_opt_->phys_plan);
        mt = scan_source_detail::ApplyFilterNodeOnMorselCore(state_, *stacked_filter_opt_, std::move(mt));
    } else if (stacked_filter_opt_) {
        mt = MakeEmptyNodeTable(*stacked_filter_opt_, static_cast<int32_t>(dev_id));
    }
    tout = std::move(mt); emitted_rows_ += tout.row_count; ++next_morsel_id_; return true;
}

bool GpuScanSource::NextMorsel(DeviceId dev_id, TenzzaStream st, uint32_t slot, uint64_t target_rows, GpuMorsel &mout) {
    const uint64_t ob = emitted_rows_, mid = next_morsel_id_; DeviceTable tbl; bool sr = false;
    if (!NextDeviceTableMorsel(dev_id, st, slot, target_rows, tbl, sr)) return false;
    ConvertDeviceTableToGpuMorsel(std::move(tbl), mid, ob, dev_id, st, slot, sr, mout); return true;
}

// ============================================================================
// Consolidated scan_source_detail Implementation
// ============================================================================

namespace scan_source_detail {

uint64_t ReadConfiguredMorselRows(const ClientContext &client) {
    Value sv;
    if (client.TryGetCurrentSetting("tenzza_morsel_rows", sv) && !sv.IsNull()) { const int64_t v = sv.GetValue<int64_t>(); if (v > 0LL) return static_cast<uint64_t>(v); }
    if (const char *ev = std::getenv("TENZZA_MORSEL_ROWS")) {
        if (ev[0]) { char *ep = nullptr; const unsigned long long p = std::strtoull(ev, &ep, 10); if (ep && ep != ev && !*ep && p > 0ULL) return static_cast<uint64_t>(p); }
    }
    return 0ULL;
}

AqeScanModeDecision SelectScanMorselMode(ExecRuntimeState &state, const ExecNode &sn,
                                         const PhysicalNodePlan *plan_opt, bool record_aqe_trigger,
                                         const ExecNode *stacked_filter_opt,
                                         bool *stacked_filter_accepted_out) {
    if (stacked_filter_accepted_out != nullptr) *stacked_filter_accepted_out = false;
    const PhysicalNodePlan &plan = (plan_opt != nullptr) ? *plan_opt : sn.phys_plan;
    const auto &papi = GetPrimitivesApi();
    AqeScanModeInput in;
    in.streaming_requested = state.use_morsel_pipeline;
    in.is_zero_row_tzdb_shell = IsZeroRowTzdbCompanionShell(state, sn);
    in.explicit_morsel_rows = ReadConfiguredMorselRows(state.exec_ctx.client);
    in.live_headroom_bytes = QueryLiveArbitratorHeadroomBytes(state.device_id);
    in.observed_rows = ResolveExactLeafRows(state, sn);
    in.fallback_morsel_rows = state.morsel_rows;
    in.stage_id = plan.pipeline_stage_id;
    in.policy = plan.aqe_fallback;
    if (!sn.scan_lowering.CanPassThroughResidentRefs()) in.policy.allow_whole_resident_passthrough = false;
    if (!sn.scan_lowering.CanWholeCompressedStoreColdLoad()) in.policy.allow_whole_compressed_store_cold_load = false;
    if (!sn.scan_lowering.CanWholeFilteredCompressedScan()) in.policy.allow_whole_filtered_compressed_scan = false;

    GpuProfileCollector *prof_opt = record_aqe_trigger ? state.profiler : nullptr;
    AqeRuntimeDriver *drv_opt = record_aqe_trigger ? state.aqe_driver : nullptr;
    if (in.is_zero_row_tzdb_shell) return AqeRuntimeDriver::SelectAqeScanMode(in, prof_opt, drv_opt);

    const bool tight_hr = (in.live_headroom_bytes == 0ULL);
    const bool et = (in.explicit_morsel_rows > 0ULL);
    if (!et && !tight_hr && !in.streaming_requested) return AqeRuntimeDriver::SelectAqeScanMode(in, prof_opt, drv_opt);

    bool fused_filter_used = false;
#ifdef TENZZA_PACKED_VARCHAR_130
    if (!et) {
        StoreScanSource src;
        if (ResolveStoreScanSourceCore(state, sn, src)) {
            in.is_resident_store_source = true;
            in.is_tzdb_store_source = (src.tz != nullptr);
            in.observed_rows = src.total_rows;
            in.has_explicit_tight_budget = HasExplicitTightVramBudget(papi, static_cast<DeviceId>(state.device_id));
            if (!tight_hr && (in.policy.allow_whole_resident_passthrough ||
                              in.policy.allow_whole_compressed_store_cold_load)) {
                std::vector<StoreColSpec> columns;
                if (ResolveScanOutputSpecs(src, sn, columns) && !columns.empty()) {
                    bool any_rowid = false, any_cold = false;
                    const bool can_size_cold = in.policy.allow_whole_compressed_store_cold_load &&
                                               !in.has_explicit_tight_budget &&
                                               in.live_headroom_bytes != plan::MemoryBoundedPolicy::kHeadroomUnknown &&
                                               src.tz != nullptr && src.tz->rg_count() > 0u;
                    bool cold_bytes_ok = can_size_cold;
                    uint64_t cold_bytes = 0ULL;
                    std::unordered_set<uint32_t> seen_cold_cidxs;
                    for (size_t i = 0u; i < columns.size(); ++i) {
                        const StoreColSpec &col = columns[i];
                        if (col.is_row_id) { any_rowid = true; break; }
                        if (IsStoreColResident(src, col, nullptr)) continue;
                        any_cold = true;
                        if (!cold_bytes_ok) continue;
                        if (col.cidx >= src.tz->num_cols()) { cold_bytes_ok = false; continue; }
                        if (!seen_cold_cidxs.insert(col.cidx).second) continue;
                        const uint64_t col_bytes = EstimateTzdbFullColGpuBytes(*src.tz, col);
                        if (col_bytes == 0ULL || col_bytes == std::numeric_limits<uint64_t>::max()) {
                            cold_bytes_ok = false; continue;
                        }
                        cold_bytes = SaturatingAddU64(cold_bytes, col_bytes);
                        if (cold_bytes == std::numeric_limits<uint64_t>::max()) cold_bytes_ok = false;
                    }
                    if (!any_rowid) {
                        if (!any_cold) {
                            in.all_outputs_resident = true;
                        } else if (src.tz != nullptr) {
                            in.has_cold_tzdb_columns = true;
                            if (cold_bytes_ok && cold_bytes > 0ULL && cold_bytes < std::numeric_limits<uint64_t>::max()) {
                                in.cold_upload_bytes_known = true;
                                in.cold_upload_bytes = cold_bytes;
                                in.cold_upload_fits_vram = !IsVramTightForColdBaseLoadStorage(
                                    state.device_id, GetStoreResidentBytesSafe(src), cold_bytes);
                            }
                        }
                    }
                }
            } else if (!tight_hr && in.policy.allow_whole_filtered_compressed_scan) {
                std::vector<StoreColSpec> sos, out_cols, flt_cols;
                bool specs_ok = false;
                if (ResolveScanOutputSpecs(src, sn, sos) && !sos.empty()) {
                    if (stacked_filter_opt != nullptr) {
                        std::vector<StoreColSpec> fos;
                        bool fos_ok = true;
                        if (!stacked_filter_opt->projection_map.empty()) {
                            fos.reserve(stacked_filter_opt->projection_map.size());
                            for (size_t i = 0u; i < stacked_filter_opt->projection_map.size(); ++i) {
                                const idx_t pm_idx = stacked_filter_opt->projection_map[i];
                                if (pm_idx >= sos.size()) { fos_ok = false; break; }
                                fos.push_back(sos[pm_idx]);
                            }
                        } else {
                            fos = sos;
                        }
                        if (fos_ok && !fos.empty()) {
                            std::vector<StoreColSpec> fsp; vector<ColumnBinding> fbd;
                            vector<unique_ptr<Expression>> prs; std::vector<uint8_t> fu;
                            if (CollectStoreScanFilterSpecsAndPredsCore(src, sn, stacked_filter_opt, sos, fsp, fbd, prs, fu)) {
                                std::vector<StoreColSpec> afsp;
                                bool rid_bad = false;
                                for (size_t i = 0u; !prs.empty() && i < fsp.size(); ++i) {
                                    if (i < fu.size() && !fu[i]) continue;
                                    if (fsp[i].is_row_id) { rid_bad = true; break; }
                                    afsp.push_back(fsp[i]);
                                }
                                if (!rid_bad) {
                                    out_cols = std::move(fos);
                                    flt_cols = std::move(afsp);
                                    specs_ok = true;
                                    fused_filter_used = true;
                                }
                            }
                        }
                    }
                    if (!specs_ok && !sn.scan_lowering.filter_column_ids.empty()) {
                        out_cols = std::move(sos);
                        flt_cols.reserve(sn.scan_lowering.filter_column_ids.size());
                        specs_ok = true;
                        for (size_t i = 0u; i < sn.scan_lowering.filter_column_ids.size(); ++i) {
                            StoreColSpec fsp;
                            if (!ResolveStoreColSpec(src, sn.scan_lowering.filter_column_ids[i], fsp) || fsp.is_row_id) {
                                specs_ok = false; break;
                            }
                            flt_cols.push_back(fsp);
                        }
                    }
                }
                if (specs_ok) {
                    bool any_cold = false;
                    const bool hr_known = (in.live_headroom_bytes != plan::MemoryBoundedPolicy::kHeadroomUnknown);
                    bool cold_bytes_ok = hr_known && !in.has_explicit_tight_budget && src.tz != nullptr && src.tz->rg_count() > 0u;
                    uint64_t cold_bytes = 0ULL;
                    std::unordered_set<uint32_t> seen_cidxs;
                    auto inspect_col = [&](const StoreColSpec &col) {
                        if (col.is_row_id || !seen_cidxs.insert(col.cidx).second || IsStoreColResident(src, col, nullptr)) return;
                        any_cold = true;
                        if (!cold_bytes_ok) return;
                        if (col.cidx >= src.tz->num_cols()) { cold_bytes_ok = false; return; }
                        const uint64_t col_bytes = EstimateTzdbFullColGpuBytes(*src.tz, col);
                        if (col_bytes == 0ULL || col_bytes == std::numeric_limits<uint64_t>::max()) {
                            cold_bytes_ok = false; return;
                        }
                        cold_bytes = SaturatingAddU64(cold_bytes, col_bytes);
                        if (cold_bytes == std::numeric_limits<uint64_t>::max()) cold_bytes_ok = false;
                    };
                    for (size_t i = 0u; i < out_cols.size(); ++i) inspect_col(out_cols[i]);
                    for (size_t i = 0u; i < flt_cols.size(); ++i) inspect_col(flt_cols[i]);
                    const uint64_t eval_bytes = ComputeFilteredCompressedScanEvalBytes(src.total_rows, out_cols, flt_cols);
                    if (eval_bytes > 0ULL && eval_bytes < std::numeric_limits<uint64_t>::max()) {
                        in.filtered_eval_bytes_known = true;
                        in.filtered_eval_bytes = eval_bytes;
                    }
                    if (!any_cold) {
                        in.all_filtered_scan_cols_resident = true;
                    } else if (src.tz != nullptr) {
                        in.has_cold_filtered_scan_tzdb_columns = true;
                        if (cold_bytes_ok && cold_bytes > 0ULL && cold_bytes < std::numeric_limits<uint64_t>::max()) {
                            in.cold_upload_bytes_known = true;
                            in.cold_upload_bytes = cold_bytes;
                            in.cold_upload_fits_vram = !IsVramTightForColdBaseLoadStorage(
                                state.device_id, GetStoreResidentBytesSafe(src), cold_bytes);
                        }
                    }
                }
            }
        }
    }
#else
    (void)stacked_filter_opt;
#endif

    const bool passthrough_ready =
        !et && !tight_hr && in.streaming_requested && in.is_resident_store_source &&
        in.policy.allow_whole_resident_passthrough && in.all_outputs_resident &&
        in.observed_rows > 0ULL;
    const bool cold_load_ready =
        !et && !tight_hr &&
        in.live_headroom_bytes != plan::MemoryBoundedPolicy::kHeadroomUnknown &&
        !in.has_explicit_tight_budget && in.streaming_requested &&
        in.is_resident_store_source && in.is_tzdb_store_source &&
        !in.all_outputs_resident && in.has_cold_tzdb_columns &&
        in.policy.allow_whole_compressed_store_cold_load &&
        in.cold_upload_bytes_known && in.cold_upload_bytes > 0ULL &&
        in.cold_upload_bytes < std::numeric_limits<uint64_t>::max() &&
        in.cold_upload_fits_vram &&
        in.cold_upload_bytes < in.live_headroom_bytes &&
        in.observed_rows > 0ULL;
    const bool filtered_warm_ready =
        in.all_filtered_scan_cols_resident && !in.has_cold_filtered_scan_tzdb_columns &&
        in.filtered_eval_bytes <= in.live_headroom_bytes / 2ULL;
    const bool filtered_cold_ready =
        !in.all_filtered_scan_cols_resident && in.has_cold_filtered_scan_tzdb_columns &&
        !in.has_explicit_tight_budget && in.is_tzdb_store_source &&
        in.cold_upload_bytes_known && in.cold_upload_bytes > 0ULL &&
        in.cold_upload_bytes < std::numeric_limits<uint64_t>::max() &&
        in.cold_upload_fits_vram &&
        in.cold_upload_bytes < in.live_headroom_bytes &&
        in.filtered_eval_bytes <= (in.live_headroom_bytes - in.cold_upload_bytes) / 2ULL;
    const bool filtered_scan_ready =
        !et && !tight_hr &&
        in.live_headroom_bytes != plan::MemoryBoundedPolicy::kHeadroomUnknown &&
        in.streaming_requested && in.is_resident_store_source &&
        in.policy.allow_whole_filtered_compressed_scan &&
        in.filtered_eval_bytes_known && in.filtered_eval_bytes > 0ULL &&
        in.filtered_eval_bytes < std::numeric_limits<uint64_t>::max() &&
        in.observed_rows > 0ULL &&
        (filtered_warm_ready || filtered_cold_ready);
    const bool need_native_plan =
        !passthrough_ready && !cold_load_ready && !filtered_scan_ready &&
        (et || in.policy.allow_morsel_chunking);
    if (need_native_plan && papi.morsel_plan_compute) {
        const uint32_t bpr =
            sn.scan_lowering.populated ? sn.scan_lowering.est_output_row_bytes : EstimateNodeBytesPerRow(sn);
        const uint64_t safe_rows =
            (bpr > 0u && in.observed_rows > std::numeric_limits<uint64_t>::max() / bpr)
                ? (std::numeric_limits<uint64_t>::max() / bpr)
                : in.observed_rows;
        TenzzaMorselPlan pl{};
        if (papi.morsel_plan_compute(state.device_id, safe_rows, bpr,
                                     in.is_resident_store_source ? 1u : 0u,
                                     1u, &pl) == TENZZA_PRIM_OK) {
            if (pl.num_streams >= 2u && pl.num_streams <= 3u) in.native_num_streams = pl.num_streams;
            in.native_resident_fast_path = (pl.adaptive_resident_fast_path != 0u);
            in.native_morsel_rows = pl.morsel_rows;
        }
    }

    const AqeScanModeDecision dec = AqeRuntimeDriver::SelectAqeScanMode(in, prof_opt, drv_opt);
    if (stacked_filter_accepted_out != nullptr) {
        *stacked_filter_accepted_out =
            fused_filter_used && (dec.mode == AqeScanMorselChoice::WholeFilteredCompressedScan);
    }
    return dec;
}

bool ResolveUnifiedMorselPlan(ExecRuntimeState &state, const ExecNode &sn, MorselMode &mode, uint64_t &mrows, uint32_t &ns) {
    const AqeScanModeDecision dec = SelectScanMorselMode(state, sn, &sn.phys_plan, false);
    mode = (dec.mode == AqeScanMorselChoice::StreamingRowGroup)
               ? MorselMode::StreamingRowGroup
               : MorselMode::WholeResident;
    mrows = dec.morsel_rows;
    ns = dec.num_streams;
    return dec.mode == AqeScanMorselChoice::StreamingRowGroup;
}

bool UnwindLinearScanFilterProjChain(const ExecNode &start, std::vector<const ExecNode *> &ops_bu, const ExecNode *&leaf) {
    ops_bu.clear(); leaf = nullptr; std::vector<const ExecNode *> td; const ExecNode *cur = &start;
    while (cur && td.size() <= kMaxLinearUnaryDepth) {
        if (IsScanLeafKind(cur->kind)) {
            if (cur->kind == ExecNodeKind::SEQ_SCAN && !cur->table_function.function) return false;
            leaf = cur; ops_bu.assign(td.rbegin(), td.rend()); return true;
        }
        if ((cur->kind == ExecNodeKind::FILTER && !cur->has_qualify_topk) || (cur->kind == ExecNodeKind::PROJECTION && !cur->is_scalar_subquery_error_guard)) {
            if (cur->children.size() != 1u || !cur->children[0]) return false;
            for (size_t i = 0u; i < cur->expressions.size(); ++i) if (!cur->expressions[i] || cur->expressions[i]->IsVolatile() || cur->expressions[i]->HasSubquery()) return false;
            td.push_back(cur); cur = cur->children[0].get(); continue;
        }
        return false;
    }
    return false;
}

DeviceTable ApplyFilterNodeOnMorselCore(ExecRuntimeState &state, const ExecNode &node, DeviceTable in) {
    EnsureHostTableUploadedToGpu(state, in); const DeviceId dev = static_cast<DeviceId>(state.device_id);
    ops_detail::ScopedStoreRefPinGuard in_pin(in, nullptr);
    if (!in.row_count) return MakeEmptyNodeTable(node, state.device_id);
    if (node.expressions.empty()) return ApplyFilterProjectionMap(in, node, dev);
    vector<unique_ptr<Expression>> preds;
    {
        std::unordered_map<uint64_t, uint64_t> b2s; std::vector<uint64_t> s2k(in.columns.size(), 0ULL); std::unordered_set<uint64_t> av;
        for (size_t c = 0u; c < in.columns.size(); ++c) { s2k[c] = c; if (c < in.bindings.size()) b2s[PackBindingKey(in.bindings[c])] = c; if (!in.columns[c].IsStoreRef() && !in.columns[c].has_nulls) av.insert(c); }
        for (size_t i = 0u; i < node.expressions.size(); ++i) if (node.expressions[i]) preds.push_back(node.expressions[i]->Copy());
        PruneRedundantIsNotNullPreds(preds, b2s, s2k, av);
        if (preds.empty()) return ApplyFilterProjectionMap(in, node, dev);
    }
    if (in.has_filter_bitmask) {
        for (size_t i = 0u; i < preds.size(); ++i) if (preds[i] && ExprContainsErrorFunction(*preds[i])) { EnsureCompactedOnGpu(in, state.device_id); break; }
        if (!in.row_count) return MakeEmptyNodeTable(node, state.device_id);
    }
    bool any_sref = false, any_vref = false;
    const size_t cn = node.projection_map.empty() ? in.columns.size() : node.projection_map.size();
    for (size_t i = 0u; i < cn; ++i) {
        const auto &col = node.projection_map.empty() ? in.columns[i] : in.columns[node.projection_map[i]];
        if (col.IsStoreRef()) { any_sref = true; any_vref = any_vref || (col.dtype == TENZZA_DTYPE_VARCHAR); }
    }
    std::vector<uint64_t> col_est(in.columns.size(), 0ULL);
    for (size_t c = 0u; c < in.columns.size(); ++c) {
        const auto &col = in.columns[c];
        col_est[c] = (col.dtype == TENZZA_DTYPE_VARCHAR)
                         ? (col.IsStoreRef() ? 1073741824ULL : SaturatingAddU64(col.byte_count, SaturatingMulU64(col.row_count, 8ULL)))
                         : SaturatingMulU64(col.row_count, DTypeElementBytes(col.dtype));
    }
    const bool cids_ok = in.has_filter_bitmask && in.has_filter_surviving_count && !in.filter_surviving_row_ids.Empty() &&
                         in.filter_surviving_count <= in.row_count &&
                         SaturatingMulU64(in.filter_surviving_count, sizeof(uint32_t)) <= in.filter_surviving_row_ids.SizeBytes();
    PredCascadeOpts opts; opts.col_est = &col_est; opts.in_filter_bits = in.has_filter_bitmask ? &in.filter_bitmask : nullptr;
    opts.has_in_surv = in.has_filter_surviving_count; opts.in_surv = in.filter_surviving_count; opts.cached_row_ids = cids_ok ? &in.filter_surviving_row_ids : nullptr;
    opts.try_vcmp_first = opts.try_chunked_varchar = opts.try_utf8_like = opts.compact_retry = true;
    PredCascadeOut co;
    if (!RunUnifiedPredicateCascade(state, in, preds, opts, co)) return MakeEmptyNodeTable(node, state.device_id);

    const bool try_pop = (any_sref || any_vref) && in.row_count >= 262144ULL;
    DeviceBuffer d_ids, cbits; bool hids = false, hcb = false; uint64_t surv = 0ULL; DeviceColumn pred;
    auto resolve_b = [&](const char *tag) {
        hcb = true;
        if (!try_pop || !CountBitmaskSetBitsOnGpu(state, cbits, in.row_count, surv)) { surv = SelectNonzeroU32OnGpu(state, nullptr, cbits.As<uint64_t>(), in.row_count, in.row_count, d_ids, tag); hids = true; }
    };
    if (co.kind == PC_ROW_IDS) {
        surv = co.surviving; d_ids = std::move(co.d_ids); hids = true;
        if (!surv) return MakeEmptyNodeTable(node, state.device_id);
        if (surv == in.row_count) { ClearFilterBitmaskMeta(in); return ApplyFilterProjectionMap(in, node, dev); }
        if ((any_sref && surv > in.row_count / 4ULL) || (any_vref && surv > kMaxDirectRowIdsCompactVarcharRows)) {
            DeviceColumn sc; if (ScatterRowIdsToBoolMaskOnGpu(state, d_ids, surv, in.row_count, sc)) { cbits = PackBoolColumnToBitmaskOnGpu(sc, state.device_id); state.RecordKernelLaunch(1ULL); hcb = true; }
        }
    } else if (co.kind == PC_BITMASK) {
        if (co.needs_in_intersect && in.has_filter_bitmask) { cbits = IntersectBitmasksOnGpu(in.filter_bitmask, co.bits, in.row_count, state.device_id); state.RecordKernelLaunch(1ULL); }
        else cbits = std::move(co.bits);
        hcb = true; if (co.has_surviving) surv = co.surviving; else resolve_b(co.tag);
    } else {
        pred = std::move(co.pred);
        if (in.has_filter_bitmask) { cbits = PackAndIntersectBoolWithBitmaskOnGpu(state, pred, in.filter_bitmask); resolve_b("ExecuteFilterNode:select_masked"); }
        else if (try_pop) { cbits = PackBoolColumnToBitmaskOnGpu(pred, state.device_id); state.RecordKernelLaunch(1ULL); resolve_b("ExecuteFilterNode:select_packed"); }
        else { surv = SelectBoolPredU32OnGpu(state, pred, in.row_count, in.row_count, d_ids, "ExecuteFilterNode:select_nonzero"); hids = true; }
    }
    if (!surv) return MakeEmptyNodeTable(node, state.device_id);
    if (surv == in.row_count) { ClearFilterBitmaskMeta(in); return ApplyFilterProjectionMap(in, node, dev); }
    const bool hmask = hcb || (pred.row_count == in.row_count && pred.dtype == TENZZA_DTYPE_BOOL);
    const uint64_t vmin = hids ? kMaxDirectRowIdsCompactVarcharRows : kLazyVarcharBitmaskMinRows;
    if (hmask && ((any_sref && surv > in.row_count / 4ULL) || (any_vref && surv > vmin))) {
        if (!hcb) { cbits = PackBoolColumnToBitmaskOnGpu(pred, state.device_id); state.RecordKernelLaunch(1ULL); }
        AttachLazyBitmaskMeta(in, std::move(cbits), surv, hids ? &d_ids : nullptr);
        return ApplyFilterProjectionMap(in, node, dev);
    }
    if (!hids) surv = hcb ? SelectNonzeroU32OnGpu(state, nullptr, cbits.As<uint64_t>(), in.row_count, surv, d_ids, "ExecuteFilterNode:select_compact")
                          : SelectBoolPredU32OnGpu(state, pred, in.row_count, surv, d_ids, "ExecuteFilterNode:select_compact");
    DeviceTable out; out.row_count = surv; out.device_id = state.device_id; out.bindings = node.output_bindings;
    const size_t on = node.projection_map.empty() ? in.columns.size() : node.projection_map.size(); out.columns.reserve(on);
    for (size_t i = 0u; i < on; ++i) out.columns.push_back(GatherColumn(in.columns[node.projection_map.empty() ? static_cast<idx_t>(i) : node.projection_map[i]], d_ids.As<int32_t>(), surv, false, state.device_id));
    return out;
}

DeviceTable ApplyLinearUnaryOpsOnMorsel(ExecRuntimeState &state, const std::vector<const ExecNode *> &ops_bu,
                                        DeviceTable m, bool preserve_single_shot_meta) {
    for (size_t i = 0u; i < ops_bu.size() && m.row_count > 0ULL; ++i) {
        ScopedActivePlanGuard og(state, &ops_bu[i]->phys_plan);
        if (ops_bu[i]->kind == ExecNodeKind::FILTER) {
            m = ApplyFilterNodeOnMorselCore(state, *ops_bu[i], std::move(m));
        } else if (ops_bu[i]->kind == ExecNodeKind::PROJECTION) {
            m = ExecuteUnifiedProjectionNodeWithInput(state, *ops_bu[i], std::move(m));
            if (!preserve_single_shot_meta) {
                EnsureHostTableUploadedToGpu(state, m);
                EnsureCompactedOnGpu(m, state.device_id);
            }
        }
    }
    return m;
}

bool ExecuteScanFilterProjStageOnPipeline(ExecRuntimeState &state, const ExecNode &root,
                                          PipelineStreamContext &sctx, DeviceTable &out,
                                          const PhysicalNodePlan *plan_opt, uint64_t row_limit) {
    if (row_limit == 0ULL) { out = MakeEmptyNodeTable(root, static_cast<int32_t>(sctx.GetDeviceId())); return true; }
    std::vector<const ExecNode *> ops_bu; const ExecNode *leaf = nullptr;
    if (!UnwindLinearScanFilterProjChain(root, ops_bu, leaf) || !leaf) return false;
    const bool has_row_limit = (row_limit < std::numeric_limits<uint64_t>::max());
#ifdef TENZZA_PACKED_VARCHAR_130
    if (has_row_limit && ExecuteColdTzdbLimitEarlyStop(state, root, *leaf, ops_bu, row_limit, out)) return true;
#endif
    const PhysicalNodePlan &root_plan = (plan_opt != nullptr) ? *plan_opt : root.phys_plan;
    const PhysicalNodePlan *leaf_plan = (leaf == &root && plan_opt != nullptr) ? plan_opt : &leaf->phys_plan;
    const DeviceId dev = sctx.GetDeviceId(); const int32_t d32 = static_cast<int32_t>(dev); const auto &papi = GetPrimitivesApi();
    const ExecNode *cand_fflt =
        (!ops_bu.empty() && ops_bu[0]->kind == ExecNodeKind::FILTER && leaf->kind == ExecNodeKind::SEQ_SCAN)
            ? ops_bu[0]
            : nullptr;
    bool stacked_filter_accepted = false;
    const AqeScanModeDecision scan_dec =
        SelectScanMorselMode(state, *leaf, leaf_plan, false, cand_fflt, &stacked_filter_accepted);
    const bool sreq = (scan_dec.mode == AqeScanMorselChoice::StreamingRowGroup);
    const bool is_whole_filtered =
        (scan_dec.mode == AqeScanMorselChoice::WholeFilteredCompressedScan);
    const ExecNode *fflt = (!sreq && (!is_whole_filtered || stacked_filter_accepted)) ? cand_fflt : nullptr;
    std::vector<const ExecNode *> rem(fflt ? (ops_bu.begin() + 1) : ops_bu.begin(), ops_bu.end());
    bool allow_lazy_vc = true, any_rem_filter = false, rem_proj_safe = !rem.empty();
    for (size_t i = 0u; i < rem.size(); ++i) {
        if (rem[i]->kind != ExecNodeKind::PROJECTION) { any_rem_filter = true; rem_proj_safe = false; continue; }
        for (size_t e = 0u; e < rem[i]->expressions.size(); ++e) {
            if (!rem[i]->expressions[e]) continue;
            if (allow_lazy_vc && ExprNeedsCompactedVarcharMask(*rem[i]->expressions[e], 0)) allow_lazy_vc = false;
            if (rem_proj_safe && ExprContainsErrorFunction(*rem[i]->expressions[e])) rem_proj_safe = false;
        }
    }
    const bool unfiltered_limit = has_row_limit && !fflt && !any_rem_filter && leaf->expressions.empty() &&
                                  (!leaf->table_filters || leaf->table_filters->filters.empty());
    std::unique_ptr<PipelineStreamContext> local_stream_ctx;
    PipelineStreamContext *eff_sctx = &sctx;
    if (sreq && !sctx.HasActiveRing()) {
        local_stream_ctx.reset(new PipelineStreamContext(dev, scan_dec.num_streams, state.cancel_token_handle));
        eff_sctx = local_stream_ctx.get();
    }
    GpuScanSource source(state, *leaf, fflt, leaf_plan, allow_lazy_vc, &scan_dec);
    ScopedScanMorselRecursionGuard rg(state);
    uint64_t cmr = (source.Desc().morsel_mode == MorselMode::WholeResident) ? 0ULL : (scan_dec.morsel_rows ? scan_dec.morsel_rows : kDefaultStreamingMorselRows);
    if (has_row_limit && source.Desc().source_kind == GpuScanSourceKind::DUCKDB_MVCC_STREAM && cmr == 0ULL) {
        cmr = scan_dec.morsel_rows ? scan_dec.morsel_rows : kDefaultStreamingMorselRows;
    }
    std::vector<DeviceTable> outs; uint32_t midx = 0u; uint64_t collected_rows = 0ULL;
    const FusedStageOp stage_op(state, &root_plan);
    try {
        DeviceTable m; pipeline_detail::ScopedStreamSyncFirstGuard sg(*eff_sctx); bool sr = false;
        while (true) {
            uint64_t req_cmr = cmr;
            if (unfiltered_limit && (source.Desc().morsel_mode == MorselMode::StreamingRowGroup ||
                                     source.Desc().source_kind == GpuScanSourceKind::DUCKDB_MVCC_STREAM)) {
                const uint64_t need = (row_limit > collected_rows) ? (row_limit - collected_rows) : 1ULL;
                req_cmr = req_cmr ? std::min<uint64_t>(req_cmr, need) : need;
            }
            if (!source.NextDeviceTableMorsel(dev, eff_sctx->GetStream(midx % eff_sctx->NumStreams()), midx % eff_sctx->NumStreams(), req_cmr, m, sr)) break;
            if (cmr == 0ULL && source.Desc().morsel_mode == MorselMode::StreamingRowGroup) {
                cmr = source.Desc().initial_morsel_rows ? source.Desc().initial_morsel_rows : kDefaultStreamingMorselRows;
            }
            CheckScanCancelled(state, papi); const uint32_t sl = midx % eff_sctx->NumStreams();
            if (sr && rem.empty()) { out = std::move(m); out.bindings = root.output_bindings; eff_sctx->SyncSlot(sl); return true; }
            if (has_row_limit && rem_proj_safe && m.row_count > 0ULL && !m.has_filter_bitmask &&
                row_limit > collected_rows && m.row_count > (row_limit - collected_rows)) {
                if (IsHostBackedTable(m)) EnsureHostTableUploadedToGpu(state, m);
                ops_detail::ScopedStoreRefPinGuard slice_pin(m, nullptr);
                m = SliceTable(m, 0ULL, row_limit - collected_rows, d32);
            }
            bool ov_em = false;
            const bool single_shot = sr && source.IsExhausted() && outs.empty();
            if (m.row_count > 0ULL && !rem.empty()) {
                ops_detail::ScopedStoreRefPinGuard morsel_pin(m, nullptr);
                try {
                    m = ApplyLinearUnaryOpsOnMorsel(state, rem, ShareTable(m), single_shot);
                } catch (const FlatVarcharOverflowException &) {
                    EnsureHostTableUploadedToGpu(state, m); EnsureCompactedOnGpu(m, d32);
                    const uint64_t tm = m.row_count, isub = std::max<uint64_t>(kOverflowFloorRows, ((tm / 2ULL) / kOverflowAlignRows) * kOverflowAlignRows);
                    stage_op.ExecuteChunked(tm, isub, kOverflowFloorRows, kOverflowAlignRows, "scan_filter_proj_morsel", [&](uint64_t pos, uint64_t cn) {
                        DeviceTable sub = ApplyLinearUnaryOpsOnMorsel(state, rem, SliceTable(m, pos, cn, d32), false);
                        if (has_row_limit && sub.has_filter_bitmask) EnsureCompactedOnGpu(sub, d32);
                        if (sub.row_count > 0ULL) { collected_rows = SaturatingAddU64(collected_rows, sub.row_count); outs.push_back(std::move(sub)); }
                    });
                    if (cmr > kOverflowFloorRows) cmr = std::max<uint64_t>(kOverflowFloorRows, ((cmr / 2ULL) / kOverflowAlignRows) * kOverflowAlignRows);
                    m = DeviceTable(); ov_em = true;
                } catch (...) {
                    eff_sctx->SyncAllNoThrow();
                    throw;
                }
                eff_sctx->SyncSlot(sl);
            } else {
                eff_sctx->SyncSlot(sl);
            }
            if (!ov_em && single_shot && (rem.empty() || m.row_count > 0ULL)) { out = std::move(m); out.bindings = root.output_bindings; return true; }
            if (!ov_em && m.row_count > 0ULL) {
                if (has_row_limit && m.has_filter_bitmask) EnsureCompactedOnGpu(m, d32);
                if (m.row_count > 0ULL) {
                    collected_rows = SaturatingAddU64(collected_rows, m.row_count);
                    outs.push_back(std::move(m));
                }
            }
            m = DeviceTable(); ++midx;
            if (has_row_limit && collected_rows >= row_limit) break;
        }
        eff_sctx->SyncAll();
    } catch (const GpuVramBudgetExceeded &) { eff_sctx->SyncAllNoThrow(); outs.clear(); throw; }
      catch (const OutOfMemoryException &ex) { eff_sctx->SyncAllNoThrow(); outs.clear(); throw MakeTypedVramBudgetExceeded(dev, ex.what()); }
    if (outs.empty()) out = MakeEmptyNodeTable(root, d32);
    else if (outs.size() == 1u) { out = std::move(outs[0]); out.bindings = root.output_bindings; }
    else out = ConcatDeviceTablesOnGpu(state, outs, root.output_types, root.output_bindings);
    return true;
}

DeviceTable ExecuteUnifiedScanNode(ExecRuntimeState &state, const ExecNode &node) {
    return GpuScanSource::ExecuteDispatch(state, node, nullptr, nullptr);
}

DeviceTable ExecuteUnifiedFilterNodeWithCb(ExecRuntimeState &state, const ExecNode &node,
                                           const PipelineNodeExecCallback *child_cb) {
    return GpuScanSource::ExecuteDispatch(state, node, child_cb, nullptr);
}

DeviceTable ExecuteUnifiedFilterNode(ExecRuntimeState &state, const ExecNode &node) {
    return GpuScanSource::ExecuteDispatch(state, node, nullptr, nullptr);
}

DeviceTable ExecuteUnifiedProjectionNodeWithInput(ExecRuntimeState &state, const ExecNode &node, DeviceTable in) {
    if (IsHostBackedTable(in)) {
        if (auto c = GetHostBackedCollection(state, in)) {
            vector<LogicalType> pt; bool ok = true;
            for (size_t i = 0u; i < node.expressions.size(); ++i) { if (!node.expressions[i]) { ok = false; break; } pt.push_back(node.expressions[i]->return_type); }
            if (ok) {
                auto pc = make_shared_ptr<ColumnDataCollection>(state.exec_ctx.client, pt);
                if (ExecuteHostProjectionOnCollection(state, node, *c, in.bindings, *pc)) return MakeHostBackedTable(state, pc, node.output_bindings);
            }
        }
        EnsureHostTableUploadedToGpu(state, in);
    }
    ops_detail::ScopedStoreRefPinGuard in_pin(in, nullptr);
    if (in.has_filter_bitmask) {
        bool nc = false, hcv = false, hcf = false;
        for (size_t i = 0u; i < node.expressions.size(); ++i) {
            if (!node.expressions[i]) continue;
            const Expression &e = *node.expressions[i];
            if (ExprContainsErrorFunction(e) || ExprCanTrapOnDeadRow(e, 0)) { nc = true; break; }
            if (ExprContainsComputedVarcharOrCompress(e, in, 0) || ExprHasComputedVarcharTransform(e, false)) hcv = true;
            else { idx_t d = 0; if (!ResolveDirectInputCol(in, e, d) && e.GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) hcf = true; }
        }
        if (!nc && (hcv || hcf) && in.row_count >= 262144ULL) {
            uint64_t surv = 0ULL; bool hs = (in.has_filter_surviving_count && in.filter_surviving_count <= in.row_count);
            if (hs) surv = in.filter_surviving_count;
            else if (CountBitmaskSetBitsOnGpu(state, in.filter_bitmask, in.row_count, surv)) { in.has_filter_surviving_count = true; in.filter_surviving_count = surv; hs = true; }
            if (hs && surv < in.row_count) {
                if (hcv) nc = (SaturatingMulU64(surv, 100ULL) < SaturatingMulU64(in.row_count, 50ULL) && surv <= 33554432ULL);
                else if (SaturatingMulU64(surv, 100ULL) < SaturatingMulU64(in.row_count, 35ULL)) { bool av = false; for (size_t c = 0u; c < in.columns.size(); ++c) if (in.columns[c].dtype == TENZZA_DTYPE_VARCHAR) { av = true; break; } nc = (!av || surv <= kLazyVarcharBitmaskMinRows); }
            }
        }
        if (nc) EnsureCompactedOnGpu(in, state.device_id);
    }
    auto eval_p = [&]() -> DeviceTable {
        DeviceTable out; out.row_count = in.row_count; out.device_id = state.device_id; out.bindings = node.output_bindings;
        ShareFilterBitmaskMeta(in, out); out.columns.reserve(node.expressions.size());
        std::unordered_map<const Expression *, size_t, CseExprKeyHash, CseExprKeyEqual> cse;
        const uint64_t scope = state.dag_cte_cache ? ComputeTableScopeKey(in) : 0ULL;
        for (size_t i = 0u; i < node.expressions.size(); ++i) {
            const Expression &e = *node.expressions[i]; idx_t ci = 0;
            if (ResolveDirectInputCol(in, e, ci)) { CheckNonBinaryCollationOrThrow(e); DeviceColumn sh = ShareColumn(in.columns[ci]); sh.logical_type = e.return_type; out.columns.push_back(std::move(sh)); continue; }
            const bool cok = IsExprEligibleForCse(e); uint64_t ckey = 0ULL;
            if (cok) {
                auto cit = cse.find(&e); if (cit != cse.end()) { out.columns.push_back(ShareColumn(out.columns[cit->second])); continue; }
                if (state.dag_cte_cache && scope) {
                    ckey = ComputePlanScopedExprCseKey(e); DeviceColumn cc;
                    if (ckey && state.dag_cte_cache->FetchCseColumn(scope, ckey, cc, &e) && cc.row_count == in.row_count && cc.logical_type == e.return_type) { cse[&e] = out.columns.size(); out.columns.push_back(std::move(cc)); continue; }
                }
            }
            const size_t oi = out.columns.size(); DeviceColumn fc;
            if (EvalDirect2ColVarcharCmpOnGpu(state, in, e, fc) || EvalUtf8WildcardLikeOnGpu(state, in, e, ExprLoweringSite::PROJECTION, fc)) out.columns.push_back(std::move(fc));
            else out.columns.push_back(EvaluateExprOnGpu(state, in, e, ExprLoweringSite::PROJECTION));
            if (cok) { cse[&e] = oi; if (state.dag_cte_cache && scope && ckey) state.dag_cte_cache->StoreCseColumn(scope, ckey, out.columns[oi], &e); }
        }
        return out;
    };
    if (!in.has_filter_bitmask) return eval_p();
    try { return eval_p(); }
    catch (const OutOfRangeException &) { EnsureCompactedOnGpu(in, state.device_id); return eval_p(); }
    catch (const ConversionException &) { EnsureCompactedOnGpu(in, state.device_id); return eval_p(); }
}

DeviceTable ExecuteUnifiedProjectionNodeWithCb(ExecRuntimeState &state, const ExecNode &node,
                                               const PipelineNodeExecCallback *child_cb) {
    return GpuScanSource::ExecuteDispatch(state, node, child_cb, nullptr);
}

DeviceTable ExecuteUnifiedProjectionNode(ExecRuntimeState &state, const ExecNode &node) {
    return GpuScanSource::ExecuteDispatch(state, node, nullptr, nullptr);
}

#ifdef TENZZA_PACKED_VARCHAR_130

bool ResolveStoreScanSourceCore(ExecRuntimeState &state, const ExecNode &sn, StoreScanSource &out) {
    out = StoreScanSource();
    if (state.device_id != 0 || sn.kind != ExecNodeKind::SEQ_SCAN || !sn.bind_data || !TenzzaGpuStoreEnabled()) return false;
    const auto *store = NativeEngineBackend::FastGpuColumnStoreAPI(); if (!store || !store->has_col) return false;
    out.store = store;
    if (auto tz = GetTzdbHandleFromBindData(sn.bind_data.get())) { out.tz = tz; out.table_hash = tz->table_hash(); out.total_rows = tz->total_rows(); }
    else if (IsTableFunctionName(sn.table_function, "seq_scan")) {
        auto &b = sn.bind_data->Cast<TableScanBindData>(); if (!b.table.IsDuckTable()) return false;
        auto &dt = b.table.Cast<DuckTableEntry>(); const auto mvcc = CheckTableMvccForResidentCache(state.exec_ctx.client, dt);
        if (mvcc.status != TableMvccCacheStatus::CLEAN_COMMITTED) return false;
        if (auto comp = TzdbRegistry::Instance().FindForDuckTable(state.exec_ctx.client, dt)) { out.tz = comp; out.table_hash = comp->table_hash(); out.total_rows = comp->total_rows(); }
        else { out.dt = &dt; out.table_hash = mvcc.committed_epoch; out.total_rows = TenzzaGetTableTotalRows(state.exec_ctx.client, dt); }
    } else return false;
    return out.total_rows > 0ULL && out.total_rows <= (1ULL << 30);
}

bool CollectStoreScanFilterSpecsAndPredsCore(const StoreScanSource &src, const ExecNode &sn, const ExecNode *ef_opt,
                                             const std::vector<StoreColSpec> &sos, std::vector<StoreColSpec> &fspecs,
                                             vector<ColumnBinding> &fbinds, vector<unique_ptr<Expression>> &preds, std::vector<uint8_t> &used) {
    fspecs.clear(); fbinds.clear(); preds.clear(); used.clear();
    const bool htf = sn.table_filters && !sn.table_filters->filters.empty(), hsc = !sn.expressions.empty(), hex = ef_opt && !ef_opt->expressions.empty();
    if (!htf && !hsc && !hex) return true;
    auto add = [&](const StoreColSpec &sp, const ColumnBinding &cb) { const idx_t s = static_cast<idx_t>(fspecs.size()); fspecs.push_back(sp); fbinds.push_back(cb); return s; };
    const idx_t kDT = std::numeric_limits<idx_t>::max();
    if (htf) {
        std::unordered_map<idx_t, idx_t> tfs;
        for (auto it = sn.table_filters->filters.begin(); it != sn.table_filters->filters.end(); ++it) {
            if (!it->second || IsTableFilterNoOpOptional(*it->second, 0)) continue;
            if (!IsTableFilterGpuExprSafe(*it->second, 0) || it->first >= sn.column_ids.size()) return false;
            StoreColSpec sp; if (!ResolveStoreColSpec(src, sn.column_ids[it->first], sp) || sp.is_row_id) return false;
            auto fit = tfs.find(it->first); const idx_t sl = (fit != tfs.end()) ? fit->second : (tfs[it->first] = add(sp, ColumnBinding(kDT, fspecs.size())));
            auto ref = make_uniq<BoundReferenceExpression>(sp.logical_type, sl); bool np = false;
            unique_ptr<Expression> fe = TableFilterToGpuExpression(*it->second, *ref, 0, np);
            if (np) continue;
            if (!fe) return false;
            CheckNonBinaryCollationOrThrow(*fe); preds.push_back(std::move(fe));
        }
    }
    if (hsc) {
        std::unordered_set<uint64_t> db; std::unordered_set<idx_t> ri; bool bad = false;
        for (size_t i = 0u; i < sn.expressions.size(); ++i) if (!sn.expressions[i] || !ast_analysis::CollectExprRefsAst(*sn.expressions[i], db, ri, bad) || bad || !db.empty()) return false;
        std::unordered_map<idx_t, idx_t> r2s;
        for (auto it = ri.begin(); it != ri.end(); ++it) {
            StoreColSpec sp;
            if (!sn.table_function.projection_pushdown) { if (!ResolveStoreColByPrimaryIdx(src, *it, sp) || sp.is_row_id) return false; }
            else { const idx_t rel = sn.projection_ids.empty() ? *it : (*it < sn.projection_ids.size() ? sn.projection_ids[*it] : sn.column_ids.size()); if (rel >= sn.column_ids.size() || !ResolveStoreColSpec(src, sn.column_ids[rel], sp) || sp.is_row_id) return false; }
            r2s[*it] = add(sp, ColumnBinding(kDT, fspecs.size()));
        }
        for (size_t i = 0u; i < sn.expressions.size(); ++i) { unique_ptr<Expression> cp = sn.expressions[i]->Copy(); if (!RemapBoundRefsInPlace(*cp, r2s)) return false; preds.push_back(std::move(cp)); }
    }
    if (hex) {
        std::unordered_map<uint64_t, size_t> b2o; for (size_t i = 0u; i < sn.output_bindings.size() && i < sos.size(); ++i) b2o[PackBindingKey(sn.output_bindings[i])] = i;
        std::unordered_set<uint64_t> eb; std::unordered_set<idx_t> er; bool bad = false;
        for (size_t i = 0u; i < ef_opt->expressions.size(); ++i) if (!ef_opt->expressions[i] || !ast_analysis::CollectExprRefsAst(*ef_opt->expressions[i], eb, er, bad) || bad || !er.empty()) return false;
        for (auto it = eb.begin(); it != eb.end(); ++it) { auto oi = b2o.find(*it); if (oi == b2o.end() || sos[oi->second].is_row_id) return false; (void)add(sos[oi->second], sn.output_bindings[oi->second]); }
        for (size_t i = 0u; i < ef_opt->expressions.size(); ++i) preds.push_back(ef_opt->expressions[i]->Copy());
    }
    if (preds.empty()) return true;
    {
        std::unordered_map<uint64_t, uint64_t> b2c; std::vector<uint64_t> s2c(fspecs.size(), 0ULL); std::unordered_set<uint64_t> av;
        for (size_t i = 0u; i < fspecs.size(); ++i) {
            const uint64_t ck = fspecs[i].cidx; s2c[i] = ck; if (i < fbinds.size()) b2c[PackBindingKey(fbinds[i])] = ck;
            if (src.tz && fspecs[i].cidx < src.tz->num_cols() && !av.count(ck)) {
                bool ok = true; for (uint32_t rg = 0u; rg < src.tz->rg_count(); ++rg) { const auto &cd = src.tz->chunk(fspecs[i].cidx, rg); if (cd.row_count && cd.validity_mode != TZDB_VAL_ALL_VALID) { ok = false; break; } }
                if (ok) av.insert(ck);
            }
        }
        PruneRedundantIsNotNullPreds(preds, b2c, s2c, av);
        if (src.tz && !preds.empty()) PruneTautologicalTzdbPreds(*src.tz, fspecs, fbinds, preds);
        if (preds.empty()) return true;
    }
    used.assign(fspecs.size(), 1u); std::unordered_map<uint64_t, size_t> fbs;
    for (size_t i = 0u; i < fbinds.size() && i < fspecs.size(); ++i) fbs[PackBindingKey(fbinds[i])] = i;
    std::unordered_set<uint64_t> rb; std::unordered_set<idx_t> ri; bool bad = false;
    for (size_t i = 0u; i < preds.size() && !bad; ++i) if (preds[i] && !ast_analysis::CollectExprRefsAst(*preds[i], rb, ri, bad)) bad = true;
    if (!bad) {
        std::vector<uint8_t> u(fspecs.size(), 0u); bool mp = true;
        for (auto it = rb.begin(); it != rb.end(); ++it) { auto s = fbs.find(*it); if (s == fbs.end() || s->second >= u.size()) { mp = false; break; } u[s->second] = 1u; }
        for (auto it = ri.begin(); mp && it != ri.end(); ++it) { if (*it >= u.size()) { mp = false; break; } u[*it] = 1u; }
        if (mp) used = std::move(u);
    }
    return true;
}

struct WholeFilteredScanPreflightState {
    bool active;
    std::vector<StoreColSpec> fspecs;
    vector<ColumnBinding> fbinds;
    vector<unique_ptr<Expression>> preds;
    std::vector<uint8_t> fused;
    WholeFilteredScanPreflightState() : active(false) {}
};

bool EvalStoreScanFiltersToSelectionImpl(ExecRuntimeState &state, const StoreScanSource &src, const ExecNode &sn,
                                         const ExecNode *ef_opt, const std::vector<StoreColSpec> &sos,
                                         std::unordered_map<uint32_t, DeviceColumn> &rrefs, bool &hsel, DeviceBuffer &d_surv,
                                         uint64_t &surv, DeviceColumn *pout, bool skip_snz, bool alvm, bool defer_lazy,
                                         DeviceBuffer *bm_out, const PhysicalNodePlan *plan_opt,
                                         AqeScanDeclineReason *decline_reason_out,
                                         std::string *decline_detail_out,
                                         bool *scan_work_started_out,
                                         const WholeFilteredScanPreflightState *wf_pre) {
    hsel = false; surv = src.total_rows; if (bm_out) bm_out->Reset();
    const bool is_whole_filtered = (wf_pre != nullptr && wf_pre->active);
    bool work_started = false;
    auto set_fail = [&](AqeScanDeclineReason r, const char *detail) -> bool {
        if (decline_reason_out) *decline_reason_out = r;
        if (decline_detail_out) *decline_detail_out = detail ? detail : "";
        if (scan_work_started_out) *scan_work_started_out = work_started;
        return false;
    };
    auto finish_ok = [&](bool res) -> bool {
        if (res && src.tz) SetTzdbStorageStatsMeta(*src.tz);
        if (scan_work_started_out) *scan_work_started_out = work_started;
        return res;
    };
    std::vector<StoreColSpec> local_fspecs;
    vector<ColumnBinding> local_fbinds;
    vector<unique_ptr<Expression>> local_preds;
    std::vector<uint8_t> local_fused;
    if (!is_whole_filtered) {
        if (!CollectStoreScanFilterSpecsAndPredsCore(src, sn, ef_opt, sos, local_fspecs, local_fbinds, local_preds, local_fused)) {
            return set_fail(AqeScanDeclineReason::StaticPlanViolation, "invalid_store_filter_specs_or_preds");
        }
    }
    const std::vector<StoreColSpec> &fspecs = is_whole_filtered ? wf_pre->fspecs : local_fspecs;
    const vector<ColumnBinding> &fbinds = is_whole_filtered ? wf_pre->fbinds : local_fbinds;
    const vector<unique_ptr<Expression>> &preds = is_whole_filtered ? wf_pre->preds : local_preds;
    const std::vector<uint8_t> &fused = is_whole_filtered ? wf_pre->fused : local_fused;

    const PhysicalNodePlan &splan = (plan_opt != nullptr) ? *plan_opt : sn.phys_plan;
    const bool allow_sip = !IsScanTier1Base(state, &splan) && splan.use_sip_bloom;
    auto try_sip = [&](const DeviceTable &ft, const DeviceBuffer *ib) -> bool {
        if (state.active_sip_blooms.empty() || !allow_sip || !state.forced_variant.empty() || src.total_rows < 32768ULL || (!bm_out && pout)) return false;
        for (size_t bi = state.active_sip_blooms.size(); bi > 0u; --bi) {
            auto &e = state.active_sip_blooms[bi - 1u]; if (e.applied || !e.bloom || e.bloom->device_id != state.device_id) continue;
            for (size_t s = 0u; s < sn.output_bindings.size() && s < sos.size(); ++s) {
                if (PackBindingKey(sn.output_bindings[s]) != e.probe_binding_key || sos[s].is_varchar || sos[s].is_row_id || sos[s].dtype != e.key_dtype) continue;
                if (!is_whole_filtered) {
                    std::vector<StoreColSpec> one(1u, sos[s]);
                    if (!EnsureStoreBaseColumnRefs(state, src, one, rrefs)) break;
                }
                auto rit = rrefs.find(sos[s].cidx); if (rit == rrefs.end()) break;
                DeviceBuffer bits; uint64_t pop = 0ULL; bool ok = false;
                try { ok = EvalBitmaskWithLiveSipOnGpu(state, ft, preds, rit->second, e, ExprLoweringSite::WHERE_FILTER, ib, bits, pop); }
                catch (const OutOfRangeException &) { ok = false; } catch (const ConversionException &) { ok = false; }
                if (!ok) break;
                work_started = true;
                FinalizeLiveSipBitmaskSelection(state, src.total_rows, std::move(bits), pop, skip_snz, alvm, defer_lazy, kLazyVarcharBitmaskMinRows, hsel, d_surv, surv, pout, bm_out);
                return true;
            }
        }
        return false;
    };
    if (preds.empty()) { if (try_sip(DeviceTable(), nullptr)) return finish_ok(true); d_surv.Reset(); return finish_ok(true); }

    auto emit_ids = [&](DeviceBuffer &&ib, uint64_t sv) -> bool {
        if (!sv) { hsel = true; surv = 0ULL; d_surv.Reset(); if (pout) *pout = DeviceColumn(); return finish_ok(true); }
        if (sv == src.total_rows) { hsel = false; surv = src.total_rows; d_surv.Reset(); if (pout) *pout = MakeConstantColumnOnGpu(Value::BOOLEAN(true), LogicalType::BOOLEAN, src.total_rows, state.device_id); return finish_ok(true); }
        hsel = true; surv = sv; d_surv = std::move(ib);
        if (pout) { if (sv > src.total_rows / 4ULL || (alvm && sv > kMaxDirectRowIdsCompactVarcharRows)) (void)ScatterRowIdsToBoolMaskOnGpu(state, d_surv, sv, src.total_rows, *pout); else *pout = DeviceColumn(); }
        return finish_ok(true);
    };
    auto fin_bits = [&](DeviceBuffer &&bits, bool hs, uint64_t ks, bool tpop, const char *tag) -> bool {
        if (skip_snz && bm_out) { hsel = true; surv = hs ? ks : src.total_rows; d_surv.Reset(); *bm_out = std::move(bits); return finish_ok(true); }
        if (skip_snz && pout && !bm_out && hs) { hsel = true; surv = ks; d_surv.Reset(); *pout = DeviceColumn(); return finish_ok(true); }
        uint64_t pop = ks; const bool hp = hs || (tpop && CountBitmaskSetBitsOnGpu(state, bits, src.total_rows, pop));
        if (hp) {
            if (!pop) return emit_ids(DeviceBuffer(), 0ULL);
            if (pop == src.total_rows) { hsel = false; surv = src.total_rows; d_surv.Reset(); return finish_ok(true); }
            if (defer_lazy && bm_out && (pop > src.total_rows / 16ULL || (alvm && pop > kLazyVarcharBitmaskMinRows))) { hsel = true; surv = pop; d_surv.Reset(); *bm_out = std::move(bits); return finish_ok(true); }
        }
        const uint64_t fs = SelectNonzeroU32OnGpu(state, nullptr, bits.As<uint64_t>(), src.total_rows, hp ? pop : src.total_rows, d_surv, tag);
        hsel = (fs < src.total_rows); surv = fs; if (bm_out) *bm_out = std::move(bits); return finish_ok(true);
    };

    DeviceBuffer zm_ids, zm_bits; uint64_t zm_s = 0ULL; bool hzi = false, hzb = false, zall = false;
    BuildTzdbZoneMapSelection(state, src, fspecs, fbinds, preds, zm_ids, zm_bits, zm_s, hzi, hzb, zall);
    if (zall) return emit_ids(DeviceBuffer(), 0ULL);

    const bool hot_cold_split_safe =
        sn.scan_lowering.CanSplitHotColdScanFilters() &&
        (!ef_opt || ef_opt->filter_lowering.CanSplitHotColdFilterPredicates());
    vector<unique_ptr<Expression>> s2_only_preds;
    if (hot_cold_split_safe && !is_whole_filtered && state.forced_variant.empty() &&
        src.total_rows >= 100000ULL &&
        src.total_rows <= static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
        const uint64_t bud = EstimateCoordinatedStoreBudgetBytes(), cres = GetStoreResidentBytesSafe(src);
        const bool zero_hr = (QueryLiveArbitratorHeadroomBytes(state.device_id) == 0ULL);
        std::vector<uint8_t> def(fspecs.size(), 0u), s1m(fspecs.size(), 0u); std::vector<StoreColSpec> s1s; bool hdef = false, ares = false;
        for (size_t i = 0u; i < fspecs.size(); ++i) {
            if (!fused[i]) continue;
            if (IsStoreColResident(src, fspecs[i], &rrefs)) { ares = true; s1s.push_back(fspecs[i]); s1m[i] = 1u; }
            else if (zero_hr || fspecs[i].is_varchar || (src.tz && (IsVramTightForColdCol(cres, EstimateTzdbFullColGpuBytes(*src.tz, fspecs[i]), bud) || (bud && cres >= (bud * 3ULL) / 4ULL)))) { def[i] = 1u; hdef = true; }
            else { s1s.push_back(fspecs[i]); s1m[i] = 1u; }
        }
        if (hdef && !s1s.empty() && (!skip_snz || ares)) {
            std::unordered_map<uint64_t, size_t> fbs; for (size_t i = 0u; i < fbinds.size() && i < fspecs.size(); ++i) fbs[PackBindingKey(fbinds[i])] = i;
            std::vector<const Expression *> fa; for (size_t i = 0u; i < preds.size(); ++i) if (preds[i]) ast_analysis::FlattenConjunctionAnd(*preds[i], fa);
            vector<unique_ptr<Expression>> s1p, s2p; bool sok = true, seen_throwing_s2 = false;
            for (size_t i = 0u; i < fa.size() && sok; ++i) {
                std::unordered_set<uint64_t> pb; std::unordered_set<idx_t> pr; bool bad = false, td = false;
                if (!fa[i] || fa[i]->IsVolatile() || fa[i]->HasSubquery() || ExprContainsErrorFunction(*fa[i]) || !ast_analysis::CollectExprRefsAst(*fa[i], pb, pr, bad) || bad) { sok = false; break; }
                for (auto it = pb.begin(); it != pb.end(); ++it) { auto s = fbs.find(*it); if (s == fbs.end()) { sok = false; break; } if (def[s->second]) td = true; }
                for (auto it = pr.begin(); sok && it != pr.end(); ++it) { if (*it >= fspecs.size()) { sok = false; break; } if (def[*it]) td = true; }
                if (sok) {
                    const bool may_throw = ops_detail::PredMayThrowAtRuntime(*fa[i]);
                    if (seen_throwing_s2 || (!s2p.empty() && may_throw)) td = true;
                    if (td && may_throw) seen_throwing_s2 = true;
                    (td ? s2p : s1p).push_back(fa[i]->Copy());
                }
            }
            if (sok && !s1p.empty() && !s2p.empty()) {
                for (size_t i = 0u; i < preds.size(); ++i) if (preds[i]) CheckNonBinaryCollationOrThrow(*preds[i]);
                if (!EnsureStoreBaseColumnRefs(state, src, s1s, rrefs)) {
                    return set_fail(AqeScanDeclineReason::LiveStoreRejectedBeforeRows, "s1_ensure_base_col_refs_failed");
                }
                DeviceTable s1t; if (!BuildStoreTableFromRefs(src, fspecs, fbinds, s1m, rrefs, state.device_id, s1t)) {
                    return set_fail(AqeScanDeclineReason::StaticPlanViolation, "s1_build_store_table_missing_ref");
                }
                ScopedScanStorePinGuard s1_pin(src.store);
                if (!s1_pin.PinTableRefs(src, s1t)) {
                    return set_fail(AqeScanDeclineReason::LiveStoreRejectedBeforeRows,
                                    "s1_pin_store_refs_failed");
                }
                work_started = true;
                DeviceBuffer s1i; uint64_t s1s_n = 0ULL;
                if (!EvalConjunctionToRowIdsOnGpu(state, s1t, s1p, ExprLoweringSite::WHERE_FILTER, hzi ? &zm_ids : nullptr, zm_s, s1i, s1s_n)) {
                    DeviceColumn fp = EvaluateConjunctionOnGpu(state, s1t, s1p, ExprLoweringSite::WHERE_FILTER); if (fp.IsStoreRef()) EnsureFlatOnGpu(fp, state.device_id);
                    s1s_n = SelectBoolPredU32OnGpu(state, fp, src.total_rows, src.total_rows, s1i, "StoreScanS1:select");
                }
                if (!s1s_n) return emit_ids(DeviceBuffer(), 0ULL);
                bool sel_s2 = false;
                if (src.tz) { const uint64_t pr = GetStoreResidentBytesSafe(src); for (size_t i = 0u; i < fspecs.size(); ++i) { uint64_t eb = 0ULL; if (def[i] && ShouldSelectiveFetchColdTzdbCol(src, fspecs[i], s1s_n, pr, bud, eb)) { sel_s2 = true; break; } } }
                if (sel_s2) {
                    std::vector<DeviceColumn> scols;
                    if (MaterializeSelectedStoreColsOnGpu(state, src, fspecs, s1i.As<int32_t>(), s1s_n, rrefs, scols, &s1i)) {
                        DeviceTable st; st.row_count = s1s_n; st.device_id = state.device_id; st.bindings = fbinds; st.columns = std::move(scols);
                        DeviceColumn vp = EvaluateConjunctionOnGpu(state, st, s2p, ExprLoweringSite::WHERE_FILTER);
                        if (vp.IsStoreRef()) EnsureFlatOnGpu(vp, state.device_id);
                        if (vp.dtype != TENZZA_DTYPE_BOOL) vp = CastColumnOnGpu(state, vp, LogicalType::BOOLEAN);
                        DeviceBuffer subi; const uint64_t fs = SelectBoolPredU32OnGpu(state, vp, s1s_n, s1s_n, subi, "StoreScanS2:select");
                        hsel = true; surv = fs;
                        if (!fs) d_surv.Reset(); else if (fs == s1s_n) d_surv = std::move(s1i);
                        else {
                            d_surv.Allocate(SaturatingMulU64(fs, sizeof(uint32_t)), state.device_id); TenzzaColumnView sv{}, dv{};
                            sv.d_data = s1i.Data(); sv.row_count = s1s_n; sv.dtype = TENZZA_DTYPE_U32; sv.storage_kind = TENZZA_STORAGE_FLAT;
                            dv.d_data = d_surv.Data(); dv.row_count = fs; dv.dtype = TENZZA_DTYPE_U32; dv.storage_kind = TENZZA_STORAGE_FLAT;
                            CheckPrimStatus(GetPrimitivesApi().gather(&sv, subi.As<int32_t>(), fs, 0u, &dv, state.device_id), "StoreScanS2:map_ids"); state.RecordKernelLaunch(1ULL);
                        }
                        if (pout) *pout = DeviceColumn();
                        return finish_ok(true);
                    }
                }
                if (SaturatingMulU64(s1s_n, 2ULL) < src.total_rows) {
                    zm_ids = std::move(s1i); zm_s = s1s_n; hzi = true; s2_only_preds = std::move(s2p);
                }
            }
        }
    }

    if (!is_whole_filtered) {
        std::vector<StoreColSpec> aspecs;
        for (size_t i = 0u; i < fspecs.size(); ++i) if (fused[i]) aspecs.push_back(fspecs[i]);
        if (!EnsureStoreBaseColumnRefs(state, src, aspecs, rrefs)) {
            return set_fail(work_started ? AqeScanDeclineReason::FailedAfterScanStarted
                                         : AqeScanDeclineReason::LiveStoreRejectedBeforeRows,
                            work_started ? "s2_ensure_base_col_refs_after_s1_scan"
                                         : "filter_ensure_base_col_refs_failed");
        }
    }
    DeviceTable ftbl;
    if (!BuildStoreTableFromRefs(src, fspecs, fbinds, fused, rrefs, state.device_id, ftbl)) {
        return set_fail(work_started ? AqeScanDeclineReason::FailedAfterScanStarted
                                     : AqeScanDeclineReason::StaticPlanViolation,
                        "filter_build_store_table_missing_ref");
    }
    ScopedScanStorePinGuard ftbl_pin(src.store);
    if (!is_whole_filtered && !ftbl_pin.PinTableRefs(src, ftbl)) {
        return set_fail(work_started ? AqeScanDeclineReason::FailedAfterScanStarted
                                     : AqeScanDeclineReason::LiveStoreRejectedBeforeRows,
                        work_started ? "s2_pin_store_refs_after_s1_scan"
                                     : "filter_pin_store_refs_failed");
    }
    if (!hzi && try_sip(ftbl, hzb ? &zm_bits : nullptr)) return finish_ok(true);

    work_started = true;
    std::vector<uint64_t> col_est(fspecs.size(), 0ULL); std::vector<uint8_t> col_enc(fspecs.size(), STORE_FENC_UNKNOWN);
    for (size_t i = 0u; i < fspecs.size(); ++i) {
        if (src.tz) { col_est[i] = EstimateTzdbFullColGpuBytes(*src.tz, fspecs[i]); col_enc[i] = ClassifyTzdbFilterColEncoding(*src.tz, fspecs[i]); }
        else col_est[i] = fspecs[i].is_varchar ? 1073741824ULL : SaturatingMulU64(src.total_rows, DTypeElementBytes(fspecs[i].dtype));
    }
    PredCascadeOpts opts; opts.col_est = &col_est; opts.col_enc = &col_enc;
    opts.zm_only_preds = (!is_whole_filtered && !s2_only_preds.empty()) ? &s2_only_preds : nullptr;
    opts.d_zm_ids = &zm_ids; opts.d_zm_bits = &zm_bits;
    opts.zm_surv = zm_s; opts.has_zm_ids = hzi; opts.has_zm_bits = hzb; opts.co_skip_select = skip_snz && bm_out != nullptr;
    opts.try_direct_row_ids = true; opts.allow_direct_bits = (bm_out != nullptr || !pout); opts.try_fixed_bits = true;
    PredCascadeOut co; RunUnifiedPredicateCascade(state, ftbl, preds, opts, co);
    if (co.kind == PC_ROW_IDS) return emit_ids(std::move(co.d_ids), co.surviving);
    if (co.kind == PC_BITMASK) {
        const bool tpop = co.from_co ? false : (co.force_popcnt || (defer_lazy && src.total_rows >= 262144ULL && bm_out != nullptr));
        return fin_bits(std::move(co.bits), co.has_surviving, co.surviving, tpop, co.tag);
    }
    DeviceColumn pred = std::move(co.pred);
    if (skip_snz && pout) { hsel = true; surv = src.total_rows; *pout = std::move(pred); return finish_ok(true); }
    if (defer_lazy && src.total_rows >= 262144ULL) {
        if (bm_out) { DeviceBuffer pk = PackBoolColumnToBitmaskOnGpu(pred, state.device_id); state.RecordKernelLaunch(1ULL); return fin_bits(std::move(pk), false, 0ULL, true, "StoreScanLateMat:select_packed"); }
        if (pout) {
            uint64_t pop = 0ULL;
            if (CountBoolTrueOnGpu(state, pred, pop)) {
                if (!pop) return emit_ids(DeviceBuffer(), 0ULL);
                if (pop == src.total_rows || pop > src.total_rows / 16ULL || (alvm && pop > kLazyVarcharBitmaskMinRows)) { hsel = (pop < src.total_rows); surv = pop; d_surv.Reset(); *pout = std::move(pred); return finish_ok(true); }
            }
        }
    }
    surv = SelectBoolPredU32OnGpu(state, pred, src.total_rows, src.total_rows, d_surv, "StoreScanLateMat:select");
    hsel = (surv < src.total_rows); if (pout) *pout = std::move(pred); return finish_ok(true);
}

bool EvalStoreScanFiltersToSelectionCore(ExecRuntimeState &state, const StoreScanSource &src, const ExecNode &sn,
                                         const ExecNode *ef_opt, const std::vector<StoreColSpec> &sos,
                                         std::unordered_map<uint32_t, DeviceColumn> &rrefs, bool &hsel, DeviceBuffer &d_surv,
                                         uint64_t &surv, DeviceColumn *pout, bool skip_snz, bool alvm, bool defer_lazy,
                                         DeviceBuffer *bm_out, const PhysicalNodePlan *plan_opt,
                                         AqeScanDeclineReason *decline_reason_out,
                                         std::string *decline_detail_out,
                                         bool *scan_work_started_out) {
    return EvalStoreScanFiltersToSelectionImpl(state, src, sn, ef_opt, sos, rrefs, hsel, d_surv,
                                               surv, pout, skip_snz, alvm, defer_lazy, bm_out,
                                               plan_opt, decline_reason_out, decline_detail_out,
                                               scan_work_started_out, nullptr);
}

bool ExecuteStoreScanOrFilterCore(ExecRuntimeState &state, const ExecNode &sn, const ExecNode *ef_opt,
                                  DeviceTable &out_table, bool alvm, const PhysicalNodePlan *plan_opt,
                                  AqeScanDeclineReason *decline_reason_out,
                                  std::string *decline_detail_out,
                                  bool *scan_work_started_out,
                                  bool *is_duck_non_tzdb_out,
                                  bool whole_filtered_mode,
                                  bool allow_filtered_cold_load) {
    if (decline_reason_out) *decline_reason_out = AqeScanDeclineReason::None;
    if (decline_detail_out) decline_detail_out->clear();
    if (scan_work_started_out) *scan_work_started_out = false;
    if (is_duck_non_tzdb_out) *is_duck_non_tzdb_out = false;
    StoreScanSource src;
    auto fail = [&](AqeScanDeclineReason r, const std::string &detail, bool started) -> bool {
        if (decline_reason_out) *decline_reason_out = r;
        if (decline_detail_out) *decline_detail_out = detail;
        if (scan_work_started_out) *scan_work_started_out = started;
        if (is_duck_non_tzdb_out) *is_duck_non_tzdb_out = (src.dt != nullptr && !src.tz);
        return false;
    };
    if (!ResolveStoreScanSourceCore(state, sn, src)) {
        return fail(AqeScanDeclineReason::LiveStoreRejectedBeforeRows, "store_source_unavailable", false);
    }
    std::vector<StoreColSpec> sos, fos;
    if (!ResolveScanOutputSpecs(src, sn, sos)) {
        return fail(AqeScanDeclineReason::StaticPlanViolation, "invalid_scan_output_specs", false);
    }
    const auto &fbinds = ef_opt ? ef_opt->output_bindings : sn.output_bindings;
    if (ef_opt && !ef_opt->projection_map.empty()) {
        for (size_t i = 0u; i < ef_opt->projection_map.size(); ++i) {
            if (ef_opt->projection_map[i] >= sos.size()) {
                return fail(AqeScanDeclineReason::StaticPlanViolation, "filter_projection_map_oob", false);
            }
            fos.push_back(sos[ef_opt->projection_map[i]]);
        }
    } else fos = sos;
    bool av = false, arid = false; for (size_t i = 0u; i < fos.size(); ++i) { av = av || fos[i].is_varchar; arid = arid || fos[i].is_row_id; }
    const bool has_filters =
        (ef_opt != nullptr && !ef_opt->expressions.empty()) ||
        !sn.expressions.empty() ||
        (sn.table_filters && !sn.table_filters->filters.empty());
    ScopedScanStorePinGuard active_pin(src.store);
    std::unordered_map<uint32_t, DeviceColumn> rrefs;
    WholeFilteredScanPreflightState wf_pre;
    if (whole_filtered_mode) {
        if (fos.empty()) {
            return fail(AqeScanDeclineReason::StaticPlanViolation,
                        "invalid_whole_filtered_scan_outputs", false);
        }
        if (!CollectStoreScanFilterSpecsAndPredsCore(
                src, sn, ef_opt, sos, wf_pre.fspecs, wf_pre.fbinds, wf_pre.preds, wf_pre.fused)) {
            return fail(AqeScanDeclineReason::StaticPlanViolation,
                        "invalid_store_filter_specs_or_preds", false);
        }
        wf_pre.active = true;
        std::vector<StoreColSpec> all_specs;
        std::vector<StoreColSpec> active_fspecs;
        std::unordered_set<uint32_t> seen_all_cidxs;
        all_specs.reserve(fos.size() + wf_pre.fspecs.size());
        for (size_t i = 0u; i < fos.size(); ++i) {
            if (fos[i].is_row_id) continue;
            if (seen_all_cidxs.insert(fos[i].cidx).second) {
                all_specs.push_back(fos[i]);
            }
        }
        for (size_t i = 0u; !wf_pre.preds.empty() && i < wf_pre.fspecs.size(); ++i) {
            if (i < wf_pre.fused.size() && !wf_pre.fused[i]) continue;
            if (wf_pre.fspecs[i].is_row_id) {
                return fail(AqeScanDeclineReason::StaticPlanViolation,
                            "rowid_filter_in_whole_filtered_scan", false);
            }
            active_fspecs.push_back(wf_pre.fspecs[i]);
            if (seen_all_cidxs.insert(wf_pre.fspecs[i].cidx).second) {
                all_specs.push_back(wf_pre.fspecs[i]);
            }
        }
        std::vector<StoreColSpec> cold_specs;
        for (size_t i = 0u; i < all_specs.size(); ++i) {
            const ScanStorePinStatus pst =
                active_pin.Pin(src, all_specs[i].cidx, all_specs[i].is_varchar);
            if (pst == ScanStorePinStatus::Failed) {
                return fail(AqeScanDeclineReason::LiveStoreRejectedBeforeRows,
                            "pin_filtered_scan_cols_failed", false);
            }
            if (pst == ScanStorePinStatus::NotResident) {
                cold_specs.push_back(all_specs[i]);
            }
        }
        const uint64_t cur_hr = QueryLiveArbitratorHeadroomBytes(state.device_id);
        const uint64_t eval_bytes =
            ComputeFilteredCompressedScanEvalBytes(src.total_rows, fos, active_fspecs);
        if (cur_hr == 0ULL || cur_hr == plan::MemoryBoundedPolicy::kHeadroomUnknown ||
            eval_bytes == 0ULL || eval_bytes == std::numeric_limits<uint64_t>::max()) {
            return fail(AqeScanDeclineReason::LiveStoreRejectedBeforeRows,
                        "live_headroom_or_eval_invalid_before_filtered_scan", false);
        }
        if (cold_specs.empty()) {
            if (eval_bytes > cur_hr / 2ULL) {
                return fail(AqeScanDeclineReason::LiveStoreRejectedBeforeRows,
                            "warm_filtered_scan_eval_exceeds_live_headroom", false);
            }
        } else {
            if (!allow_filtered_cold_load) {
                return fail(AqeScanDeclineReason::LiveStoreRejectedBeforeRows,
                            "resident_filtered_scan_col_vanished_before_filter", false);
            }
            if (!src.tz || src.tz->rg_count() == 0u) {
                return fail(AqeScanDeclineReason::LiveStoreRejectedBeforeRows,
                            "non_tzdb_cold_filtered_scan_disallowed", false);
            }
            if (HasExplicitTightVramBudget(GetPrimitivesApi(),
                                           static_cast<DeviceId>(state.device_id))) {
                return fail(AqeScanDeclineReason::LiveStoreRejectedBeforeRows,
                            "cold_filtered_scan_disallowed_under_tight_budget", false);
            }
            uint64_t cold_bytes = 0ULL;
            bool cold_ok = true;
            for (size_t i = 0u; i < cold_specs.size(); ++i) {
                if (cold_specs[i].cidx >= src.tz->num_cols()) {
                    cold_ok = false;
                    break;
                }
                const uint64_t eb = EstimateTzdbFullColGpuBytes(*src.tz, cold_specs[i]);
                if (eb == 0ULL || eb == std::numeric_limits<uint64_t>::max()) {
                    cold_ok = false;
                    break;
                }
                cold_bytes = SaturatingAddU64(cold_bytes, eb);
                if (cold_bytes == std::numeric_limits<uint64_t>::max()) {
                    cold_ok = false;
                    break;
                }
            }
            const uint64_t cur_res = GetStoreResidentBytesSafe(src);
            if (!cold_ok || cold_bytes == 0ULL || cold_bytes >= cur_hr ||
                eval_bytes > (cur_hr - cold_bytes) / 2ULL ||
                IsVramTightForColdBaseLoadStorage(state.device_id, cur_res, cold_bytes)) {
                return fail(AqeScanDeclineReason::LiveStoreRejectedBeforeRows,
                            "cold_filtered_scan_budget_rejected_before_filter", false);
            }
        }
        if (!EnsureStoreBaseColumnRefs(state, src, all_specs, rrefs)) {
            return fail(AqeScanDeclineReason::LiveStoreRejectedBeforeRows,
                        "ensure_filtered_scan_base_col_refs_failed", false);
        }
        for (size_t i = 0u; i < all_specs.size(); ++i) {
            auto rit = rrefs.find(all_specs[i].cidx);
            if (rit == rrefs.end() ||
                !active_pin.PinLoadedRef(src, rit->second, all_specs[i])) {
                return fail(AqeScanDeclineReason::LiveStoreRejectedBeforeRows,
                            "pin_loaded_filtered_scan_cols_failed", false);
            }
        }
    } else if (has_filters) {
        std::unordered_set<uint32_t> seen_fos_cidxs;
        for (size_t i = 0u; i < fos.size(); ++i) {
            if (fos[i].is_row_id || !seen_fos_cidxs.insert(fos[i].cidx).second) continue;
            const ScanStorePinStatus pst = active_pin.Pin(src, fos[i].cidx, fos[i].is_varchar);
            if (pst == ScanStorePinStatus::Failed) {
                return fail(AqeScanDeclineReason::LiveStoreRejectedBeforeRows,
                            "pin_resident_output_cols_failed", false);
            }
        }
    }
    bool hsel = false; DeviceBuffer d_surv, dbm; uint64_t surv = src.total_rows; DeviceColumn pcol;
    AqeScanDeclineReason sub_reason = AqeScanDeclineReason::None;
    std::string sub_detail;
    bool work_started = false;
    if (!EvalStoreScanFiltersToSelectionImpl(state, src, sn, ef_opt, sos, rrefs, hsel, d_surv, surv,
                                             arid ? nullptr : &pcol, false, alvm && av, !arid,
                                             arid ? nullptr : &dbm, plan_opt,
                                             &sub_reason, &sub_detail, &work_started,
                                             whole_filtered_mode ? &wf_pre : nullptr)) {
        return fail(sub_reason, sub_detail, work_started);
    }
    const auto &ftypes = ef_opt ? ef_opt->output_types : sn.output_types;
    if (hsel && !surv) { if (src.tz) SetTzdbStorageStatsMeta(*src.tz); out_table = MakeEmptyTableFromSchema(ftypes, fbinds, state.device_id); return true; }
    if (has_filters) {
        for (size_t i = 0u; i < fos.size(); ++i) {
            if (fos[i].is_row_id) continue;
            auto rit = rrefs.find(fos[i].cidx);
            if (whole_filtered_mode && rit == rrefs.end()) {
                return fail(AqeScanDeclineReason::FailedAfterScanStarted,
                            "post_filter_pin_output_col_failed", true);
            }
            if (rit != rrefs.end() &&
                !active_pin.PinLoadedRef(src, rit->second, fos[i])) {
                return fail(AqeScanDeclineReason::FailedAfterScanStarted,
                            "post_filter_pin_output_col_failed", true);
            }
        }
    }
    bool pcold = false;
    if (!whole_filtered_mode && hsel && src.tz && surv > 0ULL && surv <= 65536ULL &&
        SaturatingMulU64(surv, 20ULL) < src.total_rows) {
        const uint64_t bud = EstimateCoordinatedStoreBudgetBytes(), cres = GetStoreResidentBytesSafe(src);
        for (size_t i = 0u; i < fos.size(); ++i) { uint64_t eb = 0ULL; if (!fos[i].is_row_id && !IsStoreColResident(src, fos[i], &rrefs) && ShouldSelectiveFetchColdTzdbCol(src, fos[i], surv, cres, bud, eb)) { pcold = true; break; } }
    }
    const bool hmask = !dbm.Empty() || (pcol.row_count == src.total_rows && pcol.dtype == TENZZA_DTYPE_BOOL) || (!d_surv.Empty() && surv > 0ULL);
    const uint64_t vmin = !d_surv.Empty() ? kMaxDirectRowIdsCompactVarcharRows : kLazyVarcharBitmaskMinRows;
    auto emit_lazy = [&]() -> bool {
        std::vector<DeviceColumn> oc; if (!MaterializeSelectedStoreColsOnGpu(state, src, fos, nullptr, src.total_rows, rrefs, oc)) return false;
        DeviceBuffer lb;
        if (!dbm.Empty()) lb = std::move(dbm);
        else if (pcol.row_count == src.total_rows && pcol.dtype == TENZZA_DTYPE_BOOL) { lb = PackBoolColumnToBitmaskOnGpu(pcol, state.device_id); state.RecordKernelLaunch(1ULL); }
        else if (!d_surv.Empty() && surv > 0ULL) { DeviceColumn sc; if (!ScatterRowIdsToBoolMaskOnGpu(state, d_surv, surv, src.total_rows, sc)) return false; lb = PackBoolColumnToBitmaskOnGpu(sc, state.device_id); state.RecordKernelLaunch(1ULL); }
        else return false;
        out_table = DeviceTable(); out_table.row_count = src.total_rows; out_table.device_id = state.device_id; out_table.bindings = fbinds; out_table.columns = std::move(oc);
        AttachLazyBitmaskMeta(out_table, std::move(lb), surv, &d_surv); return true;
    };
    auto rowid_compact_exceeds_lazy = [&]() -> bool {
        if (!whole_filtered_mode || !arid) return false;
        if (av) return true;
        const uint64_t valid_b = SaturatingMulU64(BitmaskWordCount(surv), sizeof(uint64_t));
        uint64_t comp_b = 0ULL;
        for (size_t i = 0u; i < fos.size(); ++i) {
            const uint64_t elem_b = static_cast<uint64_t>(DTypeElementBytes(fos[i].dtype));
            comp_b = SaturatingAddU64(
                comp_b,
                SaturatingAddU64(SaturatingMulU64(surv, elem_b), fos[i].is_row_id ? 0ULL : valid_b));
        }
        return comp_b > SaturatingMulU64(src.total_rows, 16ULL);
    };
    if (hsel && (!arid || rowid_compact_exceeds_lazy() || (av && surv > vmin)) && !pcold && surv > 0ULL && hmask && ((src.total_rows > 4096ULL && surv > src.total_rows / 16ULL) || (alvm && av && surv > vmin))) {
        return emit_lazy() ? true
                           : fail(AqeScanDeclineReason::FailedAfterScanStarted,
                                  "lazy_materialize_after_filter_failed", true);
    }
    if (hsel && d_surv.Empty() && surv > 0ULL) {
        if (!dbm.Empty()) surv = SelectNonzeroU32OnGpu(state, nullptr, dbm.As<uint64_t>(), src.total_rows, surv, d_surv, "StoreScanOrFilter:select_bits");
        else if (pcol.row_count == src.total_rows && pcol.dtype == TENZZA_DTYPE_BOOL) surv = SelectBoolPredU32OnGpu(state, pcol, src.total_rows, surv, d_surv, "StoreScanOrFilter:select_fb");
        else return fail(AqeScanDeclineReason::FailedAfterScanStarted,
                         "missing_selection_mask_after_filter", true);
        if (!surv) { if (src.tz) SetTzdbStorageStatsMeta(*src.tz); out_table = MakeEmptyTableFromSchema(ftypes, fbinds, state.device_id); return true; }
        hsel = (surv < src.total_rows);
    }
    std::vector<DeviceColumn> oc;
    try {
        if (!MaterializeSelectedStoreColsOnGpu(state, src, fos, hsel ? d_surv.As<int32_t>() : nullptr, hsel ? surv : src.total_rows, rrefs, oc, hsel ? &d_surv : nullptr)) {
            return fail((work_started || hsel) ? AqeScanDeclineReason::FailedAfterScanStarted
                                               : AqeScanDeclineReason::LiveStoreRejectedBeforeRows,
                        (work_started || hsel) ? "materialize_after_filter_scan_failed"
                                               : "ensure_base_col_refs_failed",
                        work_started || hsel);
        }
    }
    catch (const OutOfRangeException &) { if (hsel && !arid && alvm && av && surv > 0ULL && emit_lazy()) return true; throw; }
    out_table = DeviceTable(); out_table.row_count = hsel ? surv : src.total_rows; out_table.device_id = state.device_id; out_table.bindings = fbinds; out_table.columns = std::move(oc);
    return true;
}

#endif

} // namespace scan_source_detail

uint64_t GetConfiguredMorselRows(ClientContext &context) {
    return scan_source_detail::ReadConfiguredMorselRows(context);
}

bool ExecuteMorselScanFilterProjPipeline(ExecRuntimeState &state, const ExecNode &root_node,
                                         DeviceTable &out_table, const PhysicalNodePlan *plan_opt,
                                         uint64_t row_limit) {
    const bool has_row_limit = (row_limit < std::numeric_limits<uint64_t>::max());
    if (!state.use_morsel_pipeline && !has_row_limit) return false;
    std::vector<const ExecNode *> ops;
    const ExecNode *leaf = nullptr;
    if (!scan_source_detail::UnwindLinearScanFilterProjChain(root_node, ops, leaf) ||
        !leaf || leaf->kind != ExecNodeKind::SEQ_SCAN) return false;
    if (state.dag_cte_cache != nullptr && state.dag_cte_cache->Summary().shared_groups > 0u) {
        if (has_row_limit && state.dag_cte_cache->FindBinding(root_node) != nullptr) return false;
        if (leaf != &root_node && state.dag_cte_cache->FindBinding(*leaf) != nullptr) return false;
        for (size_t i = 0u; i < ops.size(); ++i) {
            if (ops[i] != &root_node && state.dag_cte_cache->FindBinding(*ops[i]) != nullptr) return false;
        }
    }
    if (state.stream_ctx != nullptr) {
        return scan_source_detail::ExecuteScanFilterProjStageOnPipeline(state, root_node, *state.stream_ctx, out_table, plan_opt, row_limit);
    }
    PipelineStreamContext stream_ctx(static_cast<DeviceId>(state.device_id), 1u, state.cancel_token_handle);
    return scan_source_detail::ExecuteScanFilterProjStageOnPipeline(state, root_node, stream_ctx, out_table, plan_opt, row_limit);
}

} // namespace tenzza
} // namespace duckdb
