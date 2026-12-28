// SPDX-License-Identifier: Apache-2.0
// Scalar dictionary aggregation changes are licensed under LicenseRef-MITNAR-1.0.
// Ephemeral LocalDict compressed-domain weighted pre-aggregation (native A3).
// Strict -std=c++11; ZERO SC-07 tier-flag tokens; ZERO SC-08 raw function.name lowering;
// multi-GPU DeviceId safe (uses explicit state.device_id).

#include "executor/ops_internal.hpp"
#include "executor/ops_agg_dict_lift.hpp"
#include "executor/ops_agg_ext.hpp"
#include "executor/gpu_micro_ops.hpp"
#include "executor/operators/agg_sink.hpp"
#include "executor/operators/fused_stage_op.hpp"
#include "abi/ops_dispatch.hpp"
#include "abi/primitives_loader.hpp"
#include "abi/string_expr_loader.hpp"
#include "planner/expr_ast_analysis.hpp"
#include "planner/expr_compiler/physical_expr_planner.hpp"
#include "planner/fragment_tpch_ops.hpp"
#include "storage/gpu_column_store_loader_internal.hpp"
#include "tenzza_storage_api.h"
#include "tenzza_string_api.h"

#include "duckdb/common/types/decimal.hpp"
#include "duckdb/common/types/string_type.hpp"
#include "duckdb/planner/expression/bound_aggregate_expression.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <mutex>
#include <string>
#include <vector>

#if !defined(_WIN32)
#include <dlfcn.h>
#endif

namespace duckdb {
namespace tenzza {

using namespace ops_detail;

namespace {

constexpr uint64_t kMinLocalDictRows = 100000ULL;

typedef int32_t (*TenzzaLocalDictWeightsPrepareFn)(uint64_t, uint64_t, uint32_t, const uint64_t *, uint64_t, uint64_t, TenzzaLocalDictWeightsPlan *, void **, int32_t);
typedef int32_t (*TenzzaLocalDictWeightsMaterializeFn)(void *, void *, uint32_t *, uint32_t *, uint64_t *, int64_t *, int32_t);
typedef void (*TenzzaLocalDictWeightsDestroyFn)(void *);

struct LocalDictWeightsApi {
    bool resolved; TenzzaLocalDictWeightsPrepareFn prepare; TenzzaLocalDictWeightsMaterializeFn materialize; TenzzaLocalDictWeightsDestroyFn destroy;
    LocalDictWeightsApi() : resolved(false), prepare(nullptr), materialize(nullptr), destroy(nullptr) {}
    bool Available() const { return prepare && materialize && destroy; }
};

const LocalDictWeightsApi &GetLocalDictWeightsApi() {
    static std::mutex mu; static LocalDictWeightsApi api; std::lock_guard<std::mutex> lk(mu);
    if (api.resolved) return api;
#if !defined(_WIN32)
    auto open_lib = [](const char *p) -> void * {
        if (!p) return nullptr;
        void *h = dlopen(p, RTLD_LAZY | RTLD_LOCAL | RTLD_NOLOAD);
        return h ? h : dlopen(p, RTLD_LAZY | RTLD_LOCAL);
    };
    void *h = nullptr;
#ifdef TENZZA_PACKED_VARCHAR_130
    const TenzzaColumnStoreAPI *sa = NativeEngineBackend::FastGpuColumnStoreAPI();
    if (sa && sa->has_col) {
        Dl_info info; std::memset(&info, 0, sizeof(info)); void *fa = nullptr; std::memcpy(&fa, &sa->has_col, sizeof(fa));
        if (dladdr(fa, &info)) h = open_lib(info.dli_fname);
    }
#endif
    if (!h && GetPrimitivesApi().library_loaded && !GetPrimitivesApi().library_path.empty()) h = open_lib(GetPrimitivesApi().library_path.c_str());
    if (h) {
        void *p0 = dlsym(h, "tenzza_storage_local_dict_weights_prepare");
        void *p1 = dlsym(h, "tenzza_storage_local_dict_weights_materialize");
        void *p2 = dlsym(h, "tenzza_storage_local_dict_weights_destroy");
        if (p0 && p1 && p2) { std::memcpy(&api.prepare, &p0, sizeof(api.prepare)); std::memcpy(&api.materialize, &p1, sizeof(api.materialize)); std::memcpy(&api.destroy, &p2, sizeof(api.destroy)); }
        api.resolved = true;
    }
#else
    api.resolved = true;
#endif
    return api;
}

struct LocalDictWeightsHandleGuard {
    void *handle; TenzzaLocalDictWeightsDestroyFn destroy_fn;
    LocalDictWeightsHandleGuard(void *h, TenzzaLocalDictWeightsDestroyFn fn) : handle(h), destroy_fn(fn) {}
    ~LocalDictWeightsHandleGuard() { Reset(); }
    void Reset() { if (handle && destroy_fn) destroy_fn(handle); handle = nullptr; }
    LocalDictWeightsHandleGuard(const LocalDictWeightsHandleGuard &) = delete;
    LocalDictWeightsHandleGuard &operator=(const LocalDictWeightsHandleGuard &) = delete;
};

bool IsLocalDictIntDType(TenzzaDType dt) {
    return dt == TENZZA_DTYPE_I8 || dt == TENZZA_DTYPE_I16 || dt == TENZZA_DTYPE_I32 || dt == TENZZA_DTYPE_I64 ||
           dt == TENZZA_DTYPE_U8 || dt == TENZZA_DTYPE_U16 || dt == TENZZA_DTYPE_U32 || dt == TENZZA_DTYPE_U64 || dt == TENZZA_DTYPE_I128;
}

DeviceColumn BuildLocalDictMaskedWeightI64OnGpu(ExecRuntimeState &state, const DeviceColumn &vcol, const DeviceColumn &wcol) {
    if (vcol.logical_type.id() == LogicalTypeId::SQLNULL) return MakeConstantColumnOnGpu(Value::BIGINT(0), LogicalType::BIGINT, wcol.row_count, state.device_id);
    fused_stage_op::ExprProgBuilder b(2u, TENZZA_DTYPE_I64, (vcol.dtype == TENZZA_DTYPE_I128) ? static_cast<uint32_t>(TENZZA_EXPR_PROG_FLAG_USES_INT128) : 0u);
    b.Col(0u, 0u, static_cast<uint8_t>(vcol.dtype)); b.Emit(TENZZA_EOP_IS_NOT_NULL, 1u, 0u, 0u, 0u, TENZZA_DTYPE_BOOL);
    b.Col(2u, 1u, TENZZA_DTYPE_I64); b.ConstI64(3u, TENZZA_DTYPE_I64, 0LL); b.Emit(TENZZA_EOP_CASE_WHEN, 4u, 1u, 2u, 3u, TENZZA_DTYPE_I64);
    std::vector<const DeviceColumn *> ins; ins.push_back(&vcol); ins.push_back(&wcol);
    return RunCompiledProgramOnGpu(state, b.prog, ins, LogicalType::BIGINT);
}

DeviceColumn ExtractLow32FromU64OnGpu(ExecRuntimeState &state, const DeviceColumn &u64_col) {
    fused_stage_op::ExprProgBuilder b(1u, TENZZA_DTYPE_U32);
    b.Col(0u, 0u, TENZZA_DTYPE_U64); b.ConstI64(1u, TENZZA_DTYPE_U64, static_cast<int64_t>(0xFFFFFFFFULL));
    b.Emit(TENZZA_EOP_BIT_AND, 2u, 0u, 1u, 0u, TENZZA_DTYPE_U64); b.Emit(TENZZA_EOP_CAST, 3u, 2u, 0u, 0u, TENZZA_DTYPE_U32);
    std::vector<const DeviceColumn *> ins(1u, &u64_col);
    return RunCompiledProgramOnGpu(state, b.prog, ins, LogicalType::UINTEGER);
}

bool MaterializeLocalDictBuffer(const LocalDictWeightsApi &ld_api, void *handle, const LogicalType &ltype, uint64_t rows, uint64_t bytes,
                                bool has_nulls, int32_t device_id, DeviceColumn &dstr_out, DeviceColumn &dw_out) {
    dstr_out = AllocateDeviceColumn(ltype, TENZZA_DTYPE_VARCHAR, rows, bytes, has_nulls, device_id); dstr_out.has_nulls = has_nulls;
    dw_out = AllocateDeviceColumn(LogicalType::BIGINT, TENZZA_DTYPE_I64, rows, 0ULL, false, device_id); dw_out.has_nulls = false;
    return ld_api.materialize(handle, dstr_out.data.Data(), dstr_out.offsets.As<uint32_t>(), dstr_out.lengths.As<uint32_t>(),
                              has_nulls ? dstr_out.valid_bits.As<uint64_t>() : nullptr, dw_out.data.As<int64_t>(), device_id) == 0;
}

int32_t MaterializeNextLocalDictChunk(const LocalDictWeightsApi &ld_api, void *handle, const LogicalType &ltype, int32_t device_id,
                                      DeviceColumn &dstr_out, DeviceColumn &dw_out) {
    uint64_t meta[3] = {0ULL, 0ULL, 0ULL};
    const int32_t qrc = ld_api.materialize(handle, nullptr, nullptr, nullptr, nullptr, reinterpret_cast<int64_t *>(meta), device_id);
    if (qrc == 1) return 1;
    if (qrc != 0) return -1;
    return MaterializeLocalDictBuffer(ld_api, handle, ltype, meta[0], meta[1], meta[2] != 0ULL, device_id, dstr_out, dw_out) ? 0 : -1;
}

bool SumI64WeightsScalarOnGpu(ExecRuntimeState &state, DeviceColumn &&dw, int64_t &sum_out) {
    sum_out = 0LL; if (dw.row_count == 0ULL) return true;
    DeviceTable wt; wt.row_count = dw.row_count; wt.device_id = state.device_id; wt.columns.push_back(std::move(dw));
    TenzzaAggSpec as; std::memset(&as, 0, sizeof(as)); as.agg_op = static_cast<int32_t>(TENZZA_AGG_OP_SUM_I128); as.value_col_idx = 0u;
    std::vector<TenzzaAggKeySpec> nks; std::vector<TenzzaAggSpec> oas(1u, as); std::vector<LogicalType> olt(1u, LogicalType::HUGEINT);
    std::vector<TenzzaDType> odt(1u, TENZZA_DTYPE_I128); std::vector<uint64_t> ovc(1u, 0ULL); DeviceBuffer rids; std::vector<DeviceColumn> ok, oa;
    TenzzaAggResultDesc rd; std::memset(&rd, 0, sizeof(rd));
    RunGroupedAggWithRetry(state, wt, nks, oas, olt, odt, ovc, TENZZA_AGG_VARIANT_AUTO, false, nullptr, rids, ok, oa, rd);
    if (!oa.empty() && oa[0].row_count == 1ULL) {
        DeviceColumn ci = CastColumnOnGpu(state, oa[0], LogicalType::BIGINT); const PrimitivesApiTable &papi = GetPrimitivesApi();
        if (!papi.memcpy_d2h || papi.memcpy_d2h(&sum_out, ci.data.Data(), sizeof(int64_t), state.device_id) != TENZZA_PRIM_OK) return false;
    }
    return true;
}

bool HashVarcharColU64(ExecRuntimeState &state, const DeviceColumn &vc, DeviceColumn &h_out) {
    const StringExprEngineApiTable &sapi = GetStringExprEngineApi(); if (!sapi.library_loaded || !sapi.string_concat) return false;
    DeviceColumn flat; const DeviceColumn *src = &vc;
    if (vc.IsStoreRef() || vc.IsTransientDict()) { flat = MaterializeStoreRefToFlatOnGpu(vc, state.device_id); src = &flat; }
    TenzzaColumnView sv = src->MakeView(), ro; std::memset(&ro, 0, sizeof(ro)); const char tag = 1;
    if (sapi.string_concat(&sv, 1u, static_cast<uint8_t>(TENZZA_STR_DYN_HASH_MULTI), &tag, 1u, 0u, &ro, state.device_id) != TENZZA_STRING_OK || !ro.d_data) return false;
    DeviceColumn dst; dst.logical_type = LogicalType::UBIGINT; dst.dtype = TENZZA_DTYPE_U64; dst.row_count = ro.row_count;
    dst.device_id = state.device_id; dst.storage_kind = TENZZA_STORAGE_FLAT;
    dst.data = DeviceBuffer::Adopt(ro.d_data, ro.row_count * sizeof(uint64_t), state.device_id);
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    if (ro.d_offs) (void)papi.device_free(ro.d_offs, state.device_id);
    if (ro.d_lens) (void)papi.device_free(ro.d_lens, state.device_id);
    if (ro.d_valid_bits) (void)papi.device_free(ro.d_valid_bits, state.device_id);
    h_out = std::move(dst); return true;
}

bool EvalInListAndSelectIds(ExecRuntimeState &state, const DeviceColumn &probe, const TenzzaColumnView &set_v, DeviceBuffer &d_ids_out, uint64_t &cnt_out) {
    cnt_out = 0ULL; const StringExprEngineApiTable &eapi = GetStringExprEngineApi(); const PrimitivesApiTable &papi = GetPrimitivesApi();
    if (!eapi.library_loaded || !eapi.expr_eval_in_list || !papi.library_loaded || !papi.select_nonzero) return false;
    const TenzzaColumnView pv = probe.MakeView();
    DeviceColumn mask = AllocateDeviceColumn(LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL, probe.row_count, 0ULL, false, state.device_id);
    TenzzaColumnView mv = mask.MakeView();
    if (eapi.expr_eval_in_list(&pv, &set_v, 0u, 0u, &mv, state.device_id) != 0) return false;
    d_ids_out = DeviceBuffer(probe.row_count * sizeof(uint32_t), state.device_id);
    return papi.select_nonzero(mask.data.As<uint8_t>(), nullptr, probe.row_count, d_ids_out.As<uint32_t>(), &cnt_out, state.device_id) == TENZZA_PRIM_OK;
}

DeviceColumn EvalExprWithNodePlan(ExecRuntimeState &state, const DeviceTable &tbl,
                                  const ExecNode &owner_node, const Expression &expr,
                                  ExprLoweringSite site) {
    const CompiledExprNode *compiled =
        owner_node.phys_plan.expr_plan
            ? FindCompiledExpr(*owner_node.phys_plan.expr_plan, &expr)
            : nullptr;
    ScopedActivePlanGuard guard(state, &owner_node.phys_plan);
    return EvaluateExprOnGpu(state, tbl, expr, site, compiled);
}

DeviceColumn EvalStampedExprRequired(ExecRuntimeState &state, const DeviceTable &tbl,
                                     const ExecNode &owner_node, const Expression &expr,
                                     ExprLoweringSite site) {
    if (!owner_node.phys_plan.expr_plan || !owner_node.phys_plan.expr_plan->compiled) {
        throw InternalException(
            "[OWNER:PLANNER_LOWER] Stamped scalar LocalDictPreAgg missing compiled PhysicalExprPlan");
    }
    const CompiledExprNode *compiled =
        FindCompiledExpr(*owner_node.phys_plan.expr_plan, &expr);
    if (!compiled || compiled->source_expr != &expr || CompiledExprTreeHasUnset(*compiled)) {
        throw InternalException(
            "[OWNER:PLANNER_LOWER] Stamped scalar LocalDictPreAgg missing precompiled expression node");
    }
    ScopedActivePlanGuard guard(state, &owner_node.phys_plan);
    return EvaluateExprOnGpu(state, tbl, expr, site, compiled);
}

GpuVramBudgetExceeded MakeScalarDictVramBudgetExceeded(int32_t device_id, const std::string &msg) {
    uint64_t budget = 0ULL, live = 0ULL;
    if (IsPrimitivesEngineLoadedNow() && GetPrimitivesApi().mem_arbitrator_stats) {
        TenzzaMemoryArbitratorStats st;
        std::memset(&st, 0, sizeof(st));
        if (GetPrimitivesApi().mem_arbitrator_stats(device_id, &st) == TENZZA_PRIM_OK) {
            budget = st.effective_budget_bytes;
            live = st.store_live_bytes + st.query_live_bytes + st.scratch_live_bytes;
        }
    }
    return GpuVramBudgetExceeded(std::max<uint64_t>(live + 1ULL, budget + 1ULL), budget,
                                 "GpuVramBudgetExceeded / GPU_VRAM_OOM: " + msg);
}

} // namespace

namespace ops_detail {

bool IsPureDeterministicLocalDictExpr(const Expression &expr) { return !expr.IsVolatile() && !ExprContainsErrorFunction(expr); }

DeviceColumn BuildLocalDictWeightedProductI128OnGpu(ExecRuntimeState &state, const DeviceColumn &vcol, const DeviceColumn &wcol) {
    fused_stage_op::ExprProgBuilder b(2u, TENZZA_DTYPE_I128, TENZZA_EXPR_PROG_FLAG_USES_INT128);
    b.Col(0u, 0u, static_cast<uint8_t>(vcol.dtype)); uint8_t lhs = 0u;
    if (vcol.dtype != TENZZA_DTYPE_I128) { b.Emit(TENZZA_EOP_CAST, 1u, 0u, 0u, 0u, TENZZA_DTYPE_I128); lhs = 1u; }
    b.Col(static_cast<uint8_t>(lhs + 1u), 1u, TENZZA_DTYPE_I64);
    b.Emit(TENZZA_EOP_CAST, static_cast<uint8_t>(lhs + 2u), static_cast<uint8_t>(lhs + 1u), 0u, 0u, TENZZA_DTYPE_I128);
    b.Emit(TENZZA_EOP_MULTIPLY, static_cast<uint8_t>(lhs + 3u), lhs, static_cast<uint8_t>(lhs + 2u), 0u, TENZZA_DTYPE_I128);
    std::vector<const DeviceColumn *> ins; ins.push_back(&vcol); ins.push_back(&wcol);
    return RunCompiledProgramOnGpu(state, b.prog, ins, LogicalType::HUGEINT);
}

DeviceColumn BuildLocalDictWeightedProductF64OnGpu(ExecRuntimeState &state, const DeviceColumn &vf64, const DeviceColumn &wcol) {
    fused_stage_op::ExprProgBuilder b(2u, TENZZA_DTYPE_F64); b.Col(0u, 0u, TENZZA_DTYPE_F64); b.Col(1u, 1u, TENZZA_DTYPE_I64);
    b.Emit(TENZZA_EOP_CAST, 2u, 1u, 0u, 0u, TENZZA_DTYPE_F64); b.Emit(TENZZA_EOP_MULTIPLY, 3u, 0u, 2u, 0u, TENZZA_DTYPE_F64);
    std::vector<const DeviceColumn *> ins; ins.push_back(&vf64); ins.push_back(&wcol);
    return RunCompiledProgramOnGpu(state, b.prog, ins, LogicalType::DOUBLE);
}

DeviceColumn BuildLocalDictWeightedAvgDivF64OnGpu(ExecRuntimeState &state, const DeviceColumn &scol, const DeviceColumn &ccol) {
    DeviceColumn sf = (scol.dtype == TENZZA_DTYPE_F64) ? ShareColumn(scol) : CastColumnOnGpu(state, scol, LogicalType::DOUBLE);
    DeviceColumn cf = (ccol.dtype == TENZZA_DTYPE_F64) ? ShareColumn(ccol) : CastColumnOnGpu(state, ccol, LogicalType::DOUBLE);
    fused_stage_op::ExprProgBuilder b(2u, TENZZA_DTYPE_F64); b.Col(0u, 0u, TENZZA_DTYPE_F64); b.Col(1u, 1u, TENZZA_DTYPE_F64);
    b.Emit(TENZZA_EOP_DIVIDE, 2u, 0u, 1u, 0u, TENZZA_DTYPE_F64);
    std::vector<const DeviceColumn *> ins; ins.push_back(&sf); ins.push_back(&cf);
    return RunCompiledProgramOnGpu(state, b.prog, ins, LogicalType::DOUBLE);
}

bool AnalyzeLocalDictPreAggPlan(ExecRuntimeState &state, const ExecNode &agg_node, LocalDictPreAggPlan &plan_out) {
    plan_out = LocalDictPreAggPlan();
    // All scalar (ungrouped) aggregates are planned once in planner/optimizer; never probe
    // AST or route unstamped scalar nodes (including below_filter scalars) into legacy A3.
    if (agg_node.groups.empty()) return false;
    const bool forced_a3 = (state.forced_variant == "agg.a3_compressed_preagg");
    if (agg_sink_detail::IsAggTier1Base(state, &agg_node.phys_plan) || (!state.forced_variant.empty() && !forced_a3) || !GetLocalDictWeightsApi().Available()) return false;
    ast_analysis::LocalDictPreAggPlanAst ast;
    if (!ast_analysis::AnalyzeLocalDictPreAggPlanAst(agg_node, forced_a3, ast)) return false;
    plan_out.base_child = ast.base_child; plan_out.below_filter = ast.below_filter;
    plan_out.below_projs = std::move(ast.below_projs); plan_out.needed_proj_slots = std::move(ast.needed_proj_slots);
    plan_out.target_base_col_idx = ast.target_base_col_idx; plan_out.total_rewritten_aggs = ast.total_rewritten_aggs;
    plan_out.synthetic_count = ast.synthetic_count; plan_out.has_computed_expr = ast.has_computed_expr;
    plan_out.agg_kinds.reserve(ast.agg_kinds.size());
    for (size_t i = 0u; i < ast.agg_kinds.size(); ++i) plan_out.agg_kinds.push_back(static_cast<LocalDictAggKind>(ast.agg_kinds[i]));
    plan_out.agg_return_types = std::move(ast.agg_return_types); plan_out.agg_minmax_dtypes = std::move(ast.agg_minmax_dtypes);
    return true;
}

DeviceTable ExecuteScalarDictPreAgg(ExecRuntimeState &state, const ExecNode &agg_node,
                                    const ast_analysis::LocalDictPreAggPlanAst &compiled,
                                    const DeviceTable &base_input) {
    if (base_input.has_filter_bitmask) {
        throw InternalException(
            "[OWNER:PLANNER_LOWER] Stamped scalar LocalDictPreAgg received unexpected scan filter_bitmask");
    }
    if (compiled.target_base_col_idx >= base_input.columns.size() ||
        compiled.target_base_col_idx >= base_input.bindings.size()) {
        throw InternalException(
            "[OWNER:PLANNER_LOWER] Stamped scalar LocalDictPreAgg target column out of bounds");
    }
    const DeviceColumn &base_col = base_input.columns[compiled.target_base_col_idx];
    if (!base_col.IsDirectStoreRef() ||
        base_col.storage_kind != TENZZA_STORAGE_VARCHAR_NATIVE_REF ||
        base_col.dtype != TENZZA_DTYPE_VARCHAR) {
        throw InternalException(
            "[OWNER:PLANNER_LOWER] Stamped scalar LocalDictPreAgg expected direct VARCHAR_NATIVE_REF store column");
    }
    if (base_col.device_id != state.device_id ||
        base_col.ref_table_hash != compiled.bound_table_hash ||
        base_col.ref_table_rows != compiled.bound_total_rows ||
        base_col.ref_col_idx != compiled.bound_col_idx ||
        base_col.row_count != base_input.row_count ||
        base_input.row_count != compiled.bound_total_rows) {
        throw InternalException(
            "[OWNER:PLANNER_LOWER] Stamped scalar LocalDictPreAgg bound storage column identity mismatch");
    }

    CheckNonBinaryCollationInTypeOrThrow(base_col.logical_type);
    ast_analysis::CheckLocalDictPlanCollationOrThrow(agg_node, compiled.below_projs,
                                                     compiled.needed_proj_slots, nullptr);

    const LocalDictWeightsApi &ld_api = GetLocalDictWeightsApi();
    if (!ld_api.Available()) {
        throw NotImplementedException(
            "[OWNER:PLAN_ADMIT] LocalDictWeights engine API unavailable for stamped scalar route");
    }

    const uint64_t max_cap = compiled.forced_a3
        ? std::min<uint64_t>(std::max<uint64_t>(base_input.row_count, 1024ULL), 48000000ULL)
        : std::min<uint64_t>(base_input.row_count / 2ULL, 48000000ULL);
    if (max_cap == 0ULL) {
        throw InternalException(
            "[OWNER:PLANNER_LOWER] Stamped scalar LocalDictPreAgg computed zero max_entries_cap");
    }

    TenzzaLocalDictWeightsPlan ld_plan;
    std::memset(&ld_plan, 0, sizeof(ld_plan));
    void *raw_handle = nullptr;
    const int32_t prep_rc = ld_api.prepare(base_col.ref_table_hash, base_col.ref_table_rows,
                                           base_col.ref_col_idx, nullptr, base_input.row_count,
                                           max_cap, &ld_plan, &raw_handle, state.device_id);
    LocalDictWeightsHandleGuard handle_guard(raw_handle, ld_api.destroy);
    if (prep_rc < 0) {
        if (prep_rc == TENZZA_ERR_DEVICE_ALLOC) {
            throw MakeScalarDictVramBudgetExceeded(
                state.device_id,
                "[OWNER:ENGINE_KERNEL] tenzza_storage_local_dict_weights_prepare allocation failed");
        }
        throw InternalException(
            std::string("[OWNER:ENGINE_KERNEL] tenzza_storage_local_dict_weights_prepare failed with rc=") +
            std::to_string(static_cast<int>(prep_rc)));
    }
    if (prep_rc > 0) {
        throw NotImplementedException(
            std::string("[OWNER:PLAN_ADMIT] Stamped scalar LocalDictPreAgg rejected as unsupported by prepare (rc=") +
            std::to_string(static_cast<int>(prep_rc)) + ")");
    }
    if (ld_plan.out_rows == 0ULL) {
        throw InternalException(
            "[OWNER:ENGINE_KERNEL] Stamped scalar LocalDictPreAgg prepare returned 0 dictionary rows");
    }

    const uint64_t headroom = QueryLiveArbitratorHeadroomBytes(state.device_id);
    const uint64_t slots = static_cast<uint64_t>(compiled.total_rewritten_aggs) + 1ULL;
    const uint64_t est_bytes = agg_sink_detail::SaturatingMulU64(
        agg_sink_detail::SaturatingAddU64(
            ld_plan.out_bytes, agg_sink_detail::SaturatingMulU64(ld_plan.out_rows, 32ULL)),
        slots);
    if (agg_sink_detail::IsHeadroomKnown(headroom) && est_bytes > headroom / 2ULL) {
        throw MakeScalarDictVramBudgetExceeded(
            state.device_id,
            "[OWNER:AQE_RUNTIME] Stamped scalar LocalDictPreAgg post-prepare buffer exceeds live VRAM headroom");
    }

    DeviceColumn dict_str, weights_col;
    const bool mat_ok = MaterializeLocalDictBuffer(
        ld_api, handle_guard.handle, base_col.logical_type, ld_plan.out_rows, ld_plan.out_bytes,
        ld_plan.out_has_nulls != 0u, state.device_id, dict_str, weights_col);
    handle_guard.Reset();
    if (!mat_ok) {
        throw InternalException(
            "[OWNER:ENGINE_KERNEL] tenzza_storage_local_dict_weights_materialize failed");
    }
    state.RecordKernelLaunch(2ULL);
    // Record the completed dictionary reduction before the downstream scalar combiner
    // records its own physical aggregate variant.
    state.RecordVariant("agg.a3_compressed_preagg", "grouped_agg_compressed_preagg");

    DeviceTable cur_dict;
    cur_dict.row_count = dict_str.row_count;
    cur_dict.device_id = state.device_id;
    cur_dict.bindings.push_back(base_input.bindings[compiled.target_base_col_idx]);
    cur_dict.columns.push_back(std::move(dict_str));

    for (size_t p = compiled.below_projs.size(); p > 0u; --p) {
        const ExecNode *pn = compiled.below_projs[p - 1u];
        const std::vector<size_t> &pslots = compiled.needed_proj_slots[p - 1u];
        DeviceTable nxt;
        nxt.row_count = cur_dict.row_count;
        nxt.device_id = state.device_id;
        nxt.bindings.reserve(pslots.size());
        nxt.columns.reserve(pslots.size());
        for (size_t si = 0u; si < pslots.size(); ++si) {
            nxt.bindings.push_back(pn->output_bindings[pslots[si]]);
            nxt.columns.push_back(EvalStampedExprRequired(
                state, cur_dict, *pn, *pn->expressions[pslots[si]], ExprLoweringSite::PROJECTION));
        }
        cur_dict = std::move(nxt);
    }

    const size_t num_aggs = agg_node.expressions.size();
    DeviceTable wt;
    wt.row_count = cur_dict.row_count;
    wt.device_id = state.device_id;
    const uint32_t widx0 = 0u;
    wt.columns.push_back(std::move(weights_col));

    struct ScalarAggMap {
        uint32_t slot;
        LocalDictAggKind kind;
        LogicalType rt;
        ScalarAggMap() : slot(0u), kind(LD_AGG_COUNT_STAR), rt(LogicalType::BIGINT) {}
    };
    std::vector<TenzzaAggKeySpec> no_keys;
    std::vector<TenzzaAggSpec> aspecs;
    std::vector<LogicalType> oat;
    std::vector<TenzzaDType> oad;
    std::vector<uint64_t> oav;
    std::vector<DeviceBuffer> kept_fm;
    std::vector<ScalarAggMap> amaps;
    aspecs.reserve(num_aggs);
    oat.reserve(num_aggs);
    oad.reserve(num_aggs);
    oav.reserve(num_aggs);
    amaps.reserve(num_aggs);

    auto push_as = [&](TenzzaAggOpKind op, uint32_t vc, const LogicalType &lt, TenzzaDType dt,
                       uint64_t vcap, const uint64_t *fm) -> uint32_t {
        TenzzaAggSpec as;
        std::memset(&as, 0, sizeof(as));
        as.agg_op = static_cast<int32_t>(op);
        as.value_col_idx = vc;
        as.distinct_tier_hint = TENZZA_AGG_DISTINCT_AUTO;
        as.has_filter_mask = fm ? 1u : 0u;
        as.d_filter_bitmask_or_null = fm;
        const uint32_t slot = static_cast<uint32_t>(aspecs.size());
        aspecs.push_back(as);
        oat.push_back(lt);
        oad.push_back(dt);
        oav.push_back(vcap);
        return slot;
    };

    {
        ScopedActivePlanGuard agg_guard(state, &agg_node.phys_plan);
        for (size_t a = 0u; a < num_aggs; ++a) {
            const auto &agg = agg_node.expressions[a]->Cast<BoundAggregateExpression>();
            const LocalDictAggKind kind = static_cast<LocalDictAggKind>(compiled.agg_kinds[a]);
            ScalarAggMap sm;
            sm.kind = kind;
            sm.rt = compiled.agg_return_types[a];
            const uint64_t *filter = nullptr;
            if (agg.filter) {
                DeviceColumn pred = EvalStampedExprRequired(state, cur_dict, agg_node, *agg.filter,
                                                            ExprLoweringSite::AGG_FILTER);
                if (pred.dtype != TENZZA_DTYPE_BOOL) {
                    pred = CastColumnOnGpu(state, pred, LogicalType::BOOLEAN);
                }
                EnsureFlatOnGpu(pred, state.device_id);
                kept_fm.push_back(PackBoolColumnToBitmaskOnGpu(pred, state.device_id));
                filter = kept_fm.back().As<uint64_t>();
            }
            if (kind == LD_AGG_COUNT_STAR) {
                sm.slot = push_as(TENZZA_AGG_OP_SUM_I128, widx0, LogicalType::HUGEINT,
                                  TENZZA_DTYPE_I128, 0ULL, filter);
            } else {
                DeviceColumn vcol = EvalStampedExprRequired(state, cur_dict, agg_node, *agg.children[0],
                                                            ExprLoweringSite::AGG_INPUT);
                if (kind == LD_AGG_COUNT) {
                    uint32_t wi = widx0;
                    if (vcol.has_nulls || vcol.logical_type.id() == LogicalTypeId::SQLNULL) {
                        wi = static_cast<uint32_t>(wt.columns.size());
                        wt.columns.push_back(
                            BuildLocalDictMaskedWeightI64OnGpu(state, vcol, wt.columns[widx0]));
                    }
                    sm.slot = push_as(TENZZA_AGG_OP_SUM_I128, wi, LogicalType::HUGEINT,
                                      TENZZA_DTYPE_I128, 0ULL, filter);
                } else if (kind == LD_AGG_COUNT_DISTINCT) {
                    const uint32_t vi = static_cast<uint32_t>(wt.columns.size());
                    wt.columns.push_back(std::move(vcol));
                    sm.slot = push_as(TENZZA_AGG_OP_COUNT_DISTINCT, vi, LogicalType::BIGINT,
                                      TENZZA_DTYPE_I64, 0ULL, filter);
                } else if (kind == LD_AGG_SUM_I128) {
                    const uint32_t pi = static_cast<uint32_t>(wt.columns.size());
                    wt.columns.push_back(
                        BuildLocalDictWeightedProductI128OnGpu(state, vcol, wt.columns[widx0]));
                    sm.slot = push_as(TENZZA_AGG_OP_SUM_I128, pi, sm.rt, TENZZA_DTYPE_I128, 0ULL,
                                      filter);
                } else if (kind == LD_AGG_MIN || kind == LD_AGG_MAX) {
                    const uint64_t vcap = (vcol.dtype == TENZZA_DTYPE_VARCHAR && !vcol.IsStoreRef())
                                              ? std::max<uint64_t>(16ULL, vcol.byte_count)
                                              : 0ULL;
                    const uint32_t vi = static_cast<uint32_t>(wt.columns.size());
                    wt.columns.push_back(std::move(vcol));
                    sm.slot = push_as((kind == LD_AGG_MIN) ? TENZZA_AGG_OP_MIN : TENZZA_AGG_OP_MAX,
                                      vi, sm.rt, compiled.agg_minmax_dtypes[a], vcap, filter);
                } else {
                    throw InternalException(
                        "[OWNER:PLANNER_LOWER] Unsupported scalar LocalDictPreAgg kind=%d",
                        static_cast<int>(kind));
                }
            }
            amaps.push_back(std::move(sm));
        }
    }
    cur_dict = DeviceTable();

    GroupedAggExecOptions eff_opts;
    eff_opts.estimated_ndv = 1ULL;
    DeviceBuffer d_rep;
    std::vector<DeviceColumn> okc, oac;
    TenzzaAggResultDesc rd;
    std::memset(&rd, 0, sizeof(rd));
    RunGroupedAggWithRetry(state, wt, no_keys, aspecs, oat, oad, oav, TENZZA_AGG_VARIANT_AUTO,
                           true, &eff_opts, d_rep, okc, oac, rd);

    DeviceTable out;
    out.row_count = rd.out_num_groups;
    out.device_id = state.device_id;
    out.bindings = agg_node.output_bindings;
    out.columns.reserve(num_aggs);
    for (size_t a = 0u; a < amaps.size(); ++a) {
        const ScalarAggMap &sm = amaps[a];
        DeviceColumn col = agg_sink_detail::CastAggColToReturnType(state, std::move(oac[sm.slot]),
                                                                   sm.rt);
        // Weighted COUNT uses SUM, which is NULL when its FILTER rejected all dictionary
        // entries. SQL COUNT must emit zero.
        if (col.has_nulls &&
            (sm.kind == LD_AGG_COUNT || sm.kind == LD_AGG_COUNT_STAR ||
             sm.kind == LD_AGG_COUNT_DISTINCT)) {
            col = gpu_micro::EvalConstOrCastOp(state, col, TENZZA_EOP_COALESCE, TENZZA_DTYPE_I64,
                                               0, TENZZA_DTYPE_I64, LogicalType::BIGINT, true);
        }
        out.columns.push_back(std::move(col));
    }
    return out;
}

bool ExecuteLocalDictCompressedPreAgg(ExecRuntimeState &state, const ExecNode &agg_node,
                                         const LocalDictPreAggPlan &plan,
                                         const DeviceTable &base_input,
                                         const GroupedAggExecOptions *override_opts,
                                         DeviceTable &out_table) {
    if (agg_node.groups.empty()) return false;
    if (agg_sink_detail::IsAggTier1Base(state, &agg_node.phys_plan)) return false;
    const bool forced_a3 = (state.forced_variant == "agg.a3_compressed_preagg");
    const bool is_a8 = (override_opts && override_opts->has_limit && override_opts->order_by_agg_idx == std::numeric_limits<uint32_t>::max());
    if (!forced_a3 && (is_a8 || !plan.has_computed_expr || base_input.row_count < kMinLocalDictRows)) return false;
    if (plan.target_base_col_idx >= base_input.columns.size() || plan.target_base_col_idx >= base_input.bindings.size()) return false;
    const DeviceColumn &base_col = base_input.columns[plan.target_base_col_idx];
    if (!base_col.IsDirectStoreRef() || base_col.storage_kind != TENZZA_STORAGE_VARCHAR_NATIVE_REF ||
        base_col.dtype != TENZZA_DTYPE_VARCHAR || base_col.device_id != state.device_id ||
        base_col.row_count != base_input.row_count || base_input.row_count > base_col.ref_table_rows) return false;

    CheckNonBinaryCollationInTypeOrThrow(base_col.logical_type);
    ast_analysis::CheckLocalDictPlanCollationOrThrow(agg_node, plan.below_projs, plan.needed_proj_slots, plan.below_filter);

    const LocalDictWeightsApi &ld_api = GetLocalDictWeightsApi();
    if (!ld_api.Available()) return false;
    const uint64_t max_cap = forced_a3 ? std::min<uint64_t>(std::max<uint64_t>(base_input.row_count, 1024ULL), 48000000ULL)
                                       : std::min<uint64_t>(base_input.row_count / 2ULL, 48000000ULL);
    if (max_cap == 0ULL) return false;

    bool stream_ok = !plan.synthetic_count;
    for (size_t a = 0u; stream_ok && a < plan.agg_kinds.size(); ++a) if (plan.agg_kinds[a] == LD_AGG_COUNT_DISTINCT) stream_ok = false;

    TenzzaLocalDictWeightsPlan ld_plan; std::memset(&ld_plan, 0, sizeof(ld_plan));
    if (stream_ok) { ld_plan._pad[0] = 1u; ld_plan.out_bytes = 384ULL << 20; }
    void *raw_handle = nullptr;
    const int32_t prep_rc = ld_api.prepare(base_col.ref_table_hash, base_col.ref_table_rows, base_col.ref_col_idx,
                                           base_input.has_filter_bitmask ? base_input.filter_bitmask.As<uint64_t>() : nullptr,
                                           base_input.row_count, max_cap, &ld_plan, &raw_handle, state.device_id);
    LocalDictWeightsHandleGuard handle_guard(raw_handle, ld_api.destroy);
    if (prep_rc != 0) return false;

    auto ret_empty_a3 = [&]() -> bool {
        state.RecordVariant("agg.a3_compressed_preagg", "grouped_agg_compressed_preagg");
        out_table = MakeEmptyTableFromSchema(agg_node.output_types, agg_node.output_bindings, state.device_id);
        return true;
    };
    if (ld_plan.out_rows == 0ULL) { state.RecordKernelLaunch(1ULL); return ret_empty_a3(); }

    auto wrap_dict_tbl = [&](DeviceColumn &&dstr) -> DeviceTable {
        DeviceTable t; t.row_count = dstr.row_count; t.device_id = state.device_id;
        t.bindings.push_back(base_input.bindings[plan.target_base_col_idx]); t.columns.push_back(std::move(dstr)); return t;
    };
    auto apply_below_filter = [&](DeviceTable &cdict, DeviceColumn &w) -> bool {
        if (!plan.below_filter || plan.below_filter->expressions.empty()) return true;
        const PrimitivesApiTable &papi = GetPrimitivesApi(); if (!papi.library_loaded || !papi.select_nonzero) return false;
        for (size_t fi = 0u; fi < plan.below_filter->expressions.size(); ++fi) {
            if (cdict.row_count == 0ULL) return true;
            if (!plan.below_filter->expressions[fi]) continue;
            DeviceColumn fcol = EvalExprWithNodePlan(state, cdict, *plan.below_filter,
                                                     *plan.below_filter->expressions[fi],
                                                     ExprLoweringSite::WHERE_FILTER);
            DeviceBuffer dids(cdict.row_count * sizeof(uint32_t), state.device_id); uint64_t sc = 0ULL;
            if (papi.select_nonzero(fcol.data.As<uint8_t>(), fcol.has_nulls ? fcol.valid_bits.As<uint64_t>() : nullptr, cdict.row_count, dids.As<uint32_t>(), &sc, state.device_id) != TENZZA_PRIM_OK) return false;
            if (sc == 0ULL) {
                cdict.row_count = 0ULL; cdict.columns[0] = AllocateDeviceColumn(base_col.logical_type, TENZZA_DTYPE_VARCHAR, 0ULL, 0ULL, false, state.device_id);
                w = AllocateDeviceColumn(LogicalType::BIGINT, TENZZA_DTYPE_I64, 0ULL, 0ULL, false, state.device_id); return true;
            }
            if (sc < cdict.row_count) { cdict = GatherTable(cdict, dids.As<int32_t>(), sc, false, state.device_id); w = GatherColumn(w, dids.As<int32_t>(), sc, false, state.device_id); }
        }
        return true;
    };
    auto replay_projs = [&](DeviceTable &cdict) {
        for (size_t p = plan.below_projs.size(); p > 0u; --p) {
            const ExecNode *pn = plan.below_projs[p - 1u]; const std::vector<size_t> &slots = plan.needed_proj_slots[p - 1u];
            DeviceTable nxt; nxt.row_count = cdict.row_count; nxt.device_id = state.device_id; nxt.bindings.reserve(slots.size()); nxt.columns.reserve(slots.size());
            for (size_t si = 0u; si < slots.size(); ++si) {
                nxt.bindings.push_back(pn->output_bindings[slots[si]]);
                nxt.columns.push_back(EvalExprWithNodePlan(state, cdict, *pn,
                                                           *pn->expressions[slots[si]],
                                                           ExprLoweringSite::PROJECTION));
            }
            cdict = std::move(nxt);
        }
    };
    auto fetch_filtered_chunk = [&](DeviceTable &cdict, DeviceColumn &dw) -> int32_t {
        while (true) {
            DeviceColumn dstr; const int32_t st = MaterializeNextLocalDictChunk(ld_api, handle_guard.handle, base_col.logical_type, state.device_id, dstr, dw);
            if (st != 0) return st;
            cdict = wrap_dict_tbl(std::move(dstr)); if (!apply_below_filter(cdict, dw)) return -1;
            if (cdict.row_count > 0ULL) return 0;
        }
    };

    if (ld_plan._pad[0] == 1u) {
        if (!forced_a3 && plan.below_filter && ast_analysis::AllFilterExprsDirectCompressed(plan.below_filter->expressions)) { handle_guard.Reset(); return false; }
        const size_t nks = agg_node.groups.size(), nas = agg_node.expressions.size();
        if (nks == 1u && nas == 1u && plan.agg_kinds[0] == LD_AGG_COUNT_STAR) {
            auto run_wsum = [&](DeviceColumn &&kcol, DeviceColumn &&wcol, DeviceTable &op, const GroupedAggExecOptions *oo) {
                DeviceTable wt; wt.row_count = kcol.row_count; wt.device_id = state.device_id; wt.columns.push_back(std::move(kcol)); wt.columns.push_back(std::move(wcol));
                TenzzaAggKeySpec ks; std::memset(&ks, 0, sizeof(ks)); TenzzaAggSpec as; std::memset(&as, 0, sizeof(as));
                as.agg_op = static_cast<int32_t>(TENZZA_AGG_OP_SUM_I128); as.value_col_idx = 1u;
                std::vector<TenzzaAggKeySpec> ksv(1u, ks); std::vector<TenzzaAggSpec> asv(1u, as); std::vector<LogicalType> olt(1u, LogicalType::HUGEINT);
                std::vector<TenzzaDType> odt(1u, TENZZA_DTYPE_I128); std::vector<uint64_t> ovc(1u, 0ULL); DeviceBuffer rids; std::vector<DeviceColumn> ok, oa;
                TenzzaAggResultDesc rd; std::memset(&rd, 0, sizeof(rd));
                RunGroupedAggWithRetry(state, wt, ksv, asv, olt, odt, ovc, TENZZA_AGG_VARIANT_AUTO, true, oo, rids, ok, oa, rd);
                op = DeviceTable(); op.row_count = rd.out_num_groups; op.device_id = state.device_id; op.bindings = agg_node.output_bindings;
                op.columns.push_back(std::move(ok[0])); op.columns.push_back(CastColumnOnGpu(state, oa[0], LogicalType::BIGINT));
            };
            auto merge_hparts = [&](std::vector<DeviceTable> &parts) -> DeviceTable {
                if (parts.size() == 1u) { DeviceTable o = std::move(parts[0]); parts.clear(); return o; }
                vector<LogicalType> ht; ht.push_back(LogicalType::UBIGINT); ht.push_back(LogicalType::BIGINT);
                vector<ColumnBinding> hb; hb.push_back(ColumnBinding(0, 0)); hb.push_back(ColumnBinding(0, 1));
                DeviceTable hc = ConcatDeviceTablesOnGpu(state, parts, ht, hb); parts.clear();
                DeviceTable mg; run_wsum(std::move(hc.columns[0]), std::move(hc.columns[1]), mg, nullptr); return mg;
            };
            const bool can_htopk = override_opts && override_opts->has_limit && override_opts->order_desc && override_opts->order_by_agg_idx == 0u &&
                                   override_opts->min_group_count <= 1ULL && override_opts->limit_k > 0ULL && override_opts->limit_k + override_opts->offset_m <= 1024ULL &&
                                   agg_node.output_types[0].id() == LogicalTypeId::VARCHAR && StringType::GetCollation(agg_node.output_types[0]).empty() &&
                                   GetStringExprEngineApi().string_concat && GetStringExprEngineApi().expr_eval_in_list;
            struct StreamTier {
                DeviceTable tbl; uint64_t bytes; StreamTier() : bytes(0ULL) {} StreamTier(DeviceTable &&t, uint64_t b) : tbl(std::move(t)), bytes(b) {}
                StreamTier(StreamTier &&) = default; StreamTier &operator=(StreamTier &&) = default; StreamTier(const StreamTier &) = delete; StreamTier &operator=(const StreamTier &) = delete;
            };
            std::vector<StreamTier> tiers; uint64_t tiers_b = 0ULL; bool hash_mode = false, rec_h32 = false; int64_t tau_lb = 0LL;
            std::vector<DeviceTable> hparts; DeviceColumn all_h32; uint64_t h32_cur = 0ULL, cidx = 0ULL;
            auto merge_top2 = [&]() {
                StreamTier rt = std::move(tiers.back()); tiers.pop_back(); StreamTier lt = std::move(tiers.back()); tiers.pop_back();
                tiers_b -= (rt.bytes + lt.bytes); std::vector<DeviceTable> pv; pv.push_back(std::move(lt.tbl)); pv.push_back(std::move(rt.tbl));
                DeviceTable cat = ConcatDeviceTablesOnGpu(state, pv, agg_node.output_types, agg_node.output_bindings); pv.clear();
                DeviceTable mg; run_wsum(std::move(cat.columns[0]), std::move(cat.columns[1]), mg, nullptr);
                const uint64_t mb = mg.columns[0].byte_count + mg.row_count * 24ULL; tiers.push_back(StreamTier(std::move(mg), mb)); tiers_b += mb;
            };
            while (true) {
                DeviceTable cdict; DeviceColumn dw; const int32_t st = fetch_filtered_chunk(cdict, dw);
                if (st == 1) break;
                if (st < 0) return false;
                replay_projs(cdict); DeviceColumn kcol = EvalExprWithNodePlan(state, cdict, agg_node, *agg_node.groups[0], ExprLoweringSite::GROUP_BY_KEY); cdict = DeviceTable();
                if (cidx == 0ULL && can_htopk && kcol.row_count >= 131072ULL && kcol.byte_count >= (64ULL << 20)) {
                    const uint64_t nk = override_opts->limit_k + override_opts->offset_m;
                    GroupedAggExecOptions c0o; c0o.has_limit = true; c0o.limit_k = nk; c0o.order_by_agg_idx = 0u; c0o.order_desc = true;
                    DeviceTable c0t; run_wsum(ShareColumn(kcol), ShareColumn(dw), c0t, &c0o);
                    if (c0t.row_count >= nk) {
                        std::vector<int64_t> hc(c0t.row_count, 0LL); const PrimitivesApiTable &papi = GetPrimitivesApi();
                        if (papi.memcpy_d2h && papi.memcpy_d2h(hc.data(), c0t.columns[1].data.Data(), hc.size() * sizeof(int64_t), state.device_id) == TENZZA_PRIM_OK) {
                            std::sort(hc.begin(), hc.end(), std::greater<int64_t>());
                            if (hc[nk - 1u] >= 2LL) {
                                tau_lb = hc[nk - 1u]; hash_mode = true;
                                const uint64_t hb = agg_sink_detail::SaturatingMulU64(ld_plan.out_rows, sizeof(uint32_t)), hr = QueryLiveArbitratorHeadroomBytes(state.device_id);
                                if (!plan.below_filter && ld_plan.out_rows <= 67108864ULL && hb <= (384ULL << 20) && (!agg_sink_detail::IsHeadroomKnown(hr) || agg_sink_detail::SaturatingMulU64(hb, 3ULL) < hr) && papi.elementwise_where) {
                                    all_h32 = AllocateDeviceColumn(LogicalType::UINTEGER, TENZZA_DTYPE_U32, ld_plan.out_rows, 0ULL, false, state.device_id);
                                    rec_h32 = true; h32_cur = 0ULL;
                                }
                            }
                        }
                    }
                }
                if (hash_mode) {
                    DeviceColumn hcol; if (!HashVarcharColU64(state, kcol, hcol)) return false;
                    kcol = DeviceColumn();
                    if (rec_h32) {
                        const PrimitivesApiTable &papi = GetPrimitivesApi();
                        if (h32_cur + hcol.row_count <= ld_plan.out_rows && papi.elementwise_where &&
                            DeviceMemcpyD2D(papi, all_h32.data.As<uint32_t>() + h32_cur, ExtractLow32FromU64OnGpu(state, hcol).data.Data(), hcol.row_count * sizeof(uint32_t), state.device_id) == TENZZA_PRIM_OK) {
                            h32_cur += hcol.row_count;
                        } else { rec_h32 = false; all_h32 = DeviceColumn(); }
                    }
                    DeviceTable hp; run_wsum(std::move(hcol), std::move(dw), hp, nullptr); hparts.push_back(std::move(hp));
                    if (hparts.size() >= 4u) { DeviceTable hm = merge_hparts(hparts); hparts.push_back(std::move(hm)); }
                } else {
                    DeviceTable pt; run_wsum(std::move(kcol), std::move(dw), pt, nullptr);
                    if (pt.row_count > 0ULL) {
                        const uint64_t pb = pt.columns[0].byte_count + pt.row_count * 24ULL; tiers.push_back(StreamTier(std::move(pt), pb)); tiers_b += pb;
                        while (tiers.size() >= 2u && (tiers_b >= (512ULL << 20) || tiers.size() >= 6u || tiers[tiers.size() - 1u].bytes * 2ULL >= tiers[tiers.size() - 2u].bytes)) merge_top2();
                    }
                }
                ++cidx;
            }
            if (hash_mode) {
                DeviceTable hm = hparts.empty() ? DeviceTable() : merge_hparts(hparts);
                fused_stage_op::ExprProgBuilder tb(1u, TENZZA_DTYPE_BOOL); tb.Col(0u, 0u, TENZZA_DTYPE_I64); tb.ConstI64(1u, TENZZA_DTYPE_I64, tau_lb);
                tb.Emit(TENZZA_EOP_GREATER_THAN_OR_EQUAL, 2u, 0u, 1u, 0u, TENZZA_DTYPE_BOOL); std::vector<const DeviceColumn *> tin(1u, &hm.columns[1]);
                DeviceColumn kmask = RunCompiledProgramOnGpu(state, tb.prog, tin, LogicalType::BOOLEAN); const PrimitivesApiTable &papi = GetPrimitivesApi();
                DeviceBuffer dkids(hm.row_count * sizeof(uint32_t), state.device_id); uint64_t kcnt = 0ULL;
                if (!papi.select_nonzero || papi.select_nonzero(kmask.data.As<uint8_t>(), nullptr, hm.row_count, dkids.As<uint32_t>(), &kcnt, state.device_id) != TENZZA_PRIM_OK || kcnt == 0ULL || kcnt > 65536ULL) return false;
                DeviceColumn surv_h = GatherColumn(hm.columns[0], dkids.As<int32_t>(), kcnt, false, state.device_id); hm = DeviceTable();
                const TenzzaColumnView set_v = surv_h.MakeView();
                auto finish_exact = [&](DeviceColumn &&ek, DeviceColumn &&ew) -> bool {
                    DeviceTable eo; run_wsum(std::move(ek), std::move(ew), eo, nullptr);
                    if (eo.row_count > 0ULL) eo = ApplyDeferredDictTopKOnGpu(state, std::move(eo), agg_node, *override_opts, 1u, 1u);
                    state.RecordVariant("agg.a3_compressed_preagg", "grouped_agg_compressed_preagg"); out_table = std::move(eo); return true;
                };
                if (rec_h32 && h32_cur == ld_plan.out_rows) {
                    DeviceColumn sh32 = ExtractLow32FromU64OnGpu(state, surv_h); DeviceBuffer dhids; uint64_t hcnt = 0ULL;
                    if (EvalInListAndSelectIds(state, all_h32, sh32.MakeView(), dhids, hcnt)) {
                        all_h32 = DeviceColumn();
                        if (hcnt == 0ULL) { handle_guard.Reset(); return ret_empty_a3(); }
                        uint64_t gcmd[3] = {~1ULL, hcnt, 0ULL};
                        if (hcnt <= 1048576ULL && ld_api.materialize(handle_guard.handle, nullptr, dhids.As<uint32_t>(), nullptr, nullptr, reinterpret_cast<int64_t *>(gcmd), state.device_id) == 0 &&
                            gcmd[0] == hcnt && gcmd[1] <= (256ULL << 20)) {
                            DeviceColumn gdstr, gdw;
                            if (MaterializeLocalDictBuffer(ld_api, handle_guard.handle, base_col.logical_type, hcnt, gcmd[1], gcmd[2] != 0ULL, state.device_id, gdstr, gdw)) {
                                handle_guard.Reset(); DeviceTable gdict = wrap_dict_tbl(std::move(gdstr)); replay_projs(gdict);
                                DeviceColumn gk = EvalExprWithNodePlan(state, gdict, agg_node, *agg_node.groups[0], ExprLoweringSite::GROUP_BY_KEY); gdict = DeviceTable();
                                DeviceColumn gh; DeviceBuffer deids; uint64_t ecnt = 0ULL;
                                if (!HashVarcharColU64(state, gk, gh) || !EvalInListAndSelectIds(state, gh, set_v, deids, ecnt)) return false;
                                if (ecnt == 0ULL) return ret_empty_a3();
                                DeviceColumn ek = (ecnt == gk.row_count) ? std::move(gk) : GatherColumn(gk, deids.As<int32_t>(), ecnt, false, state.device_id);
                                DeviceColumn ew = (ecnt == gdw.row_count) ? std::move(gdw) : GatherColumn(gdw, deids.As<int32_t>(), ecnt, false, state.device_id);
                                return finish_exact(std::move(ek), std::move(ew));
                            }
                        }
                    }
                    all_h32 = DeviceColumn();
                }
                uint64_t rmeta[3] = {~0ULL, 0ULL, 0ULL};
                if (ld_api.materialize(handle_guard.handle, nullptr, nullptr, nullptr, nullptr, reinterpret_cast<int64_t *>(rmeta), state.device_id) != 0) return false;
                std::vector<DeviceTable> cparts;
                while (true) {
                    DeviceTable cdict; DeviceColumn dw; const int32_t st = fetch_filtered_chunk(cdict, dw);
                    if (st == 1) break;
                    if (st < 0) return false;
                    replay_projs(cdict); DeviceColumn kc = EvalExprWithNodePlan(state, cdict, agg_node, *agg_node.groups[0], ExprLoweringSite::GROUP_BY_KEY); cdict = DeviceTable();
                    DeviceColumn hc; DeviceBuffer dcids; uint64_t ccnt = 0ULL;
                    if (!HashVarcharColU64(state, kc, hc) || !EvalInListAndSelectIds(state, hc, set_v, dcids, ccnt)) return false;
                    if (ccnt > 0ULL) {
                        DeviceTable cp; cp.row_count = ccnt; cp.device_id = state.device_id; cp.bindings = agg_node.output_bindings;
                        cp.columns.push_back(GatherColumn(kc, dcids.As<int32_t>(), ccnt, false, state.device_id));
                        cp.columns.push_back(GatherColumn(dw, dcids.As<int32_t>(), ccnt, false, state.device_id)); cparts.push_back(std::move(cp));
                    }
                }
                handle_guard.Reset(); if (cparts.empty()) return ret_empty_a3();
                DeviceTable cat = ConcatDeviceTablesOnGpu(state, cparts, agg_node.output_types, agg_node.output_bindings); cparts.clear();
                return finish_exact(std::move(cat.columns[0]), std::move(cat.columns[1]));
            }
            handle_guard.Reset(); while (tiers.size() >= 2u) merge_top2();
            DeviceTable fo = tiers.empty() ? MakeEmptyTableFromSchema(agg_node.output_types, agg_node.output_bindings, state.device_id) : std::move(tiers[0].tbl);
            tiers.clear();
            if (override_opts && override_opts->has_limit && fo.row_count > 0ULL) fo = ApplyDeferredDictTopKOnGpu(state, std::move(fo), agg_node, *override_opts, 1u, 1u);
            state.RecordVariant("agg.a3_compressed_preagg", "grouped_agg_compressed_preagg"); out_table = std::move(fo); return true;
        }
        return false;
    }

    DeviceColumn dict_str, weights_col;
    const bool mat_ok = MaterializeLocalDictBuffer(ld_api, handle_guard.handle, base_col.logical_type, ld_plan.out_rows, ld_plan.out_bytes, ld_plan.out_has_nulls != 0u, state.device_id, dict_str, weights_col);
    handle_guard.Reset(); if (!mat_ok) return false;
    state.RecordKernelLaunch(2ULL);
    DeviceTable cur_dict = wrap_dict_tbl(std::move(dict_str));
    if (!apply_below_filter(cur_dict, weights_col)) return false;
    if (cur_dict.row_count == 0ULL) return ret_empty_a3();
    const uint64_t eff_m_rows = cur_dict.row_count; replay_projs(cur_dict);
    const size_t num_keys = agg_node.groups.size(), num_aggs = agg_node.expressions.size();
    DeviceTable wt; wt.row_count = eff_m_rows; wt.device_id = state.device_id;
    std::vector<TenzzaAggKeySpec> kspecs; kspecs.reserve(num_keys);
    for (size_t k = 0u; k < num_keys; ++k) {
        TenzzaAggKeySpec ks; std::memset(&ks, 0, sizeof(ks)); ks.col_idx = static_cast<uint32_t>(wt.columns.size());
        wt.columns.push_back(EvalExprWithNodePlan(state, cur_dict, agg_node, *agg_node.groups[k], ExprLoweringSite::GROUP_BY_KEY)); kspecs.push_back(ks);
    }
    const uint32_t widx0 = static_cast<uint32_t>(wt.columns.size()); wt.columns.push_back(std::move(weights_col));
    struct RewrittenAggMap { bool is_avg; uint32_t s0, s1; uint8_t dec_scale; LogicalType rt; RewrittenAggMap() : is_avg(false), s0(0u), s1(0u), dec_scale(0u), rt(LogicalType::BIGINT) {} };
    std::vector<TenzzaAggSpec> aspecs; std::vector<LogicalType> oat; std::vector<TenzzaDType> oad;
    std::vector<uint64_t> oav; std::vector<DeviceBuffer> kept_fm; std::vector<RewrittenAggMap> amaps;
    auto push_as = [&](TenzzaAggOpKind op, uint32_t vc, const LogicalType &lt, TenzzaDType dt, uint64_t vcap, const uint64_t *fm) -> uint32_t {
        TenzzaAggSpec as; std::memset(&as, 0, sizeof(as)); as.agg_op = static_cast<int32_t>(op); as.value_col_idx = vc;
        as.distinct_tier_hint = TENZZA_AGG_DISTINCT_AUTO; as.has_filter_mask = fm ? 1u : 0u; as.d_filter_bitmask_or_null = fm;
        const uint32_t slot = static_cast<uint32_t>(aspecs.size()); aspecs.push_back(as); oat.push_back(lt); oad.push_back(dt); oav.push_back(vcap); return slot;
    };
    if (plan.synthetic_count) {
        (void)push_as(TENZZA_AGG_OP_COUNT_STAR, 0u, LogicalType::BIGINT, TENZZA_DTYPE_I64, 0ULL, nullptr);
    } else {
        for (size_t a = 0u; a < num_aggs; ++a) {
            const auto &agg = agg_node.expressions[a]->Cast<BoundAggregateExpression>(); const LocalDictAggKind kind = plan.agg_kinds[a];
            RewrittenAggMap rm; rm.rt = plan.agg_return_types[a];
            const uint64_t *filter = nullptr;
            if (agg.filter) {
                auto predicate = EvalExprWithNodePlan(state, cur_dict, agg_node, *agg.filter, ExprLoweringSite::AGG_FILTER);
                if (predicate.dtype != TENZZA_DTYPE_BOOL) {
                    predicate = CastColumnOnGpu(state, predicate, LogicalType::BOOLEAN);
                }
                EnsureFlatOnGpu(predicate, state.device_id);
                kept_fm.push_back(PackBoolColumnToBitmaskOnGpu(predicate, state.device_id));
                filter = kept_fm.back().As<uint64_t>();
            }
            if (kind == LD_AGG_COUNT_STAR) {
                rm.s0 = push_as(TENZZA_AGG_OP_SUM_I128, widx0, LogicalType::HUGEINT, TENZZA_DTYPE_I128, 0ULL, filter);
            } else {
                DeviceColumn vcol = EvalExprWithNodePlan(state, cur_dict, agg_node, *agg.children[0], ExprLoweringSite::AGG_INPUT);
                if (kind == LD_AGG_COUNT) {
                    uint32_t wi = widx0;
                    if (vcol.has_nulls || vcol.logical_type.id() == LogicalTypeId::SQLNULL) { wi = static_cast<uint32_t>(wt.columns.size()); wt.columns.push_back(BuildLocalDictMaskedWeightI64OnGpu(state, vcol, wt.columns[widx0])); }
                    rm.s0 = push_as(TENZZA_AGG_OP_SUM_I128, wi, LogicalType::HUGEINT, TENZZA_DTYPE_I128, 0ULL, filter);
                } else if (kind == LD_AGG_COUNT_DISTINCT) {
                    const uint32_t vi = static_cast<uint32_t>(wt.columns.size()); wt.columns.push_back(std::move(vcol));
                    rm.s0 = push_as(TENZZA_AGG_OP_COUNT_DISTINCT, vi, LogicalType::BIGINT, TENZZA_DTYPE_I64, 0ULL, filter);
                } else if (kind == LD_AGG_SUM_I128) {
                    const uint32_t pi = static_cast<uint32_t>(wt.columns.size()); wt.columns.push_back(BuildLocalDictWeightedProductI128OnGpu(state, vcol, wt.columns[widx0]));
                    rm.s0 = push_as(TENZZA_AGG_OP_SUM_I128, pi, rm.rt, TENZZA_DTYPE_I128, 0ULL, filter);
                } else if (kind == LD_AGG_SUM_F64) {
                    DeviceColumn vf = (vcol.dtype == TENZZA_DTYPE_F64) ? std::move(vcol) : CastColumnOnGpu(state, vcol, LogicalType::DOUBLE);
                    const uint32_t pi = static_cast<uint32_t>(wt.columns.size()); wt.columns.push_back(BuildLocalDictWeightedProductF64OnGpu(state, vf, wt.columns[widx0]));
                    rm.s0 = push_as(TENZZA_AGG_OP_SUM_F64, pi, LogicalType::DOUBLE, TENZZA_DTYPE_F64, 0ULL, nullptr);
                } else if (kind == LD_AGG_AVG) {
                    rm.is_avg = true; if (agg.children[0]->return_type.id() == LogicalTypeId::DECIMAL) rm.dec_scale = DecimalType::GetScale(agg.children[0]->return_type);
                    const uint64_t *fm = nullptr; if (vcol.has_nulls && !vcol.valid_bits.Empty()) { kept_fm.push_back(vcol.valid_bits.Share()); fm = kept_fm.back().As<uint64_t>(); }
                    const uint32_t pi = static_cast<uint32_t>(wt.columns.size());
                    if (IsLocalDictIntDType(vcol.dtype)) { wt.columns.push_back(BuildLocalDictWeightedProductI128OnGpu(state, vcol, wt.columns[widx0])); rm.s0 = push_as(TENZZA_AGG_OP_SUM_I128, pi, LogicalType::HUGEINT, TENZZA_DTYPE_I128, 0ULL, nullptr); }
                    else { DeviceColumn vf = (vcol.dtype == TENZZA_DTYPE_F64) ? std::move(vcol) : CastColumnOnGpu(state, vcol, LogicalType::DOUBLE); wt.columns.push_back(BuildLocalDictWeightedProductF64OnGpu(state, vf, wt.columns[widx0])); rm.s0 = push_as(TENZZA_AGG_OP_SUM_F64, pi, LogicalType::DOUBLE, TENZZA_DTYPE_F64, 0ULL, nullptr); }
                    rm.s1 = push_as(TENZZA_AGG_OP_SUM_I128, widx0, LogicalType::HUGEINT, TENZZA_DTYPE_I128, 0ULL, fm);
                } else {
                    const uint64_t vcap = (vcol.dtype == TENZZA_DTYPE_VARCHAR && !vcol.IsStoreRef()) ? std::max<uint64_t>(16ULL, vcol.byte_count) : 0ULL;
                    const uint32_t vi = static_cast<uint32_t>(wt.columns.size()); wt.columns.push_back(std::move(vcol));
                    rm.s0 = push_as((kind == LD_AGG_MIN) ? TENZZA_AGG_OP_MIN : TENZZA_AGG_OP_MAX, vi, rm.rt, plan.agg_minmax_dtypes[a], vcap, filter);
                }
            }
            amaps.push_back(std::move(rm));
        }
    }
    cur_dict = DeviceTable();
    GroupedAggExecOptions eff_opts; bool post_topn = false; uint32_t orig_ord_idx = std::numeric_limits<uint32_t>::max();
    if (override_opts) {
        eff_opts = *override_opts;
        if (eff_opts.has_limit && eff_opts.order_by_agg_idx != std::numeric_limits<uint32_t>::max()) {
            orig_ord_idx = eff_opts.order_by_agg_idx;
            if (orig_ord_idx < amaps.size() && !amaps[orig_ord_idx].is_avg) eff_opts.order_by_agg_idx = amaps[orig_ord_idx].s0;
            else { if ((eff_opts.sec_tiebreak_flags & 0x01u) != 0u) return false; agg_sink_detail::ClearAggLimitOptions(eff_opts); post_topn = true; }
        }
    }
    if (eff_opts.estimated_ndv == 0ULL) eff_opts.estimated_ndv = std::min<uint64_t>(ld_plan.out_rows, EstimateGroupedAggNdv(state, agg_node, ld_plan.out_rows));
    else if (eff_opts.estimated_ndv > ld_plan.out_rows) eff_opts.estimated_ndv = ld_plan.out_rows;
    if (!eff_opts.has_limit && ld_plan.out_rows >= 2000000ULL && plan.has_computed_expr) eff_opts.estimated_ndv = std::max<uint64_t>(eff_opts.estimated_ndv, std::min<uint64_t>(ld_plan.out_rows, 4194304ULL));

    DeviceBuffer d_rep; std::vector<DeviceColumn> okc, oac; TenzzaAggResultDesc rd; std::memset(&rd, 0, sizeof(rd));
    try { RunGroupedAggWithRetry(state, wt, kspecs, aspecs, oat, oad, oav, TENZZA_AGG_VARIANT_AUTO, true, &eff_opts, d_rep, okc, oac, rd); }
    catch (const FlatVarcharOverflowException &) { return false; }

    state.RecordVariant("agg.a3_compressed_preagg", "grouped_agg_compressed_preagg");
    DeviceTable out; out.row_count = rd.out_num_groups; out.device_id = state.device_id; out.bindings = agg_node.output_bindings; out.columns.reserve(num_keys + num_aggs);
    for (size_t k = 0u; k < okc.size(); ++k) out.columns.push_back(std::move(okc[k]));
    if (!plan.synthetic_count) {
        for (size_t a = 0u; a < amaps.size(); ++a) {
            const RewrittenAggMap &rm = amaps[a]; DeviceColumn col;
            if (rm.is_avg) {
                col = BuildLocalDictWeightedAvgDivF64OnGpu(state, oac[rm.s0], oac[rm.s1]);
                if (rm.dec_scale > 0u) col = ScaleDecimalF64OnGpu(state, col, rm.dec_scale);
                col.logical_type = rm.rt;
            } else col = agg_sink_detail::CastAggColToReturnType(state, std::move(oac[rm.s0]), rm.rt);
            out.columns.push_back(std::move(col));
        }
    }
    if (post_topn && override_opts && override_opts->has_limit && orig_ord_idx < num_aggs) {
        out = ApplyDeferredDictTopKOnGpu(state, std::move(out), agg_node, *override_opts, num_keys, num_aggs); out.bindings = agg_node.output_bindings;
    }
    out_table = std::move(out); return true;
}

bool CountSingleVarcharDictExprFilter(ExecRuntimeState &state, const DeviceColumn &base_col, const Expression &pred_expr_ref0, uint64_t &count_out) {
    count_out = 0ULL; const LocalDictWeightsApi &ld_api = GetLocalDictWeightsApi(); const PrimitivesApiTable &papi = GetPrimitivesApi();
    if (agg_sink_detail::IsAggTier1Base(state, state.active_node_plan) || base_col.device_id != state.device_id || !base_col.IsDirectStoreRef() ||
        base_col.storage_kind != TENZZA_STORAGE_VARCHAR_NATIVE_REF || base_col.dtype != TENZZA_DTYPE_VARCHAR || base_col.row_count < 100000ULL ||
        !IsPureDeterministicLocalDictExpr(pred_expr_ref0) || !ld_api.Available() || !papi.library_loaded || !papi.select_nonzero || !papi.memcpy_d2h) return false;
    CheckNonBinaryCollationInTypeOrThrow(base_col.logical_type); CheckNonBinaryCollationOrThrow(pred_expr_ref0);
    const uint64_t max_cap = std::min<uint64_t>(base_col.row_count / 2ULL, 48000000ULL); if (max_cap == 0ULL) return false;
    TenzzaLocalDictWeightsPlan ld_plan; std::memset(&ld_plan, 0, sizeof(ld_plan)); ld_plan._pad[0] = 1u; ld_plan.out_bytes = 384ULL << 20;
    void *raw_handle = nullptr;
    const int32_t rc = ld_api.prepare(base_col.ref_table_hash, base_col.ref_table_rows, base_col.ref_col_idx, nullptr, base_col.row_count, max_cap, &ld_plan, &raw_handle, state.device_id);
    LocalDictWeightsHandleGuard hg(raw_handle, ld_api.destroy);
    if (rc != 0) return false;
    if (ld_plan.out_rows == 0ULL) return true;
    auto eval_sum = [&](DeviceColumn &&dstr, DeviceColumn &&dw, uint64_t &acc) -> bool {
        const uint64_t nr = dstr.row_count; if (nr == 0ULL) return true;
        DeviceTable tbl; tbl.row_count = nr; tbl.device_id = state.device_id; tbl.bindings.push_back(ColumnBinding(0, 0)); tbl.columns.push_back(std::move(dstr));
        DeviceColumn fcol = EvaluateExprOnGpu(state, tbl, pred_expr_ref0, ExprLoweringSite::WHERE_FILTER);
        DeviceBuffer dids(nr * sizeof(uint32_t), state.device_id); uint64_t sc = 0ULL;
        if (papi.select_nonzero(fcol.data.As<uint8_t>(), fcol.has_nulls ? fcol.valid_bits.As<uint64_t>() : nullptr, nr, dids.As<uint32_t>(), &sc, state.device_id) != TENZZA_PRIM_OK) return false;
        if (sc == 0ULL) return true;
        DeviceColumn sw = (sc < nr) ? GatherColumn(dw, dids.As<int32_t>(), sc, false, state.device_id) : std::move(dw);
        int64_t psum = 0LL; if (!SumI64WeightsScalarOnGpu(state, std::move(sw), psum)) return false;
        if (psum > 0LL) acc += static_cast<uint64_t>(psum);
        return true;
    };
    uint64_t total = 0ULL;
    if (ld_plan._pad[0] == 1u) {
        while (true) {
            DeviceColumn dstr, dw; const int32_t st = MaterializeNextLocalDictChunk(ld_api, hg.handle, base_col.logical_type, state.device_id, dstr, dw);
            if (st == 1) break;
            if (st < 0 || !eval_sum(std::move(dstr), std::move(dw), total)) return false;
        }
    } else {
        DeviceColumn dstr, dw;
        const bool ok = MaterializeLocalDictBuffer(ld_api, hg.handle, base_col.logical_type, ld_plan.out_rows, ld_plan.out_bytes, ld_plan.out_has_nulls != 0u, state.device_id, dstr, dw);
        hg.Reset(); if (!ok || !eval_sum(std::move(dstr), std::move(dw), total)) return false;
    }
    count_out = total; return true;
}

} // namespace ops_detail
} // namespace tenzza
} // namespace duckdb
