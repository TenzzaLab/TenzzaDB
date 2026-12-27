// SPDX-License-Identifier: Apache-2.0
// Hardware-parameterized Join Runtime Breaker AQE and Live SIP Bloom Pushdown
// Producer/Consumer helpers (strict -std=c++11; ZERO optimizer/ includes; ZERO SC-07/SC-19b).

#include "executor/join_runtime_aqe.hpp"
#include "executor/dag_cte_cache.hpp"
#include "executor/explain_analyze.hpp"

#include "abi/engine_loader.hpp"
#include "abi/native_backend.hpp"
#include "abi/ops_dispatch.hpp"
#include "abi/primitives_loader.hpp"
#include "abi/string_expr_loader.hpp"
#include "executor/ops_pruner_helpers.hpp"
#include "plan/memory_bounded_policy.hpp"
#include "planner/expr_program_lowerer.hpp"
#include "tenzza_expr_api.h"

#include "duckdb/common/exception.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_conjunction_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <mutex>
#include <vector>
#if !defined(_WIN32)
#include <dlfcn.h>
#endif

namespace duckdb {
namespace tenzza {

namespace {

static const uint64_t kDefaultL2CacheBytes = (4ULL << 20), kDefaultVramBytes = (4ULL << 30), kDefaultSmemBytes = 49152ULL;
static const uint64_t kJ1MaxBuildRowsAqe = 4096ULL, kJ1OpenAddrMaxRowsAqe = 1024ULL, kJ1SmemChainedSlotsAqe = 2048ULL;
static const uint64_t kJoinHashSlotBytes = 16ULL, kJ1SmemFixedOverheadBytes = (256ULL + 17ULL) * 4ULL + 256ULL * 8ULL + 80ULL, kJ3MinProbeFloorRows = 65536ULL;
uint64_t NextPow2U64(uint64_t v) { uint64_t p = 1ULL; while (p < v && p < (1ULL << 62)) p <<= 1u; return p; }
uint64_t SaturatingAddU64(uint64_t a, uint64_t b) { const uint64_t m = std::numeric_limits<uint64_t>::max(); return (a > m - b) ? m : (a + b); }
uint64_t SaturatingMulU64(uint64_t a, uint64_t b) {
    if (a == 0ULL || b == 0ULL) return 0ULL;
    const uint64_t max_v = std::numeric_limits<uint64_t>::max();
    return (a > max_v / b) ? max_v : (a * b);
}
uint64_t EstimateBuildHashTableBytes(uint64_t build_rows, uint32_t num_keys) {
    if (build_rows == 0ULL) return 0ULL;
    const uint64_t slots = NextPow2U64(SaturatingMulU64(build_rows, 2ULL)), slot_bytes = SaturatingMulU64(slots, kJoinHashSlotBytes);
    const uint64_t aux_bytes = SaturatingMulU64(build_rows, 4ULL + (num_keys > 1u ? static_cast<uint64_t>(num_keys - 1u) * 8ULL : 0ULL));
    const uint64_t max_v = std::numeric_limits<uint64_t>::max();
    return (slot_bytes > max_v - aux_bytes) ? max_v : (slot_bytes + aux_bytes);
}
typedef int32_t (*TenzzaExprEvalBitmaskSipFn)(const TenzzaExprProgramDesc *, const TenzzaColumnView *, uint32_t, uint64_t, const uint64_t *,
    const struct TenzzaJoinBloomFilterHandle *, uint32_t, uint64_t *, uint64_t *, int32_t);
TenzzaExprEvalBitmaskSipFn GetExprEvalBitmaskSipFn() {
    static std::mutex mu; static bool resolved = false; static TenzzaExprEvalBitmaskSipFn fn = nullptr; std::lock_guard<std::mutex> lk(mu);
    if (resolved) return fn;
#if !defined(_WIN32)
    auto open_lib = [](const std::string &path) -> void * {
        if (path.empty()) return nullptr;
        void *handle = dlopen(path.c_str(), RTLD_LAZY | RTLD_LOCAL | RTLD_NOLOAD);
        return handle ? handle : dlopen(path.c_str(), RTLD_LAZY | RTLD_LOCAL);
    };
    void *h = nullptr;
    const StringExprEngineApiTable &sapi = GetStringExprEngineApi(); if (sapi.library_loaded) h = open_lib(sapi.library_path);
    if (!h && GetNativeAnalyticalApi().library_loaded) h = open_lib(GetNativeAnalyticalApi().library_path);
    if (!h && GetPrimitivesApi().library_loaded) h = open_lib(GetPrimitivesApi().library_path);
#ifdef TENZZA_PACKED_VARCHAR_130
    if (!h) {
        const TenzzaColumnStoreAPI *store_api = NativeEngineBackend::FastGpuColumnStoreAPI();
        if (store_api && store_api->has_col) {
            Dl_info info{}; void *fn_addr = nullptr; std::memcpy(&fn_addr, &store_api->has_col, sizeof(fn_addr));
            if (dladdr(fn_addr, &info) && info.dli_fname != nullptr) h = open_lib(info.dli_fname);
        }
    }
#endif
    if (h) { void *raw = dlsym(h, "tenzza_expr_eval_bitmask_sip"); if (raw) std::memcpy(&fn, &raw, sizeof(fn)); resolved = true; }
#else
    resolved = true;
#endif
    return fn;
}
uint64_t PackBindingKeyAqe(const ColumnBinding &b) {
    return (static_cast<uint64_t>(b.table_index) << 32u) | static_cast<uint64_t>(static_cast<uint32_t>(b.column_index));
}
bool FindBindingIndex(const vector<ColumnBinding> &bindings, const ColumnBinding &target, size_t &idx_out) {
    for (size_t i = 0u; i < bindings.size(); ++i) if (bindings[i] == target) { idx_out = i; return true; }
    return false;
}
bool ExtractDirectBindingFromExpr(const Expression &expr, const ExecNode &ref_owner, ColumnBinding &out) {
    const ExpressionClass cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COLUMN_REF) {
        const auto &cr = expr.Cast<BoundColumnRefExpression>(); if (cr.depth != 0) return false;
        out = cr.binding; return true;
    }
    if (cls == ExpressionClass::BOUND_REF) {
        const idx_t idx = expr.Cast<BoundReferenceExpression>().index;
        if (idx >= ref_owner.output_bindings.size()) return false;
        out = ref_owner.output_bindings[idx]; return true;
    }
    return false;
}
} // namespace

void EmitJoinAqeTrigger(GpuProfileCollector *profile_opt, uint32_t stage_id, const char *trigger_kind,
                        const char *from_strategy, const char *to_strategy, uint64_t actual_rows, const std::string &reason) {
    if (profile_opt == nullptr) return;
    AqeTriggerRecord rec; rec.stage_id = stage_id;
    rec.trigger_kind = trigger_kind ? trigger_kind : "join_aqe";
    rec.from_strategy = from_strategy ? from_strategy : "HashJoinMaterialized";
    rec.to_strategy = to_strategy ? to_strategy : "HashJoinMaterialized";
    rec.estimated_rows = 0ULL; rec.actual_rows = actual_rows;
    rec.reason = (reason.find("[OWNER:") == 0u) ? reason : (std::string("[OWNER:AQE_RUNTIME] ") + reason);
    profile_opt->RecordAqeTrigger(rec);
}
bool IsPipelineBreakerJoinChild(const ExecNode *child) {
    const ExecNode *cur = child;
    for (int hops = 0; cur != nullptr && hops < 32 && (cur->kind == ExecNodeKind::PROJECTION || cur->kind == ExecNodeKind::FILTER); ++hops) {
        if (cur->opt_is_pipeline_breaker) return true;
        cur = cur->children.empty() ? nullptr : cur->children[0].get();
    }
    if (cur == nullptr) return false;
    return cur->opt_is_pipeline_breaker || (cur->kind != ExecNodeKind::SEQ_SCAN && cur->kind != ExecNodeKind::DIRECT_STORAGE_SCAN &&
           cur->kind != ExecNodeKind::CHUNK_GET && cur->kind != ExecNodeKind::DUMMY_SCAN &&
           cur->kind != ExecNodeKind::EXPRESSION_GET && cur->kind != ExecNodeKind::EMPTY_RESULT);
}
uint64_t EffectiveObservedRows(const DeviceTable &t) {
    return (t.has_filter_bitmask && t.has_filter_surviving_count) ? std::min<uint64_t>(t.row_count, t.filter_surviving_count) : t.row_count;
}
uint32_t EstimateObservedRowBytes(const DeviceTable &t) {
    uint64_t total = 0ULL;
    for (size_t c = 0u; c < t.columns.size(); ++c) {
        const DeviceColumn &col = t.columns[c];
        if (col.dtype == TENZZA_DTYPE_VARCHAR || col.IsTransientDict() || col.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_REF ||
            col.storage_kind == TENZZA_STORAGE_VARCHAR_NATIVE_REF || col.IsNativeNested()) total += 16ULL;
        else { const uint64_t elem_b = DTypeElementBytes(col.dtype); total += (elem_b > 0ULL) ? elem_b : 8ULL; }
    }
    return static_cast<uint32_t>(std::max<uint64_t>(8ULL, std::min<uint64_t>(65536ULL, total)));
}
bool ShouldSwapInnerSidesAtRuntime(const GpuHardwareCostProfile &hw, const DeviceTable &lhs, const DeviceTable &rhs,
                                   JoinType join_type, RuntimeJoinSideForce forced_side, uint32_t num_keys) {
    if (join_type != JoinType::INNER) return false;
    if (!lhs.has_filter_bitmask && rhs.has_filter_bitmask) return true;
    if (lhs.has_filter_bitmask && !rhs.has_filter_bitmask) return false;
    if (forced_side == RuntimeJoinSideForce::FORCE_LHS_BUILD) return true;
    if (forced_side == RuntimeJoinSideForce::FORCE_RHS_BUILD) return false;
    const uint64_t lhs_rows = EffectiveObservedRows(lhs), rhs_rows = EffectiveObservedRows(rhs);
    if (lhs_rows == 0ULL && rhs_rows > 0ULL) return true;
    if (rhs_rows == 0ULL) return false;
    const uint32_t lhs_bytes = EstimateObservedRowBytes(lhs), rhs_bytes = EstimateObservedRowBytes(rhs), eff_keys = std::max<uint32_t>(1u, num_keys);
    if (ShouldSwapJoinBuildSideForGpu(hw, lhs_rows, rhs_rows, lhs_bytes, rhs_bytes, eff_keys)) return true;
    if (ShouldSwapJoinBuildSideForGpu(hw, rhs_rows, lhs_rows, rhs_bytes, lhs_bytes, eff_keys)) return false;
    if (lhs_rows <= kJ1MaxBuildRowsAqe && rhs_rows > kJ1MaxBuildRowsAqe) return true;
    if (rhs_rows <= kJ1MaxBuildRowsAqe && lhs_rows > kJ1MaxBuildRowsAqe) return false;
    return lhs_rows < rhs_rows;
}
bool ExceedsHardwareL2JoinBuildThreshold(const GpuHardwareCostProfile &hw, uint64_t build_rows, uint32_t num_keys) {
    const uint64_t l2 = (hw.l2_cache_bytes > 0ULL) ? hw.l2_cache_bytes : kDefaultL2CacheBytes;
    return EstimateBuildHashTableBytes(build_rows, num_keys) > SaturatingMulU64(l2, 2ULL);
}
int32_t SelectJoinVariantAtRuntimeBreaker(const GpuHardwareCostProfile &hw, uint64_t build_rows, uint32_t /*build_row_bytes*/,
                                          uint64_t probe_rows, uint32_t /*probe_row_bytes*/, uint32_t num_keys, bool /*is_breaker*/, TenzzaJoinKind join_type) {
    if (join_type == TENZZA_JOIN_SEMI || join_type == TENZZA_JOIN_ANTI || join_type == TENZZA_JOIN_MARK ||
        build_rows == 0ULL || probe_rows == 0ULL || num_keys == 0u) return TENZZA_JOIN_VARIANT_AUTO;
    const uint64_t smem_limit = (hw.max_shared_mem_bytes > 0u) ? static_cast<uint64_t>(hw.max_shared_mem_bytes) : kDefaultSmemBytes;
    if (build_rows <= kJ1MaxBuildRowsAqe) {
        const uint64_t j1_slots = (build_rows > kJ1OpenAddrMaxRowsAqe) ? kJ1SmemChainedSlotsAqe : NextPow2U64(build_rows * 2ULL);
        if (j1_slots * kJoinHashSlotBytes + kJ1SmemFixedOverheadBytes <= smem_limit) return TENZZA_JOIN_VARIANT_J1_SMEM_BROADCAST;
    }
    if (ShouldBypassHeavyJoinSetupForSmallBranch(hw, build_rows, probe_rows, num_keys)) return TENZZA_JOIN_VARIANT_J2_CHAINED_PROBE;
    if (ExceedsHardwareL2JoinBuildThreshold(hw, build_rows, num_keys) && probe_rows >= std::max<uint64_t>(build_rows / 4ULL, kJ3MinProbeFloorRows)) {
        return TENZZA_JOIN_VARIANT_J3_RADIX_PARTITIONED;
    }
    return TENZZA_JOIN_VARIANT_J2_CHAINED_PROBE;
}
bool ShouldEnableRuntimeSipBloom(const GpuHardwareCostProfile &hw, uint64_t build_rows, uint64_t eff_probe_rows) {
    return (build_rows > 0ULL && eff_probe_rows > 0ULL) && EvaluateSipPushdownBenefit(hw, build_rows, eff_probe_rows);
}
AqeJoinProbeChunkDecision SelectAqeJoinProbeChunkRows(uint64_t probe_rows, size_t base_probe_cols, size_t key_count, bool any_probe_varchar,
                                                      uint64_t live_headroom_bytes, uint32_t stage_id, GpuProfileCollector *profile_opt) {
    AqeJoinProbeChunkDecision dec;
    if (probe_rows <= 16777216ULL || live_headroom_bytes == plan::MemoryBoundedPolicy::kHeadroomUnknown) return dec;
    const uint64_t tot_cols = SaturatingAddU64(static_cast<uint64_t>(base_probe_cols), static_cast<uint64_t>(key_count));
    const uint64_t res_bpr = SaturatingAddU64(32ULL, SaturatingMulU64(any_probe_varchar ? 64ULL : 24ULL, std::max<uint64_t>(1ULL, tot_cols)));
    if (SaturatingMulU64(probe_rows, res_bpr) <= live_headroom_bytes / 3ULL) return dec;
    const uint64_t raw_cn = (live_headroom_bytes / 4ULL) / std::max<uint64_t>(1ULL, res_bpr);
    dec.should_chunk = true;
    dec.chunk_rows = (raw_cn >= 16777216ULL && live_headroom_bytes >= (6ULL << 30)) ? 16777216ULL
                         : ((raw_cn >= 8388608ULL && live_headroom_bytes >= (3584ULL << 20)) ? 8388608ULL : 4194304ULL);
    EmitJoinAqeTrigger(profile_opt, stage_id, "LiveVramHeadroom", "HashJoinMaterialized", "ChunkedResidualProbe",
                       probe_rows, "join_residual_probe_chunking (chunk_rows=" + std::to_string(dec.chunk_rows) + ")");
    return dec;
}
bool SelectAqeJoinPreProbeSip(const GpuHardwareCostProfile &hw, uint64_t measured_build_rows, uint64_t exact_probe_rows_or_zero, uint64_t live_headroom_bytes) {
    if (measured_build_rows == 0ULL || measured_build_rows > 2000000ULL) return false;
    if (live_headroom_bytes != plan::MemoryBoundedPolicy::kHeadroomUnknown && SaturatingMulU64(measured_build_rows, 8ULL) > live_headroom_bytes / 8ULL) return false;
    return (exact_probe_rows_or_zero > 0ULL) ? EvaluateSipPushdownBenefit(hw, measured_build_rows, exact_probe_rows_or_zero) : true;
}
bool SelectAqeStarZeroMatMode(const GpuHardwareCostProfile &hw, const AqeStarZeroMatObservation &obs, uint32_t stage_id, GpuProfileCollector *profile_opt) {
    if (obs.probe_rows == 0ULL || obs.total_build_rows == 0ULL || obs.num_dimension_joins == 0u) return false;
    const uint64_t vram = (hw.total_vram_bytes > 0ULL) ? hw.total_vram_bytes : kDefaultVramBytes;
    const uint64_t l2 = (hw.l2_cache_bytes > 0ULL) ? hw.l2_cache_bytes : kDefaultL2CacheBytes, hw_cap = vram / 3ULL;
    const uint64_t vram_budget = (obs.live_headroom_bytes != plan::MemoryBoundedPolicy::kHeadroomUnknown)
                                     ? std::min<uint64_t>(hw_cap, obs.live_headroom_bytes / 2ULL) : hw_cap;
    const uint64_t build_ht_bytes = SaturatingMulU64(obs.total_build_rows, 40ULL);
    auto reject = [&](const char *kind, uint64_t rows, const char *why) -> bool {
        EmitJoinAqeTrigger(profile_opt, stage_id, kind, "HashJoinZeroMatStar", "HashJoinMaterialized", rows, why); return false;
    };
    if (build_ht_bytes > vram_budget) return reject("LiveVramHeadroom", obs.total_build_rows, "zeromat_build_exceeds_vram_headroom");
    if (obs.num_group_keys == 0u) {
        const bool ok = EvaluateStarZeroMatBenefit(hw, obs.probe_rows, obs.total_build_rows, obs.num_dimension_joins) ||
                        (obs.total_build_rows <= 65536ULL && obs.total_build_rows <= obs.probe_rows);
        return ok ? true : reject("zeromat_fail_closed", obs.total_build_rows, "zeromat_ungrouped_cost_fail_closed");
    }
    if (!obs.all_keys_from_builds && !obs.domain_cap_known) return reject("zeromat_fail_closed", obs.probe_rows, "zeromat_unbounded_fact_group_keys");
    if (obs.has_varchar_group_key || build_ht_bytes > (l2 / 2ULL) || obs.total_build_rows >= obs.probe_rows)
        return reject("zeromat_fail_closed", obs.total_build_rows, "zeromat_varchar_or_build_l2_fail_closed");
    const uint32_t na = std::max<uint32_t>(1u, obs.num_aggs);
    const uint64_t eff_groups = std::max<uint64_t>(1ULL, obs.measured_group_bound);
    const uint64_t ht_slot_bytes = 48ULL + static_cast<uint64_t>(std::max<uint32_t>(32u, obs.agg_slot_bytes));
    const uint64_t agg_ht_bytes = SaturatingMulU64(SaturatingMulU64(eff_groups, 2ULL), ht_slot_bytes);
    const uint32_t ht_slot_u32 = static_cast<uint32_t>(std::min<uint64_t>(ht_slot_bytes, static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())));
    if (agg_ht_bytes > std::max<uint64_t>(1ULL, l2 / 2ULL) || ShouldUseL2RadixAgg(hw, eff_groups, ht_slot_u32) || eff_groups > 16384ULL)
        return reject("zeromat_fail_closed", eff_groups, "zeromat_group_table_exceeds_l2_cap");
    const double p_rows = static_cast<double>(std::max<uint64_t>(1ULL, obs.probe_rows));
    const double saved = p_rows * (24.0 + 16.0 * static_cast<double>(obs.num_dimension_joins - 1u));
    const uint64_t smem_slots = std::max<uint64_t>(4ULL, std::min<uint64_t>(128ULL, 8192ULL / (4ULL + 24ULL * static_cast<uint64_t>(na))));
    const double miss = (eff_groups <= smem_slots) ? 0.05 : std::max(0.05, std::min(0.99, 1.0 - static_cast<double>(smem_slots) / static_cast<double>(eff_groups)));
    const double cost = p_rows * miss * (6.0 + 3.0 * static_cast<double>(na)) +
                        ((obs.num_dimension_joins >= 2u) ? (p_rows * static_cast<double>(obs.num_dimension_joins) * 16.0) : 0.0) +
                        ((obs.num_group_keys > 1u) ? (p_rows * static_cast<double>(obs.num_group_keys) * 48.0) : 0.0) +
                        ((build_ht_bytes > (l2 / 4ULL)) ? (static_cast<double>(build_ht_bytes) * 0.25) : 0.0);
    return (saved > cost) ? true : reject("zeromat_fail_closed", obs.probe_rows, "zeromat_grouped_cost_fail_closed");
}
bool IsScalarFixedSipKeyDType(TenzzaDType dt) {
    return dt == TENZZA_DTYPE_I8 || dt == TENZZA_DTYPE_I16 || dt == TENZZA_DTYPE_I32 || dt == TENZZA_DTYPE_I64 ||
           dt == TENZZA_DTYPE_U8 || dt == TENZZA_DTYPE_U16 || dt == TENZZA_DTYPE_U32 || dt == TENZZA_DTYPE_U64 ||
           dt == TENZZA_DTYPE_BOOL || dt == TENZZA_DTYPE_F32 || dt == TENZZA_DTYPE_F64 || dt == TENZZA_DTYPE_I128;
}
bool TraceScalarProbeKeyToScanBinding(const ExecNode *probe_root, const Expression &probe_key_expr,
                                      ColumnBinding &scan_binding_out, bool allow_group_by_agg, const DagCteCache *dag_cache) {
    if (probe_root == nullptr) return false;
    const LogicalType expected_type = probe_key_expr.return_type; ColumnBinding cur_bind;
    if (!ExtractDirectBindingFromExpr(probe_key_expr, *probe_root, cur_bind)) return false;
    const ExecNode *cur = probe_root;
    for (int hops = 0; cur != nullptr && hops < 32; ++hops) {
        if (dag_cache != nullptr && dag_cache->Summary().shared_groups > 0u && dag_cache->FindBinding(*cur) != nullptr) return false;
        size_t slot = 0u;
        if (cur->kind == ExecNodeKind::SEQ_SCAN || cur->kind == ExecNodeKind::DIRECT_STORAGE_SCAN) {
            if (!FindBindingIndex(cur->output_bindings, cur_bind, slot) ||
                (slot < cur->output_types.size() && cur->output_types[slot] != expected_type)) return false;
            scan_binding_out = cur_bind; return true;
        }
        if (cur->kind == ExecNodeKind::FILTER) {
            if (!FindBindingIndex(cur->output_bindings, cur_bind, slot) || cur->children.empty() || !cur->children[0]) return false;
            cur = cur->children[0].get(); continue;
        }
        if (cur->kind == ExecNodeKind::PROJECTION) {
            if (!FindBindingIndex(cur->output_bindings, cur_bind, slot) || slot >= cur->expressions.size() || !cur->expressions[slot] ||
                cur->children.empty() || !cur->children[0] || cur->expressions[slot]->return_type != expected_type ||
                !ExtractDirectBindingFromExpr(*cur->expressions[slot], *cur->children[0], cur_bind)) return false;
            cur = cur->children[0].get(); continue;
        }
        if (allow_group_by_agg && cur->kind == ExecNodeKind::AGGREGATE) {
            if (cur->has_grouping_sets || cur->groups.empty() || cur->children.size() != 1u || !cur->children[0] ||
                !FindBindingIndex(cur->output_bindings, cur_bind, slot) || slot >= cur->groups.size() || !cur->groups[slot] ||
                (slot < cur->output_types.size() && cur->output_types[slot] != expected_type) || cur->groups[slot]->return_type != expected_type ||
                !ExtractDirectBindingFromExpr(*cur->groups[slot], *cur->children[0], cur_bind)) return false;
            cur = cur->children[0].get(); continue;
        }
        return false;
    }
    return false;
}
bool EvalBitmaskWithLiveSipOnGpu(ExecRuntimeState &state, const DeviceTable &filter_table, const vector<unique_ptr<Expression>> &preds,
                                 const DeviceColumn &sip_key_col, ActiveSipBloomBinding &sip_entry, ExprLoweringSite site,
                                 const DeviceBuffer *d_in_bits_or_null, DeviceBuffer &bitmask_out, uint64_t &popcount_out) {
    popcount_out = 0ULL;
    if (state.EffectiveExecutionTier() == ExecutionTier::Tier1Base || !state.forced_variant.empty() || sip_entry.applied ||
        sip_entry.bloom == nullptr || sip_entry.bloom->device_id != state.device_id || sip_key_col.row_count == 0ULL || sip_key_col.host_source ||
        sip_key_col.IsIndexedStoreRef() || !IsScalarFixedSipKeyDType(sip_key_col.dtype) || sip_key_col.dtype != sip_entry.key_dtype) return false;
    const TenzzaExprEvalBitmaskSipFn sip_fn = GetExprEvalBitmaskSipFn();
    if (sip_fn == nullptr) return false;
    const uint64_t n = sip_key_col.row_count; TenzzaExprProgramDesc prog{};
    std::vector<TenzzaColumnView> in_views; uint32_t sip_key_col_idx = 0u;
    if (preds.empty()) {
        prog.num_instructions = 1u; prog.output_reg = 0u; prog.output_dtype = TENZZA_DTYPE_BOOL; prog.num_inputs = 1u; prog.max_live_regs = 1u;
        prog.instructions[0].opcode = TENZZA_EOP_CONSTANT; prog.instructions[0].result_type = TENZZA_DTYPE_BOOL;
        prog.instructions[0].imm_i64 = 1LL; in_views.push_back(sip_key_col.MakeView());
    } else {
        if (filter_table.row_count != n) return false;
        for (size_t i = 0u; i < preds.size(); ++i)
            if (!preds[i] || preds[i]->CanThrow() || ExprContainsErrorFunction(*preds[i]) || !pruner_helpers::IsSafeDirectBitmaskFixedExpr(*preds[i])) return false;
        unique_ptr<Expression> combined_holder; const Expression *root_expr = preds[0].get();
        if (preds.size() > 1u) {
            auto conj = make_uniq<BoundConjunctionExpression>(ExpressionType::CONJUNCTION_AND); conj->children.reserve(preds.size());
            for (size_t i = 0u; i < preds.size(); ++i) conj->children.push_back(preds[i]->Copy());
            combined_holder = std::move(conj); root_expr = combined_holder.get();
        }
        ExprLoweringOptions opts; opts.site = site; opts.external_input_types.reserve(filter_table.columns.size());
        for (size_t c = 0u; c < filter_table.columns.size(); ++c) opts.external_input_types.push_back(filter_table.columns[c].logical_type);
        LoweredExprProgram lowered = ExprProgramLowerer::LowerExpression(*root_expr, opts);
        if (!lowered.ok || !lowered.string_ops.empty() || lowered.uses_int128 || lowered.produces_varchar ||
            lowered.program.output_dtype != TENZZA_DTYPE_BOOL || lowered.program.num_instructions == 0u ||
            lowered.program.num_instructions > TENZZA_EXPR_MAX_INSTRUCTIONS || lowered.program.max_live_regs > TENZZA_EXPR_MAX_REGISTERS) return false;
        prog = lowered.program; in_views.reserve(lowered.inputs.size() + 1u); bool found_sip_slot = false;
        for (size_t i = 0u; i < lowered.inputs.size(); ++i) {
            const ExprInputColumn &ic = lowered.inputs[i]; idx_t col_idx = filter_table.columns.size();
            if (ic.is_bound_ref) col_idx = ic.ref_index;
            else if (!filter_table.FindColumnByBinding(ic.binding, col_idx)) return false;
            if (col_idx >= filter_table.columns.size()) return false;
            const DeviceColumn &col = filter_table.columns[col_idx];
            if (col.host_source || col.IsIndexedStoreRef() || col.dtype == TENZZA_DTYPE_VARCHAR || col.dtype == TENZZA_DTYPE_I128) return false;
            if (!found_sip_slot && col_idx < filter_table.bindings.size() && PackBindingKeyAqe(filter_table.bindings[col_idx]) == sip_entry.probe_binding_key) {
                sip_key_col_idx = static_cast<uint32_t>(in_views.size()); found_sip_slot = true;
            }
            in_views.push_back(col.MakeView());
        }
        if (!found_sip_slot) { if (in_views.size() >= 64u) return false; sip_key_col_idx = static_cast<uint32_t>(in_views.size()); in_views.push_back(sip_key_col.MakeView()); }
    }
    DeviceBuffer bits(BitmaskWordCount(n) * sizeof(uint64_t), state.device_id); uint64_t popcnt = 0ULL;
    const uint64_t *d_in_bits = (d_in_bits_or_null != nullptr && !d_in_bits_or_null->Empty()) ? d_in_bits_or_null->As<uint64_t>() : nullptr;
    const int32_t rc = sip_fn(&prog, in_views.empty() ? nullptr : &in_views[0], static_cast<uint32_t>(in_views.size()), n, d_in_bits,
                              sip_entry.bloom, sip_key_col_idx, bits.As<uint64_t>(), &popcnt, state.device_id);
    if (rc == TENZZA_EXPR_OK) {
        sip_entry.applied = true; bitmask_out = std::move(bits); popcount_out = popcnt;
        state.RecordVariant("expr.e5_jit", "expression_get"); state.RecordKernelLaunch(1ULL); return true;
    }
    if (rc == TENZZA_EXPR_OVERFLOW_OUT_OF_RANGE) throw OutOfRangeException("Overflow in GPU Mode F0 SIP bitmask evaluation");
    return false;
}
void FinalizeLiveSipBitmaskSelection(ExecRuntimeState &state, uint64_t total_rows, DeviceBuffer &&direct_bits, uint64_t popcnt_surv,
                                     bool skip_select_nonzero, bool allow_varchar_lazy_mask, bool defer_select_nonzero_for_lazy_mask,
                                     uint64_t lazy_varchar_min_rows, bool &has_selection_out, DeviceBuffer &d_surv_ids_out, uint64_t &surviving_out,
                                     DeviceColumn *pred_out_or_null, DeviceBuffer *bitmask_out_or_null) {
    if (skip_select_nonzero && bitmask_out_or_null != nullptr) { has_selection_out = true; surviving_out = popcnt_surv; d_surv_ids_out.Reset(); *bitmask_out_or_null = std::move(direct_bits); return; }
    if (popcnt_surv == 0ULL) { has_selection_out = true; surviving_out = 0ULL; d_surv_ids_out.Reset(); if (pred_out_or_null) *pred_out_or_null = DeviceColumn(); return; }
    if (popcnt_surv == total_rows) { has_selection_out = false; surviving_out = total_rows; d_surv_ids_out.Reset(); return; }
    if (defer_select_nonzero_for_lazy_mask && bitmask_out_or_null != nullptr && (popcnt_surv > total_rows / 16ULL || (allow_varchar_lazy_mask && popcnt_surv > lazy_varchar_min_rows))) {
        has_selection_out = true; surviving_out = popcnt_surv; d_surv_ids_out.Reset(); *bitmask_out_or_null = std::move(direct_bits); return;
    }
    d_surv_ids_out.Allocate(popcnt_surv * sizeof(uint32_t), state.device_id); uint64_t final_surv = 0ULL;
    CheckPrimStatus(GetPrimitivesApi().select_nonzero(nullptr, direct_bits.As<uint64_t>(), total_rows, d_surv_ids_out.As<uint32_t>(), &final_surv, state.device_id),
                    "StoreScanLiveSipModeF0:select_nonzero");
    state.RecordKernelLaunch(1ULL); has_selection_out = (final_surv < total_rows); surviving_out = final_surv;
    if (bitmask_out_or_null != nullptr) *bitmask_out_or_null = std::move(direct_bits);
}
} // namespace tenzza
} // namespace duckdb
