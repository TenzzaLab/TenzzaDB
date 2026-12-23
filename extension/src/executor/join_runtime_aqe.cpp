// SPDX-License-Identifier: Apache-2.0
// Hardware-parameterized Join Runtime Breaker AQE and Live SIP Bloom Pushdown
// Producer/Consumer helpers (strict -std=c++11).

#include "executor/join_runtime_aqe.hpp"
#include "executor/dag_cte_cache.hpp"

#include "abi/engine_loader.hpp"
#include "abi/native_backend.hpp"
#include "abi/ops_dispatch.hpp"
#include "abi/primitives_loader.hpp"
#include "abi/string_expr_loader.hpp"
#include "executor/ops_pruner_helpers.hpp"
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

static const uint64_t kDefaultL2CacheBytes = (4ULL << 20);
static const uint64_t kDefaultSmemBytes = 49152ULL;
static const uint64_t kJ1MaxBuildRowsAqe = 4096ULL;
static const uint64_t kJ1OpenAddrMaxRowsAqe = 1024ULL;
static const uint64_t kJ1SmemChainedSlotsAqe = 2048ULL;
static const uint64_t kJoinHashSlotBytes = 16ULL;
static const uint64_t kJ1SmemFixedOverheadBytes = (256ULL + 17ULL) * 4ULL + 256ULL * 8ULL + 80ULL;
static const uint64_t kJ3MinProbeFloorRows = 65536ULL;

uint64_t NextPow2U64(uint64_t v) {
    if (v <= 1ULL) {
        return 1ULL;
    }
    uint64_t p = 1ULL;
    while (p < v && p < (1ULL << 62)) {
        p <<= 1u;
    }
    return p;
}

uint64_t SaturatingMulU64(uint64_t a, uint64_t b) {
    if (a == 0ULL || b == 0ULL) {
        return 0ULL;
    }
    const uint64_t max_v = std::numeric_limits<uint64_t>::max();
    if (a > max_v / b) {
        return max_v;
    }
    return a * b;
}

uint64_t EstimateBuildHashTableBytes(uint64_t build_rows, uint32_t num_keys) {
    if (build_rows == 0ULL) {
        return 0ULL;
    }
    const uint64_t slots = NextPow2U64(SaturatingMulU64(build_rows, 2ULL));
    const uint64_t slot_bytes = SaturatingMulU64(slots, kJoinHashSlotBytes);
    const uint64_t chain_and_key_per_row =
        4ULL + (num_keys > 1u ? static_cast<uint64_t>(num_keys - 1u) * 8ULL : 0ULL);
    const uint64_t aux_bytes = SaturatingMulU64(build_rows, chain_and_key_per_row);
    const uint64_t max_v = std::numeric_limits<uint64_t>::max();
    return (slot_bytes > max_v - aux_bytes) ? max_v : (slot_bytes + aux_bytes);
}

typedef int32_t (*TenzzaExprEvalBitmaskSipFn)(
    const TenzzaExprProgramDesc *, const TenzzaColumnView *, uint32_t, uint64_t, const uint64_t *,
    const struct TenzzaJoinBloomFilterHandle *, uint32_t, uint64_t *, uint64_t *, int32_t);

TenzzaExprEvalBitmaskSipFn GetExprEvalBitmaskSipFn() {
    static std::mutex mu;
    static bool resolved = false;
    static TenzzaExprEvalBitmaskSipFn fn = nullptr;
    std::lock_guard<std::mutex> lk(mu);
    if (resolved) {
        return fn;
    }
#if !defined(_WIN32)
    void *h = nullptr;
    const StringExprEngineApiTable &sapi = GetStringExprEngineApi();
    if (sapi.library_loaded && !sapi.library_path.empty()) {
        h = dlopen(sapi.library_path.c_str(), RTLD_LAZY | RTLD_LOCAL | RTLD_NOLOAD);
        if (!h) {
            h = dlopen(sapi.library_path.c_str(), RTLD_LAZY | RTLD_LOCAL);
        }
    }
    if (!h) {
        const NativeAnalyticalApiTable &ana_api = GetNativeAnalyticalApi();
        if (ana_api.library_loaded && !ana_api.library_path.empty()) {
            h = dlopen(ana_api.library_path.c_str(), RTLD_LAZY | RTLD_LOCAL | RTLD_NOLOAD);
            if (!h) {
                h = dlopen(ana_api.library_path.c_str(), RTLD_LAZY | RTLD_LOCAL);
            }
        }
    }
    if (!h) {
        const PrimitivesApiTable &papi = GetPrimitivesApi();
        if (papi.library_loaded && !papi.library_path.empty()) {
            h = dlopen(papi.library_path.c_str(), RTLD_LAZY | RTLD_LOCAL | RTLD_NOLOAD);
            if (!h) {
                h = dlopen(papi.library_path.c_str(), RTLD_LAZY | RTLD_LOCAL);
            }
        }
    }
#ifdef TENZZA_PACKED_VARCHAR_130
    if (!h) {
        const TenzzaColumnStoreAPI *store_api = NativeEngineBackend::FastGpuColumnStoreAPI();
        if (store_api && store_api->has_col) {
            Dl_info info;
            std::memset(&info, 0, sizeof(info));
            void *fn_addr = nullptr;
            std::memcpy(&fn_addr, &store_api->has_col, sizeof(fn_addr));
            if (dladdr(fn_addr, &info) && info.dli_fname != nullptr) {
                h = dlopen(info.dli_fname, RTLD_LAZY | RTLD_LOCAL | RTLD_NOLOAD);
                if (!h) {
                    h = dlopen(info.dli_fname, RTLD_LAZY | RTLD_LOCAL);
                }
            }
        }
    }
#endif
    if (h) {
        void *raw = dlsym(h, "tenzza_expr_eval_bitmask_sip");
        if (raw) {
            std::memcpy(&fn, &raw, sizeof(fn));
        }
        resolved = true;
    }
#else
    resolved = true;
#endif
    return fn;
}

uint64_t PackBindingKeyAqe(const ColumnBinding &b) {
    return (static_cast<uint64_t>(b.table_index) << 32u) |
           static_cast<uint64_t>(static_cast<uint32_t>(b.column_index));
}

bool FindBindingIndex(const vector<ColumnBinding> &bindings, const ColumnBinding &target,
                      size_t &idx_out) {
    for (size_t i = 0u; i < bindings.size(); ++i) {
        if (bindings[i] == target) {
            idx_out = i;
            return true;
        }
    }
    return false;
}

} // namespace

bool IsPipelineBreakerJoinChild(const ExecNode *child) {
    const ExecNode *cur = child;
    for (int hops = 0; cur != nullptr && hops < 32 &&
                       (cur->kind == ExecNodeKind::PROJECTION ||
                        cur->kind == ExecNodeKind::FILTER);
         ++hops) {
        if (cur->opt_is_pipeline_breaker) {
            return true;
        }
        cur = cur->children.empty() ? nullptr : cur->children[0].get();
    }
    if (cur == nullptr) {
        return false;
    }
    if (cur->opt_is_pipeline_breaker) {
        return true;
    }
    return cur->kind != ExecNodeKind::SEQ_SCAN &&
           cur->kind != ExecNodeKind::DIRECT_STORAGE_SCAN &&
           cur->kind != ExecNodeKind::CHUNK_GET &&
           cur->kind != ExecNodeKind::DUMMY_SCAN &&
           cur->kind != ExecNodeKind::EXPRESSION_GET &&
           cur->kind != ExecNodeKind::EMPTY_RESULT;
}

uint64_t EffectiveObservedRows(const DeviceTable &t) {
    if (t.has_filter_bitmask && t.has_filter_surviving_count) {
        return std::min<uint64_t>(t.row_count, t.filter_surviving_count);
    }
    return t.row_count;
}

uint32_t EstimateObservedRowBytes(const DeviceTable &t) {
    uint64_t total = 0ULL;
    for (size_t c = 0u; c < t.columns.size(); ++c) {
        const DeviceColumn &col = t.columns[c];
        if (col.dtype == TENZZA_DTYPE_VARCHAR || col.IsTransientDict() ||
            col.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_REF ||
            col.storage_kind == TENZZA_STORAGE_VARCHAR_NATIVE_REF ||
            col.IsNativeNested()) {
            total += 16ULL;
        } else {
            const uint64_t elem_b = DTypeElementBytes(col.dtype);
            total += (elem_b > 0ULL) ? elem_b : 8ULL;
        }
    }
    if (total < 8ULL) {
        total = 8ULL;
    }
    if (total > 65536ULL) {
        total = 65536ULL;
    }
    return static_cast<uint32_t>(total);
}

bool ShouldSwapInnerSidesAtRuntime(const GpuHardwareCostProfile &hw,
                                   const DeviceTable &lhs,
                                   const DeviceTable &rhs,
                                   JoinType join_type,
                                   RuntimeJoinSideForce forced_side,
                                   uint32_t num_keys) {
    if (join_type != JoinType::INNER) {
        return false;
    }
    // Never move a masked table onto the build side while the other side is unmasked.
    if (!lhs.has_filter_bitmask && rhs.has_filter_bitmask) {
        return true;
    }
    if (lhs.has_filter_bitmask && !rhs.has_filter_bitmask) {
        return false;
    }
    if (forced_side == RuntimeJoinSideForce::FORCE_LHS_BUILD) {
        return true;
    }
    if (forced_side == RuntimeJoinSideForce::FORCE_RHS_BUILD) {
        return false;
    }

    const uint64_t lhs_rows = EffectiveObservedRows(lhs);
    const uint64_t rhs_rows = EffectiveObservedRows(rhs);
    if (lhs_rows == 0ULL && rhs_rows > 0ULL) {
        return true;
    }
    if (rhs_rows == 0ULL) {
        return false;
    }

    const uint32_t lhs_bytes = EstimateObservedRowBytes(lhs);
    const uint32_t rhs_bytes = EstimateObservedRowBytes(rhs);
    const uint32_t eff_keys = std::max<uint32_t>(1u, num_keys);

    if (ShouldSwapJoinBuildSideForGpu(hw, lhs_rows, rhs_rows, lhs_bytes, rhs_bytes, eff_keys)) {
        return true;
    }
    if (ShouldSwapJoinBuildSideForGpu(hw, rhs_rows, lhs_rows, rhs_bytes, lhs_bytes, eff_keys)) {
        return false;
    }
    // Tie-breaker below the fixed launch-overhead floor: prefer J1 SMEM broadcast eligibility,
    // otherwise place the strictly smaller actual surviving side on build.
    if (lhs_rows <= kJ1MaxBuildRowsAqe && rhs_rows > kJ1MaxBuildRowsAqe) {
        return true;
    }
    if (rhs_rows <= kJ1MaxBuildRowsAqe && lhs_rows > kJ1MaxBuildRowsAqe) {
        return false;
    }
    return lhs_rows < rhs_rows;
}

bool ExceedsHardwareL2JoinBuildThreshold(const GpuHardwareCostProfile &hw,
                                         uint64_t build_rows,
                                         uint32_t num_keys) {
    const uint64_t l2 =
        (hw.l2_cache_bytes > 0ULL) ? hw.l2_cache_bytes : kDefaultL2CacheBytes;
    const uint64_t build_ht_bytes = EstimateBuildHashTableBytes(build_rows, num_keys);
    return build_ht_bytes > SaturatingMulU64(l2, 2ULL);
}

int32_t SelectJoinVariantAtRuntimeBreaker(const GpuHardwareCostProfile &hw,
                                          uint64_t build_rows,
                                          uint32_t /*build_row_bytes*/,
                                          uint64_t probe_rows,
                                          uint32_t /*probe_row_bytes*/,
                                          uint32_t num_keys,
                                          bool /*is_breaker*/,
                                          TenzzaJoinKind join_type) {
    // Preserve TENZZA_JOIN_VARIANT_AUTO for SEMI / ANTI / MARK so the native L2 deduplicated
    // hash-set fast path activates automatically inside tenzza_join_core_eval.
    if (join_type == TENZZA_JOIN_SEMI || join_type == TENZZA_JOIN_ANTI ||
        join_type == TENZZA_JOIN_MARK) {
        return TENZZA_JOIN_VARIANT_AUTO;
    }
    if (build_rows == 0ULL || probe_rows == 0ULL || num_keys == 0u) {
        return TENZZA_JOIN_VARIANT_AUTO;
    }

    const uint64_t smem_limit =
        (hw.max_shared_mem_bytes > 0u) ? static_cast<uint64_t>(hw.max_shared_mem_bytes)
                                       : kDefaultSmemBytes;
    if (build_rows <= kJ1MaxBuildRowsAqe) {
        const uint64_t j1_slots = (build_rows > kJ1OpenAddrMaxRowsAqe)
                                      ? kJ1SmemChainedSlotsAqe
                                      : NextPow2U64(build_rows * 2ULL);
        const uint64_t smem_needed =
            j1_slots * kJoinHashSlotBytes + kJ1SmemFixedOverheadBytes;
        if (smem_needed <= smem_limit) {
            return TENZZA_JOIN_VARIANT_J1_SMEM_BROADCAST;
        }
    }

    if (ShouldBypassHeavyJoinSetupForSmallBranch(hw, build_rows, probe_rows, num_keys)) {
        return TENZZA_JOIN_VARIANT_J2_CHAINED_PROBE;
    }
    const uint64_t min_j3_probe = std::max<uint64_t>(build_rows / 4ULL, kJ3MinProbeFloorRows);
    if (ExceedsHardwareL2JoinBuildThreshold(hw, build_rows, num_keys) &&
        probe_rows >= min_j3_probe) {
        return TENZZA_JOIN_VARIANT_J3_RADIX_PARTITIONED;
    }
    return TENZZA_JOIN_VARIANT_J2_CHAINED_PROBE;
}

bool ShouldEnableRuntimeSipBloom(const GpuHardwareCostProfile &hw,
                                 uint64_t build_rows,
                                 uint64_t eff_probe_rows) {
    if (build_rows == 0ULL || eff_probe_rows == 0ULL) {
        return false;
    }
    return EvaluateSipPushdownBenefit(hw, build_rows, eff_probe_rows);
}

bool IsScalarFixedSipKeyDType(TenzzaDType dt) {
    return dt == TENZZA_DTYPE_I8 || dt == TENZZA_DTYPE_I16 || dt == TENZZA_DTYPE_I32 ||
           dt == TENZZA_DTYPE_I64 || dt == TENZZA_DTYPE_U8 || dt == TENZZA_DTYPE_U16 ||
           dt == TENZZA_DTYPE_U32 || dt == TENZZA_DTYPE_U64 || dt == TENZZA_DTYPE_BOOL ||
           dt == TENZZA_DTYPE_F32 || dt == TENZZA_DTYPE_F64 || dt == TENZZA_DTYPE_I128;
}

bool TraceScalarProbeKeyToScanBinding(const ExecNode *probe_root,
                                      const Expression &probe_key_expr,
                                      ColumnBinding &scan_binding_out,
                                      bool allow_group_by_agg,
                                      const DagCteCache *dag_cache) {
    if (probe_root == nullptr) {
        return false;
    }
    const LogicalType expected_type = probe_key_expr.return_type;
    ColumnBinding cur_bind;
    const ExpressionClass root_cls = probe_key_expr.GetExpressionClass();
    if (root_cls == ExpressionClass::BOUND_COLUMN_REF) {
        const BoundColumnRefExpression &cr = probe_key_expr.Cast<BoundColumnRefExpression>();
        if (cr.depth != 0) {
            return false;
        }
        cur_bind = cr.binding;
    } else if (root_cls == ExpressionClass::BOUND_REF) {
        const idx_t idx = probe_key_expr.Cast<BoundReferenceExpression>().index;
        if (idx >= probe_root->output_bindings.size()) {
            return false;
        }
        cur_bind = probe_root->output_bindings[idx];
    } else {
        return false;
    }

    const ExecNode *cur = probe_root;
    for (int hops = 0; cur != nullptr && hops < 32; ++hops) {
        if (dag_cache != nullptr && dag_cache->Summary().shared_groups > 0u &&
            dag_cache->FindBinding(*cur) != nullptr) {
            return false;
        }
        if (cur->kind == ExecNodeKind::SEQ_SCAN ||
            cur->kind == ExecNodeKind::DIRECT_STORAGE_SCAN) {
            size_t scan_slot = 0u;
            if (!FindBindingIndex(cur->output_bindings, cur_bind, scan_slot)) {
                return false;
            }
            if (scan_slot < cur->output_types.size() &&
                cur->output_types[scan_slot] != expected_type) {
                return false;
            }
            scan_binding_out = cur_bind;
            return true;
        }
        if (cur->kind == ExecNodeKind::FILTER) {
            size_t fslot = 0u;
            if (!FindBindingIndex(cur->output_bindings, cur_bind, fslot) ||
                cur->children.empty() || !cur->children[0]) {
                return false;
            }
            cur = cur->children[0].get();
            continue;
        }
        if (cur->kind == ExecNodeKind::PROJECTION) {
            size_t pslot = 0u;
            if (!FindBindingIndex(cur->output_bindings, cur_bind, pslot) ||
                pslot >= cur->expressions.size() || !cur->expressions[pslot] ||
                cur->children.empty() || !cur->children[0]) {
                return false;
            }
            const Expression &pe = *cur->expressions[pslot];
            if (pe.return_type != expected_type) {
                return false;
            }
            const ExpressionClass pcls = pe.GetExpressionClass();
            if (pcls == ExpressionClass::BOUND_COLUMN_REF) {
                const BoundColumnRefExpression &cr = pe.Cast<BoundColumnRefExpression>();
                if (cr.depth != 0) {
                    return false;
                }
                cur_bind = cr.binding;
            } else if (pcls == ExpressionClass::BOUND_REF) {
                const idx_t idx = pe.Cast<BoundReferenceExpression>().index;
                if (idx >= cur->children[0]->output_bindings.size()) {
                    return false;
                }
                cur_bind = cur->children[0]->output_bindings[idx];
            } else {
                return false;
            }
            cur = cur->children[0].get();
            continue;
        }
        if (allow_group_by_agg && cur->kind == ExecNodeKind::AGGREGATE) {
            size_t gslot = 0u;
            if (cur->has_grouping_sets || cur->groups.empty() ||
                cur->children.size() != 1u || !cur->children[0] ||
                !FindBindingIndex(cur->output_bindings, cur_bind, gslot) ||
                gslot >= cur->groups.size() || !cur->groups[gslot]) {
                return false;
            }
            if (gslot < cur->output_types.size() &&
                cur->output_types[gslot] != expected_type) {
                return false;
            }
            const Expression &ge = *cur->groups[gslot];
            if (ge.return_type != expected_type) {
                return false;
            }
            const ExpressionClass gcls = ge.GetExpressionClass();
            if (gcls == ExpressionClass::BOUND_COLUMN_REF) {
                const BoundColumnRefExpression &cr = ge.Cast<BoundColumnRefExpression>();
                if (cr.depth != 0) {
                    return false;
                }
                cur_bind = cr.binding;
            } else if (gcls == ExpressionClass::BOUND_REF) {
                const idx_t idx = ge.Cast<BoundReferenceExpression>().index;
                if (idx >= cur->children[0]->output_bindings.size()) {
                    return false;
                }
                cur_bind = cur->children[0]->output_bindings[idx];
            } else {
                return false;
            }
            cur = cur->children[0].get();
            continue;
        }
        return false;
    }
    return false;
}

bool TryEvalBitmaskWithLiveSipOnGpu(ExecRuntimeState &state,
                                    const DeviceTable &filter_table,
                                    const vector<unique_ptr<Expression>> &preds,
                                    const DeviceColumn &sip_key_col,
                                    ActiveSipBloomBinding &sip_entry,
                                    ExprLoweringSite site,
                                    const DeviceBuffer *d_in_bits_or_null,
                                    DeviceBuffer &bitmask_out,
                                    uint64_t &popcount_out) {
    popcount_out = 0ULL;
    if (state.disable_specializations || !state.forced_variant.empty() || sip_entry.applied ||
        sip_entry.bloom == nullptr || sip_entry.bloom->device_id != state.device_id ||
        sip_key_col.row_count == 0ULL || sip_key_col.host_source ||
        sip_key_col.IsIndexedStoreRef() || !IsScalarFixedSipKeyDType(sip_key_col.dtype) ||
        sip_key_col.dtype != sip_entry.key_dtype) {
        return false;
    }
    const TenzzaExprEvalBitmaskSipFn sip_fn = GetExprEvalBitmaskSipFn();
    if (sip_fn == nullptr) {
        return false;
    }

    const uint64_t n = sip_key_col.row_count;
    TenzzaExprProgramDesc prog;
    std::memset(&prog, 0, sizeof(prog));
    std::vector<TenzzaColumnView> in_views;
    uint32_t sip_key_col_idx = 0u;

    if (preds.empty()) {
        prog.num_instructions = 1u;
        prog.output_reg = 0u;
        prog.output_dtype = TENZZA_DTYPE_BOOL;
        prog.num_inputs = 1u;
        prog.max_live_regs = 1u;
        prog.instructions[0].opcode = TENZZA_EOP_CONSTANT;
        prog.instructions[0].dst_reg = 0u;
        prog.instructions[0].result_type = TENZZA_DTYPE_BOOL;
        prog.instructions[0].imm_i64 = 1LL;
        in_views.push_back(sip_key_col.MakeView());
        sip_key_col_idx = 0u;
    } else {
        if (filter_table.row_count != n) {
            return false;
        }
        for (size_t i = 0u; i < preds.size(); ++i) {
            if (!preds[i] || preds[i]->CanThrow() || ExprContainsErrorFunction(*preds[i]) ||
                !pruner_helpers::IsSafeDirectBitmaskFixedExpr(*preds[i])) {
                return false;
            }
        }
        unique_ptr<Expression> combined_holder;
        const Expression *root_expr = preds[0].get();
        if (preds.size() > 1u) {
            unique_ptr<BoundConjunctionExpression> conj =
                make_uniq<BoundConjunctionExpression>(ExpressionType::CONJUNCTION_AND);
            conj->children.reserve(preds.size());
            for (size_t i = 0u; i < preds.size(); ++i) {
                conj->children.push_back(preds[i]->Copy());
            }
            combined_holder = std::move(conj);
            root_expr = combined_holder.get();
        }

        ExprLoweringOptions opts;
        opts.site = site;
        opts.external_input_types.reserve(filter_table.columns.size());
        for (size_t c = 0u; c < filter_table.columns.size(); ++c) {
            opts.external_input_types.push_back(filter_table.columns[c].logical_type);
        }
        LoweredExprProgram lowered = ExprProgramLowerer::LowerExpression(*root_expr, opts);
        if (!lowered.ok || !lowered.string_ops.empty() || lowered.uses_int128 ||
            lowered.produces_varchar || lowered.program.output_dtype != TENZZA_DTYPE_BOOL ||
            lowered.program.num_instructions == 0u ||
            lowered.program.num_instructions > TENZZA_EXPR_MAX_INSTRUCTIONS ||
            lowered.program.max_live_regs > TENZZA_EXPR_MAX_REGISTERS) {
            return false;
        }
        prog = lowered.program;
        in_views.reserve(lowered.inputs.size() + 1u);
        bool found_sip_slot = false;
        for (size_t i = 0u; i < lowered.inputs.size(); ++i) {
            const ExprInputColumn &ic = lowered.inputs[i];
            idx_t col_idx = filter_table.columns.size();
            if (ic.is_bound_ref) {
                col_idx = ic.ref_index;
            } else if (!filter_table.FindColumnByBinding(ic.binding, col_idx)) {
                return false;
            }
            if (col_idx >= filter_table.columns.size()) {
                return false;
            }
            const DeviceColumn &col = filter_table.columns[col_idx];
            if (col.host_source || col.IsIndexedStoreRef() || col.dtype == TENZZA_DTYPE_VARCHAR ||
                col.dtype == TENZZA_DTYPE_I128) {
                return false;
            }
            if (!found_sip_slot && col_idx < filter_table.bindings.size() &&
                PackBindingKeyAqe(filter_table.bindings[col_idx]) == sip_entry.probe_binding_key) {
                sip_key_col_idx = static_cast<uint32_t>(in_views.size());
                found_sip_slot = true;
            }
            in_views.push_back(col.MakeView());
        }
        if (!found_sip_slot) {
            if (in_views.size() >= 64u) {
                return false;
            }
            sip_key_col_idx = static_cast<uint32_t>(in_views.size());
            in_views.push_back(sip_key_col.MakeView());
        }
    }

    DeviceBuffer bits(BitmaskWordCount(n) * sizeof(uint64_t), state.device_id);
    uint64_t popcnt = 0ULL;
    const uint64_t *d_in_bits =
        (d_in_bits_or_null != nullptr && !d_in_bits_or_null->Empty())
            ? d_in_bits_or_null->As<uint64_t>()
            : nullptr;
    const int32_t rc = sip_fn(&prog, in_views.empty() ? nullptr : &in_views[0],
                              static_cast<uint32_t>(in_views.size()), n, d_in_bits,
                              sip_entry.bloom, sip_key_col_idx, bits.As<uint64_t>(), &popcnt,
                              state.device_id);
    if (rc == TENZZA_EXPR_OK) {
        sip_entry.applied = true;
        bitmask_out = std::move(bits);
        popcount_out = popcnt;
        state.RecordVariant("expr.e5_jit", "expression_get");
        state.RecordKernelLaunch(1ULL);
        return true;
    }
    if (rc == TENZZA_EXPR_OVERFLOW_OUT_OF_RANGE) {
        throw OutOfRangeException("Overflow in GPU Mode F0 SIP bitmask evaluation");
    }
    return false;
}

void FinalizeLiveSipBitmaskSelection(ExecRuntimeState &state, uint64_t total_rows,
                                     DeviceBuffer &&direct_bits, uint64_t popcnt_surv,
                                     bool skip_select_nonzero, bool allow_varchar_lazy_mask,
                                     bool defer_select_nonzero_for_lazy_mask,
                                     uint64_t lazy_varchar_min_rows, bool &has_selection_out,
                                     DeviceBuffer &d_surv_ids_out, uint64_t &surviving_out,
                                     DeviceColumn *pred_out_or_null,
                                     DeviceBuffer *bitmask_out_or_null) {
    if (skip_select_nonzero && bitmask_out_or_null != nullptr) {
        has_selection_out = true;
        surviving_out = popcnt_surv;
        d_surv_ids_out.Reset();
        *bitmask_out_or_null = std::move(direct_bits);
        return;
    }
    if (popcnt_surv == 0ULL) {
        has_selection_out = true;
        surviving_out = 0ULL;
        d_surv_ids_out.Reset();
        if (pred_out_or_null != nullptr) {
            *pred_out_or_null = DeviceColumn();
        }
        return;
    }
    if (popcnt_surv == total_rows) {
        has_selection_out = false;
        surviving_out = total_rows;
        d_surv_ids_out.Reset();
        return;
    }
    if (defer_select_nonzero_for_lazy_mask && bitmask_out_or_null != nullptr &&
        (popcnt_surv > total_rows / 16ULL ||
         (allow_varchar_lazy_mask && popcnt_surv > lazy_varchar_min_rows))) {
        has_selection_out = true;
        surviving_out = popcnt_surv;
        d_surv_ids_out.Reset();
        *bitmask_out_or_null = std::move(direct_bits);
        return;
    }
    d_surv_ids_out.Allocate(popcnt_surv * sizeof(uint32_t), state.device_id);
    uint64_t final_surv = 0ULL;
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    CheckPrimStatus(papi.select_nonzero(nullptr, direct_bits.As<uint64_t>(), total_rows,
                                       d_surv_ids_out.As<uint32_t>(), &final_surv,
                                       state.device_id),
                   "StoreScanLiveSipModeF0:select_nonzero");
    state.RecordKernelLaunch(1ULL);
    has_selection_out = (final_surv < total_rows);
    surviving_out = final_surv;
    if (bitmask_out_or_null != nullptr) {
        *bitmask_out_or_null = std::move(direct_bits);
    }
}

} // namespace tenzza
} // namespace duckdb
