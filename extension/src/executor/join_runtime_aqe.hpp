// SPDX-License-Identifier: Apache-2.0
// Hardware-parameterized Join Runtime Breaker AQE (post-breaker side-swap, J1/J2/J3
// variant selection, runtime SIP Bloom gating) and Live SIP Bloom Pushdown Producer/Consumer
// helpers (strict -std=c++11).
#pragma once

#include "abi/column_bridge.hpp"
#include "executor/expr_eval.hpp"
#include "executor/fragment_executor.hpp"
#include "planner/gpu_cost_model.hpp"
#include "tenzza_join_api.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace duckdb {
namespace tenzza {

// Explicit runtime build-side pin when a caller-supplied SIP Bloom or structural
// constraint fixes the join build side.
enum class RuntimeJoinSideForce : int8_t {
    AUTO = 0,
    FORCE_LHS_BUILD = 1,
    FORCE_RHS_BUILD = 2
};

// Returns true iff `child` (after peeling PROJECTION / FILTER wrappers) originates from
// a pipeline breaker operator (or carries `opt_is_pipeline_breaker`).
bool IsPipelineBreakerJoinChild(const ExecNode *child);

// Returns actual surviving row count observed at runtime (respecting lazy filter bitmasks).
uint64_t EffectiveObservedRows(const DeviceTable &t);

// Estimates observed per-row byte width (fixed dtype widths + 16 B per VARCHAR/dict/nested col).
uint32_t EstimateObservedRowBytes(const DeviceTable &t);

// Dynamically decides whether to swap build & probe sides for INNER / CROSS joins using
// actual observed surviving rows, row widths, and hardware-grounded GPU join cost.
// Returns true iff LHS should become the build side (and RHS the probe side).
bool ShouldSwapInnerSidesAtRuntime(const GpuHardwareCostProfile &hw,
                                   const DeviceTable &lhs,
                                   const DeviceTable &rhs,
                                   JoinType join_type,
                                   RuntimeJoinSideForce forced_side = RuntimeJoinSideForce::AUTO,
                                   uint32_t num_keys = 1u);

// Selects Core GPU hash-join variant (J1 / J2 / J3 / AUTO) at runtime using actual
// observed build/probe cardinalities and device SMEM/L2 profile:
//   - Keeps TENZZA_JOIN_VARIANT_AUTO for SEMI / ANTI / MARK (preserving deduplicated hash-set).
//   - Selects J1 SMEM Broadcast when build_rows <= 4096 and slots fit device SMEM.
//   - Selects J3 Radix Partitioned when build HT > 2 * L2 AND probe_rows >= max(build/4, 64K).
//   - Selects J2 Chained Probe otherwise (avoiding J3 overhead on tiny post-breaker probes).
int32_t SelectJoinVariantAtRuntimeBreaker(const GpuHardwareCostProfile &hw,
                                          uint64_t build_rows,
                                          uint32_t build_row_bytes,
                                          uint64_t probe_rows,
                                          uint32_t probe_row_bytes,
                                          uint32_t num_keys,
                                          bool is_breaker,
                                          TenzzaJoinKind join_type);

// Evaluates hardware-grounded SIP Bloom pushdown benefit on actual observed row counts.
bool ShouldEnableRuntimeSipBloom(const GpuHardwareCostProfile &hw,
                                 uint64_t build_rows,
                                 uint64_t eff_probe_rows);

// Returns true iff `build_rows` hash-table working set exceeds 2x device L2 cache.
bool ExceedsHardwareL2JoinBuildThreshold(const GpuHardwareCostProfile &hw,
                                         uint64_t build_rows,
                                         uint32_t num_keys = 1u);

// Returns true iff `dt` is a scalar fixed-width dtype eligible for Mode F0 E5 SIP Bloom fusion.
bool IsScalarFixedSipKeyDType(TenzzaDType dt);

// Traces a bare probe-side join key expression through commuting operators
// (PROJECTION* / FILTER*, and optionally non-grouping-set AGGREGATE on a GROUP BY key)
// down to a leaf SEQ_SCAN / DIRECT_STORAGE_SCAN output ColumnBinding.
// Rejects non-commuting operators (LIMIT / TOP_N / WINDOW / DISTINCT / CTE_REF / SET_OP / joins)
// and any node registered in `dag_cache`.
bool TraceScalarProbeKeyToScanBinding(const ExecNode *probe_root,
                                      const Expression &probe_key_expr,
                                      ColumnBinding &scan_binding_out,
                                      bool allow_group_by_agg = false,
                                      const DagCteCache *dag_cache = nullptr);

// RAII guard pushing a live Join SIP Bloom binding onto `state.active_sip_blooms` for the
// duration of probe-subtree execution and popping it cleanly on scope exit.
class ScopedActiveSipBloomGuard {
public:
    ScopedActiveSipBloomGuard() : stack_(nullptr), index_(0u), active_(false) {}
    ~ScopedActiveSipBloomGuard() { Pop(); }

    void Push(std::vector<ActiveSipBloomBinding> &stack, const ActiveSipBloomBinding &binding) {
        Pop();
        stack_ = &stack;
        index_ = stack.size();
        stack.push_back(binding);
        active_ = true;
    }

    bool WasApplied() const {
        return active_ && stack_ != nullptr && index_ < stack_->size() &&
               (*stack_)[index_].applied;
    }

    void Pop() {
        if (active_ && stack_ != nullptr && index_ < stack_->size()) {
            stack_->erase(stack_->begin() + static_cast<std::ptrdiff_t>(index_));
        }
        stack_ = nullptr;
        index_ = 0u;
        active_ = false;
    }

private:
    ScopedActiveSipBloomGuard(const ScopedActiveSipBloomGuard &);
    ScopedActiveSipBloomGuard &operator=(const ScopedActiveSipBloomGuard &);

    std::vector<ActiveSipBloomBinding> *stack_;
    size_t index_;
    bool active_;
};

// Consumer-side single-pass Mode F0 E5 filter + live SIP Bloom bitmask evaluator.
// Resolves `tenzza_expr_eval_bitmask_sip` lazily from libtenzza_engine.so.
// Marks `sip_entry.applied = true` ONLY when `tenzza_expr_eval_bitmask_sip` succeeds (OK).
// Returns false without setting `applied` on TENZZA_EXPR_ERR_UNSUPPORTED or ineligible plans.
bool TryEvalBitmaskWithLiveSipOnGpu(ExecRuntimeState &state,
                                    const DeviceTable &filter_table,
                                    const vector<unique_ptr<Expression>> &preds,
                                    const DeviceColumn &sip_key_col,
                                    ActiveSipBloomBinding &sip_entry,
                                    ExprLoweringSite site,
                                    const DeviceBuffer *d_in_bits_or_null,
                                    DeviceBuffer &bitmask_out,
                                    uint64_t &popcount_out);

// Finalizes a Mode F0 bitmask + popcount into store-scan selection outputs.
void FinalizeLiveSipBitmaskSelection(ExecRuntimeState &state, uint64_t total_rows,
                                     DeviceBuffer &&direct_bits, uint64_t popcnt_surv,
                                     bool skip_select_nonzero, bool allow_varchar_lazy_mask,
                                     bool defer_select_nonzero_for_lazy_mask,
                                     uint64_t lazy_varchar_min_rows, bool &has_selection_out,
                                     DeviceBuffer &d_surv_ids_out, uint64_t &surviving_out,
                                     DeviceColumn *pred_out_or_null,
                                     DeviceBuffer *bitmask_out_or_null);

} // namespace tenzza
} // namespace duckdb
