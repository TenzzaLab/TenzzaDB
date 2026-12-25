// SPDX-License-Identifier: Apache-2.0
// Hardware-parameterized Join Runtime Breaker AQE (post-breaker side-swap, J1/J2/J3
// variant selection, runtime SIP Bloom gating) and Live SIP Bloom Pushdown Producer/Consumer
// helpers (strict -std=c++11; ZERO optimizer/ includes; ZERO SC-07 tier-flag tokens).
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

enum class RuntimeJoinSideForce : int8_t {
    AUTO = 0, FORCE_LHS_BUILD = 1, FORCE_RHS_BUILD = 2
};
bool IsPipelineBreakerJoinChild(const ExecNode *child);
uint64_t EffectiveObservedRows(const DeviceTable &t);
uint32_t EstimateObservedRowBytes(const DeviceTable &t);
bool ShouldSwapInnerSidesAtRuntime(const GpuHardwareCostProfile &hw, const DeviceTable &lhs, const DeviceTable &rhs, JoinType join_type,
                                   RuntimeJoinSideForce forced_side = RuntimeJoinSideForce::AUTO, uint32_t num_keys = 1u);
int32_t SelectJoinVariantAtRuntimeBreaker(const GpuHardwareCostProfile &hw, uint64_t build_rows,
                                          uint32_t build_row_bytes, uint64_t probe_rows, uint32_t probe_row_bytes,
                                          uint32_t num_keys, bool is_breaker, TenzzaJoinKind join_type);
bool ShouldEnableRuntimeSipBloom(const GpuHardwareCostProfile &hw, uint64_t build_rows, uint64_t eff_probe_rows);
bool ExceedsHardwareL2JoinBuildThreshold(const GpuHardwareCostProfile &hw, uint64_t build_rows, uint32_t num_keys = 1u);
bool IsScalarFixedSipKeyDType(TenzzaDType dt);
bool TraceScalarProbeKeyToScanBinding(const ExecNode *probe_root, const Expression &probe_key_expr,
                                      ColumnBinding &scan_binding_out, bool allow_group_by_agg = false, const DagCteCache *dag_cache = nullptr);
class ScopedActiveSipBloomGuard {
public:
    ScopedActiveSipBloomGuard() : stack_(nullptr), index_(0u), active_(false) {}
    ~ScopedActiveSipBloomGuard() { Pop(); }
    void Push(std::vector<ActiveSipBloomBinding> &stack, const ActiveSipBloomBinding &binding) {
        Pop(); stack_ = &stack; index_ = stack.size(); stack.push_back(binding); active_ = true;
    }
    bool WasApplied() const { return active_ && stack_ != nullptr && index_ < stack_->size() && (*stack_)[index_].applied; }
    void Pop() {
        if (active_ && stack_ != nullptr && index_ < stack_->size()) stack_->erase(stack_->begin() + static_cast<std::ptrdiff_t>(index_));
        stack_ = nullptr; index_ = 0u; active_ = false;
    }
private:
    ScopedActiveSipBloomGuard(const ScopedActiveSipBloomGuard &); ScopedActiveSipBloomGuard &operator=(const ScopedActiveSipBloomGuard &);
    std::vector<ActiveSipBloomBinding> *stack_; size_t index_; bool active_;
};
bool TryEvalBitmaskWithLiveSipOnGpu(ExecRuntimeState &state, const DeviceTable &filter_table,
                                    const vector<unique_ptr<Expression>> &preds, const DeviceColumn &sip_key_col,
                                    ActiveSipBloomBinding &sip_entry, ExprLoweringSite site,
                                    const DeviceBuffer *d_in_bits_or_null, DeviceBuffer &bitmask_out, uint64_t &popcount_out);
void FinalizeLiveSipBitmaskSelection(ExecRuntimeState &state, uint64_t total_rows, DeviceBuffer &&direct_bits, uint64_t popcnt_surv,
                                     bool skip_select_nonzero, bool allow_varchar_lazy_mask, bool defer_select_nonzero_for_lazy_mask,
                                     uint64_t lazy_varchar_min_rows, bool &has_selection_out, DeviceBuffer &d_surv_ids_out, uint64_t &surviving_out,
                                     DeviceColumn *pred_out_or_null, DeviceBuffer *bitmask_out_or_null);
} // namespace tenzza
} // namespace duckdb
