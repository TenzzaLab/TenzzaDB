// SPDX-License-Identifier: Apache-2.0
// PipelineOperator, PipelineChain, and CallbackPipelineOperator implementations.
// Portable across NVIDIA CUDA and AMD ROCm HIP.

#include "pipeline/pipeline_operator.hpp"
#include "runtime/cancellation.hpp"

#include <utility>

namespace tenzza::pipeline {

bool MorselExecutionContext::IsCancelled() const noexcept {
    if (cancel_token_handle != 0ULL && runtime::IsCancelTokenTriggered(cancel_token_handle)) {
        return true;
    }
    return runtime::IsActiveThreadCancelled();
}

int32_t MorselExecutionContext::CheckCancelled() const noexcept {
    return IsCancelled() ? TENZZA_PRIM_ERR_CANCELLED : TENZZA_PRIM_OK;
}

void MorselBatchState::ResetCounters() noexcept {
    rows_in = 0ULL;
    rows_out = 0ULL;
    bytes_staged = 0ULL;
    bytes_spilled = 0ULL;
    memory_pressure = false;
    spilled = false;
    user_slot_state = nullptr;
    spill_handles.clear();
}

int32_t PipelineOperator::Prepare(int32_t /*device_id*/,
                                  const TenzzaMorselPlan & /*plan*/,
                                  uint64_t /*query_id*/,
                                  uint64_t cancel_token_handle) {
    if (cancel_token_handle != 0ULL && runtime::IsCancelTokenTriggered(cancel_token_handle)) {
        return TENZZA_PRIM_ERR_CANCELLED;
    }
    return TENZZA_PRIM_OK;
}

int32_t PipelineOperator::StageAsyncIoH2D(MorselExecutionContext &ctx,
                                          MorselBatchState & /*state*/) {
    return ctx.CheckCancelled();
}

int32_t PipelineOperator::StageDecode(MorselExecutionContext &ctx,
                                      MorselBatchState & /*state*/) {
    return ctx.CheckCancelled();
}

int32_t PipelineOperator::StageSpill(MorselExecutionContext &ctx,
                                     MorselBatchState & /*state*/) {
    return ctx.CheckCancelled();
}

int32_t PipelineOperator::Finalize(int32_t /*device_id*/, uint64_t cancel_token_handle) {
    if (cancel_token_handle != 0ULL && runtime::IsCancelTokenTriggered(cancel_token_handle)) {
        return TENZZA_PRIM_ERR_CANCELLED;
    }
    return TENZZA_PRIM_OK;
}

void PipelineOperator::ReleaseSlotState(int32_t /*device_id*/, MorselBatchState &state) noexcept {
    state.ResetCounters();
}

PipelineChain::PipelineChain(const char *name) noexcept
    : name_(name != nullptr ? name : "pipeline_chain") {}

void PipelineChain::AddOperator(PipelineOperator *op) {
    if (op != nullptr) {
        ops_.push_back(op);
    }
}

int32_t PipelineChain::Prepare(int32_t device_id,
                               const TenzzaMorselPlan &plan,
                               uint64_t query_id,
                               uint64_t cancel_token_handle) {
    for (PipelineOperator *op : ops_) {
        if (cancel_token_handle != 0ULL && runtime::IsCancelTokenTriggered(cancel_token_handle)) {
            return TENZZA_PRIM_ERR_CANCELLED;
        }
        const int32_t rc = op->Prepare(device_id, plan, query_id, cancel_token_handle);
        if (rc != TENZZA_PRIM_OK) return rc;
    }
    return TENZZA_PRIM_OK;
}

int32_t PipelineChain::StageAsyncIoH2D(MorselExecutionContext &ctx, MorselBatchState &state) {
    for (PipelineOperator *op : ops_) {
        if (ctx.IsCancelled()) return TENZZA_PRIM_ERR_CANCELLED;
        const int32_t rc = op->StageAsyncIoH2D(ctx, state);
        if (rc != TENZZA_PRIM_OK) return rc;
    }
    return TENZZA_PRIM_OK;
}

int32_t PipelineChain::StageDecode(MorselExecutionContext &ctx, MorselBatchState &state) {
    for (PipelineOperator *op : ops_) {
        if (ctx.IsCancelled()) return TENZZA_PRIM_ERR_CANCELLED;
        const int32_t rc = op->StageDecode(ctx, state);
        if (rc != TENZZA_PRIM_OK) return rc;
    }
    return TENZZA_PRIM_OK;
}

int32_t PipelineChain::StageCompute(MorselExecutionContext &ctx, MorselBatchState &state) {
    for (PipelineOperator *op : ops_) {
        if (ctx.IsCancelled()) return TENZZA_PRIM_ERR_CANCELLED;
        const int32_t rc = op->StageCompute(ctx, state);
        if (rc != TENZZA_PRIM_OK) return rc;
    }
    return TENZZA_PRIM_OK;
}

int32_t PipelineChain::StageSpill(MorselExecutionContext &ctx, MorselBatchState &state) {
    for (PipelineOperator *op : ops_) {
        if (ctx.IsCancelled()) return TENZZA_PRIM_ERR_CANCELLED;
        const int32_t rc = op->StageSpill(ctx, state);
        if (rc != TENZZA_PRIM_OK) return rc;
    }
    return TENZZA_PRIM_OK;
}

int32_t PipelineChain::Finalize(int32_t device_id, uint64_t cancel_token_handle) {
    for (PipelineOperator *op : ops_) {
        if (cancel_token_handle != 0ULL && runtime::IsCancelTokenTriggered(cancel_token_handle)) {
            return TENZZA_PRIM_ERR_CANCELLED;
        }
        const int32_t rc = op->Finalize(device_id, cancel_token_handle);
        if (rc != TENZZA_PRIM_OK) return rc;
    }
    return TENZZA_PRIM_OK;
}

void PipelineChain::ReleaseSlotState(int32_t device_id, MorselBatchState &state) noexcept {
    for (auto it = ops_.rbegin(); it != ops_.rend(); ++it) {
        (*it)->ReleaseSlotState(device_id, state);
    }
    state.ResetCounters();
}

CallbackPipelineOperator::CallbackPipelineOperator(Callbacks callbacks)
    : callbacks_(std::move(callbacks)) {
    if (callbacks_.name == nullptr) {
        callbacks_.name = "callback_pipeline_op";
    }
}

int32_t CallbackPipelineOperator::Prepare(int32_t device_id,
                                          const TenzzaMorselPlan &plan,
                                          uint64_t query_id,
                                          uint64_t cancel_token_handle) {
    if (cancel_token_handle != 0ULL && runtime::IsCancelTokenTriggered(cancel_token_handle)) {
        return TENZZA_PRIM_ERR_CANCELLED;
    }
    return callbacks_.on_prepare
               ? callbacks_.on_prepare(device_id, plan, query_id, cancel_token_handle)
               : TENZZA_PRIM_OK;
}

int32_t CallbackPipelineOperator::StageAsyncIoH2D(MorselExecutionContext &ctx,
                                                  MorselBatchState &state) {
    if (ctx.IsCancelled()) return TENZZA_PRIM_ERR_CANCELLED;
    return callbacks_.on_h2d ? callbacks_.on_h2d(ctx, state) : TENZZA_PRIM_OK;
}

int32_t CallbackPipelineOperator::StageDecode(MorselExecutionContext &ctx,
                                              MorselBatchState &state) {
    if (ctx.IsCancelled()) return TENZZA_PRIM_ERR_CANCELLED;
    return callbacks_.on_decode ? callbacks_.on_decode(ctx, state) : TENZZA_PRIM_OK;
}

int32_t CallbackPipelineOperator::StageCompute(MorselExecutionContext &ctx,
                                               MorselBatchState &state) {
    if (ctx.IsCancelled()) return TENZZA_PRIM_ERR_CANCELLED;
    return callbacks_.on_compute ? callbacks_.on_compute(ctx, state) : TENZZA_PRIM_OK;
}

int32_t CallbackPipelineOperator::StageSpill(MorselExecutionContext &ctx,
                                             MorselBatchState &state) {
    if (ctx.IsCancelled()) return TENZZA_PRIM_ERR_CANCELLED;
    return callbacks_.on_spill ? callbacks_.on_spill(ctx, state) : TENZZA_PRIM_OK;
}

int32_t CallbackPipelineOperator::Finalize(int32_t device_id, uint64_t cancel_token_handle) {
    if (cancel_token_handle != 0ULL && runtime::IsCancelTokenTriggered(cancel_token_handle)) {
        return TENZZA_PRIM_ERR_CANCELLED;
    }
    return callbacks_.on_finalize ? callbacks_.on_finalize(device_id, cancel_token_handle)
                                  : TENZZA_PRIM_OK;
}

void CallbackPipelineOperator::ReleaseSlotState(int32_t device_id,
                                                MorselBatchState &state) noexcept {
    if (callbacks_.on_release) {
        callbacks_.on_release(device_id, state);
    }
    state.ResetCounters();
}

} // namespace tenzza::pipeline
