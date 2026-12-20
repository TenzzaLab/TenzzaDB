// SPDX-License-Identifier: Apache-2.0
// Internal C++20 PipelineOperator abstraction coordinating multi-stream overlapped
// AsyncIo/H2D -> Decode -> Compute -> Spill stages with cooperative CancellationToken
// and MemoryArbitrator integration. Portable across NVIDIA CUDA and AMD ROCm HIP.
#pragma once

#include "runtime/gpu_compat.hpp"
#include "tenzza_primitives_api.h"

#include <cstdint>
#include <functional>
#include <vector>

namespace tenzza::runtime {
class MemoryArbitrator;
class HostSpillManager;
} // namespace tenzza::runtime

namespace tenzza::pipeline {

enum class PipelineStage : uint8_t {
    kAsyncIoH2D = 0u,
    kDecode = 1u,
    kCompute = 2u,
    kSpill = 3u,
    kFinalize = 4u
};

struct MorselExecutionContext {
    int32_t device_id = 0;
    uint64_t query_id = 0ULL;
    uint64_t cancel_token_handle = 0ULL;
    const volatile uint32_t *d_cancel_flag = nullptr;
    TenzzaMorselRange range{};
    hipStream_t stream = nullptr;
    runtime::MemoryArbitrator *arbitrator = nullptr;
    runtime::HostSpillManager *spill_manager = nullptr;

    bool IsCancelled() const noexcept;
    int32_t CheckCancelled() const noexcept;
};

struct MorselBatchState {
    uint64_t rows_in = 0ULL;
    uint64_t rows_out = 0ULL;
    uint64_t bytes_staged = 0ULL;
    uint64_t bytes_spilled = 0ULL;
    bool memory_pressure = false;
    bool spilled = false;
    void *user_slot_state = nullptr;
    std::vector<TenzzaSpillHandle> spill_handles;

    void ResetCounters() noexcept;
};

class PipelineOperator {
public:
    virtual ~PipelineOperator() = default;

    virtual const char *Name() const noexcept = 0;

    virtual int32_t Prepare(int32_t device_id,
                            const TenzzaMorselPlan &plan,
                            uint64_t query_id,
                            uint64_t cancel_token_handle);

    virtual int32_t StageAsyncIoH2D(MorselExecutionContext &ctx, MorselBatchState &state);
    virtual int32_t StageDecode(MorselExecutionContext &ctx, MorselBatchState &state);
    virtual int32_t StageCompute(MorselExecutionContext &ctx, MorselBatchState &state) = 0;
    virtual int32_t StageSpill(MorselExecutionContext &ctx, MorselBatchState &state);

    virtual int32_t Finalize(int32_t device_id, uint64_t cancel_token_handle);
    virtual void ReleaseSlotState(int32_t device_id, MorselBatchState &state) noexcept;
};

// Composes a linear chain of PipelineOperator stages with cancellation checkpoints
// between every operator boundary.
class PipelineChain final : public PipelineOperator {
public:
    explicit PipelineChain(const char *name = "pipeline_chain") noexcept;

    void AddOperator(PipelineOperator *op);
    size_t Size() const noexcept { return ops_.size(); }
    bool Empty() const noexcept { return ops_.empty(); }

    const char *Name() const noexcept override { return name_; }

    int32_t Prepare(int32_t device_id,
                    const TenzzaMorselPlan &plan,
                    uint64_t query_id,
                    uint64_t cancel_token_handle) override;
    int32_t StageAsyncIoH2D(MorselExecutionContext &ctx, MorselBatchState &state) override;
    int32_t StageDecode(MorselExecutionContext &ctx, MorselBatchState &state) override;
    int32_t StageCompute(MorselExecutionContext &ctx, MorselBatchState &state) override;
    int32_t StageSpill(MorselExecutionContext &ctx, MorselBatchState &state) override;
    int32_t Finalize(int32_t device_id, uint64_t cancel_token_handle) override;
    void ReleaseSlotState(int32_t device_id, MorselBatchState &state) noexcept override;

private:
    const char *name_;
    std::vector<PipelineOperator *> ops_;
};

// Lightweight callback-driven PipelineOperator adapter for engine-internal callers.
class CallbackPipelineOperator final : public PipelineOperator {
public:
    using StageFn = std::function<int32_t(MorselExecutionContext &, MorselBatchState &)>;
    using PrepareFn =
        std::function<int32_t(int32_t, const TenzzaMorselPlan &, uint64_t, uint64_t)>;
    using FinalizeFn = std::function<int32_t(int32_t, uint64_t)>;
    using ReleaseFn = std::function<void(int32_t, MorselBatchState &)>;

    struct Callbacks {
        const char *name = "callback_pipeline_op";
        PrepareFn on_prepare;
        StageFn on_h2d;
        StageFn on_decode;
        StageFn on_compute;
        StageFn on_spill;
        FinalizeFn on_finalize;
        ReleaseFn on_release;
    };

    explicit CallbackPipelineOperator(Callbacks callbacks);

    const char *Name() const noexcept override { return callbacks_.name; }

    int32_t Prepare(int32_t device_id,
                    const TenzzaMorselPlan &plan,
                    uint64_t query_id,
                    uint64_t cancel_token_handle) override;
    int32_t StageAsyncIoH2D(MorselExecutionContext &ctx, MorselBatchState &state) override;
    int32_t StageDecode(MorselExecutionContext &ctx, MorselBatchState &state) override;
    int32_t StageCompute(MorselExecutionContext &ctx, MorselBatchState &state) override;
    int32_t StageSpill(MorselExecutionContext &ctx, MorselBatchState &state) override;
    int32_t Finalize(int32_t device_id, uint64_t cancel_token_handle) override;
    void ReleaseSlotState(int32_t device_id, MorselBatchState &state) noexcept override;

private:
    Callbacks callbacks_;
};

} // namespace tenzza::pipeline
