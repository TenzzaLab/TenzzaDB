// SPDX-License-Identifier: Apache-2.0
// Strangler Fig GPU Pipeline Executor with:
//   - Per-query `PipelineStreamContext` (2..3 stream ring; zero default-stream stalls)
//   - Per-query `PipelineBufferRegistry` (ref-counted intermediate buffers + multi-slot sync
//     + 0-leak abort drain)
//   - Phase-4 multi-GPU ready `GpuSource` / `GpuOperator` / `GpuSink` interfaces
//   - Single isolated `LegacyExecNodeStageAdapter` hook (retired when operator migration finishes)
//   - Fail-fast 0-leak `GpuVramBudgetExceeded` (reused from `common/error_and_cancel.hpp`)
// Strict -std=c++11; ZERO includes of optimizer/; ZERO global mutable statics.
#pragma once

#include "abi/column_bridge.hpp"
#include "abi/primitives_loader.hpp"
#include "common/error_and_cancel.hpp"
#include "common/telemetry_and_profile.hpp"
#include "executor/aqe_runtime.hpp"
#include "executor/explain_analyze.hpp"
#include "executor/fragment_executor.hpp"
#include "executor/gpu_morsel.hpp"
#include "plan/exec_ir.hpp"
#include "plan/pipeline_ir.hpp"
#include "tenzza_execution_mode.hpp"

#include "duckdb/common/types/column/column_data_collection.hpp"
#include "duckdb/execution/execution_context.hpp"

#include <climits>
#include <cstdint>
#include <functional>
#include <string>
#include <unordered_map>
#include <vector>

namespace duckdb {
namespace tenzza {

class TenzzaClientContextState;

// Per-query RAII stream ring owning 2..3 asynchronous compute streams on `device_id`.
// Gracefully degrades to a no-op when `libtenzza_engine` is not loaded (CPU-only tests).
class PipelineStreamContext {
public:
    explicit PipelineStreamContext(DeviceId device_id = kDefaultDeviceId,
                                   uint32_t num_streams = 2u,
                                   uint64_t external_cancel_token = 0ULL);
    ~PipelineStreamContext();

    PipelineStreamContext(const PipelineStreamContext &) = delete;
    PipelineStreamContext &operator=(const PipelineStreamContext &) = delete;

    DeviceId GetDeviceId() const { return device_id_; }
    uint32_t NumStreams() const { return num_streams_; }
    uint64_t RingHandle() const { return stream_ring_handle_; }
    uint64_t CancelTokenHandle() const { return cancel_token_handle_; }
    bool HasActiveRing() const { return stream_ring_handle_ != 0ULL; }

    TenzzaStream GetStream(uint32_t slot) const;
    void SyncSlot(uint32_t slot) const;
    void SyncAll() const;
    void SyncAllNoThrow() const noexcept;

private:
    DeviceId device_id_;
    uint32_t num_streams_;
    uint64_t stream_ring_handle_;
    uint64_t cancel_token_handle_;
    bool owns_cancel_token_;
};

// Per-query reference-counted registry of materialized intermediate/CTE/Delim GPU buffers.
// Tracks all producer/consumer stream slots that touched each buffer, synchronizes every
// touched slot prior to freeing VRAM when `remaining_consumers` reaches 0, and drains all
// entries cleanly on `GpuVramBudgetExceeded` or cancellation (0-leak guarantee).
class PipelineBufferRegistry {
public:
    static const uint32_t kAnyStreamSlot = 0xFFFFFFFFu;

    struct Entry {
        DeviceTable table;
        std::vector<StreamScopedDeviceBuf> owned_bufs;
        uint32_t remaining_consumers;
        DeviceId device_id;
        uint32_t last_stream_slot;
        uint32_t touched_stream_mask;
        uint64_t approx_bytes;

        Entry()
            : table(),
              remaining_consumers(0u),
              device_id(kDefaultDeviceId),
              last_stream_slot(0u),
              touched_stream_mask(0u),
              approx_bytes(0ULL) {}

        Entry(Entry &&other) noexcept
            : table(std::move(other.table)),
              owned_bufs(std::move(other.owned_bufs)),
              remaining_consumers(other.remaining_consumers),
              device_id(other.device_id),
              last_stream_slot(other.last_stream_slot),
              touched_stream_mask(other.touched_stream_mask),
              approx_bytes(other.approx_bytes) {
            other.remaining_consumers = 0u;
            other.touched_stream_mask = 0u;
            other.approx_bytes = 0ULL;
        }

        Entry &operator=(Entry &&other) noexcept {
            if (this != &other) {
                // Move-assign `owned_bufs` BEFORE `table` so stream-scoped RAII buffers
                // synchronize their bound slots before tearing down DeviceTable memory.
                owned_bufs = std::move(other.owned_bufs);
                table = std::move(other.table);
                remaining_consumers = other.remaining_consumers;
                device_id = other.device_id;
                last_stream_slot = other.last_stream_slot;
                touched_stream_mask = other.touched_stream_mask;
                approx_bytes = other.approx_bytes;
                other.remaining_consumers = 0u;
                other.touched_stream_mask = 0u;
                other.approx_bytes = 0ULL;
            }
            return *this;
        }

        Entry(const Entry &) = delete;
        Entry &operator=(const Entry &) = delete;
    };

    PipelineBufferRegistry() {}
    ~PipelineBufferRegistry() {}

    PipelineBufferRegistry(const PipelineBufferRegistry &) = delete;
    PipelineBufferRegistry &operator=(const PipelineBufferRegistry &) = delete;

    // Publishes a stage output buffer with exact `consumer_ref_count`.
    // If `buffer_id` already exists, safely synchronizes its touched stream slots and
    // releases it first (even when `consumer_ref_count == 0`).
    void Publish(uint32_t buffer_id,
                 DeviceTable &&table,
                 std::vector<StreamScopedDeviceBuf> &&owned_bufs,
                 uint32_t consumer_ref_count,
                 DeviceId device_id,
                 uint32_t stream_slot,
                 uint64_t approx_bytes = 0ULL,
                 const PipelineStreamContext *stream_ctx_opt = nullptr);

    const Entry *AcquireReadOnly(uint32_t buffer_id) const;
    bool HasBuffer(uint32_t buffer_id) const;
    uint32_t RemainingConsumers(uint32_t buffer_id) const;
    uint32_t TouchedStreamMask(uint32_t buffer_id) const;
    size_t LiveBufferCount() const { return entries_.size(); }
    uint64_t LiveApproxBytes() const;

    // Records `consumer_stream_slot` in `touched_stream_mask` (or all slots when
    // `consumer_stream_slot == kAnyStreamSlot`), decrements `remaining_consumers`, and
    // syncs EVERY touched slot before freeing VRAM when `remaining_consumers` hits 0.
    // Returns true iff the buffer was freed.
    bool ReleaseConsumer(uint32_t buffer_id,
                         const PipelineStreamContext &stream_ctx,
                         uint32_t consumer_stream_slot = kAnyStreamSlot);

    // Synchronizes this query's stream ring and frees EVERY registered buffer (0-leak).
    void DrainAllOnAbort(const PipelineStreamContext &stream_ctx) noexcept;

private:
    static void SyncTouchedMask(uint32_t mask, const PipelineStreamContext &stream_ctx);

    std::unordered_map<uint32_t, Entry> entries_;
};

// Phase-4 multi-GPU ready streaming pipeline operator interfaces.
class GpuSource {
public:
    virtual ~GpuSource() {}
    virtual bool NextMorsel(DeviceId device_id,
                            TenzzaStream stream,
                            uint32_t stream_slot,
                            uint64_t target_morsel_rows,
                            GpuMorsel &morsel_out) = 0;
};

class GpuOperator {
public:
    virtual ~GpuOperator() {}
    virtual void ProcessMorsel(DeviceId device_id,
                               TenzzaStream stream,
                               uint32_t stream_slot,
                               GpuMorsel &in_out_morsel) = 0;
};

class GpuSink {
public:
    virtual ~GpuSink() {}
    virtual void ConsumeMorsel(DeviceId device_id,
                               TenzzaStream stream,
                               uint32_t stream_slot,
                               GpuMorsel &&morsel) = 0;
    virtual void Finalize(DeviceId device_id,
                          TenzzaStream stream,
                          PipelineBufferRegistry &registry) = 0;
};

// Single isolated Strangler Fig adapter delegating unmigrated ExecNode trees to
// `ExecuteExecTreeOnGpu` (scheduled for removal once all operator families migrate).
typedef std::function<void(ExecutionContext &,
                           const ExecNode &,
                           const std::string &,
                           DeviceId,
                           ColumnDataCollection &,
                           ExecutionStats &,
                           TenzzaClientContextState *)>
    LegacyStageExecCallback;

class LegacyExecNodeStageAdapter {
public:
    static void Execute(ExecutionContext &exec_ctx,
                        const ExecNode &root,
                        const std::string &forced_variant,
                        DeviceId device_id,
                        ColumnDataCollection &out_collection,
                        ExecutionStats &stats_out,
                        TenzzaClientContextState *hook_state,
                        const LegacyStageExecCallback *override_cb_opt = nullptr);
};

struct GpuPipelineExecOutcome {
    bool executed_on_gpu;
    bool cpu_fallback_requested;
    std::string host_fallback_reason;
    uint32_t stages_scheduled;
    uint32_t breakers_evaluated;
    std::vector<AqeTriggerRecord> aqe_triggers;

    GpuPipelineExecOutcome()
        : executed_on_gpu(false),
          cpu_fallback_requested(false),
          stages_scheduled(0u),
          breakers_evaluated(0u) {}
};

class GpuPipelineExecutor {
public:
    static GpuPipelineExecOutcome Execute(
        ExecutionContext &exec_ctx,
        const GpuPipelineGraph &graph,
        const ExecNode *legacy_root_opt,
        TenzzaExecutionMode exec_mode,
        DeviceId device_id,
        ColumnDataCollection &out_collection,
        ExecutionStats &stats_out,
        TenzzaClientContextState *hook_state,
        GpuProfileCollector *profile_opt = nullptr,
        const LegacyStageExecCallback *legacy_override_opt = nullptr);
};

} // namespace tenzza
} // namespace duckdb
