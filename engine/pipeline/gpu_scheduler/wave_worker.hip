// SPDX-License-Identifier: Apache-2.0
// GPU-Based Scheduler Pure-C11 Exports (7 symbols) & Handle Lifecycle Registry.
// Delegates `exec_scan_agg`, `exec_sip_probe`, and `exec_spill_agg` into dedicated
// wave-worker TUs (`scan_agg_wave.hip`, `sip_probe_wave.hip`, `spill_agg_wave.hip`)
// keeping every TU well below the 1,500 LOC soft cap while retaining `probe`/
// `create`/`destroy`/`stats` with zero idle GPU VRAM at create().
// Portable across NVIDIA CUDA and AMD ROCm HIP.

#include "pipeline/gpu_scheduler/host_io_proxy.hpp"
#include "pipeline/gpu_scheduler/ring_protocol.hpp"
#include "runtime/device_context.hpp"
#include "runtime/gpu_compat.hpp"
#include "runtime/memory_arbitrator.hpp"
#include "runtime/primitives_internal.hpp"
#include "runtime/stream_scoped_buf.hpp"
#include "tenzza_expr_api.h"
#include "tenzza_storage_api.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <unordered_map>

namespace tenzza::pipeline::gpu_sched {

// Defined in scan_agg_wave.hip, sip_probe_wave.hip, and spill_agg_wave.hip.
int32_t RunScanAggWaveSession(int32_t device_id,
                              const TenzzaGpuSchedulerConfig &cfg,
                              HostIoProxy &proxy,
                              hipStream_t s_comp,
                              hipEvent_t wave_ev,
                              const TenzzaGpuSchedScanAggDesc *desc,
                              TenzzaGpuSchedScanAggResult *result_out);

int32_t RunSipProbeWaveSession(int32_t device_id,
                               const TenzzaGpuSchedulerConfig &cfg,
                               HostIoProxy &proxy,
                               hipStream_t s_comp,
                               hipEvent_t wave_ev,
                               const TenzzaGpuSchedSipProbeDesc *desc,
                               TenzzaGpuSchedSipProbeResult *result_out);

int32_t RunSpillAggWaveSession(int32_t device_id,
                               const TenzzaGpuSchedulerConfig &cfg,
                               HostIoProxy &proxy,
                               hipStream_t s_comp,
                               hipEvent_t wave_ev,
                               const TenzzaGpuSchedSpillAggDesc *desc,
                               TenzzaGpuSchedSpillAggResult *result_out);

namespace {

struct SchedulerInstance {
    int32_t device_id = 0;
    TenzzaGpuSchedulerConfig cfg{};
    HostIoProxy proxy;
    hipStream_t s_comp = nullptr;
    hipEvent_t wave_ev = nullptr;
    std::mutex exec_mu;
    std::mutex stats_mu;
    TenzzaGpuSchedulerStats last_stats{};

    ~SchedulerInstance() {
        proxy.Shutdown();
        tenzza::runtime::ScopedFenceDeviceGuard dev_guard(device_id);
        if (wave_ev != nullptr) {
            (void)hipEventDestroy(wave_ev);
            wave_ev = nullptr;
        }
        if (s_comp != nullptr) {
            tenzza::runtime::SyncStreamOnDevice(device_id, s_comp);
            (void)hipStreamDestroy(s_comp);
            s_comp = nullptr;
        }
    }
};

struct SchedulerRegistry {
    std::mutex mu;
    std::atomic<uint64_t> next_handle{1ULL};
    std::unordered_map<uint64_t, std::shared_ptr<SchedulerInstance>> instances;
};

SchedulerRegistry &GetSchedulerRegistry() {
    static auto *reg = new SchedulerRegistry();
    return *reg;
}

std::shared_ptr<SchedulerInstance> LookupScheduler(uint64_t handle) {
    if (handle == 0ULL) return nullptr;
    auto &reg = GetSchedulerRegistry();
    std::lock_guard<std::mutex> lk(reg.mu);
    auto it = reg.instances.find(handle);
    return (it == reg.instances.end()) ? nullptr : it->second;
}

} // namespace

} // namespace tenzza::pipeline::gpu_sched

// ============================================================================
// Pure-C11 GPU-Based Scheduler Exports (7 symbols)
// ============================================================================

extern "C" {

TENZZA_INTERNAL_EXPORT int32_t tenzza_gpu_scheduler_probe(int32_t device_id,
                                                          TenzzaGpuSchedulerCaps *caps_out) {
    using namespace tenzza::pipeline::gpu_sched;
    using namespace tenzza::runtime::prim_core;
    if (caps_out == nullptr) return TENZZA_PRIM_ERR_INVALID_ARG;
    std::memset(caps_out, 0, sizeof(*caps_out));
    if (ValidateDeviceFast(device_id, false) != TENZZA_PRIM_OK) {
        return TENZZA_PRIM_ERR_INVALID_ARG;
    }

    int can_map = 0;
    if (hipDeviceGetAttribute(&can_map, hipDeviceAttributeCanMapHostMemory, device_id) != hipSuccess) {
        (void)hipGetLastError();
        can_map = 0;
    }
    const auto &prof = tenzza::runtime::hw::GetGpuDeviceProfile(device_id);
    const bool uring_ok = HostIoProxy::ProbeIoUring();
    const bool gds_ok = HostIoProxy::ProbeGds(device_id);

    caps_out->abi_version = TENZZA_PRIMITIVES_ABI_VERSION;
    caps_out->mapped_ring_ok = (can_map != 0) ? 1u : 0u;
    caps_out->io_uring_ok = uring_ok ? 1u : 0u;
    caps_out->uma_zero_dma = prof.unified_memory;
    caps_out->gds_ok = gds_ok ? 1u : 0u;
    caps_out->available = caps_out->mapped_ring_ok;
    caps_out->transport_kind = gds_ok
                                   ? TENZZA_GPUSCHED_TRANSPORT_GDS
                                   : (uring_ok ? TENZZA_GPUSCHED_TRANSPORT_IO_URING
                                               : TENZZA_GPUSCHED_TRANSPORT_PREAD);

    const uint64_t eff_free = tenzza::runtime::QueryEffectiveFreeVramBytes(device_id);
    uint64_t rec_pool = eff_free / 4ULL;
    if (rec_pool < (32ULL << 20)) rec_pool = std::min<uint64_t>(eff_free, 32ULL << 20);
    if (rec_pool > (512ULL << 20)) rec_pool = 512ULL << 20;
    caps_out->recommended_pool_bytes = rec_pool;
    return TENZZA_PRIM_OK;
}

TENZZA_INTERNAL_EXPORT int32_t tenzza_gpu_scheduler_create(int32_t device_id,
                                                           const TenzzaGpuSchedulerConfig *cfg,
                                                           uint64_t *handle_out) {
    using namespace tenzza::pipeline::gpu_sched;
    using namespace tenzza::runtime::prim_core;
    if (handle_out == nullptr) return TENZZA_PRIM_ERR_INVALID_ARG;
    *handle_out = 0ULL;
    if (ValidateDevice(device_id) != TENZZA_PRIM_OK) {
        return TENZZA_PRIM_ERR_INVALID_ARG;
    }

    TenzzaGpuSchedulerConfig eff_cfg{};
    if (cfg != nullptr) {
        eff_cfg = *cfg;
    } else {
        eff_cfg.sq_ring_capacity = kDefaultSqRingCapacity;
        eff_cfg.wave_budget_ms = kDefaultWaveBudgetMs;
        eff_cfg.max_in_flight_ios = kDefaultMaxInFlightIos;
        eff_cfg.enable_coalescing = 1u;
        eff_cfg.prefer_o_direct = 1u;
    }
    if (eff_cfg.wave_budget_ms == 0u) eff_cfg.wave_budget_ms = kDefaultWaveBudgetMs;
    if (eff_cfg.sq_ring_capacity == 0u) eff_cfg.sq_ring_capacity = kDefaultSqRingCapacity;
    if (eff_cfg.max_in_flight_ios == 0u) eff_cfg.max_in_flight_ios = kDefaultMaxInFlightIos;

    auto inst = std::make_shared<SchedulerInstance>();
    inst->device_id = device_id;
    inst->cfg = eff_cfg;

    tenzza::runtime::ScopedFenceDeviceGuard dev_guard(device_id);
    if (!dev_guard.ok) return TENZZA_PRIM_ERR_INVALID_ARG;

    if (hipStreamCreateWithFlags(&inst->s_comp, hipStreamNonBlocking) != hipSuccess ||
        inst->s_comp == nullptr ||
        hipEventCreateWithFlags(&inst->wave_ev, hipEventDisableTiming) != hipSuccess ||
        inst->wave_ev == nullptr) {
        (void)hipGetLastError();
        return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
    }

    // Allocates ONLY tiny (<256 KiB) host-mapped ring & proxy thread; 0 bytes GPU VRAM!
    const int32_t prc = inst->proxy.Init(device_id, eff_cfg);
    if (prc != TENZZA_PRIM_OK) return prc;

    inst->last_stats.transport_kind = inst->proxy.TransportKind();

    auto &reg = GetSchedulerRegistry();
    const uint64_t h = reg.next_handle.fetch_add(1ULL, std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> lk(reg.mu);
        reg.instances[h] = std::move(inst);
    }
    *handle_out = h;
    return TENZZA_PRIM_OK;
}

TENZZA_INTERNAL_EXPORT int32_t tenzza_gpu_scheduler_destroy(uint64_t handle) {
    using namespace tenzza::pipeline::gpu_sched;
    if (handle == 0ULL) return TENZZA_PRIM_OK;
    auto &reg = GetSchedulerRegistry();
    std::shared_ptr<SchedulerInstance> inst;
    {
        std::lock_guard<std::mutex> lk(reg.mu);
        auto it = reg.instances.find(handle);
        if (it == reg.instances.end()) return TENZZA_PRIM_OK;
        inst = std::move(it->second);
        reg.instances.erase(it);
    }
    inst.reset();
    return TENZZA_PRIM_OK;
}

TENZZA_INTERNAL_EXPORT int32_t tenzza_gpu_scheduler_stats(uint64_t handle,
                                                          TenzzaGpuSchedulerStats *stats_out) {
    using namespace tenzza::pipeline::gpu_sched;
    if (stats_out == nullptr) return TENZZA_PRIM_ERR_INVALID_ARG;
    auto inst = LookupScheduler(handle);
    if (!inst) return TENZZA_PRIM_ERR_INVALID_ARG;
    std::lock_guard<std::mutex> lk(inst->stats_mu);
    *stats_out = inst->last_stats;
    return TENZZA_PRIM_OK;
}

TENZZA_INTERNAL_EXPORT int32_t tenzza_gpu_scheduler_exec_sip_probe(
    uint64_t handle,
    const TenzzaGpuSchedSipProbeDesc *desc,
    TenzzaGpuSchedSipProbeResult *result_out) {
    using namespace tenzza::pipeline::gpu_sched;
    if (desc == nullptr || result_out == nullptr) return TENZZA_PRIM_ERR_INVALID_ARG;
    std::memset(result_out, 0, sizeof(*result_out));

    auto inst = LookupScheduler(handle);
    if (!inst) {
        result_out->status = TENZZA_PRIM_ERR_INVALID_ARG;
        return TENZZA_PRIM_ERR_INVALID_ARG;
    }

    std::lock_guard<std::mutex> exec_lk(inst->exec_mu);
    const int32_t rc = RunSipProbeWaveSession(inst->device_id, inst->cfg, inst->proxy, inst->s_comp,
                                              inst->wave_ev, desc, result_out);
    if (result_out->stats.waves_executed > 0ULL || result_out->stats.io_error_count > 0u) {
        std::lock_guard<std::mutex> slk(inst->stats_mu);
        inst->last_stats = result_out->stats;
    }
    return rc;
}

TENZZA_INTERNAL_EXPORT int32_t tenzza_gpu_scheduler_exec_spill_agg(
    uint64_t handle,
    const TenzzaGpuSchedSpillAggDesc *desc,
    TenzzaGpuSchedSpillAggResult *result_out) {
    using namespace tenzza::pipeline::gpu_sched;
    if (desc == nullptr || result_out == nullptr) return TENZZA_PRIM_ERR_INVALID_ARG;
    std::memset(result_out, 0, sizeof(*result_out));

    auto inst = LookupScheduler(handle);
    if (!inst) {
        result_out->status = TENZZA_PRIM_ERR_INVALID_ARG;
        return TENZZA_PRIM_ERR_INVALID_ARG;
    }

    std::lock_guard<std::mutex> exec_lk(inst->exec_mu);
    const int32_t rc = RunSpillAggWaveSession(inst->device_id, inst->cfg, inst->proxy, inst->s_comp,
                                              inst->wave_ev, desc, result_out);
    if (result_out->stats.waves_executed > 0ULL || result_out->stats.io_error_count > 0u) {
        std::lock_guard<std::mutex> slk(inst->stats_mu);
        inst->last_stats = result_out->stats;
    }
    return rc;
}

TENZZA_INTERNAL_EXPORT int32_t tenzza_gpu_scheduler_exec_scan_agg(
    uint64_t handle,
    const TenzzaGpuSchedScanAggDesc *desc,
    TenzzaGpuSchedScanAggResult *result_out) {
    using namespace tenzza::pipeline::gpu_sched;
    if (desc == nullptr || result_out == nullptr) return TENZZA_PRIM_ERR_INVALID_ARG;
    std::memset(result_out, 0, sizeof(*result_out));

    auto inst = LookupScheduler(handle);
    if (!inst) {
        result_out->status = TENZZA_PRIM_ERR_INVALID_ARG;
        return TENZZA_PRIM_ERR_INVALID_ARG;
    }

    std::lock_guard<std::mutex> exec_lk(inst->exec_mu);
    const int32_t rc = RunScanAggWaveSession(inst->device_id, inst->cfg, inst->proxy, inst->s_comp,
                                             inst->wave_ev, desc, result_out);
    if (result_out->stats.waves_executed > 0ULL || result_out->stats.io_error_count > 0u) {
        std::lock_guard<std::mutex> slk(inst->stats_mu);
        inst->last_stats = result_out->stats;
    }
    return rc;
}

// ============================================================================
// Phase 4 Additive Pure-C11 Fail-Closed Stubs (8 symbols; 191 -> 199 lockstep)
// Non-scheduler stubs are relocated into their owning runtime/storage/expr TUs
// in follow-up wiring while preserving exact 199-export ABI parity here.
// ============================================================================

TENZZA_INTERNAL_EXPORT int32_t tenzza_gpu_scheduler_exec_stage(
    uint64_t handle,
    const TenzzaGpuSchedulerStageReq *req,
    TenzzaGpuSchedulerStageResult *out) {
    if (out != nullptr) {
        std::memset(out, 0, sizeof(*out));
        out->struct_size = static_cast<uint32_t>(sizeof(*out));
    }
    if (req == nullptr || out == nullptr) {
        if (out != nullptr) out->status = TENZZA_PRIM_ERR_INVALID_ARG;
        return TENZZA_PRIM_ERR_INVALID_ARG;
    }
    (void)handle;
    out->status = TENZZA_PRIM_ERR_UNSUPPORTED;
    return TENZZA_PRIM_ERR_UNSUPPORTED;
}

TENZZA_INTERNAL_EXPORT int32_t tenzza_device_wrap_host_uma(void *host_ptr,
                                                           uint64_t bytes,
                                                           int32_t device_id,
                                                           void **d_ptr_out) {
    if (d_ptr_out != nullptr) *d_ptr_out = nullptr;
    if (host_ptr == nullptr || d_ptr_out == nullptr || bytes == 0ULL) {
        return TENZZA_PRIM_ERR_INVALID_ARG;
    }
    (void)device_id;
    return TENZZA_PRIM_ERR_UNSUPPORTED;
}

TENZZA_INTERNAL_EXPORT int32_t tenzza_storage_begin_rg_ingest(
    const TenzzaStorageRgIngestBeginDesc *desc,
    uint64_t *ingest_handle_out) {
    if (ingest_handle_out != nullptr) *ingest_handle_out = 0ULL;
    if (desc == nullptr || ingest_handle_out == nullptr) {
        return TENZZA_ERR_INVALID_ARG;
    }
    return TENZZA_ERR_UNSUPPORTED;
}

TENZZA_INTERNAL_EXPORT int32_t tenzza_storage_publish_rg_chunk(
    uint64_t ingest_handle,
    const TenzzaStorageRgChunkPublishDesc *chunk) {
    if (ingest_handle == 0ULL || chunk == nullptr) {
        return TENZZA_ERR_INVALID_ARG;
    }
    return TENZZA_ERR_UNSUPPORTED;
}

TENZZA_INTERNAL_EXPORT int32_t tenzza_storage_commit_rg_ingest(
    uint64_t ingest_handle,
    uint8_t commit_flag,
    TenzzaStorageRgIngestCommitResult *result_out) {
    if (result_out != nullptr) {
        std::memset(result_out, 0, sizeof(*result_out));
        result_out->struct_size = static_cast<uint32_t>(sizeof(*result_out));
    }
    (void)commit_flag;
    if (ingest_handle == 0ULL || result_out == nullptr) {
        if (result_out != nullptr) result_out->status = TENZZA_ERR_INVALID_ARG;
        return TENZZA_ERR_INVALID_ARG;
    }
    result_out->status = TENZZA_ERR_UNSUPPORTED;
    return TENZZA_ERR_UNSUPPORTED;
}

TENZZA_INTERNAL_EXPORT int32_t tenzza_stage_exec_post_agg_topk(
    const TenzzaStagePostAggTopkDesc *desc,
    TenzzaStagePostAggTopkResult *result_out) {
    if (result_out != nullptr) {
        std::memset(result_out, 0, sizeof(*result_out));
        result_out->struct_size = static_cast<uint32_t>(sizeof(*result_out));
    }
    if (desc == nullptr || result_out == nullptr) {
        if (result_out != nullptr) result_out->status = TENZZA_EXPR_ERR_INVALID_ARG;
        return TENZZA_EXPR_ERR_INVALID_ARG;
    }
    result_out->status = TENZZA_EXPR_ERR_UNSUPPORTED;
    return TENZZA_EXPR_ERR_UNSUPPORTED;
}

TENZZA_INTERNAL_EXPORT int32_t tenzza_stage_exec_hash_build(
    const TenzzaStageHashBuildDesc *desc,
    TenzzaStageHashBuildResult *result_out) {
    if (result_out != nullptr) {
        std::memset(result_out, 0, sizeof(*result_out));
        result_out->struct_size = static_cast<uint32_t>(sizeof(*result_out));
    }
    if (desc == nullptr || result_out == nullptr) {
        if (result_out != nullptr) result_out->status = TENZZA_EXPR_ERR_INVALID_ARG;
        return TENZZA_EXPR_ERR_INVALID_ARG;
    }
    result_out->status = TENZZA_EXPR_ERR_UNSUPPORTED;
    return TENZZA_EXPR_ERR_UNSUPPORTED;
}

TENZZA_INTERNAL_EXPORT int32_t tenzza_stage_exec_multi_sink(
    const TenzzaStageMultiSinkDesc *desc,
    TenzzaStageMultiSinkResult *result_out) {
    if (result_out != nullptr) {
        std::memset(result_out, 0, sizeof(*result_out));
        result_out->struct_size = static_cast<uint32_t>(sizeof(*result_out));
    }
    if (desc == nullptr || result_out == nullptr) {
        if (result_out != nullptr) result_out->status = TENZZA_EXPR_ERR_INVALID_ARG;
        return TENZZA_EXPR_ERR_INVALID_ARG;
    }
    result_out->status = TENZZA_EXPR_ERR_UNSUPPORTED;
    return TENZZA_EXPR_ERR_UNSUPPORTED;
}

} // extern "C"
