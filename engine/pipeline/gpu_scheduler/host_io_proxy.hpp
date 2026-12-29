// SPDX-License-Identifier: Apache-2.0
// Pluggable Coalescing Host I/O & Async DMA Proxy for TenzzaDB GPU-Based Scheduler.
// Supports Linux raw io_uring (with O_DIRECT + EINVAL buffered fallback), pread fallback,
// optional cuFile GDS probe, adjacent sub-page coalescing, and unified spill backing.
#pragma once

#include "pipeline/gpu_scheduler/ring_protocol.hpp"
#include "runtime/gpu_compat.hpp"

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace tenzza::pipeline::gpu_sched {

struct ProxySessionMeta {
    uint64_t cancel_token_handle = 0ULL;
    uint32_t num_rgs = 0u;
    uint32_t num_payload_cols = 0u;
    uint64_t min_staging_slot_bytes = 0ULL;
    // [pc * num_rgs + rg] chunk base file offsets (used when kSqFlagPrependForBpHeader is set).
    std::vector<uint64_t> payload_chunk_file_offsets;
    // [sp_id] -> rg_idx mapping for sub-pages.
    std::vector<uint32_t> sp_to_rg;
};

struct ProxySessionSummary {
    uint64_t coalesced_ios = 0ULL;
    uint64_t spill_bytes = 0ULL;
    uint64_t unspill_bytes = 0ULL;
    uint32_t io_error_count = 0u;
    int32_t  last_host_errno = 0;
    bool     aborted = false;
};

class HostIoProxy {
public:
    HostIoProxy();
    ~HostIoProxy();

    HostIoProxy(const HostIoProxy &) = delete;
    HostIoProxy &operator=(const HostIoProxy &) = delete;

    // Static probes (safe without creating a scheduler handle).
    static bool ProbeIoUring() noexcept;
    static bool ProbeGds(int32_t device_id) noexcept;

    // Initializes ONLY the tiny (<256 KiB) host-mapped ring, non-blocking copy stream s_dma,
    // and sleeping proxy thread. Allocates 0 bytes of GPU VRAM.
    int32_t Init(int32_t device_id, const TenzzaGpuSchedulerConfig &cfg);

    // Stops proxy thread, releases staging/spill resources, destroys s_dma and mapped ring.
    void Shutdown();

    // Activates proxy thread for one query execution and resets ring counters cleanly.
    int32_t BeginQuerySession(const ProxySessionMeta &meta);

    // Signals proxy to quiesce the active query, syncs s_dma, collects summary, cleans spill.
    ProxySessionSummary EndQuerySession();

    // Host & device pointers to the coherent mapped SQ/CQ ring.
    MappedRingHeader *HostHeader() noexcept { return h_hdr_; }
    MappedRingHeader *DeviceHeader() noexcept { return d_hdr_; }
    GpuIoSqEntry *DeviceSq() noexcept { return d_sq_; }
    GpuIoCqEntry *DeviceCq() noexcept { return d_cq_; }
    uint32_t RingCapacity() const noexcept { return ring_cap_; }
    uint32_t TransportKind() const noexcept { return transport_kind_; }

    // Triggers fail-fast abort from the coordinator (e.g. cancellation detected between waves).
    void SignalAbort(int32_t err_code) noexcept;

private:
    struct StagingSlot {
        uint8_t *base = nullptr;
        hipEvent_t dma_ev = nullptr;
        std::vector<GpuIoSqEntry> pending_cqes;
        std::vector<uint64_t> pending_bytes;
    };

    struct SpillRecord {
        uint64_t bytes = 0ULL;
        uint8_t *pinned_buf = nullptr;
        int tmp_fd = -1;
    };

    struct ForBpHdrKey {
        int fd = -1;
        uint64_t chunk_off = 0ULL;

        bool operator==(const ForBpHdrKey &o) const noexcept {
            return fd == o.fd && chunk_off == o.chunk_off;
        }
    };

    struct ForBpHdrKeyHash {
        size_t operator()(const ForBpHdrKey &k) const noexcept {
            return static_cast<size_t>(
                tzdb_mix64(k.chunk_off ^ 0x517CC1B727220A95ULL) ^
                (static_cast<uint64_t>(static_cast<uint32_t>(k.fd)) * 0x9E3779B97F4A7C15ULL));
        }
    };

    struct UringState;

    int32_t EnsureStagingPool(uint64_t min_slot_bytes);
    void ReleaseStagingPool();
    void ClearSessionCaches();
    void ReleaseAllSpillRecords();
    int GetBufferedFd(int fd);
    bool ReadForBpHeaderCached(int fd, uint64_t chunk_off, uint8_t out_hdr[24], int &err_out);
    void EmitCqe(uint32_t opcode, uint32_t item_id, uint32_t slot_idx, uint32_t col_idx,
                 uint32_t status, int32_t err_code, uint64_t bytes_done);
    void HandleAbort(int32_t err_code);
    bool ExecuteReadSpan(int fd, uint64_t file_off, uint64_t byte_len, uint8_t *dst_aligned,
                         uint64_t dst_cap, uint64_t &prefix_out, int &err_out);
    void ProcessReadBatch(std::vector<GpuIoSqEntry> &batch);
    void ProcessSpillOp(const GpuIoSqEntry &sqe);
    void ProcessUnspillOp(const GpuIoSqEntry &sqe);
    void PollCompletedDmas();
    void DrainAllDmas();
    void WorkerLoop();

    int32_t device_id_ = 0;
    TenzzaGpuSchedulerConfig cfg_{};
    uint32_t ring_cap_ = kDefaultSqRingCapacity;
    uint32_t ring_mask_ = kDefaultSqRingCapacity - 1u;
    uint32_t transport_kind_ = TENZZA_GPUSCHED_TRANSPORT_PREAD;
    bool initialized_ = false;

    // Coherent host-mapped control ring (< 256 KiB host pinned, 0 GPU VRAM).
    MappedRingHeader *h_hdr_ = nullptr;
    MappedRingHeader *d_hdr_ = nullptr;
    GpuIoSqEntry *h_sq_ = nullptr;
    GpuIoSqEntry *d_sq_ = nullptr;
    GpuIoCqEntry *h_cq_ = nullptr;
    GpuIoCqEntry *d_cq_ = nullptr;

    // Dedicated non-blocking async copy stream (never stream 0).
    hipStream_t s_dma_ = nullptr;

    // Lazily initialized 4 KiB-aligned pinned host staging pool (0 bytes at create()).
    uint8_t *staging_base_ = nullptr;
    uint64_t staging_slot_bytes_ = 0ULL;
    uint32_t staging_slot_count_ = 0u;
    std::vector<StagingSlot> staging_slots_;
    std::vector<uint32_t> free_staging_;
    std::vector<uint32_t> dma_pending_;

    // Raw Linux io_uring state (heap-allocated opaque struct to keep header portable).
    UringState *uring_ = nullptr;

    // Proxy thread & session lifecycle synchronization.
    std::mutex mu_;
    std::condition_variable cv_;
    std::thread worker_;
    std::atomic<bool> stop_worker_{false};
    bool session_active_ = false;
    std::atomic<bool> session_stop_req_{false};
    bool session_quiesced_ = true;

    // Active query session state (owned exclusively by worker thread while session_active_).
    ProxySessionMeta session_meta_{};
    uint32_t sq_head_local_ = 0u;
    uint32_t cq_tail_local_ = 0u;
    uint64_t session_coalesced_ios_ = 0ULL;
    uint64_t session_spill_bytes_ = 0ULL;
    uint64_t session_unspill_bytes_ = 0ULL;
    uint32_t session_io_errors_ = 0u;
    int32_t  session_last_errno_ = 0;
    bool     session_aborted_ = false;

    // Per-session caches: EINVAL O_DIRECT buffered fallback fds & FOR_BP 24B headers.
    std::unordered_map<int, int> buffered_fds_;
    std::unordered_map<ForBpHdrKey, std::array<uint8_t, 24>, ForBpHdrKeyHash> for_bp_hdr_cache_;

    // Unified Tier-1 pinned host / Tier-2 NVMe temp spill table.
    uint64_t next_spill_id_ = 1ULL;
    uint64_t pinned_spill_used_ = 0ULL;
    std::unordered_map<uint64_t, SpillRecord> spill_records_;
    std::string spill_dir_;
};

} // namespace tenzza::pipeline::gpu_sched
