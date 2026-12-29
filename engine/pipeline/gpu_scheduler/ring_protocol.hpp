// SPDX-License-Identifier: Apache-2.0
// Lock-Free Host-Mapped SQ/CQ Ring Protocol & DeviceChunkTable Descriptors for
// the TenzzaDB GPU-Based Scheduler (portable across CUDA and ROCm HIP).
#pragma once

#include "tenzza_primitives_api.h"

#include <cstddef>
#include <cstdint>

namespace tenzza::pipeline::gpu_sched {

// Default mapped ring capacities (2048 entries => ~192 KiB pinned host RAM, < 256 KiB cap).
constexpr uint32_t kMinSqRingCapacity = 128u;
constexpr uint32_t kDefaultSqRingCapacity = 2048u;
constexpr uint32_t kMaxSqRingCapacity = 2048u;
constexpr uint32_t kDefaultMaxInFlightIos = 256u;
constexpr uint32_t kDefaultWaveBudgetMs = 3u;
constexpr uint32_t kMinWaveBudgetMs = 1u;
constexpr uint32_t kMaxWaveBudgetMs = 10u;
constexpr uint32_t kQueueEmptySentinel = 0xFFFFFFFFu;
constexpr uint32_t kMaxFilterCols = 16u;
constexpr uint32_t kMaxPayloadCols = 16u;
constexpr uint32_t kMaxPreds = 32u;
constexpr uint32_t kMaxGroupKeys = 4u;
constexpr uint32_t kMaxAggs = 16u;
constexpr uint64_t kCoalesceMaxGapBytes = 4096ULL;
constexpr uint64_t kCoalesceMaxSpanBytes = 4ULL << 20;

enum GpuIoOpcode : uint32_t {
    OP_NONE = 0u,
    OP_READ_RG = 1u,
    OP_READ_SUBPAGE = 2u,
    OP_READ_ROWID_RUN = 3u,
    OP_SPILL_SLAB = 4u,
    OP_UNSPILL_SLAB = 5u,
    OP_SHUTDOWN = 6u
};

enum GpuIoCqStatus : uint32_t {
    CQ_STATUS_PENDING = 0u,
    CQ_STATUS_OK = 1u,
    CQ_STATUS_ERROR = 2u
};

// Bit flags carried in GpuIoSqEntry::flags.
constexpr uint32_t kSqFlagHasValidSpan = 1u << 0u;
constexpr uint32_t kSqFlagCoalescable = 1u << 1u;
constexpr uint32_t kSqFlagPrependForBpHeader = 1u << 2u;

// 64-byte cacheline-aligned GPU -> Host Submission Queue Entry.
// GPU populates all fields, calls tenzza_sys_threadfence(), then stores ready=1 with release.
// Host loads ready with acquire, copies fields, then clears ready=0 with release.
struct alignas(64) GpuIoSqEntry {
    uint32_t ready;        /* 0=empty, 1=ready for host */
    uint32_t opcode;       /* GpuIoOpcode */
    uint32_t item_id;      /* RG index, global Sub-Page index, or spill slab index */
    uint32_t slot_idx;     /* DeviceChunkTable slot index (pinned with pin_refcnt >= 1) */
    int32_t  fd;           /* POSIX file descriptor (-1 for spill / shutdown) */
    uint32_t col_idx;      /* Column index within filter or payload column set */
    uint64_t file_offset;  /* File byte offset (or spill handle id on UNSPILL) */
    uint64_t byte_length;  /* Primary span byte length (or spill slab bytes) */
    uint64_t dst_gpu_ptr;  /* Destination (READ/UNSPILL) or source (SPILL) device pointer */
    uint64_t aux_u64;      /* Optional validity span offset or chunk header file offset */
    uint32_t aux_len;      /* Optional validity span length */
    uint32_t flags;        /* kSqFlag* bitmask */
};
static_assert(sizeof(GpuIoSqEntry) == 64u, "GpuIoSqEntry must be 64 bytes");

// 32-byte Host -> GPU Completion Queue Entry.
// Host writes payload fields after DMA completes on s_dma, then stores status with release.
// GPU loads status with acquire, consumes entry, then clears status=0 with release.
struct alignas(32) GpuIoCqEntry {
    uint32_t status;       /* GpuIoCqStatus: 0=PENDING, 1=OK, 2=ERROR */
    uint32_t opcode;       /* Echoed GpuIoOpcode */
    uint32_t item_id;      /* Echoed item_id */
    uint32_t slot_idx;     /* Echoed slot_idx */
    uint32_t col_idx;      /* Echoed col_idx */
    int32_t  err_code;     /* POSIX errno or TenzzaPrimStatus on ERROR */
    uint64_t bytes_done;   /* Bytes transferred or spill handle id */
};
static_assert(sizeof(GpuIoCqEntry) == 32u, "GpuIoCqEntry must be 32 bytes");

// 64-byte Host-Mapped Coherent Ring Header shared across PCIe / UMA.
struct alignas(64) MappedRingHeader {
    uint32_t sq_tail;            /* GPU increments via tenzza_sys_atomic_add_u32 */
    uint32_t sq_head;            /* Host advances after consuming SQEs */
    uint32_t cq_tail;            /* Host advances after DMA finishes and CQE status is written */
    uint32_t host_abort_flag;    /* Host stores 1 on any I/O error or cancellation */
    int32_t  last_host_errno;    /* First POSIX errno (>0) or TenzzaPrimStatus (<0) */
    uint32_t ring_capacity;      /* Power of 2 */
    uint32_t ring_mask;          /* ring_capacity - 1 */
    uint32_t host_shutdown;      /* Set to 1 on scheduler destruction */
    uint64_t host_coalesced_ios; /* Adjacent sub-page reads merged by Host Proxy */
    uint64_t host_spill_bytes;   /* Bytes spilled via OP_SPILL_SLAB */
    uint64_t host_unspill_bytes; /* Bytes restored via OP_UNSPILL_SLAB */
    uint32_t host_io_errors;     /* Count of Host Proxy I/O errors in active query */
    uint32_t reserved;           /* Must be 0 */
};
static_assert(sizeof(MappedRingHeader) == 64u, "MappedRingHeader must be 64 bytes");

// DeviceChunkTable slot lifecycle states.
enum RgSlotState : uint32_t {
    RG_STATE_COLD = 0u,
    RG_STATE_IN_FLIGHT = 1u,
    RG_STATE_READY = 2u,
    RG_STATE_DONE = 3u
};

enum SubPageSlotState : uint32_t {
    SP_STATE_COLD = 0u,
    SP_STATE_DEFERRED = 1u,
    SP_STATE_IN_FLIGHT = 2u,
    SP_STATE_READY = 3u,
    SP_STATE_DONE = 4u
};

// Device-resident per-RowGroup directory slot (atomic pin_refcnt & multi-column pending count).
struct DeviceRgSlot {
    uint32_t row_count;
    uint32_t sp_base_id;
    uint32_t num_subpages;
    uint32_t rows_per_sp;
    uint32_t filter_slot;
    uint32_t pin_refcnt;
    uint32_t cols_pending;
    uint32_t state;
};

// Device-resident per-Sub-Page directory slot (up to 16 per RG).
struct DeviceSubPageSlot {
    uint32_t rg_idx;
    uint32_t sp_local;
    uint32_t sp_row_start;
    uint32_t sp_rows;
    uint32_t payload_slot;
    uint32_t pin_refcnt;
    uint32_t cols_pending;
    uint32_t surv_popcnt;
    uint32_t state;
    uint32_t _pad;
};

// Device-resident bounded lock-free work queue descriptor (for ready/free/deferred_sp_q rings).
struct DeviceRingQueue {
    uint32_t *items;
    uint32_t head;
    uint32_t tail;
    uint32_t cap_mask;
    uint32_t _pad;
};

inline uint64_t AlignUpBytes(uint64_t val, uint64_t align) noexcept {
    return (val + (align - 1ULL)) & ~(align - 1ULL);
}

inline uint32_t NextPow2U32(uint32_t v) noexcept {
    if (v <= 1u) return 1u;
    --v;
    v |= v >> 1u;
    v |= v >> 2u;
    v |= v >> 4u;
    v |= v >> 8u;
    v |= v >> 16u;
    return v + 1u;
}

} // namespace tenzza::pipeline::gpu_sched
