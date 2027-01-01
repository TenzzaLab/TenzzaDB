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
constexpr uint32_t kMorselExitSentinel = 0xFFFFFFFEu;
constexpr uint32_t kMaxFilterCols = 16u;
constexpr uint32_t kMaxPayloadCols = 16u;
constexpr uint32_t kMaxMorselCols = 16u;
constexpr uint32_t kMaxPreds = 32u;
constexpr uint32_t kMaxGroupKeys = 4u;
constexpr uint32_t kMaxAggs = 16u;
constexpr uint64_t kCoalesceMaxGapBytes = 4096ULL;
constexpr uint64_t kCoalesceMaxSpanBytes = 4ULL << 20;

// Bit flags carried in MappedProgressTail::error_flags.
constexpr uint32_t kProgressErrGroupOverflow = 1u << 0u;
constexpr uint32_t kProgressErrExprOverflow = 1u << 1u;
constexpr uint32_t kProgressErrDeviceAbort = 1u << 2u;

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

// Unified morsel lifecycle states across COLD_SUBPAGE, COLD_WHOLE_RG, WARM_STORE_REF, SPILL_SLAB.
enum MorselSlotState : uint32_t {
    MORSEL_STATE_FREE = 0u,
    MORSEL_STATE_IN_FLIGHT = 1u,
    MORSEL_STATE_READY = 2u,
    MORSEL_STATE_PROCESSING = 3u,
    MORSEL_STATE_DONE = 4u
};

// Task kinds carried by ReadyMorselQueue / DeviceMorselSlot.
enum ReadyMorselTaskKind : uint32_t {
    MORSEL_TASK_NONE = 0u,
    MORSEL_TASK_PAYLOAD = 1u,
    MORSEL_TASK_FILTER = 2u,
    MORSEL_TASK_STAGE_COMPUTE = 3u,
    MORSEL_TASK_EXIT = kMorselExitSentinel
};

// Unified device-resident morsel descriptor generalizing DeviceChunkTable slots
// across COLD_SUBPAGE, COLD_WHOLE_RG, WARM_STORE_REF (zero-I/O GPU resident column
// pointers), and SPILL_SLAB morsels. Matches StageEmitter::EmitWaveKernel() ABI bit-for-bit.
struct alignas(16) DeviceMorselSlot {
    uint32_t morsel_kind;                      /* TenzzaGpuSchedMorselKind (0..3) */
    uint32_t rg_index;                         /* Row-group or partition index */
    uint32_t subpage_index;                    /* Sub-page index (0 for whole-RG / warm ref) */
    uint32_t state;                            /* MorselSlotState */
    uint64_t row_offset;                       /* Global/RG starting row offset */
    uint32_t row_count;                        /* Rows in this morsel */
    uint32_t num_cols;                         /* Active columns (<= kMaxMorselCols) */
    uint32_t pool_slot_idx;                    /* VRAM pool slot or kQueueEmptySentinel */
    uint32_t pin_refcnt;                       /* Atomic pin refcount */
    uint32_t cols_pending;                     /* Atomic remaining CQE columns */
    uint32_t task_kind;                        /* ReadyMorselTaskKind */
    uint64_t col_ptrs[kMaxMorselCols];         /* Device data pointers (flat/decoded/resident) */
    uint64_t col_valid_ptrs[kMaxMorselCols];   /* Optional device validity bitmask pointers */
    uint64_t col_offs_ptrs[kMaxMorselCols];    /* Optional VARCHAR offsets / segment pointers */
    uint64_t col_lens_ptrs[kMaxMorselCols];    /* Optional VARCHAR lengths / RLE prefix pointers */
    uint8_t  col_storage_kinds[kMaxMorselCols];/* TenzzaColumnStorageKind per column */
    uint8_t  col_dtypes[kMaxMorselCols];       /* TenzzaDType per column */
    uint64_t active_mask_ptr;                  /* Optional surviving-row bitmask device pointer */
    uint64_t _pad_tail;                        /* Explicit tail padding to 608 bytes */
};
static_assert(sizeof(DeviceMorselSlot) == 608u, "DeviceMorselSlot must be 608 bytes");

// Compatibility alias for generalized DeviceChunkTable consumers.
using DeviceChunkSlot = DeviceMorselSlot;

// 64-byte cacheline-aligned zero-copy host-mapped progress tail written exclusively
// by Block 0 / wave-exit flush so host polls progress without full-state D2H copies.
struct alignas(64) MappedProgressTail {
    uint32_t cq_head;               /* Latest CQE index consumed by CTA 0 */
    uint32_t morsels_completed;     /* Completed morsels */
    uint32_t morsels_total;         /* Scheduled / total morsels */
    uint32_t wave_done_flag;        /* 1 when all work completed or aborted */
    uint32_t error_flags;           /* kProgressErr* bitmask */
    uint32_t sq_inflight;           /* Total SQEs currently in flight */
    uint32_t ready_depth;           /* Snapshot of VRAM ready queue depth */
    uint32_t wave_seq;              /* Monotonic sequence published with release */
    uint64_t waves_executed;        /* Cumulative waves executed */
    uint64_t rows_processed;        /* Cumulative rows processed / matched */
    uint64_t subpages_read;         /* Cumulative sub-pages read */
    uint64_t subpages_skipped;      /* Cumulative sub-pages skipped */
};
static_assert(sizeof(MappedProgressTail) == 64u, "MappedProgressTail must be 64 bytes");

// VRAM-resident lock-free bounded SPMC/MPMC ring holding ready DeviceMorselSlot indices
// for worker CTAs 1..gridDim.x-1 (zero PCIe mapped-memory polling by worker CTAs).
// Matches StageEmitter::EmitWaveKernel() ABI bit-for-bit.
struct alignas(8) ReadyMorselQueue {
    uint32_t *items;           /* Ring buffer in GPU VRAM [cap_mask + 1] */
    uint32_t head;             /* Consumer pop cursor */
    uint32_t tail;             /* Producer push cursor */
    uint32_t cap_mask;         /* Power-of-2 capacity - 1 */
    uint32_t wave_stop_flag;   /* Set to 1 by Block 0 when wave slice or query ends */
};
static_assert(sizeof(ReadyMorselQueue) == 24u, "ReadyMorselQueue must be 24 bytes");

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

inline uint32_t EncodeReadyMorselItem(uint32_t task_kind, uint32_t item_id) noexcept {
    return ((task_kind & 0xFu) << 28u) | (item_id & 0x0FFFFFFFu);
}

inline uint32_t DecodeReadyMorselKind(uint32_t raw) noexcept {
    return (raw >> 28u) & 0xFu;
}

inline uint32_t DecodeReadyMorselId(uint32_t raw) noexcept {
    return raw & 0x0FFFFFFFu;
}

} // namespace tenzza::pipeline::gpu_sched
