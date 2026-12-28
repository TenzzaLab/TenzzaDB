// SPDX-License-Identifier: Apache-2.0
// Whole-stage E5 JIT fused scan + compressed-read + filter + multi-expr + A0/A4 aggregation.
// Pure host-safe C++20 header (zero vendor GPU runtime headers).
#pragma once

#include "common/runtime_utils/jit_cache_key.hpp"
#include "tenzza_agg_api.h"
#include "tenzza_expr_api.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace tenzza::jit {

class CompiledJitModule;

// Optional live Join SIP 512-bit Blocked Bloom + signed-I64 ZoneMap pushdown descriptor.
struct FusedSipBloomDesc {
    const uint32_t *d_bloom_words = nullptr; // uint32_t[num_blocks * 16] (512-bit cache-line blocks)
    uint64_t num_blocks = 0ULL;
    int64_t min_i64 = 0LL;
    int64_t max_i64 = 0LL;
    uint32_t key_col_idx = TENZZA_NO_COL;    // input column index to probe
    uint32_t has_zonemap = 0u;               // 1 iff min_i64/max_i64 active for signed int keys
};

// Optional extended plan descriptor supporting fused SIP Bloom pushdown inside E5 scan+filter(+agg).
struct FusedAggPlan {
    const TenzzaTableDesc *input_table = nullptr;
    const TenzzaAggPlanDesc *plan = nullptr;
    const TenzzaAggFusedExprInput *fused_expr_or_null = nullptr;
    const uint32_t *d_sip_bloom_words_or_null = nullptr; // optional 512-bit blocked bloom filter
    uint64_t sip_bloom_num_blocks = 0ULL;                // number of 512-bit (16x u32) blocks
    int64_t sip_min_i64 = 0LL;                           // optional signed I64 ZoneMap min
    int64_t sip_max_i64 = 0LL;                           // optional signed I64 ZoneMap max
    uint32_t sip_key_col_idx = TENZZA_NO_COL;            // input_table column index to probe
    uint32_t sip_has_zonemap = 0u;                       // 1 iff sip_min_i64/sip_max_i64 active
};

// Attempts whole-stage E5 JIT execution for fused scan + compressed read + filter +
// multi-expr + ungrouped (A0) or low/medium-cardinality grouped (A4) aggregation.
// - Sets *out_handled = false and returns TENZZA_AGG_OK if ineligible, disabled, or unsupported
//   (caller falls through cleanly to TinyAlu/E3/A4 interpreter).
// - Sets *out_handled = true and populates *result_inout on success.
// - Sets *out_handled = true and returns TENZZA_AGG_ERR_OVERFLOW (or error status) on checked
//   arithmetic overflow or hard runtime failure.
TenzzaAggStatus TryRunE5FusedAgg(
    const TenzzaTableDesc *input_table,
    const TenzzaAggPlanDesc *plan,
    const TenzzaAggFusedExprInput *fused_expr_or_null,
    TenzzaAggResultDesc *result_inout,
    int32_t device_id,
    bool *out_handled);

// Overload accepting FusedAggPlan (with optional SIP Bloom pushdown fields).
TenzzaAggStatus TryRunE5FusedAgg(
    const FusedAggPlan *fused_plan,
    TenzzaAggResultDesc *result_inout,
    int32_t device_id,
    bool *out_handled);

// Clears the process-lifetime E5 fused-agg JIT module cache (diagnostics/tests).
void ClearFusedAggJitCache();

// Attempts E5 JIT direct-to-bitmask filter evaluation over FLAT and/or FIXED_COMP_REF cols.
// Writes 64-bit packed predicate bitmask into dst_bits (1 bit per row, tail bits 0).
// Optional in_filter_bits_or_null (if non-null, ANDs predicate with it and skips all-zero words).
// Sets *out_handled=true on completion (or error), *out_handled=false to fall through cleanly.
TenzzaExprStatus TryRunE5BitmaskFilter(
    const TenzzaExprProgramDesc *prog,
    const TenzzaColumnView *cols,
    uint32_t num_cols,
    uint64_t row_count,
    const uint64_t *in_filter_bits_or_null,
    uint64_t *dst_bits,
    int32_t device_id,
    uint64_t *out_popcount_or_null,
    bool *out_handled,
    const FusedSipBloomDesc *sip_bloom_or_null = nullptr);

// ---------------------------------------------------------------------------
// Internal Host/Device ABI & Structural IR (shared by fused_agg_* & fused_filter_jit)
// ---------------------------------------------------------------------------

inline constexpr uint32_t kFusedSmemCompCap = 12u; // Max compressed cols cached in SMEM CompCache
inline constexpr uint32_t kFusedMaxDeltaForSlots = 4u;
inline constexpr uint32_t kFusedMaxGroupedAggs = 8u;   // Single-kernel grouped chunk size
inline constexpr uint32_t kFusedMaxUngroupedAggs = 16u; // Single-kernel ungrouped chunk size
inline constexpr uint32_t kFusedMaxGroupedKeys = 8u;   // Universal N-key bit-packing (1..8 keys)
inline constexpr uint32_t kFusedMaxExprRegs = 64u;
inline constexpr uint32_t kFusedBlockThreads = 256u;
inline constexpr uint16_t kFusedInvalidColIdx = 0xFFFFu;

enum class FusedAggMode : uint8_t {
    UngroupedA0 = 0,
    GroupedB1SmemRep = 1,
    GroupedB2SmemBlock = 2,
    GroupedB3Coalesced = 3,
    BitmaskFilterF0 = 4
};

inline constexpr uint8_t kFusedCompEncConst  = 1u << 0u;
inline constexpr uint8_t kFusedCompEncRle    = 1u << 1u;
inline constexpr uint8_t kFusedCompEncBp     = 1u << 2u;
inline constexpr uint8_t kFusedCompEncUncomp = 1u << 3u;
inline constexpr uint8_t kFusedCompEncAll    = 0x0Fu;

enum class FusedColStorageKind : uint8_t {
    FlatBitmask = 0,
    FlatByteValid = 1,
    CompressedFixed = 2,
    DictCodeU32 = 3 // Dictionary-coded VARCHAR represented as uint32_t code (0xFFFFFFFFu = NULL)
};

// Runtime device argument structs (exact layout mirrored in emitted JIT CUDA/HIP source).
struct FusedFlatColArg {
    const void *data;
    const void *valid; // uint64_t* for FlatBitmask/DictCodeU32, uint8_t* for FlatByteValid, else nullptr
};

struct FusedCompColArg {
    const void *d_segs; // const tenzza::storage::internal::FixedCompSegDesc*
    const uint8_t *d_payload;
    const uint64_t *d_valid;
    const uint32_t *d_rle_prefix;
    uint32_t num_segs;
    uint32_t _pad;
};

// Variable-length device column descriptor staged in arena scratch (zero fixed col ceiling!).
struct FusedKernelCols {
    const FusedFlatColArg *d_flat;
    const FusedCompColArg *d_comp;
    const uint64_t *const *d_agg_filter;
    const uint32_t *d_sip_bloom_words;
    uint64_t sip_bloom_num_blocks;
    int64_t sip_min_i64;
    int64_t sip_max_i64;
    uint32_t num_flat;
    uint32_t num_comp;
    uint32_t num_agg_filters;
    uint32_t sip_has_zonemap;
};
static_assert(sizeof(FusedKernelCols) == 72u, "FusedKernelCols ABI size mismatch with JIT struct");

struct FusedKernelColsHost {
    std::vector<FusedFlatColArg> flat;
    std::vector<FusedCompColArg> comp;
    std::vector<const uint64_t *> agg_filter;
    const uint32_t *d_sip_bloom_words = nullptr;
    uint64_t sip_bloom_num_blocks = 0ULL;
    int64_t sip_min_i64 = 0LL;
    int64_t sip_max_i64 = 0LL;
    uint32_t sip_has_zonemap = 0u;
};

// Per-block partial aggregate state for Mode A0 (32 bytes, 8B aligned).
struct FusedA0Partial {
    uint64_t u0; // count, or i128.lo, or f64 bits, or min/max total-order key / i128.lo
    uint64_t u1; // i128.hi (SUM or I128 MIN/MAX)
    uint64_t u2; // i128.ext (differs from sign(hi) on signed 128-bit overflow)
    uint64_t u3; // non-null count (0 => SQL NULL for SUM/AVG/MIN/MAX)
};

// Per-aggregate global hash-table SoA pointers for Mode B1/B2/B3.
struct FusedAggSoaSlotPtrs {
    uint64_t *u64_a; // count, or i128.lo, or min/max total-order key, or i128 min/max ord_hi
    uint64_t *u64_b; // i128.hi, or f64/min/max count, or i128 min/max lo
    uint64_t *u64_c; // i128.ext, or i128 min/max lock
    uint64_t *u64_d; // i128 non-null count (SUM or I128 MIN/MAX)
    double *f64_a;   // f64 sum / avg numerator
};

struct FusedAggSoaDev {
    FusedAggSoaSlotPtrs ptrs[kFusedMaxGroupedAggs];
};

// Purely structural column descriptor (zero pointers, zero table/row hashes).
struct FusedColDesc {
    FusedColStorageKind storage_kind = FusedColStorageKind::FlatBitmask;
    uint8_t dtype = TENZZA_DTYPE_I64;
    uint8_t has_nulls = 0u;
    uint8_t fixed_width = 0u;    // 0 = native dtype width, else narrowed signed width (1/2/4/8)
    uint8_t has_delta_for = 0u;  // 1 iff compressed col contains DELTA_FOR segments
    uint8_t comp_enc_mask = 0u;  // bitmask of kFusedCompEnc* (0 = all encodings)
    uint8_t is_filter_col = 0u;  // 1 iff referenced by filter_expr or SIP bloom
    uint8_t is_payload_col = 0u; // 1 iff referenced by key or aggregate
    uint16_t comp_slot = kFusedInvalidColIdx; // 0..num_comp_cols-1 if CompressedFixed
    uint16_t _pad = 0u;
};

// Never accept DictCodeU32 / VARCHAR or non-scalar dtypes for SIP Bloom (join_bloom_build hashes UTF-8).
inline constexpr bool IsSipBloomColEligible(const FusedColDesc &cd) {
    if (cd.storage_kind == FusedColStorageKind::DictCodeU32) return false;
    switch (cd.dtype) {
    case TENZZA_DTYPE_I8:
    case TENZZA_DTYPE_I16:
    case TENZZA_DTYPE_I32:
    case TENZZA_DTYPE_I64:
    case TENZZA_DTYPE_U8:
    case TENZZA_DTYPE_U16:
    case TENZZA_DTYPE_U32:
    case TENZZA_DTYPE_U64:
    case TENZZA_DTYPE_BOOL:
    case TENZZA_DTYPE_F32:
    case TENZZA_DTYPE_F64:
    case TENZZA_DTYPE_I128:
        return true;
    default:
        return false;
    }
}

// Purely structural expression instruction (literal values extracted into FusedAggLiteralPack).
struct FusedExprInstrIR {
    uint8_t opcode = 0u;
    uint8_t dst_reg = 0u;
    uint8_t src0_reg = 0u;
    uint8_t src1_reg = 0u;
    uint8_t src2_reg = 0u;
    uint8_t result_type = 0u;
    uint8_t flags = 0u;
    uint8_t aux_u8 = 0u;
    uint16_t const_slot = 0xFFFFu;
    uint16_t unified_col_idx = kFusedInvalidColIdx;
    int64_t meta_i64 = 0LL;   // structural metadata only (e.g., decimal shift/width)
    uint64_t meta_u64 = 0ULL; // structural metadata only (e.g., logical cast spec / decimal scales)
};

struct FusedExprIR {
    bool active = false;
    uint8_t output_reg = 0u;
    uint8_t output_dtype = 0u;
    uint8_t _pad = 0u;
    std::vector<FusedExprInstrIR> instructions;
};

struct FusedAggKeyIR {
    uint8_t is_expr = 0u;
    uint8_t is_dict_code = 0u; // 1 iff dictionary-coded VARCHAR (uint32_t dict code)
    uint8_t dtype = 0u;        // TENZZA_DTYPE_U32 when is_dict_code == 1
    uint8_t nullable = 0u;
    uint16_t unified_col_idx = kFusedInvalidColIdx;
    uint16_t _pad = 0u;
    FusedExprIR expr;
};

// Per-key bit-packing field plan for universal 1..8 key 64-bit / 128-bit packing.
struct FusedKeyFieldPack {
    uint8_t val_bits = 0u;      // 1..64 bits packed for key value
    uint8_t bit_offset = 0u;    // 0..127 bit offset in (k0, k1)
    uint8_t has_null_bit = 0u;  // 1 iff validity bit (1=valid, 0=null) packed inside key64
    uint8_t null_bit_pos = 0u;  // 0..63 bit position of validity bit in key64
    uint8_t has_bias = 0u;      // 1 iff integer stored biased by d_consts[bias_const_slot]
    uint8_t is_dict_code = 0u;  // 1 iff raw uint32_t dictionary code
    uint16_t bias_const_slot = 0xFFFFu;
};

struct FusedKeyPackPlan {
    uint8_t key_is_128 = 0u;
    uint8_t key_has_nulls = 0u;
    uint8_t single_direct = 0u; // 1 iff num_keys==1 && !key_is_128 (uses ht_cap+1 null slot)
    uint8_t total_bits = 0u;
    FusedKeyFieldPack fields[kFusedMaxGroupedKeys]{};
};

struct FusedAggItemIR {
    uint8_t agg_op = 0u;
    uint8_t input_dtype = 0u;
    uint8_t is_int_avg = 0u;
    uint8_t is_expr = 0u;
    uint8_t has_agg_filter = 0u;
    uint8_t input_nullable = 0u;
    uint8_t smem_mode = 0u; // 0=full, 1=narrow64+cnt, 2=narrow64_share_cstar, 3=f64_share_cstar
    uint8_t checked_i128 = 0u; // 1 iff SUM_CHECKED_I128 or AVG_CHECKED_I128 (safe_hi order guard)
    uint16_t unified_col_idx = kFusedInvalidColIdx;
    uint16_t smem_word_off = 0u;
    FusedExprIR expr;
};

// Literal-free structural IR: two queries differing only in literal constants hash identically.
struct FusedAggStructuralIR {
    uint64_t sig_lo = 0ULL;
    uint64_t sig_hi = 0ULL;
    FusedAggMode mode = FusedAggMode::UngroupedA0;
    uint8_t has_global_filter_bits = 0u;
    uint8_t has_filter_prog = 0u;
    uint8_t has_sip_bloom = 0u;
    uint8_t use_lane_refill = 0u;
    uint8_t num_keys = 0u;
    uint8_t key_is_128 = 0u;
    uint8_t key_has_nulls = 0u;
    uint8_t num_aggs = 0u;
    uint8_t num_dfor_slots = 0u;
    uint8_t smem_reps = 0u;
    uint8_t smem_bounded_probe = 0u;
    int8_t first_unfiltered_cstar = -1;
    uint16_t num_cols = 0u;
    uint16_t num_comp_cols = 0u;
    uint16_t sip_unified_col_idx = kFusedInvalidColIdx;
    uint16_t smem_cap = 0u;
    uint16_t smem_wps = 0u;
    uint16_t num_const_slots = 0u;
    FusedKeyPackPlan key_pack{};
    std::vector<FusedColDesc> cols;
    FusedExprIR filter_expr;
    FusedAggKeyIR keys[kFusedMaxGroupedKeys];
    FusedAggItemIR aggs[kFusedMaxUngroupedAggs];
};

struct FusedAggLiteralPack {
    std::vector<uint64_t> words;
};

// Host-side column min/max bounds (optional, used for NDV routing & tight key bit-packing).
struct FusedColBounds {
    bool has_bounds = false;
    bool is_dict_card = false;
    int64_t min_val = 0LL;
    int64_t max_val = 0LL;
    uint32_t dict_max_code = 0u;
};

// Diagnostics counters for the E5 fused-agg/filter async module cache.
struct FusedAggCacheStats {
    uint64_t cache_hits = 0ULL;
    uint64_t disk_hits = 0ULL;
    uint64_t cache_misses = 0ULL;
    uint64_t async_enqueued = 0ULL;
    uint64_t async_deduped = 0ULL;
    uint64_t async_dropped_full = 0ULL;
    uint64_t sync_compiles = 0ULL;
    uint64_t compile_succeeded = 0ULL;
    uint64_t compile_failed = 0ULL;
    uint32_t resident_modules = 0u;
    uint32_t pending_jobs = 0u;
    uint32_t sync_waiters = 0u;
};

namespace detail {

// Backend-agnostic bounded async module cache with synchronous warm disk-cache
// lookup, in-flight key deduplication, sync job-stealing/inline compile bypass,
// generation-safe Clear(), and clean worker join on StopWorkerForExit() / dtor.
template <class Key, class Payload, class Module>
class AsyncFusedModuleCache {
public:
    using ModulePtr = std::shared_ptr<Module>;
    using DiskLoadFn =
        std::function<ModulePtr(const Key &, const Payload &, const std::atomic<bool> &)>;
    using CompileFn =
        std::function<ModulePtr(const Key &, const Payload &, const std::atomic<bool> &)>;

    AsyncFusedModuleCache(std::size_t capacity, std::size_t max_pending, DiskLoadFn try_load_disk,
                          CompileFn compile)
        : capacity_hint_(capacity),
          max_pending_(max_pending),
          try_load_disk_(std::move(try_load_disk)),
          compile_(std::move(compile)),
          completed_(capacity) {}

    AsyncFusedModuleCache(const AsyncFusedModuleCache &) = delete;
    AsyncFusedModuleCache &operator=(const AsyncFusedModuleCache &) = delete;

    ~AsyncFusedModuleCache() {
        StopWorkerForExit(/*bounded_for_process_exit=*/false);
        completed_.Clear();
    }

    // Idempotently stops and joins the background worker before process-exit
    // `_dl_fini()` tears down RTC compiler libraries. Intentionally skips
    // `completed_.Clear()` so driver module unload never races `__cxa_finalize`.
    // When `bounded_for_process_exit` is true (process-exit atexit handler on an
    // immortal singleton), waits up to `exit_timeout` (default 1500 ms) for the
    // worker to exit cleanly and detaches if the worker is trapped inside external
    // RTC/driver teardown, avoiding LIFO atexit deadlocks while keeping destructor
    // joins deterministic.
    void StopWorkerForExit(
        bool bounded_for_process_exit = false,
        std::chrono::milliseconds exit_timeout = std::chrono::milliseconds(1500)) {
        stopping_.store(true, std::memory_order_release);
        std::thread to_join;
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            for (const auto &job : pending_) {
                if (job->entry->state == EntryState::Pending) {
                    job->entry->state = EntryState::Aborted;
                }
            }
            pending_.clear();
            for (const auto &it : inflight_) {
                if (it.second->state == EntryState::Pending) {
                    it.second->state = EntryState::Aborted;
                }
            }
            inflight_.clear();
            if (worker_.joinable()) {
                to_join = std::move(worker_);
            }
        }
        work_cv_.notify_all();
        done_cv_.notify_all();
        if (!to_join.joinable()) {
            if (!bounded_for_process_exit) {
                std::unique_lock<std::mutex> lk(mu_);
                done_cv_.wait(lk, [&] { return !worker_started_ || worker_exited_; });
            }
            return;
        }
        if (bounded_for_process_exit) {
            std::unique_lock<std::mutex> lk(mu_);
            const bool exited =
                done_cv_.wait_for(lk, exit_timeout, [&] { return worker_exited_; });
            lk.unlock();
            if (!exited) {
                to_join.detach();
                return;
            }
        }
        to_join.join();
    }

    ModulePtr Acquire(const Key &key, const Payload &payload, bool block) {
        for (int attempt = 0; attempt < 3; ++attempt) {
            std::shared_ptr<Entry> entry;
            std::shared_ptr<Job> stolen_job;
            uint64_t gen = 0ULL;
            bool run_disk_then_compile = false;

            {
                std::unique_lock<std::mutex> lk(mu_);
                if (stop_) return {};
                if (auto hit = completed_.Get(key)) {
                    ++stats_.cache_hits;
                    return (hit->state == EntryState::Ready) ? hit->module : ModulePtr{};
                }

                std::shared_ptr<Entry> existing;
                for (const auto &it : inflight_) {
                    if (it.first == key) {
                        existing = it.second;
                        break;
                    }
                }
                if (existing) {
                    if (!block) {
                        ++stats_.async_deduped;
                        return {};
                    }
                    // Steal unstarted queued job so sync callers never stall behind queue.
                    for (auto pit = pending_.begin(); pit != pending_.end(); ++pit) {
                        if ((*pit)->entry == existing) {
                            stolen_job = std::move(*pit);
                            pending_.erase(pit);
                            ++stats_.sync_compiles;
                            break;
                        }
                    }
                    if (!stolen_job) {
                        ++existing->sync_waiters;
                        ++stats_.sync_waiters;
                        done_cv_.wait(lk, [&] {
                            return existing->state != EntryState::Pending;
                        });
                        --existing->sync_waiters;
                        --stats_.sync_waiters;
                        if (existing->state == EntryState::Ready) return existing->module;
                        if (existing->state == EntryState::Failed) return {};
                        if (stop_) return {};
                        continue;
                    }
                } else {
                    ++stats_.cache_misses;
                    entry = std::make_shared<Entry>();
                    gen = generation_;
                    inflight_.emplace_back(key, entry);
                    run_disk_then_compile = true;
                }
            }

            if (stolen_job) {
                ModulePtr compiled = InvokeCompile(stolen_job->key, stolen_job->payload);
                return PublishCompiled(stolen_job->key, stolen_job->entry, stolen_job->generation,
                                       std::move(compiled));
            }

            if (!run_disk_then_compile) return {};

            // Synchronous fast persistent disk-cache check before scheduling async compile.
            ModulePtr disk_mod;
            if (try_load_disk_ && !stopping_.load(std::memory_order_acquire)) {
                try {
                    disk_mod = try_load_disk_(key, payload, stopping_);
                } catch (...) {
                    disk_mod.reset();
                }
            }

            if (disk_mod) {
                std::shared_ptr<Entry> retired;
                ModulePtr discard_mod;
                bool retry_after_clear = false;
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    if (stop_ || gen != generation_) {
                        RemoveInflightLocked(entry);
                        if (entry->state == EntryState::Pending) {
                            entry->state = EntryState::Aborted;
                        }
                        discard_mod = std::move(disk_mod);
                        retry_after_clear = (block && !stop_);
                    } else {
                        RemoveInflightLocked(entry);
                        entry->module = disk_mod;
                        entry->state = EntryState::Ready;
                        ++stats_.disk_hits;
                        try {
                            retired = completed_.Put(key, entry);
                            if (retired && retired->module) --stats_.resident_modules;
                            ++stats_.resident_modules;
                        } catch (...) {
                            // OOM on LRU insert: still return loaded module cleanly.
                        }
                    }
                }
                done_cv_.notify_all();
                if (retry_after_clear) continue;
                return disk_mod;
            }

            // Cold disk miss: either enqueue bounded async compile or compile inline when forced.
            bool compile_inline = false;
            bool retry_after_clear = false;
            bool notify_done = false;
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (stop_) {
                    RemoveInflightLocked(entry);
                    if (entry->state == EntryState::Pending) {
                        entry->state = EntryState::Aborted;
                    }
                    notify_done = true;
                } else if (gen != generation_) {
                    retry_after_clear = block;
                } else if (!block) {
                    const std::size_t active_q = pending_.size() + (worker_active_ ? 1u : 0u);
                    if (max_pending_ == 0u || active_q >= max_pending_) {
                        RemoveInflightLocked(entry);
                        entry->state = EntryState::Aborted;
                        ++stats_.async_dropped_full;
                        notify_done = true;
                    } else {
                        try {
                            auto job = std::make_shared<Job>(Job{key, payload, entry, gen});
                            EnsureWorkerStartedLocked();
                            if (entry->sync_waiters > 0u) {
                                pending_.push_front(std::move(job));
                            } else {
                                pending_.push_back(std::move(job));
                            }
                            ++stats_.async_enqueued;
                        } catch (...) {
                            RemoveInflightLocked(entry);
                            entry->state = EntryState::Aborted;
                            notify_done = true;
                        }
                    }
                } else {
                    ++stats_.sync_compiles;
                    compile_inline = true;
                }
            }

            if (notify_done) {
                done_cv_.notify_all();
                return {};
            }
            if (retry_after_clear) continue;
            if (!compile_inline) {
                work_cv_.notify_one();
                return {};
            }

            ModulePtr compiled = InvokeCompile(key, payload);
            return PublishCompiled(key, entry, gen, std::move(compiled));
        }
        return {};
    }

    void Clear() {
        tenzza::common::runtime_utils::LruCache<Key, Entry> retired(capacity_hint_);
        {
            std::lock_guard<std::mutex> lk(mu_);
            ++generation_;
            for (const auto &job : pending_) {
                if (job->entry->state == EntryState::Pending) {
                    job->entry->state = EntryState::Aborted;
                }
            }
            pending_.clear();
            for (const auto &it : inflight_) {
                if (it.second->state == EntryState::Pending) {
                    it.second->state = EntryState::Aborted;
                }
            }
            inflight_.clear();
            completed_.Swap(retired);
            stats_.resident_modules = 0u;
        }
        done_cv_.notify_all();
    }

    FusedAggCacheStats Stats() {
        std::lock_guard<std::mutex> lk(mu_);
        FusedAggCacheStats out = stats_;
        out.pending_jobs = static_cast<uint32_t>(pending_.size() + (worker_active_ ? 1u : 0u));
        return out;
    }

private:
    enum class EntryState : uint8_t {
        Pending = 0u,
        Ready = 1u,
        Failed = 2u,
        Aborted = 3u
    };

    struct Entry {
        EntryState state = EntryState::Pending;
        uint32_t sync_waiters = 0u;
        ModulePtr module;
    };

    struct Job {
        Key key;
        Payload payload;
        std::shared_ptr<Entry> entry;
        uint64_t generation = 0ULL;
    };

    void EnsureWorkerStartedLocked() {
        if (!worker_started_ && !stop_) {
            std::thread t(&AsyncFusedModuleCache::WorkerLoop, this);
            worker_ = std::move(t);
            worker_started_ = true;
        }
    }

    void RemoveInflightLocked(const std::shared_ptr<Entry> &target) {
        for (auto it = inflight_.begin(); it != inflight_.end(); ++it) {
            if (it->second == target) {
                inflight_.erase(it);
                return;
            }
        }
    }

    ModulePtr InvokeCompile(const Key &key, const Payload &payload) noexcept {
        if (!compile_ || stopping_.load(std::memory_order_acquire)) return {};
        try {
            return compile_(key, payload, stopping_);
        } catch (...) {
            return {};
        }
    }

    ModulePtr PublishCompiled(const Key &key, const std::shared_ptr<Entry> &entry, uint64_t gen,
                              ModulePtr compiled) {
        std::shared_ptr<Entry> retired;
        ModulePtr discard_mod;
        ModulePtr result;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (stop_ || gen != generation_) {
                RemoveInflightLocked(entry);
                if (entry->state == EntryState::Pending) {
                    entry->state = EntryState::Aborted;
                }
                discard_mod = std::move(compiled);
            } else {
                RemoveInflightLocked(entry);
                if (compiled) {
                    entry->module = compiled;
                    entry->state = EntryState::Ready;
                    ++stats_.compile_succeeded;
                    result = std::move(compiled);
                } else {
                    entry->state = EntryState::Failed;
                    ++stats_.compile_failed;
                }
                try {
                    retired = completed_.Put(key, entry);
                    if (retired && retired->module) --stats_.resident_modules;
                    if (entry->module) ++stats_.resident_modules;
                } catch (...) {
                    // OOM on LRU insert: entry still carries result for waiters.
                }
            }
        }
        done_cv_.notify_all();
        return result;
    }

    void WorkerLoop() {
        try {
            WorkerLoopBody();
        } catch (...) {
            // Preserve noexcept-safe thread exit on unexpected host exceptions.
        }
        std::lock_guard<std::mutex> lk(mu_);
        worker_active_ = false;
        worker_exited_ = true;
        done_cv_.notify_all();
    }

    void WorkerLoopBody() {
        for (;;) {
            std::shared_ptr<Job> job;
            {
                std::unique_lock<std::mutex> lk(mu_);
                work_cv_.wait(lk, [&] { return stop_ || !pending_.empty(); });
                if (stop_) return;
                job = std::move(pending_.front());
                pending_.pop_front();
                worker_active_ = true;
            }

            ModulePtr compiled = InvokeCompile(job->key, job->payload);

            std::shared_ptr<Entry> retired;
            ModulePtr discard_mod;
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (stop_) {
                    if (job->entry->state == EntryState::Pending) {
                        job->entry->state = EntryState::Aborted;
                    }
                    discard_mod = std::move(compiled);
                    done_cv_.notify_all();
                    return;
                }
                worker_active_ = false;
                if (job->generation != generation_) {
                    if (job->entry->state == EntryState::Pending) {
                        job->entry->state = EntryState::Aborted;
                    }
                    discard_mod = std::move(compiled);
                } else {
                    RemoveInflightLocked(job->entry);
                    if (compiled) {
                        job->entry->module = std::move(compiled);
                        job->entry->state = EntryState::Ready;
                        ++stats_.compile_succeeded;
                    } else {
                        job->entry->state = EntryState::Failed;
                        ++stats_.compile_failed;
                    }
                    try {
                        retired = completed_.Put(job->key, job->entry);
                        if (retired && retired->module) --stats_.resident_modules;
                        if (job->entry->module) ++stats_.resident_modules;
                    } catch (...) {
                        // OOM on LRU insert: entry still carries result for waiters.
                    }
                }
            }
            done_cv_.notify_all();
        }
    }

    std::size_t capacity_hint_ = 128u;
    std::size_t max_pending_ = 8u;
    DiskLoadFn try_load_disk_;
    CompileFn compile_;
    std::mutex mu_;
    std::condition_variable work_cv_;
    std::condition_variable done_cv_;
    tenzza::common::runtime_utils::LruCache<Key, Entry> completed_;
    std::list<std::shared_ptr<Job>> pending_;
    std::vector<std::pair<Key, std::shared_ptr<Entry>>> inflight_;
    FusedAggCacheStats stats_{};
    uint64_t generation_ = 0ULL;
    std::atomic<bool> stopping_{false};
    bool stop_ = false;
    bool worker_started_ = false;
    bool worker_active_ = false;
    bool worker_exited_ = false;
    std::thread worker_;
};

} // namespace detail

// Host codegen / cache helpers implemented in fused_agg_jit.cpp.
uint64_t FusedAggMinRowsThreshold();
bool ShouldBlockFusedAggCompile();

using FusedColResolveFn = bool (*)(void *ctx, uint32_t orig_col_idx, uint8_t want_dtype,
                                   uint16_t &unified_col_out);

bool LowerExprToFusedIR(const TenzzaExprProgramDesc &prog, uint32_t num_input_cols,
                        bool is_filter_stage, FusedColResolveFn resolve_fn, void *resolve_ctx,
                        FusedAggLiteralPack &literals, FusedExprIR &expr_out);

bool PlanFusedGroupedLayout(FusedAggStructuralIR &ir, uint64_t est_ndv,
                            uint32_t max_smem_per_block = 49152u, uint32_t warp_size = 32u);

void FinalizeFusedAggIRSignature(FusedAggStructuralIR &ir);

bool EmitFusedAggKernelSource(const FusedAggStructuralIR &ir, std::string &source_out,
                              std::string &entry_out, std::string &error_out);

std::shared_ptr<CompiledJitModule> AcquireFusedAggModule(const FusedAggStructuralIR &ir,
                                                         int device,
                                                         const std::string &arch,
                                                         bool block);

std::shared_ptr<CompiledJitModule> AcquireFusedAggModuleSync(const FusedAggStructuralIR &ir,
                                                             int device,
                                                             const std::string &arch);

} // namespace tenzza::jit
