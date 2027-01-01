// SPDX-License-Identifier: Apache-2.0
// Apple Silicon Metal UMA Backend for TenzzaDB GPU-Based Scheduler (8 C ABI exports).
// Executes Scan+Filter+Agg, SIP Bloom Join Probe, Radix-Partitioned Spill/Unspill Agg,
// and unified StageIR waves (`tenzza_gpu_scheduler_exec_stage`) across all 4
// `TenzzaGpuSchedMorselKind`s using:
//   1. `tenzza::jit::StageIR` + `MetalDialect` + `StageEmitter::Emit` compiled via
//      `[MTLDevice newLibraryWithSource:...]` and cached by canonical StageSignature.
//   2. 2-slot double-buffered async `MTLCommandBuffer` wave pipeline (`ring_slot = wave_idx & 1u`)
//      with `MTLResourceStorageModeShared` staging buffers, `dispatch_semaphore_t` completion
//      handlers, and Metal 3 `[encoder useResource:usage:]` indirect buffer residency tracking.
//   3. Mandatory `[cmdBuf waitUntilCompleted]` + `m8::flush()` UMA coherence fence before any
//      host readback of results or telemetry.
// Strictly zero vendor CUDA/HIP or Linux-only includes.

#include "metal_context.hpp"
#include "metal_memory.hpp"
#include "common/semantics/duckdb_semantics.hpp"
#include "expr/jit_codegen/metal_dialect.hpp"
#include "expr/jit_codegen/stage_emitter.hpp"
#include "expr/jit_codegen/stage_ir.hpp"
#include "pipeline/gpu_scheduler/subpage_decode.hpp"
#include "tenzza_expr_api.h"
#include "tenzza_primitives_api.h"
#include "tenzza_storage_api.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <dispatch/dispatch.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace {
using namespace tenzza::pipeline::gpu_sched;
using namespace tenzza::jit;

constexpr uint32_t kMetalMaxFilterCols = 16u;
constexpr uint32_t kMetalMaxPayloadCols = 16u;
constexpr uint32_t kMetalMaxPreds = 32u;
constexpr uint32_t kMetalMaxGroupKeys = 4u;
constexpr uint32_t kMetalMaxAggs = 16u;
constexpr uint32_t kMetalWaveRingSlots = 2u;
constexpr uint32_t kMetalWaveThreadsPerTg = 256u;
constexpr uint32_t kMetalWarmWaveRows = 262144u;
constexpr uint32_t kMetalStageFlagFdStripped = 1u << 0u;
constexpr uint32_t kMetalStageFlagMetalDialectJit = 1u << 1u;
constexpr uint32_t kMetalStageFlagAsyncDoubleBuffered = 1u << 2u;

// Host <-> MSL ABI Struct Mirrors (exact layout parity with tzdb_decode.metal)
struct MetalStageA0Partial { uint64_t lo = 0ULL, hi = 0ULL, cnt = 0ULL; };
static_assert(sizeof(MetalStageA0Partial) == 24u, "MetalStageA0Partial ABI size");
struct MetalStageAggSlot { uint64_t u32_gpu_addr = 0ULL, u64_gpu_addr = 0ULL, cnt_gpu_addr = 0ULL; };
static_assert(sizeof(MetalStageAggSlot) == 24u, "MetalStageAggSlot ABI size");
struct MetalSchedColGpu { uint64_t vals_gpu_addr = 0ULL, pfx8_gpu_addr = 0ULL, valid_gpu_addr = 0ULL; };
static_assert(sizeof(MetalSchedColGpu) == 24u, "MetalSchedColGpu ABI size");
struct MetalSchedPredGpu {
    uint32_t col_slot = 0u, op = 0u, flags = 0u, in_set_off = 0u, in_set_cnt = 0u, _pad0 = 0u;
    int64_t lo_i64 = 0LL, hi_i64 = 0LL;
    uint64_t lo_f64_bits = 0ULL, hi_f64_bits = 0ULL;
};
static_assert(sizeof(MetalSchedPredGpu) == 56u, "MetalSchedPredGpu ABI size");
struct MetalSchedPredCfg { uint32_t num_rows = 0u, num_preds = 0u, rows_per_sp = 0u, num_sps = 0u, keep_existing_mask = 0u, _pad0 = 0u; };
static_assert(sizeof(MetalSchedPredCfg) == 24u, "MetalSchedPredCfg ABI size");
struct MetalSchedSipCfg {
    uint64_t bloom_mask = 0ULL, bloom_seed = 0ULL, ht_slot_count = 0ULL, row_start = 0ULL;
    uint32_t num_rows = 0u, rows_per_sp = 0u, num_sps = 0u, join_kind = 0u;
    uint32_t bloom_enabled = 0u, has_ht_payloads = 0u, pair_mode = 0u, max_pairs = 0u;
};
static_assert(sizeof(MetalSchedSipCfg) == 64u, "MetalSchedSipCfg ABI size");
struct MetalSchedAggSpecGpu { uint32_t agg_op = 0u, col_slot = 0u, is_signed = 0u, is_u64 = 0u; };
static_assert(sizeof(MetalSchedAggSpecGpu) == 16u, "MetalSchedAggSpecGpu ABI size");
struct MetalSchedAggCfg {
    uint32_t num_rows = 0u, num_group_keys = 0u, num_aggs = 0u, ht_cap = 0u, max_groups = 0u, use_row_pairs = 0u;
    uint32_t key_slots[4] = {0u, 0u, 0u, 0u};
    uint32_t fd_strip_mask = 0u, _pad0 = 0u;
};
static_assert(sizeof(MetalSchedAggCfg) == 48u, "MetalSchedAggCfg ABI size");
struct MetalSchedRadixCfg { uint32_t num_rows = 0u, num_group_keys = 0u, num_val_cols = 0u, num_parts = 0u, rec_stride_u64 = 0u, phase = 0u, _pad0 = 0u, _pad1 = 0u; };
static_assert(sizeof(MetalSchedRadixCfg) == 32u, "MetalSchedRadixCfg ABI size");

// ============================================================================
// Handle Registry, StageIR MetalDialect Cache, Wave Pipelines & Double-Buffer Ring
// ============================================================================

struct MetalSchedHandle {
    int32_t device_id = 0;
    TenzzaGpuSchedulerConfig cfg{};
    id<MTLCommandQueue> wave_queue = nil;
    std::mutex mu;
    TenzzaGpuSchedulerStats last_stats{};
};

struct MetalSchedRegistry {
    std::mutex mu;
    std::atomic<uint64_t> next_handle{1ULL};
    std::unordered_map<uint64_t, std::shared_ptr<MetalSchedHandle>> handles;
};

MetalSchedRegistry &GetMetalSchedRegistry() {
    static auto *reg = new MetalSchedRegistry();
    return *reg;
}

std::shared_ptr<MetalSchedHandle> LookupMetalHandle(uint64_t h) {
    if (!h) return nullptr;
    auto &reg = GetMetalSchedRegistry();
    std::lock_guard<std::mutex> lk(reg.mu);
    auto it = reg.handles.find(h);
    return (it == reg.handles.end()) ? nullptr : it->second;
}

struct MetalStageKernelEntry {
    id<MTLComputePipelineState> pipeline = nil;
    std::string entry_name;
    uint32_t approx_smem_bytes = 0u;
};

class MetalStageKernelCache {
public:
    static MetalStageKernelCache &Instance() { static auto *inst = new MetalStageKernelCache(); return *inst; }

    bool GetOrCompile(const StageIR &canon_ir, const StageSignature &sig,
                      MetalStageKernelEntry &out, std::string &error_out) {
        const std::string key = sig.FormatHex();
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (auto it = cache_.find(key); it != cache_.end()) { out = it->second; return true; }
        }
        MetalDialect dialect;
        StageEmitter emitter(dialect);
        const StageEmitResult emitted = emitter.Emit(canon_ir, sig);
        if (!emitted.ok) { error_out = emitted.error; return false; }
        @autoreleasepool {
            id<MTLDevice> dev = m8::device();
            if (!dev) { error_out = "MetalStageKernelCache: nil MTLDevice"; return false; }
            NSError *err = nil;
            id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:emitted.source.c_str()]
                                                   options:nil
                                                     error:&err];
            if (!lib) {
                error_out = err ? std::string(err.localizedDescription.UTF8String) : "newLibraryWithSource failed";
                return false;
            }
            id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:emitted.entry_name.c_str()]];
            id<MTLComputePipelineState> pso = fn ? [dev newComputePipelineStateWithFunction:fn error:&err] : nil;
            if (!pso) { error_out = "MetalStageKernelCache: pipeline creation failed"; return false; }
            std::lock_guard<std::mutex> lk(mu_);
            out = cache_.emplace(key, MetalStageKernelEntry{pso, emitted.entry_name, emitted.approx_smem_bytes}).first->second;
            return true;
        }
    }

private:
    std::mutex mu_;
    std::unordered_map<std::string, MetalStageKernelEntry> cache_;
};

struct MetalWavePipelines {
    id<MTLComputePipelineState> eval_preds = nil, sip_probe = nil, agg_grouped = nil, radix_partition = nil, radix_prefix = nil;
    bool ok = false;
};

const MetalWavePipelines &GetMetalWavePipelines() {
    static std::mutex mu;
    static MetalWavePipelines pipes;
    std::lock_guard<std::mutex> lk(mu);
    if (pipes.ok) return pipes;
    @autoreleasepool {
        if (!m8::device()) return pipes;
        pipes.eval_preds = m8::getPipeline("metal_sched_eval_preds");
        pipes.sip_probe = m8::getPipeline("metal_sched_sip_probe");
        pipes.agg_grouped = m8::getPipeline("metal_sched_wave_agg_grouped");
        pipes.radix_partition = m8::getPipeline("metal_sched_radix_partition");
        pipes.radix_prefix = m8::getPipeline("metal_sched_radix_prefix");
        pipes.ok = (pipes.eval_preds && pipes.sip_probe && pipes.agg_grouped &&
                    pipes.radix_partition && pipes.radix_prefix);
    }
    return pipes;
}

id<MTLBuffer> AllocSharedMetalBuf(size_t bytes) {
    id<MTLDevice> dev = m8::device();
    return dev ? [dev newBufferWithLength:static_cast<NSUInteger>(std::max<size_t>(bytes, 64u))
                                  options:MTLResourceStorageModeShared] : nil;
}

void EncodeUseIndirectResources(id<MTLComputeCommandEncoder> enc, const std::vector<id<MTLBuffer>> &resources) {
    for (id<MTLBuffer> buf : resources)
        if (buf != nil) [enc useResource:buf usage:(MTLResourceUsageRead | MTLResourceUsageWrite)];
}

void BindStageCommonBuffers(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> pso,
                            id<MTLBuffer> meta, id<MTLBuffer> consts, id<MTLBuffer> dummy, uint64_t nr64) {
    [enc setComputePipelineState:pso];
    [enc setBuffer:meta offset:0 atIndex:0];
    [enc setBuffer:consts offset:0 atIndex:1];
    [enc setBuffer:dummy offset:0 atIndex:2];
    [enc setBytes:&nr64 length:8 atIndex:3];
}

struct MetalWaveSlot {
    dispatch_semaphore_t sem = nullptr;
    id<MTLCommandBuffer> cmd_buf = nil;
    std::atomic<bool> failed{false};
    bool in_flight = false;
    id<MTLBuffer> uma_staging = nil, wave_vals = nil, wave_mask = nil, wave_meta = nil;
    std::vector<id<MTLBuffer>> keep_alive;
    std::function<void()> on_drain;

    MetalWaveSlot() { sem = dispatch_semaphore_create(1); }
    ~MetalWaveSlot() = default;
    MetalWaveSlot(const MetalWaveSlot &) = delete;
    MetalWaveSlot &operator=(const MetalWaveSlot &) = delete;

    bool ensureBuf(id<MTLBuffer> &buf, size_t need) {
        if (buf != nil && static_cast<size_t>(buf.length) >= need) return true;
        return (buf = AllocSharedMetalBuf(need)) != nil;
    }
};

// 2-slot double-buffered async MTLCommandBuffer wave ring (`ring_slot = wave_idx & 1u`).
class MetalWaveRing {
public:
    explicit MetalWaveRing(id<MTLCommandQueue> q) : queue_(q) {}
    ~MetalWaveRing() { (void)drainAll(false); }
    MetalWaveRing(const MetalWaveRing &) = delete;
    MetalWaveRing &operator=(const MetalWaveRing &) = delete;
    id<MTLCommandQueue> queue() const noexcept { return queue_; }

    MetalWaveSlot *acquireSlot(uint32_t slotIdx, bool &okOut, bool invoke_callbacks = true) {
        okOut = true;
        MetalWaveSlot &s = slots_[slotIdx & 1u];
        dispatch_semaphore_wait(s.sem, DISPATCH_TIME_FOREVER);
        if (s.in_flight) {
            if (s.cmd_buf != nil) {
                [s.cmd_buf waitUntilCompleted];
                if (s.cmd_buf.status != MTLCommandBufferStatusCompleted) s.failed.store(true, std::memory_order_release);
            }
            if (s.failed.load(std::memory_order_acquire)) okOut = false;
            if (invoke_callbacks && okOut && s.on_drain) s.on_drain();
            s.on_drain = nullptr; s.cmd_buf = nil; s.keep_alive.clear(); s.in_flight = false;
        }
        s.failed.store(false, std::memory_order_relaxed);
        return &s;
    }

    void releaseUnusedSlot(uint32_t slotIdx) {
        MetalWaveSlot &s = slots_[slotIdx & 1u];
        s.keep_alive.clear(); s.on_drain = nullptr;
        dispatch_semaphore_signal(s.sem);
    }

    void submitSlotAsync(uint32_t slotIdx, id<MTLCommandBuffer> cmdBuf, std::function<void()> onDrain = nullptr) {
        MetalWaveSlot &s = slots_[slotIdx & 1u];
        if (cmdBuf == nil) {
            s.failed.store(true, std::memory_order_release);
            s.on_drain = nullptr; s.keep_alive.clear(); s.in_flight = false;
            dispatch_semaphore_signal(s.sem);
            return;
        }
        s.cmd_buf = cmdBuf; s.in_flight = true; s.on_drain = std::move(onDrain);
        dispatch_semaphore_t sem = s.sem;
        std::atomic<bool> *errPtr = &s.failed;
        [cmdBuf addCompletedHandler:^(id<MTLCommandBuffer> cb) {
            if (cb.status != MTLCommandBufferStatusCompleted) errPtr->store(true, std::memory_order_release);
            dispatch_semaphore_signal(sem);
        }];
        [cmdBuf commit];
    }

    bool drainAll(bool invoke_callbacks = true) {
        bool ok = true;
        for (uint32_t i = 0u; i < kMetalWaveRingSlots; ++i) {
            bool slot_ok = true;
            (void)acquireSlot(i, slot_ok, invoke_callbacks);
            releaseUnusedSlot(i);
            if (!slot_ok) ok = false;
        }
        return ok;
    }

private:
    id<MTLCommandQueue> queue_ = nil;
    std::array<MetalWaveSlot, kMetalWaveRingSlots> slots_;
};

struct ScopedWaveSlot {
    MetalWaveRing &ring;
    uint32_t slot_idx = 0u;
    MetalWaveSlot *slot = nullptr;
    bool armed = true;

    ScopedWaveSlot(MetalWaveRing &r, uint32_t idx, bool &okOut)
        : ring(r), slot_idx(idx), slot(r.acquireSlot(idx, okOut)) {}
    ~ScopedWaveSlot() { if (armed) ring.releaseUnusedSlot(slot_idx); }
    ScopedWaveSlot(const ScopedWaveSlot &) = delete;
    ScopedWaveSlot &operator=(const ScopedWaveSlot &) = delete;

    MetalWaveSlot *operator->() const noexcept { return slot; }
    MetalWaveSlot &operator*() const noexcept { return *slot; }
    void submitAsync(id<MTLCommandBuffer> cmd, std::function<void()> onDrain = nullptr) {
        armed = false;
        ring.submitSlotAsync(slot_idx, cmd, std::move(onDrain));
    }
};

struct ScopedRingCancelGuard {
    MetalWaveRing &ring;
    bool armed = true;
    explicit ScopedRingCancelGuard(MetalWaveRing &r) : ring(r) {}
    ~ScopedRingCancelGuard() { if (armed) (void)ring.drainAll(false); }
    void disarm() noexcept { armed = false; }
    ScopedRingCancelGuard(const ScopedRingCancelGuard &) = delete;
    ScopedRingCancelGuard &operator=(const ScopedRingCancelGuard &) = delete;
};

// ============================================================================
// POSIX I/O, .tzdb Outer/Sub-Page Proxy, ZoneMap & Shared Staging Helpers
// ============================================================================

bool IsUmaCancelled(uint64_t tok) noexcept {
    return tok ? (tenzza_cancel_token_is_cancelled(tok) != 0) : m8::cancelled();
}

bool PreadExact(int fd, uint64_t off, uint64_t len, uint8_t *dst) noexcept {
    if (fd < 0) return false;
    for (uint64_t done = 0ULL; done < len;) {
        const ssize_t n = ::pread(fd, dst + done, static_cast<size_t>(len - done), static_cast<off_t>(off + done));
        if (n < 0) { if (errno == EINTR) continue; return false; }
        if (n == 0) return false;
        done += static_cast<uint64_t>(n);
    }
    return true;
}

bool PwriteExactFd(int fd, uint64_t off, const uint8_t *src, size_t len) noexcept {
    for (size_t done = 0u; done < len;) {
        const ssize_t n = ::pwrite(fd, src + done, len - done, static_cast<off_t>(off + done));
        if (n < 0) { if (errno == EINTR) continue; return false; }
        if (n == 0) return false;
        done += static_cast<size_t>(n);
    }
    return true;
}

struct MetalZstdFns {
    size_t (*decompress)(void *, size_t, const void *, size_t) = nullptr;
    unsigned (*is_error)(size_t) = nullptr;
};

const MetalZstdFns &GetMetalZstdFns() {
    static const MetalZstdFns fns = []() {
        MetalZstdFns r{};
        auto try_l = [&](void *h) {
            if (!h) return false;
            auto d = reinterpret_cast<size_t (*)(void *, size_t, const void *, size_t)>(dlsym(h, "ZSTD_decompress"));
            auto e = reinterpret_cast<unsigned (*)(size_t)>(dlsym(h, "ZSTD_isError"));
            if (d && e) { r.decompress = d; r.is_error = e; return true; }
            return false;
        };
        if (try_l(RTLD_DEFAULT)) return r;
        for (const char *n : {"libzstd.dylib", "libzstd.1.dylib", "libzstd.so.1", "libzstd.so"})
            if (try_l(dlopen(n, RTLD_LAZY | RTLD_LOCAL))) return r;
        return r;
    }();
    return fns;
}

bool DecompressOuterBlockUma(uint8_t codec, const uint8_t *src, uint32_t sb, uint8_t *dst, uint32_t eb) {
    if (!eb) return sb == 0u;
    if (codec == TENZZA_CODEC_NONE) { if (sb != eb) return false; std::memcpy(dst, src, eb); return true; }
    if (codec == TENZZA_CODEC_SNAPPY || codec == TENZZA_CODEC_LZ4_RAW ||
        codec == TENZZA_CODEC_RANS_32 || codec == TENZZA_CODEC_LZ4_RANS) {
        uint32_t act = 0u;
        return tenzza_cpu_block_decompress(codec, src, sb, dst, eb, &act) == TENZZA_CODEC_OK && act == eb;
    }
    if (codec == TENZZA_CODEC_ZSTD) {
        const auto &z = GetMetalZstdFns();
        if (z.decompress && z.is_error) { const size_t r = z.decompress(dst, eb, src, sb); if (!z.is_error(r) && r == eb) return true; }
        TenzzaCodecPageDesc pd{}; pd.compressed_bytes = sb; pd.expected_uncompressed_bytes = eb; pd.codec = TENZZA_CODEC_ZSTD;
        uint32_t act = 0u; int32_t st = 0;
        return tenzza_codec_decompress_batch(&pd, 1u, src, sb, dst, eb, TENZZA_CODEC_FLAG_HOST_IO, nullptr, &act, &st) == TENZZA_CODEC_OK &&
               st == TENZZA_CODEC_OK && act == eb;
    }
    return false;
}

struct MetalOuterFrameInfo {
    TzdbOuterFrameHeader hdr{};
    std::vector<TzdbOuterBlockDesc> blocks;
    std::vector<uint32_t> block_uncomp_offs;
    uint64_t data_base_off = 0ULL;
};

bool ParseOuterFrameHeaderUma(const TenzzaGpuSchedColChunkMeta &m, MetalOuterFrameInfo &out) {
    if (m.compressed_bytes < sizeof(TzdbOuterFrameHeader) ||
        !PreadExact(m.fd, m.file_offset, sizeof(TzdbOuterFrameHeader), reinterpret_cast<uint8_t *>(&out.hdr)) ||
        out.hdr.magic != TZDB_OUTER_FRAME_MAGIC || !out.hdr.num_blocks || out.hdr.num_blocks > 4096u) return false;
    const uint64_t desc_b = static_cast<uint64_t>(out.hdr.num_blocks) * sizeof(TzdbOuterBlockDesc);
    const uint64_t hdr_tot = sizeof(TzdbOuterFrameHeader) + desc_b;
    if (hdr_tot > m.compressed_bytes) return false;
    out.blocks.resize(out.hdr.num_blocks);
    if (!PreadExact(m.fd, m.file_offset + sizeof(TzdbOuterFrameHeader), desc_b, reinterpret_cast<uint8_t *>(out.blocks.data())) ||
        !ValidateOuterFrameBlocks(out.hdr, out.blocks, m.compressed_bytes, m.uncompressed_bytes, hdr_tot)) return false;
    out.block_uncomp_offs.resize(out.hdr.num_blocks, 0u);
    uint64_t acc = 0ULL;
    for (uint32_t b = 0u; b < out.hdr.num_blocks; ++b) { out.block_uncomp_offs[b] = static_cast<uint32_t>(acc); acc += out.blocks[b].uncompressed_bytes; }
    out.data_base_off = m.file_offset + hdr_tot;
    return true;
}

bool ReadOuterBlockUma(const TenzzaGpuSchedColChunkMeta &m, const MetalOuterFrameInfo &fi, uint32_t bi, uint8_t *dst) {
    if (bi >= fi.blocks.size()) return false;
    const auto &bd = fi.blocks[bi];
    if (!bd.compressed_bytes && !bd.uncompressed_bytes) return true;
    std::vector<uint8_t> comp(bd.compressed_bytes);
    return PreadExact(m.fd, fi.data_base_off + bd.payload_offset, bd.compressed_bytes, comp.data()) &&
           DecompressOuterBlockUma(bd.codec, comp.data(), bd.compressed_bytes, dst, bd.uncompressed_bytes);
}

bool ReadAndDecodeWholeRgUma(const TenzzaGpuSchedColChunkMeta &m, std::vector<uint8_t> &raw_out) {
    if (m.validity_mode == TZDB_VAL_ALL_NULL) { raw_out.assign(16u, 0u); return true; }
    if (m.outer_codec == TENZZA_CODEC_NONE) {
        raw_out.resize(m.compressed_bytes);
        if (!PreadExact(m.fd, m.file_offset, m.compressed_bytes, raw_out.data())) return false;
    } else {
        MetalOuterFrameInfo fi{};
        if (!ParseOuterFrameHeaderUma(m, fi)) return false;
        raw_out.assign(fi.hdr.uncompressed_bytes, 0u);
        for (uint32_t b = 0u; b < fi.hdr.num_blocks; ++b) {
            const uint32_t uo = fi.block_uncomp_offs[b];
            if (static_cast<uint64_t>(uo) + fi.blocks[b].uncompressed_bytes > raw_out.size() ||
                !ReadOuterBlockUma(m, fi, b, raw_out.data() + uo)) return false;
        }
    }
    return PreprocessWholeRgInPlace(raw_out, m.inner_codec, m.validity_mode, m.row_count, m.elem_bytes);
}

struct MetalSubPageCache {
    uint8_t eff_layout = TZDB_SP_LAYOUT_WHOLE_RG;
    MetalOuterFrameInfo outer_frame{};
    std::vector<uint8_t> cached_hdr, cached_val_rg;
    uint32_t first_sp_blk = 0u, plane_count = 0u;
};

bool PrepareSubPageCacheUma(const TenzzaGpuSchedColChunkMeta &m, uint8_t eff, uint32_t nsp, MetalSubPageCache &c) {
    c.eff_layout = eff;
    if (eff == TZDB_SP_LAYOUT_WHOLE_RG) return true;
    const auto &sp = m.subpage_entry;
    if (eff == TZDB_SP_LAYOUT_CONTIGUOUS_INNER || eff == TZDB_SP_LAYOUT_PLANAR_INNER) {
        c.plane_count = (eff == TZDB_SP_LAYOUT_PLANAR_INNER) ? ((sp.flags >> 8u) & 0xFFu) : 0u;
        const uint32_t hb = (m.inner_codec == TZDB_INNER_RAW_FIXED) ? 0u : sp.header_bytes;
        if (!hb) return true;
        if (hb > m.compressed_bytes) return false;
        c.cached_hdr.resize(hb);
        return PreadExact(m.fd, m.file_offset, hb, c.cached_hdr.data()) &&
               (m.inner_codec != TZDB_INNER_VARCHAR_DICT_SUBSTREAM || ExpandVarcharDictSubstreamHeaderIfNeeded(c.cached_hdr));
    }
    if (eff == TZDB_SP_LAYOUT_VARCHAR_RAW_SPLIT && m.outer_codec == TENZZA_CODEC_NONE) return true;
    if (!ParseOuterFrameHeaderUma(m, c.outer_frame)) return false;
    c.first_sp_blk = sp.aux_u32;
    c.plane_count = (eff == TZDB_SP_LAYOUT_ALIGNED_OUTER_PLANAR) ? ((sp.flags >> 8u) & 0xFFu) : 1u;
    const uint32_t need = (eff == TZDB_SP_LAYOUT_VARCHAR_RAW_SPLIT) ? (2u * nsp) : (c.plane_count * nsp);
    if (c.first_sp_blk + need > c.outer_frame.hdr.num_blocks) return false;
    if (eff != TZDB_SP_LAYOUT_VARCHAR_RAW_SPLIT && c.first_sp_blk > 0u) {
        uint64_t end = 0ULL;
        for (uint32_t b = 0u; b < c.first_sp_blk; ++b)
            end = std::max<uint64_t>(end, static_cast<uint64_t>(c.outer_frame.block_uncomp_offs[b]) + c.outer_frame.blocks[b].uncompressed_bytes);
        c.cached_hdr.assign(static_cast<size_t>(end), 0u);
        for (uint32_t b = 0u; b < c.first_sp_blk; ++b)
            if (!ReadOuterBlockUma(m, c.outer_frame, b, c.cached_hdr.data() + c.outer_frame.block_uncomp_offs[b])) return false;
        if (sp.header_bytes && sp.header_bytes < c.cached_hdr.size()) c.cached_hdr.resize(sp.header_bytes);
        if (m.inner_codec == TZDB_INNER_VARCHAR_DICT_SUBSTREAM && !ExpandVarcharDictSubstreamHeaderIfNeeded(c.cached_hdr)) return false;
    }
    if (CodecHasTrailingValidityBitmask(m.inner_codec, m.validity_mode) && (sp.flags & TZDB_SP_FLAG_OUTER_VAL_BLOCK)) {
        const uint32_t vb = c.outer_frame.hdr.num_blocks - 1u, rvb = tzdb_valid_bitmask_bytes(m.row_count);
        if (vb < c.first_sp_blk + need || c.outer_frame.blocks[vb].uncompressed_bytes < rvb) return false;
        std::vector<uint8_t> tmp(c.outer_frame.blocks[vb].uncompressed_bytes);
        if (!ReadOuterBlockUma(m, c.outer_frame, vb, tmp.data())) return false;
        c.cached_val_rg.assign(tmp.end() - static_cast<std::ptrdiff_t>(rvb), tmp.end());
    }
    return true;
}

bool AssembleSubPageIntoUma(const TenzzaGpuSchedColChunkMeta &m, const MetalSubPageCache &c,
                            uint32_t sl, uint32_t nsp, uint32_t rps, uint32_t rg_rows,
                            uint8_t *dst, uint64_t cap, uint64_t &written_out) {
    const uint32_t r0 = sl * rps, r1 = (sl + 1u == nsp) ? rg_rows : std::min<uint32_t>(rg_rows, r0 + rps);
    const uint32_t sr = (r1 > r0) ? (r1 - r0) : 0u;
    const auto &sp = m.subpage_entry;
    const uint32_t vlen = CodecHasTrailingValidityBitmask(m.inner_codec, m.validity_mode) ? SpValidBitmaskBytes(sr) : 0u;
    auto copy_val = [&](uint32_t voff, bool is_outer) -> bool {
        if (!vlen) return true;
        if (!is_outer) return PreadExact(m.fd, m.file_offset + sp.valid_offset + (static_cast<uint64_t>(sl) * rps) / 8ULL, vlen, dst + voff);
        const size_t bo = static_cast<size_t>((sl * rps) / 8u);
        if (bo + vlen > c.cached_val_rg.size()) return false;
        std::memcpy(dst + voff, c.cached_val_rg.data() + bo, vlen);
        return true;
    };
    AssembledSubPageHeader ah{}; ah.magic = kAssembledSpMagic; ah.sp_rows = sr;
    if (c.eff_layout == TZDB_SP_LAYOUT_VARCHAR_RAW_SPLIT) {
        const uint32_t ob = (sr + 1u) * 4u;
        if (!ValidateAssembledSubPage(m.inner_codec, m.elem_bytes, m.row_count, sr, nullptr, 0u, ob, 0u)) return false;
        const bool unc = (m.outer_codec == TENZZA_CODEC_NONE);
        const uint32_t slen = unc ? (sp.sp_offsets[sl + 1u] - sp.sp_offsets[sl])
                                  : c.outer_frame.blocks[c.first_sp_blk + nsp + sl].uncompressed_bytes;
        const uint32_t soff = SpAlignUp8(32u + ob), voff = vlen ? SpAlignUp8(soff + slen) : 0u;
        const uint64_t tot = vlen ? (voff + vlen) : (soff + slen);
        if (tot > cap) return false;
        ah.data_offset = 32u; ah.data_bytes = ob; ah.aux_offset = soff; ah.aux_bytes = slen; ah.valid_offset = voff;
        std::memcpy(dst, &ah, 32u);
        if (unc) {
            if (!PreadExact(m.fd, m.file_offset + 16ULL + static_cast<uint64_t>(r0) * 4ULL, ob, dst + 32u) ||
                (slen && !PreadExact(m.fd, m.file_offset + sp.sp_offsets[sl], slen, dst + soff)) || !copy_val(voff, false)) return false;
        } else {
            const uint32_t obi = c.first_sp_blk + sl, sbi = c.first_sp_blk + nsp + sl, oub = c.outer_frame.blocks[obi].uncompressed_bytes;
            if ((oub != sr * 4u && oub != ob) || !ReadOuterBlockUma(m, c.outer_frame, obi, dst + 32u)) return false;
            if (oub == sr * 4u) SpWriteU32Le(dst + 32u + static_cast<size_t>(sr) * 4u, (sr ? SpReadU32Le(dst + 32u) : 0u) + slen);
            if ((slen && !ReadOuterBlockUma(m, c.outer_frame, sbi, dst + soff)) || !copy_val(voff, true)) return false;
        }
        written_out = tot; return true;
    }
    const uint32_t hlen = static_cast<uint32_t>(c.cached_hdr.size()), doff = 32u + SpAlignUp8(hlen);
    const uint32_t dlen = (c.eff_layout == TZDB_SP_LAYOUT_CONTIGUOUS_INNER) ? (sp.sp_offsets[sl + 1u] - sp.sp_offsets[sl])
                        : (c.eff_layout == TZDB_SP_LAYOUT_ALIGNED_OUTER_BLOCKS) ? c.outer_frame.blocks[c.first_sp_blk + sl].uncompressed_bytes
                        : (c.plane_count * sr);
    if (!ValidateAssembledSubPage(m.inner_codec, m.elem_bytes, m.row_count, sr, c.cached_hdr.empty() ? nullptr : c.cached_hdr.data(), hlen, dlen, sr)) return false;
    const uint32_t voff = vlen ? SpAlignUp8(doff + dlen) : 0u;
    const uint64_t tot = vlen ? (voff + vlen) : (doff + dlen);
    if (tot > cap) return false;
    ah.header_bytes = hlen; ah.data_offset = doff; ah.data_bytes = dlen; ah.valid_offset = voff; ah.aux_bytes = sr;
    std::memcpy(dst, &ah, 32u);
    if (hlen) std::memcpy(dst + 32u, c.cached_hdr.data(), hlen);
    if (c.eff_layout == TZDB_SP_LAYOUT_CONTIGUOUS_INNER) {
        if ((dlen && !PreadExact(m.fd, m.file_offset + sp.sp_offsets[sl], dlen, dst + doff)) || !copy_val(voff, false)) return false;
    } else if (c.eff_layout == TZDB_SP_LAYOUT_ALIGNED_OUTER_BLOCKS) {
        if (!ReadOuterBlockUma(m, c.outer_frame, c.first_sp_blk + sl, dst + doff) || !copy_val(voff, true)) return false;
    } else if (c.eff_layout == TZDB_SP_LAYOUT_PLANAR_INNER || c.eff_layout == TZDB_SP_LAYOUT_ALIGNED_OUTER_PLANAR) {
        const bool is_o = (c.eff_layout == TZDB_SP_LAYOUT_ALIGNED_OUTER_PLANAR);
        for (uint32_t p = 0u; p < c.plane_count; ++p) {
            if (is_o) {
                const uint32_t bi = c.first_sp_blk + p * nsp + sl;
                if (c.outer_frame.blocks[bi].uncompressed_bytes != sr || !ReadOuterBlockUma(m, c.outer_frame, bi, dst + doff + p * sr)) return false;
            } else if (!PreadExact(m.fd, m.file_offset + sp.sp_offsets[0] + static_cast<uint64_t>(p) * m.row_count + r0, sr, dst + doff + p * sr)) return false;
        }
        if (!copy_val(voff, is_o)) return false;
    } else return false;
    written_out = tot; return true;
}

CodecDecodeMeta MakeDecodeMetaUma(const TenzzaGpuSchedColChunkMeta &m, uint8_t eff) noexcept {
    return CodecDecodeMeta{m.row_count, m.inner_codec, m.validity_mode, m.elem_bytes, m.is_signed, m.is_floating, eff, 0u};
}

int32_t InferMetalDType(const TenzzaGpuSchedColChunkMeta &m) noexcept {
    if (m.is_floating) return (m.elem_bytes == 4u) ? TENZZA_DTYPE_F32 : TENZZA_DTYPE_F64;
    if (m.is_signed) return (m.elem_bytes == 1u) ? TENZZA_DTYPE_I8 : (m.elem_bytes == 2u) ? TENZZA_DTYPE_I16 : (m.elem_bytes == 4u) ? TENZZA_DTYPE_I32 : TENZZA_DTYPE_I64;
    return (m.elem_bytes == 1u) ? TENZZA_DTYPE_U8 : (m.elem_bytes == 2u) ? TENZZA_DTYPE_U16 : (m.elem_bytes == 4u) ? TENZZA_DTYPE_U32 : TENZZA_DTYPE_U64;
}

uint32_t NextPow2Uma(uint32_t v) noexcept {
    if (v <= 1u) return 1u;
    --v; v |= v >> 1u; v |= v >> 2u; v |= v >> 4u; v |= v >> 8u; v |= v >> 16u;
    return v + 1u;
}

void ResolveRgSpLayoutUma(const TenzzaGpuSchedColChunkMeta &ref_m, const TenzzaGpuSchedColChunkMeta *pay,
                          uint32_t nr, uint32_t np, uint32_t rg, uint32_t &rows_o, uint32_t &rps_o, uint32_t &nsp_o) noexcept {
    const TenzzaGpuSchedColChunkMeta *sp_ref = &ref_m;
    uint32_t best = (ref_m.subpage_entry.num_subpages <= TZDB_SUBPAGES_PER_RG) ? ref_m.subpage_entry.num_subpages : 0u;
    for (uint32_t pc = 0u; pc < np; ++pc) {
        const auto &c = pay[pc * nr + rg];
        if (c.subpage_entry.num_subpages > best && c.subpage_entry.num_subpages <= TZDB_SUBPAGES_PER_RG) { best = c.subpage_entry.num_subpages; sp_ref = &c; }
    }
    rows_o = ref_m.row_count;
    rps_o = sp_ref->subpage_entry.rows_per_sp ? sp_ref->subpage_entry.rows_per_sp : TZDB_SUBPAGE_ROWS;
    nsp_o = (sp_ref->subpage_entry.num_subpages && sp_ref->subpage_entry.num_subpages <= TZDB_SUBPAGES_PER_RG)
                ? sp_ref->subpage_entry.num_subpages : std::min<uint32_t>(TZDB_SUBPAGES_PER_RG, std::max<uint32_t>(1u, (rows_o + rps_o - 1u) / rps_o));
}

template <typename T>
bool ZoneRangePrunes(uint32_t op, T r0, T r1, T lo, T hi, bool gt_ge) noexcept {
    return (op == TENZZA_GPUSCHED_PRED_EQ && (lo < r0 || lo > r1)) || (op == TENZZA_GPUSCHED_PRED_LT && r0 >= lo) ||
           (op == TENZZA_GPUSCHED_PRED_LE && r0 > lo) || (gt_ge && op == TENZZA_GPUSCHED_PRED_GT && r1 <= lo) ||
           (gt_ge && op == TENZZA_GPUSCHED_PRED_GE && r1 < lo) || (op == TENZZA_GPUSCHED_PRED_BETWEEN && (r1 < lo || r0 > hi));
}

bool RgZoneMapMayMatchUma(const TenzzaGpuSchedPredSpec *preds, uint32_t np,
                          const TenzzaGpuSchedColChunkMeta *f_chunks, uint32_t nr, uint32_t rg) noexcept {
    for (uint32_t p = 0u; p < np; ++p) {
        const auto &pr = preds[p];
        if (pr.e3_prog_or_null) continue;
        const auto &fm = f_chunks[pr.col_slot * nr + rg];
        if (pr.op == TENZZA_GPUSCHED_PRED_IS_NULL) {
            if (fm.validity_mode == TZDB_VAL_ALL_VALID || (!IsVarcharInnerCodec(fm.inner_codec) && fm.has_zone_map && !fm.null_count)) return false;
            continue;
        }
        if (fm.validity_mode == TZDB_VAL_ALL_NULL) return false;
        if (pr.op == TENZZA_GPUSCHED_PRED_IS_NOT_NULL || IsVarcharInnerCodec(fm.inner_codec) || !fm.has_zone_map) continue;
        if (pr.flags & kPredFlagIsFloat) {
            if (tenzza::common::semantics::IsNaNF64(fm.min_f64) || tenzza::common::semantics::IsNaNF64(fm.max_f64) ||
                tenzza::common::semantics::IsNaNF64(pr.lo_f64) || (pr.op == TENZZA_GPUSCHED_PRED_BETWEEN && tenzza::common::semantics::IsNaNF64(pr.hi_f64))) continue;
            if (ZoneRangePrunes(pr.op, tenzza::common::semantics::DoubleTotalOrderKey(fm.min_f64),
                                tenzza::common::semantics::DoubleTotalOrderKey(fm.max_f64),
                                tenzza::common::semantics::DoubleTotalOrderKey(pr.lo_f64),
                                tenzza::common::semantics::DoubleTotalOrderKey(pr.hi_f64), false)) return false;
        } else if (pr.flags & kPredFlagIsUnsigned) {
            if (ZoneRangePrunes(pr.op, static_cast<uint64_t>(fm.min_i64), static_cast<uint64_t>(fm.max_i64),
                                static_cast<uint64_t>(pr.lo_i64), static_cast<uint64_t>(pr.hi_i64), true)) return false;
        } else if (ZoneRangePrunes(pr.op, fm.min_i64, fm.max_i64, pr.lo_i64, pr.hi_i64, true)) return false;
    }
    return true;
}

void StageDecodedColumnForGpu(const uint8_t *raw, const TenzzaGpuSchedColChunkMeta &m, uint8_t eff,
                              uint32_t r0, uint32_t r1, uint64_t *vals, uint64_t *pfx8, uint64_t *vbits,
                              bool canonical_float_vals = false) {
    const CodecDecodeMeta dm = MakeDecodeMetaUma(m, eff);
    const bool is_f = (m.is_floating && !IsVarcharInnerCodec(m.inner_codec)), is_v = IsVarcharInnerCodec(m.inner_codec);
    for (uint32_t r = r0; r < r1; ++r) {
        int64_t iv = 0LL; double fv = 0.0; uint64_t p8 = 0ULL;
        if (DecodeSlotValue(raw, dm, r, r - r0, iv, fv, nullptr, is_v ? &p8 : nullptr)) {
            vbits[r >> 6u] |= (1ULL << (r & 63u));
            vals[r] = (is_f && !canonical_float_vals) ? tenzza::common::semantics::DoubleToBits(fv)
                                                      : static_cast<uint64_t>(iv);
            if (pfx8) pfx8[r] = is_f ? static_cast<uint64_t>(iv) : p8;
        } else { vals[r] = 0ULL; if (pfx8) pfx8[r] = 0ULL; }
    }
}

void StageTypedColumnForStageIR(const uint8_t *raw, const TenzzaGpuSchedColChunkMeta &m, uint32_t rows, uint8_t *dst, uint64_t *vbits) {
    const CodecDecodeMeta dm = MakeDecodeMetaUma(m, TZDB_SP_LAYOUT_WHOLE_RG);
    for (uint32_t r = 0u; r < rows; ++r) {
        int64_t iv = 0LL; double fv = 0.0; uint64_t rw = 0ULL;
        if (DecodeSlotValue(raw, dm, r, r, iv, fv, &rw, nullptr)) {
            vbits[r >> 6u] |= (1ULL << (r & 63u));
            std::memcpy(dst + static_cast<size_t>(r) * m.elem_bytes, &rw, m.elem_bytes);
        } else std::memset(dst + static_cast<size_t>(r) * m.elem_bytes, 0, m.elem_bytes);
    }
}

int32_t EvalE3PredMaskUma(const TenzzaExprProgramDesc *prog, const TenzzaGpuSchedColChunkMeta *f_chunks,
                          uint32_t nf, uint32_t nr, uint32_t rg, uint32_t rows,
                          const std::vector<uint8_t *> &fptrs, uint8_t *rmask) {
    const uint32_t nin = prog->num_inputs;
    if (nin > nf) return TENZZA_PRIM_ERR_INVALID_ARG;
    const size_t vb = static_cast<size_t>((rows + 63u) / 64u) * 8u;
    std::vector<void *> allocs;
    auto cleanup = [&]() { for (void *p : allocs) if (p) tenzza_device_free(p, 0); allocs.clear(); };
    auto alloc_u = [&](size_t b) -> void * {
        void *p = nullptr;
        if (tenzza_device_alloc(std::max<size_t>(b, 16u), &p, 0) != TENZZA_OK || !p) return nullptr;
        allocs.push_back(p); return p;
    };
    std::vector<TenzzaColumnView> views(nin);
    for (uint32_t i = 0u; i < nin; ++i) {
        const auto &fm = f_chunks[i * nr + rg];
        if (IsVarcharInnerCodec(fm.inner_codec)) { cleanup(); return TENZZA_PRIM_ERR_UNSUPPORTED; }
        void *dd = alloc_u(static_cast<size_t>(rows) * fm.elem_bytes), *dv = alloc_u(vb);
        if (!dd || !dv) { cleanup(); return TENZZA_PRIM_ERR_DEVICE_ALLOC; }
        std::memset(dv, 0, vb);
        StageTypedColumnForStageIR(fptrs[i], fm, rows, static_cast<uint8_t *>(dd), static_cast<uint64_t *>(dv));
        views[i].d_data = dd; views[i].d_valid_bits = static_cast<uint64_t *>(dv);
        views[i].row_count = rows; views[i].dtype = InferMetalDType(fm);
        views[i].has_nulls = (fm.validity_mode != TZDB_VAL_ALL_VALID) ? 1u : 0u;
    }
    for (uint16_t pc = 0u; pc < prog->num_instructions; ++pc) {
        const auto &ins = prog->instructions[pc];
        if (ins.opcode == TENZZA_EOP_COLUMN && ins.src0_reg < nin && ins.result_type == TENZZA_DTYPE_BOOL) {
            const auto &fm = f_chunks[static_cast<size_t>(ins.src0_reg) * nr + rg];
            if (fm.elem_bytes == 1u && !fm.is_floating && !IsVarcharInnerCodec(fm.inner_codec)) views[ins.src0_reg].dtype = TENZZA_DTYPE_BOOL;
        }
    }
    void *od = alloc_u(rows), *ov = alloc_u(vb);
    if (!od || !ov) { cleanup(); return TENZZA_PRIM_ERR_DEVICE_ALLOC; }
    TenzzaColumnView dst{}; dst.d_data = od; dst.d_valid_bits = static_cast<uint64_t *>(ov); dst.row_count = rows; dst.dtype = TENZZA_DTYPE_BOOL;
    const int32_t rc = tenzza_expr_eval_vm(prog, views.data(), nin, nullptr, 0u, &dst, 0);
    if (rc != TENZZA_EXPR_OK || !m8::flush()) {
        cleanup();
        if (rc == TENZZA_EXPR_OVERFLOW_OUT_OF_RANGE) return TENZZA_PRIM_ERR_OVERFLOW;
        if (rc == TENZZA_EXPR_ERR_UNSUPPORTED || rc == TENZZA_EXPR_ERR_NON_BINARY_COLLATION || rc == TENZZA_EXPR_ERR_PROGRAM_TOO_LARGE) return TENZZA_PRIM_ERR_UNSUPPORTED;
        return (rc == TENZZA_EXPR_ERR_INVALID_ARG) ? TENZZA_PRIM_ERR_INVALID_ARG : TENZZA_PRIM_ERR_KERNEL_LAUNCH;
    }
    const auto *ob = static_cast<const uint8_t *>(od);
    const auto *ovb = static_cast<const uint64_t *>(ov);
    for (uint32_t r = 0u; r < rows; ++r) if (!((((ovb[r >> 6u] >> (r & 63u)) & 1ULL) != 0ULL) && ob[r] != 0u)) rmask[r] = 0u;
    cleanup(); return TENZZA_PRIM_OK;
}

void WriteEmptyScalarOutputsUma(uint32_t na, const TenzzaGpuSchedAggSpec *aggs,
                                uint64_t *const *lo, int64_t *const *hi, uint8_t *const *val) noexcept {
    for (uint32_t a = 0u; a < na; ++a) {
        const uint32_t ds = aggs[a].dst_slot;
        const bool ic = (aggs[a].agg_op == TENZZA_GPUSCHED_AGG_COUNT_STAR || aggs[a].agg_op == TENZZA_GPUSCHED_AGG_COUNT_COL);
        lo[ds][0] = 0ULL; if (hi && hi[ds]) hi[ds][0] = 0LL; if (val && val[ds]) val[ds][0] = ic ? 1u : 0u;
    }
}

int32_t ValidatePredSpecs(const TenzzaGpuSchedPredSpec *preds, uint32_t np, uint32_t ncols) noexcept {
    for (uint32_t p = 0u; p < np; ++p) {
        if (preds[p].e3_prog_or_null) {
            const auto *prog = static_cast<const TenzzaExprProgramDesc *>(preds[p].e3_prog_or_null);
            if (prog->collation_is_non_binary || !prog->num_instructions || prog->output_dtype != TENZZA_DTYPE_BOOL || prog->num_inputs > ncols)
                return TENZZA_PRIM_ERR_UNSUPPORTED;
        } else if (preds[p].op > TENZZA_GPUSCHED_PRED_IN_SET || preds[p].col_slot >= ncols ||
                   (preds[p].op == TENZZA_GPUSCHED_PRED_IN_SET && preds[p].in_set_count && !preds[p].in_set_vals)) {
            return TENZZA_PRIM_ERR_INVALID_ARG;
        }
    }
    return TENZZA_PRIM_OK;
}

int32_t ValidateAggSlots(const TenzzaGpuSchedAggSpec *aggs, uint32_t na, uint32_t npay, bool allow_no_col,
                         uint64_t *const *out_lo, uint32_t order_slot, uint32_t &order_idx_out) noexcept {
    uint32_t mask = 0u; order_idx_out = 0u;
    for (uint32_t a = 0u; a < na; ++a) {
        const uint32_t ds = aggs[a].dst_slot;
        if (aggs[a].agg_op > TENZZA_GPUSCHED_AGG_MAX_F64 || ds >= na || ((mask >> ds) & 1u) || !out_lo[ds]) return TENZZA_PRIM_ERR_INVALID_ARG;
        mask |= (1u << ds);
        if (ds == order_slot) order_idx_out = a;
        if (aggs[a].agg_op != TENZZA_GPUSCHED_AGG_COUNT_STAR && aggs[a].payload_col_slot >= npay &&
            !(allow_no_col && aggs[a].payload_col_slot == TENZZA_NO_COL)) return TENZZA_PRIM_ERR_INVALID_ARG;
    }
    return TENZZA_PRIM_OK;
}

int32_t PlanRgWavePool(const TenzzaGpuSchedColChunkMeta *f_chunks, uint32_t nf,
                       const TenzzaGpuSchedColChunkMeta *p_chunks, uint32_t np, uint32_t nr,
                       bool force_whole_rg, bool check_row_eq, uint64_t vram_budget,
                       std::vector<uint8_t> &eff_layouts, uint64_t &pool_need_out) {
    pool_need_out = 4096ULL; uint64_t max_io = 0ULL;
    eff_layouts.assign(static_cast<size_t>(np) * nr, TZDB_SP_LAYOUT_WHOLE_RG);
    for (uint32_t rg = 0u; rg < nr; ++rg) {
        uint32_t rg_rows = 0u, rps = TZDB_SUBPAGE_ROWS, nsp = 1u;
        ResolveRgSpLayoutUma(nf ? f_chunks[rg] : p_chunks[rg], p_chunks, nr, np, rg, rg_rows, rps, nsp);
        const uint32_t lr0 = nsp ? (nsp - 1u) * rps : 0u;
        const uint32_t max_sp = nsp ? std::max<uint32_t>(rps, (lr0 < rg_rows) ? (rg_rows - lr0) : 0u) : rg_rows;
        uint64_t rn = 0ULL;
        for (uint32_t fc = 0u; fc < nf; ++fc) {
            const auto &m = f_chunks[fc * nr + rg];
            if (check_row_eq && m.row_count != rg_rows) return TENZZA_PRIM_ERR_INVALID_ARG;
            if (!IsSupportedScanAggChunk(m)) return TENZZA_PRIM_ERR_UNSUPPORTED;
            const uint64_t need = ComputeWholeRgSlotUpperBound(m);
            rn = tzdb_align_up_u64(rn + need, 16ULL); max_io = std::max<uint64_t>(max_io, need);
        }
        for (uint32_t pc = 0u; pc < np; ++pc) {
            const auto &m = p_chunks[pc * nr + rg];
            if (check_row_eq && m.row_count != rg_rows) return TENZZA_PRIM_ERR_INVALID_ARG;
            if (!IsSupportedScanAggChunk(m)) return TENZZA_PRIM_ERR_UNSUPPORTED;
            const uint8_t eff = force_whole_rg ? static_cast<uint8_t>(TZDB_SP_LAYOUT_WHOLE_RG) : ResolveEffectivePayloadLayout(m, nsp, rps);
            eff_layouts[pc * nr + rg] = eff;
            const uint64_t sps = ComputeSubPageSlotUpperBound(m, eff, nsp, max_sp), wh = ComputeWholeRgSlotUpperBound(m);
            rn = tzdb_align_up_u64(rn + ((eff == TZDB_SP_LAYOUT_WHOLE_RG) ? wh : std::max<uint64_t>(wh, sps * nsp)), 16ULL);
            max_io = std::max<uint64_t>(max_io, sps);
        }
        pool_need_out = std::max<uint64_t>(pool_need_out, rn);
    }
    return (max_io > (60ULL << 20) || (vram_budget && pool_need_out > vram_budget)) ? TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS : TENZZA_PRIM_OK;
}

std::vector<MetalSchedAggSpecGpu> BuildMetalAggSpecs(const TenzzaGpuSchedAggSpec *aggs, uint32_t na,
                                                     const TenzzaGpuSchedColChunkMeta *chunks, uint32_t nr, uint32_t nc) {
    std::vector<MetalSchedAggSpecGpu> out(na);
    for (uint32_t a = 0u; a < na; ++a) {
        out[a].agg_op = aggs[a].agg_op; out[a].col_slot = aggs[a].payload_col_slot;
        if (aggs[a].agg_op != TENZZA_GPUSCHED_AGG_COUNT_STAR && aggs[a].payload_col_slot != TENZZA_NO_COL && nc) {
            const auto &m0 = chunks[aggs[a].payload_col_slot * nr];
            out[a].is_signed = m0.is_signed ? 1u : 0u;
            out[a].is_u64 = (!IsVarcharInnerCodec(m0.inner_codec) && !m0.is_signed && !m0.is_floating && m0.elem_bytes == 8u) ? 1u : 0u;
        } else out[a].is_signed = 1u;
    }
    return out;
}

int32_t StageWaveFilterColsUma(const TenzzaGpuSchedColChunkMeta *f_chunks, uint32_t nf, uint32_t nr,
                               const TenzzaGpuSchedPredSpec *preds, uint32_t npreds, uint32_t rg,
                               uint32_t rg_rows, uint32_t vw, size_t cstr, uint64_t pool_need,
                               MetalWaveSlot &slot, uint64_t &cursor, id<MTLBuffer> &pred_b,
                               id<MTLBuffer> &inset_b, uint32_t &gp_cnt, bool &any_e3, TenzzaGpuSchedulerStats &qs) {
    auto *uma = static_cast<uint8_t *>(slot.uma_staging.contents), *vp = static_cast<uint8_t *>(slot.wave_vals.contents);
    auto *rm = static_cast<uint8_t *>(slot.wave_mask.contents);
    auto *cd = static_cast<MetalSchedColGpu *>(slot.wave_meta.contents);
    std::vector<uint8_t *> fptrs(nf, nullptr);
    for (uint32_t fc = 0u; fc < nf; ++fc) {
        const auto &fm = f_chunks[fc * nr + rg];
        std::vector<uint8_t> dec;
        if (!ReadAndDecodeWholeRgUma(fm, dec)) { ++qs.io_error_count; return TENZZA_PRIM_ERR_IO; }
        if (cursor + dec.size() > pool_need) return TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS;
        fptrs[fc] = uma + cursor; if (!dec.empty()) std::memcpy(fptrs[fc], dec.data(), dec.size());
        cursor = tzdb_align_up_u64(cursor + dec.size(), 16ULL);
        const size_t b = static_cast<size_t>(fc) * cstr, po = b + static_cast<size_t>(rg_rows) * 8u;
        const size_t vo = b + tzdb_align_up_u64(static_cast<uint64_t>(rg_rows) * 16ULL, 64ULL);
        std::memset(vp + vo, 0, static_cast<size_t>(vw) * 8u);
        StageDecodedColumnForGpu(fptrs[fc], fm, TZDB_SP_LAYOUT_WHOLE_RG, 0u, rg_rows,
                                 reinterpret_cast<uint64_t *>(vp + b), reinterpret_cast<uint64_t *>(vp + po),
                                 reinterpret_cast<uint64_t *>(vp + vo));
        cd[fc] = {slot.wave_vals.gpuAddress + b, slot.wave_vals.gpuAddress + po, slot.wave_vals.gpuAddress + vo};
    }
    any_e3 = false;
    std::vector<MetalSchedPredGpu> gp; std::vector<int64_t> ivs;
    for (uint32_t p = 0u; p < npreds; ++p) {
        if (preds[p].e3_prog_or_null) {
            any_e3 = true;
            if (int32_t rc = EvalE3PredMaskUma(static_cast<const TenzzaExprProgramDesc *>(preds[p].e3_prog_or_null),
                                               f_chunks, nf, nr, rg, rg_rows, fptrs, rm)) return rc;
            continue;
        }
        MetalSchedPredGpu mp{}; mp.col_slot = preds[p].col_slot; mp.op = preds[p].op; mp.flags = preds[p].flags;
        if (IsVarcharInnerCodec(f_chunks[preds[p].col_slot * nr + rg].inner_codec)) mp.flags |= kPredFlagIsUnsigned;
        mp.lo_i64 = preds[p].lo_i64; mp.hi_i64 = preds[p].hi_i64;
        mp.lo_f64_bits = tenzza::common::semantics::DoubleToBits(preds[p].lo_f64);
        mp.hi_f64_bits = tenzza::common::semantics::DoubleToBits(preds[p].hi_f64);
        if (preds[p].op == TENZZA_GPUSCHED_PRED_IN_SET && preds[p].in_set_count) {
            mp.in_set_off = static_cast<uint32_t>(ivs.size()); mp.in_set_cnt = preds[p].in_set_count;
            ivs.insert(ivs.end(), preds[p].in_set_vals, preds[p].in_set_vals + preds[p].in_set_count);
        }
        gp.push_back(mp);
    }
    gp_cnt = static_cast<uint32_t>(gp.size());
    pred_b = AllocSharedMetalBuf(std::max<size_t>(1u, gp.size()) * sizeof(MetalSchedPredGpu));
    inset_b = AllocSharedMetalBuf(std::max<size_t>(1u, ivs.size()) * sizeof(int64_t));
    if (!pred_b || !inset_b) return TENZZA_PRIM_ERR_DEVICE_ALLOC;
    if (!gp.empty()) std::memcpy(pred_b.contents, gp.data(), gp.size() * sizeof(MetalSchedPredGpu));
    if (!ivs.empty()) std::memcpy(inset_b.contents, ivs.data(), ivs.size() * sizeof(int64_t));
    return TENZZA_PRIM_OK;
}

void EncodeEvalPredsPass(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> pso, MetalWaveSlot &slot,
                         id<MTLBuffer> pb, id<MTLBuffer> ib, size_t moff, const MetalSchedPredCfg &pcfg) {
    [enc setComputePipelineState:pso];
    [enc setBuffer:slot.wave_meta offset:0 atIndex:0]; [enc setBuffer:pb offset:0 atIndex:1];
    [enc setBuffer:ib offset:0 atIndex:2]; [enc setBuffer:slot.wave_mask offset:0 atIndex:3];
    [enc setBuffer:slot.wave_mask offset:moff atIndex:4]; [enc setBytes:&pcfg length:sizeof(pcfg) atIndex:5];
    const uint32_t nt = std::max<uint32_t>(1u, (pcfg.num_rows + kMetalWaveThreadsPerTg - 1u) / kMetalWaveThreadsPerTg);
    [enc dispatchThreadgroups:MTLSizeMake(nt, 1, 1) threadsPerThreadgroup:MTLSizeMake(kMetalWaveThreadsPerTg, 1, 1)];
}

int32_t LoadAndStagePayloadWaveUma(const TenzzaGpuSchedColChunkMeta *p_chunks, const std::vector<uint8_t> &effs,
                                   uint32_t nr, uint32_t np, uint32_t rg, uint32_t rg_rows, uint32_t rps,
                                   uint32_t nsp, uint32_t vw, size_t cstr, const std::vector<uint32_t> &hits,
                                   bool coalescing, MetalWaveSlot &slot, uint64_t pool_need, uint64_t &cursor,
                                   TenzzaGpuSchedulerStats &qs) {
    if (!np) return TENZZA_PRIM_OK;
    qs.subpages_read += hits.size();
    if (coalescing && hits.size() >= 2u)
        for (size_t i = 1u; i < hits.size(); ++i) if (hits[i] == hits[i - 1u] + 1u) qs.coalesced_ios += np;
    auto *uma = static_cast<uint8_t *>(slot.uma_staging.contents), *vp = static_cast<uint8_t *>(slot.wave_vals.contents);
    auto *cd = static_cast<MetalSchedColGpu *>(slot.wave_meta.contents);
    for (uint32_t pc = 0u; pc < np; ++pc) {
        const auto &pm = p_chunks[pc * nr + rg];
        const uint8_t eff = effs[pc * nr + rg];
        std::vector<uint8_t *> sp_ptrs(hits.size(), nullptr);
        if (eff == TZDB_SP_LAYOUT_WHOLE_RG) {
            std::vector<uint8_t> dec;
            if (!ReadAndDecodeWholeRgUma(pm, dec)) { ++qs.io_error_count; return TENZZA_PRIM_ERR_IO; }
            if (cursor + dec.size() > pool_need) return TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS;
            uint8_t *dst = uma + cursor; if (!dec.empty()) std::memcpy(dst, dec.data(), dec.size());
            cursor = tzdb_align_up_u64(cursor + dec.size(), 16ULL); sp_ptrs.assign(hits.size(), dst);
        } else {
            MetalSubPageCache cache{};
            if (!PrepareSubPageCacheUma(pm, eff, nsp, cache)) { ++qs.io_error_count; return TENZZA_PRIM_ERR_IO; }
            for (size_t hi = 0u; hi < hits.size(); ++hi) {
                uint64_t written = 0ULL;
                if (!AssembleSubPageIntoUma(pm, cache, hits[hi], nsp, rps, rg_rows, uma + cursor, pool_need - cursor, written)) {
                    ++qs.io_error_count; return TENZZA_PRIM_ERR_IO;
                }
                sp_ptrs[hi] = uma + cursor; cursor = tzdb_align_up_u64(cursor + written, 16ULL);
            }
        }
        const size_t b = static_cast<size_t>(pc) * cstr, po = b + static_cast<size_t>(rg_rows) * 8u;
        const size_t vo = b + tzdb_align_up_u64(static_cast<uint64_t>(rg_rows) * 16ULL, 64ULL);
        const bool is_f = (pm.is_floating && !IsVarcharInnerCodec(pm.inner_codec));
        std::memset(vp + vo, 0, static_cast<size_t>(vw) * 8u);
        for (size_t hi = 0u; hi < hits.size(); ++hi) {
            const uint32_t s = hits[hi], r0 = s * rps, r1 = (s + 1u == nsp) ? rg_rows : std::min<uint32_t>(rg_rows, r0 + rps);
            StageDecodedColumnForGpu(sp_ptrs[hi], pm, eff, r0, r1, reinterpret_cast<uint64_t *>(vp + b),
                                     is_f ? reinterpret_cast<uint64_t *>(vp + po) : nullptr,
                                     reinterpret_cast<uint64_t *>(vp + vo));
        }
        cd[pc] = {slot.wave_vals.gpuAddress + b, is_f ? (slot.wave_vals.gpuAddress + po) : 0ULL, slot.wave_vals.gpuAddress + vo};
    }
    return TENZZA_PRIM_OK;
}

// ============================================================================
// StageIR MetalDialect Plan Builder & Shared GPU Hash Aggregator Table
// ============================================================================

struct MetalStageIrPlan {
    StageIR canon_ir; StageLiteralBindings bindings; StageSignature sig; MetalStageKernelEntry kernel;
    uint32_t num_cols = 0u, num_stage_aggs = 0u;
    bool has_hidden_row_count = false, is_ungrouped = true;
    int32_t key_dtype = TENZZA_DTYPE_I32;
    std::vector<bool> col_from_filter; std::vector<uint32_t> col_src_idx;
};

int64_t DecodeMslOrd32Back(int32_t dt, uint32_t ord) noexcept {
    return (dt >= TENZZA_DTYPE_I8 && dt <= TENZZA_DTYPE_I64) ? static_cast<int64_t>(static_cast<int32_t>(ord ^ 0x80000000u)) : static_cast<int64_t>(ord);
}

bool FitsInMetalDType(int32_t dt, int64_t val, bool is_unsigned_pred) noexcept {
    switch (dt) {
        case TENZZA_DTYPE_I8:  return !is_unsigned_pred && val >= std::numeric_limits<int8_t>::min() && val <= std::numeric_limits<int8_t>::max();
        case TENZZA_DTYPE_I16: return !is_unsigned_pred && val >= std::numeric_limits<int16_t>::min() && val <= std::numeric_limits<int16_t>::max();
        case TENZZA_DTYPE_I32: return !is_unsigned_pred && val >= std::numeric_limits<int32_t>::min() && val <= std::numeric_limits<int32_t>::max();
        case TENZZA_DTYPE_I64: return !is_unsigned_pred;
        case TENZZA_DTYPE_U8:  return (is_unsigned_pred || val >= 0LL) && static_cast<uint64_t>(val) <= std::numeric_limits<uint8_t>::max();
        case TENZZA_DTYPE_U16: return (is_unsigned_pred || val >= 0LL) && static_cast<uint64_t>(val) <= std::numeric_limits<uint16_t>::max();
        case TENZZA_DTYPE_U32: return (is_unsigned_pred || val >= 0LL) && static_cast<uint64_t>(val) <= std::numeric_limits<uint32_t>::max();
        case TENZZA_DTYPE_U64: return is_unsigned_pred || val >= 0LL;
        default: return false;
    }
}

bool TryBuildScanAggMetalStagePlan(const TenzzaGpuSchedScanAggDesc *d, uint32_t fd_mask, MetalStageIrPlan &out) {
    if (!d->num_rgs || d->num_group_keys > 1u || !d->num_aggs) return false;
    const bool grouped = (d->num_group_keys == 1u) && ((fd_mask & 1u) == 0u);
    if (d->num_group_keys == 1u && !grouped) return false;
    for (uint32_t p = 0u; p < d->num_preds; ++p) {
        const auto &pr = d->preds[p];
        if (pr.e3_prog_or_null || (pr.flags & (kPredFlagIsFloat | kPredFlagVarcharPrefix8))) return false;
        const auto &fm0 = d->filter_chunks[pr.col_slot * d->num_rgs];
        if (IsVarcharInnerCodec(fm0.inner_codec) || fm0.is_floating) return false;
    }
    StageIR raw{}; raw.kind = grouped ? StageKind::AGG_GROUPED : StageKind::AGG_UNGROUPED;
    raw.sink.kind = raw.kind; raw.sink.agg_mode = grouped ? StageAggMode::GLOBAL_HASH : StageAggMode::UNGROUPED_A0;
    std::vector<uint16_t> f2c(d->num_filter_cols, kStageInvalidLoadId), p2c(d->num_payload_cols, kStageInvalidLoadId);
    auto add_col = [&](bool is_f, uint32_t idx, const TenzzaGpuSchedColChunkMeta &m0) -> uint16_t {
        auto &v = is_f ? f2c : p2c;
        if (v[idx] != kStageInvalidLoadId) return v[idx];
        const int32_t dt = InferMetalDType(m0);
        if (IsVarcharInnerCodec(m0.inner_codec) || dt == TENZZA_DTYPE_F64 || dt == TENZZA_DTYPE_I128) return kStageInvalidLoadId;
        const uint16_t cid = static_cast<uint16_t>(raw.columns.size());
        StageColumnInput sc{}; sc.dtype = dt; sc.source_kind = StageSourceKind::FLAT; sc.has_nulls = 1u; sc.orig_col_idx = cid;
        raw.columns.push_back(sc); out.col_from_filter.push_back(is_f); out.col_src_idx.push_back(idx);
        return v[idx] = cid;
    };
    uint8_t nr = 0u;
    auto emit_i = [&](uint8_t op, uint8_t s0, uint8_t s1, int32_t dt, uint16_t lid, int64_t imm) {
        StageExprInstr i{}; i.opcode = op; i.dst_reg = nr++; i.src0_reg = s0; i.src1_reg = s1;
        i.result_dtype = static_cast<uint8_t>(dt); i.load_id = lid; i.imm_i64 = imm;
        raw.instrs.push_back(i); return i.dst_reg;
    };
    for (uint32_t p = 0u; p < d->num_preds; ++p) {
        const auto &pr = d->preds[p]; const auto &fm0 = d->filter_chunks[pr.col_slot * d->num_rgs];
        const uint16_t cid = add_col(true, pr.col_slot, fm0);
        if (cid == kStageInvalidLoadId) return false;
        const int32_t dt = InferMetalDType(fm0);
        const bool is_u = (pr.flags & kPredFlagIsUnsigned) != 0u;
        if (pr.op == TENZZA_GPUSCHED_PRED_IN_SET) {
            if (!pr.in_set_count || pr.in_set_count > kStageMaxInListValues) return false;
            StageInListSpec il{}; il.load_id = cid; il.dtype = dt; il.num_values = static_cast<uint16_t>(pr.in_set_count);
            for (uint32_t i = 0u; i < pr.in_set_count; ++i) {
                if (!FitsInMetalDType(dt, pr.in_set_vals[i], is_u)) return false;
                il.raw_values.push_back(static_cast<uint64_t>(pr.in_set_vals[i]));
            }
            il.use_bitset = CanUseInListBitset(dt, il.raw_values) ? 1u : 0u;
            const uint16_t ii = static_cast<uint16_t>(raw.in_lists.size()); raw.in_lists.push_back(std::move(il));
            raw.filters.push_back({static_cast<uint8_t>(StageFilterKind::IN_LIST), 0u, kStageNoReg, ii, 0u, 0u});
        } else {
            const uint8_t cr = emit_i(TENZZA_EOP_COLUMN, 0u, 0u, dt, cid, 0LL);
            auto push_f = [&](uint8_t r) { raw.filters.push_back({static_cast<uint8_t>(StageFilterKind::EXPR_PRED), 0u, r, kStageNoSlot, 0u, 0u}); };
            if (pr.op == TENZZA_GPUSCHED_PRED_IS_NULL || pr.op == TENZZA_GPUSCHED_PRED_IS_NOT_NULL) {
                push_f(emit_i((pr.op == TENZZA_GPUSCHED_PRED_IS_NULL) ? TENZZA_EOP_IS_NULL : TENZZA_EOP_IS_NOT_NULL, cr, 0u, TENZZA_DTYPE_BOOL, kStageInvalidLoadId, 0LL));
            } else if (pr.op == TENZZA_GPUSCHED_PRED_BETWEEN) {
                if (!FitsInMetalDType(dt, pr.lo_i64, is_u) || !FitsInMetalDType(dt, pr.hi_i64, is_u)) return false;
                push_f(emit_i(TENZZA_EOP_GREATER_THAN_OR_EQUAL, cr, emit_i(TENZZA_EOP_CONSTANT, 0u, 0u, dt, kStageInvalidLoadId, pr.lo_i64), TENZZA_DTYPE_BOOL, kStageInvalidLoadId, 0LL));
                push_f(emit_i(TENZZA_EOP_LESS_THAN_OR_EQUAL, cr, emit_i(TENZZA_EOP_CONSTANT, 0u, 0u, dt, kStageInvalidLoadId, pr.hi_i64), TENZZA_DTYPE_BOOL, kStageInvalidLoadId, 0LL));
            } else {
                if (!FitsInMetalDType(dt, pr.lo_i64, is_u)) return false;
                static constexpr uint8_t kOps[6] = {TENZZA_EOP_EQUAL, TENZZA_EOP_NOT_EQUAL, TENZZA_EOP_LESS_THAN,
                                                    TENZZA_EOP_LESS_THAN_OR_EQUAL, TENZZA_EOP_GREATER_THAN, TENZZA_EOP_GREATER_THAN_OR_EQUAL};
                push_f(emit_i(kOps[pr.op], cr, emit_i(TENZZA_EOP_CONSTANT, 0u, 0u, dt, kStageInvalidLoadId, pr.lo_i64), TENZZA_DTYPE_BOOL, kStageInvalidLoadId, 0LL));
            }
        }
        if (nr > 140u) return false;
    }
    if (grouped) {
        const uint32_t ps = d->group_key_payload_slots[0]; const auto &km0 = d->payload_chunks[ps * d->num_rgs];
        if (IsVarcharInnerCodec(km0.inner_codec) || km0.elem_bytes > 4u || km0.is_floating) return false;
        const uint16_t cid = add_col(false, ps, km0); if (cid == kStageInvalidLoadId) return false;
        const int32_t kdt = InferMetalDType(km0);
        raw.sink.num_keys = 1u; raw.sink.key_regs[0] = emit_i(TENZZA_EOP_COLUMN, 0u, 0u, kdt, cid, 0LL); raw.sink.key_dtypes[0] = out.key_dtype = kdt;
    }
    raw.sink.num_aggs = static_cast<uint8_t>(d->num_aggs);
    for (uint32_t a = 0u; a < d->num_aggs; ++a) {
        const auto &as = d->aggs[a]; StageAggItemSpec it{};
        if (as.agg_op == TENZZA_GPUSCHED_AGG_COUNT_STAR) {
            it.agg_op = TENZZA_AGG_OP_COUNT_STAR; it.val_dtype = it.out_dtype = TENZZA_DTYPE_I64;
        } else {
            const auto &pm0 = d->payload_chunks[as.payload_col_slot * d->num_rgs];
            if (IsVarcharInnerCodec(pm0.inner_codec) || pm0.is_floating) return false;
            const int32_t vdt = InferMetalDType(pm0);
            if (as.agg_op == TENZZA_GPUSCHED_AGG_SUM_I128 && (vdt == TENZZA_DTYPE_U64 || (!grouped && pm0.elem_bytes > 4u))) return false;
            if ((as.agg_op == TENZZA_GPUSCHED_AGG_MIN_I64 || as.agg_op == TENZZA_GPUSCHED_AGG_MAX_I64) &&
                ((!grouped && vdt == TENZZA_DTYPE_U64) || (grouped && pm0.elem_bytes > 4u))) return false;
            const uint16_t cid = add_col(false, as.payload_col_slot, pm0); if (cid == kStageInvalidLoadId) return false;
            it.val_reg = emit_i(TENZZA_EOP_COLUMN, 0u, 0u, vdt, cid, 0LL); it.has_val = 1u; it.val_dtype = vdt;
            if (as.agg_op == TENZZA_GPUSCHED_AGG_COUNT_COL) { it.agg_op = TENZZA_AGG_OP_COUNT; it.out_dtype = TENZZA_DTYPE_I64; }
            else if (as.agg_op == TENZZA_GPUSCHED_AGG_SUM_I128) { it.agg_op = TENZZA_AGG_OP_SUM_I128; it.out_dtype = TENZZA_DTYPE_I128; }
            else if (as.agg_op == TENZZA_GPUSCHED_AGG_MIN_I64) { it.agg_op = TENZZA_AGG_OP_MIN; it.out_dtype = vdt; }
            else if (as.agg_op == TENZZA_GPUSCHED_AGG_MAX_I64) { it.agg_op = TENZZA_AGG_OP_MAX; it.out_dtype = vdt; }
            else return false;
        }
        raw.sink.aggs[a] = it;
    }
    if ((out.has_hidden_row_count = (d->num_aggs < kStageMaxAggs))) {
        auto &h = raw.sink.aggs[d->num_aggs]; h = StageAggItemSpec{};
        h.agg_op = TENZZA_AGG_OP_COUNT_STAR; h.val_dtype = h.out_dtype = TENZZA_DTYPE_I64;
        raw.sink.num_aggs = static_cast<uint8_t>(d->num_aggs + 1u);
    }
    out.num_stage_aggs = raw.sink.num_aggs;
    std::string err;
    if (!CanonicalizeStageIR(raw, out.canon_ir, out.bindings, out.sig, err) ||
        !ValidateMetalStageSupport(out.canon_ir, err) ||
        !MetalStageKernelCache::Instance().GetOrCompile(out.canon_ir, out.sig, out.kernel, err)) return false;
    out.num_cols = static_cast<uint32_t>(out.canon_ir.col_loads.entries.size());
    out.is_ungrouped = !grouped; return true;
}

struct MaterializedGroupRow {
    uint32_t valid_mask = 0u;
    int64_t keys[kMetalMaxGroupKeys] = {0LL, 0LL, 0LL, 0LL};
    uint64_t agg_lo[kMetalMaxAggs] = {}; int64_t agg_hi[kMetalMaxAggs] = {}; uint8_t agg_valid[kMetalMaxAggs] = {};
};

struct MetalGpuAggTable {
    uint32_t num_group_keys = 0u, num_aggs = 0u, ht_cap = 1u;
    id<MTLBuffer> ht_state = nil, ht_keys = nil, ht_agg_words = nil, ht_agg_cnt = nil, ht_meta = nil, agg_specs_buf = nil;
    std::vector<bool> agg_is_u64;

    bool init(uint32_t nk, uint32_t na, uint32_t max_g, const TenzzaGpuSchedAggSpec *aggs, const std::vector<MetalSchedAggSpecGpu> &specs) {
        num_group_keys = nk; num_aggs = na; ht_cap = nk ? NextPow2Uma(std::max<uint32_t>(64u, max_g * 2u)) : 1u;
        ht_state = AllocSharedMetalBuf(static_cast<size_t>(ht_cap) * 4u); ht_keys = AllocSharedMetalBuf(static_cast<size_t>(ht_cap) * 40u);
        ht_agg_words = AllocSharedMetalBuf(static_cast<size_t>(ht_cap) * na * 16u); ht_agg_cnt = AllocSharedMetalBuf(static_cast<size_t>(ht_cap) * na * 4u);
        ht_meta = AllocSharedMetalBuf(16u); agg_specs_buf = AllocSharedMetalBuf(std::max<size_t>(1u, specs.size()) * sizeof(MetalSchedAggSpecGpu));
        if (!ht_state || !ht_keys || !ht_agg_words || !ht_agg_cnt || !ht_meta || !agg_specs_buf) return false;
        for (id<MTLBuffer> b : {ht_state, ht_keys, ht_agg_words, ht_agg_cnt, ht_meta}) std::memset(b.contents, 0, b.length);
        if (!specs.empty()) std::memcpy(agg_specs_buf.contents, specs.data(), specs.size() * sizeof(MetalSchedAggSpecGpu));
        agg_is_u64.assign(na, false);
        auto *wp = static_cast<uint32_t *>(ht_agg_words.contents);
        for (uint32_t a = 0u; a < na; ++a) {
            agg_is_u64[a] = (specs[a].is_u64 != 0u);
            if (aggs[a].agg_op == TENZZA_GPUSCHED_AGG_MIN_I64 || aggs[a].agg_op == TENZZA_GPUSCHED_AGG_MIN_F64)
                for (uint32_t s = 0u; s < ht_cap; ++s) { const size_t b = (static_cast<size_t>(s) * na + a) * 4u; wp[b] = wp[b + 1u] = 0xFFFFFFFFu; }
        }
        return true;
    }

    bool overflowed() const noexcept { return static_cast<const uint32_t *>(ht_meta.contents)[1] != 0u; }

    void encodePass(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> pso, id<MTLBuffer> col_meta, id<MTLBuffer> col_vals,
                    id<MTLBuffer> row_mask, id<MTLBuffer> pr, id<MTLBuffer> bp, id<MTLBuffer> bv, const MetalSchedAggCfg &cfg) const {
        EncodeUseIndirectResources(enc, {col_vals, col_meta});
        [enc setComputePipelineState:pso];
        [enc setBuffer:col_meta offset:0 atIndex:0]; [enc setBuffer:agg_specs_buf offset:0 atIndex:1];
        [enc setBuffer:row_mask offset:0 atIndex:2]; [enc setBuffer:pr offset:0 atIndex:3];
        [enc setBuffer:bp offset:0 atIndex:4]; [enc setBuffer:bv offset:0 atIndex:5];
        [enc setBuffer:ht_state offset:0 atIndex:6]; [enc setBuffer:ht_keys offset:0 atIndex:7];
        [enc setBuffer:ht_agg_words offset:0 atIndex:8]; [enc setBuffer:ht_agg_cnt offset:0 atIndex:9];
        [enc setBuffer:ht_meta offset:0 atIndex:10]; [enc setBytes:&cfg length:sizeof(cfg) atIndex:11];
        const uint32_t nt = std::max<uint32_t>(1u, (cfg.num_rows + kMetalWaveThreadsPerTg - 1u) / kMetalWaveThreadsPerTg);
        [enc dispatchThreadgroups:MTLSizeMake(nt, 1, 1) threadsPerThreadgroup:MTLSizeMake(kMetalWaveThreadsPerTg, 1, 1)];
    }

    void extractRows(const TenzzaGpuSchedAggSpec *aggs, std::vector<MaterializedGroupRow> &rows_out) const {
        rows_out.clear();
        const auto *st = static_cast<const uint32_t *>(ht_state.contents), *wp = static_cast<const uint32_t *>(ht_agg_words.contents), *cp = static_cast<const uint32_t *>(ht_agg_cnt.contents);
        const auto *kp = static_cast<const uint64_t *>(ht_keys.contents);
        for (uint32_t s = 0u, slots = num_group_keys ? ht_cap : 1u; s < slots; ++s) {
            if (num_group_keys && st[s] != 2u) continue;
            MaterializedGroupRow row{};
            if (num_group_keys) {
                row.valid_mask = static_cast<uint32_t>(kp[static_cast<size_t>(s) * 5u]);
                for (uint32_t k = 0u; k < num_group_keys; ++k) row.keys[k] = static_cast<int64_t>(kp[static_cast<size_t>(s) * 5u + 1u + k]);
            }
            for (uint32_t a = 0u; a < num_aggs; ++a) {
                const size_t idx = static_cast<size_t>(s) * num_aggs + a;
                const bool ic = (aggs[a].agg_op == TENZZA_GPUSCHED_AGG_COUNT_STAR || aggs[a].agg_op == TENZZA_GPUSCHED_AGG_COUNT_COL);
                row.agg_valid[a] = (ic || cp[idx]) ? 1u : 0u;
                if (!row.agg_valid[a]) continue;
                const uint64_t lo = static_cast<uint64_t>(wp[idx * 4u]) | (static_cast<uint64_t>(wp[idx * 4u + 1u]) << 32u);
                const uint64_t hi = static_cast<uint64_t>(wp[idx * 4u + 2u]) | (static_cast<uint64_t>(wp[idx * 4u + 3u]) << 32u);
                if (aggs[a].agg_op == TENZZA_GPUSCHED_AGG_MIN_I64 || aggs[a].agg_op == TENZZA_GPUSCHED_AGG_MAX_I64)
                    row.agg_lo[a] = agg_is_u64[a] ? lo : (lo ^ 0x8000000000000000ULL);
                else if (aggs[a].agg_op == TENZZA_GPUSCHED_AGG_MIN_F64 || aggs[a].agg_op == TENZZA_GPUSCHED_AGG_MAX_F64)
                    row.agg_lo[a] = (lo & 0x8000000000000000ULL) ? (lo ^ 0x8000000000000000ULL) : (~lo);
                else if (aggs[a].agg_op == TENZZA_GPUSCHED_AGG_SUM_I128) { row.agg_lo[a] = lo; row.agg_hi[a] = static_cast<int64_t>(hi); }
                else row.agg_lo[a] = lo;
            }
            rows_out.push_back(row);
        }
    }
};

void WriteMaterializedRows(const std::vector<MaterializedGroupRow> &rows, const std::vector<uint32_t> &ord,
                           uint32_t nk, uint32_t na, const TenzzaGpuSchedAggSpec *aggs, int64_t *const *ogk,
                           uint8_t *const *ogkv, uint64_t *const *olo, int64_t *const *ohi, uint8_t *const *oval) noexcept {
    for (size_t i = 0u; i < ord.size(); ++i) {
        const auto &r = rows[ord[i]];
        for (uint32_t k = 0u; k < nk; ++k) { ogk[k][i] = r.keys[k]; if (ogkv && ogkv[k]) ogkv[k][i] = ((r.valid_mask >> k) & 1u) ? 1u : 0u; }
        for (uint32_t a = 0u; a < na; ++a) {
            const uint32_t ds = aggs[a].dst_slot; const bool v = (r.agg_valid[a] != 0u);
            olo[ds][i] = v ? r.agg_lo[a] : 0ULL;
            if (ohi && ohi[ds]) ohi[ds][i] = v ? r.agg_hi[a] : 0LL;
            if (oval && oval[ds]) oval[ds][i] = v ? 1u : 0u;
        }
    }
}

void WriteMaterializedRowsIdentity(const std::vector<MaterializedGroupRow> &rows, uint32_t nk, uint32_t na,
                                   const TenzzaGpuSchedAggSpec *aggs, int64_t *const *ogk, uint8_t *const *ogkv,
                                   uint64_t *const *olo, int64_t *const *ohi, uint8_t *const *oval) {
    std::vector<uint32_t> ord(rows.size());
    for (size_t i = 0u; i < rows.size(); ++i) ord[i] = static_cast<uint32_t>(i);
    WriteMaterializedRows(rows, ord, nk, na, aggs, ogk, ogkv, olo, ohi, oval);
}

// ============================================================================
// Core Unified Metal Wave Executors (Scan+Agg, SIP Probe, Spill Agg, Warm Stage)
// ============================================================================

int32_t ExecuteScanAggStageIRWaves(MetalWaveRing &ring, const TenzzaGpuSchedScanAggDesc *desc, const MetalStageIrPlan &plan,
                                   TenzzaGpuSchedulerStats &qstats, uint64_t &matched_rows, std::vector<MaterializedGroupRow> &final_rows) {
    id<MTLBuffer> consts_buf = AllocSharedMetalBuf(std::max<size_t>(1u, plan.bindings.words.size()) * 8u), dummy_buf = AllocSharedMetalBuf(64u);
    if (!consts_buf || !dummy_buf) return TENZZA_PRIM_ERR_DEVICE_ALLOC;
    if (!plan.bindings.words.empty()) std::memcpy(consts_buf.contents, plan.bindings.words.data(), plan.bindings.words.size() * 8u);
    std::memset(dummy_buf.contents, 0, 64u);

    const uint32_t s_aggs = plan.num_stage_aggs, g_cap = plan.is_ungrouped ? 1u : NextPow2Uma(std::max<uint32_t>(64u, desc->max_groups * 2u)), g_slots = g_cap + 2u;
    MaterializedGroupRow total{}; std::vector<uint64_t> total_cnt(s_aggs, 0ULL); bool a0_flag_err = false;
    ScopedRingCancelGuard cancel_guard(ring);
    for (uint32_t a = 0u; a < desc->num_aggs; ++a) {
        if (desc->aggs[a].agg_op == TENZZA_GPUSCHED_AGG_MIN_I64) total.agg_lo[a] = static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
        else if (desc->aggs[a].agg_op == TENZZA_GPUSCHED_AGG_MAX_I64) total.agg_lo[a] = static_cast<uint64_t>(std::numeric_limits<int64_t>::min());
    }
    id<MTLBuffer> g_ht = nil, g_su = nil, g_as = nil, g_fl = nil;
    std::vector<id<MTLBuffer>> gu32(s_aggs, nil), gu64(s_aggs, nil), gcnt(s_aggs, nil), g_ind;
    if (!plan.is_ungrouped) {
        g_ht = AllocSharedMetalBuf(static_cast<size_t>(g_cap) * 4u); g_su = AllocSharedMetalBuf(16u);
        g_as = AllocSharedMetalBuf(static_cast<size_t>(s_aggs) * sizeof(MetalStageAggSlot)); g_fl = AllocSharedMetalBuf(64u);
        if (!g_ht || !g_su || !g_as || !g_fl) return TENZZA_PRIM_ERR_DEVICE_ALLOC;
        std::memset(g_ht.contents, 0xFF, static_cast<size_t>(g_cap) * 4u); std::memset(g_su.contents, 0, 16u); std::memset(g_fl.contents, 0, 64u);
        auto *sp = static_cast<MetalStageAggSlot *>(g_as.contents);
        for (uint32_t a = 0u; a < s_aggs; ++a) {
            const int32_t op = plan.canon_ir.sink.aggs[a].agg_op;
            const size_t uw = (op == TENZZA_AGG_OP_SUM_I128) ? (static_cast<size_t>(g_slots) * 4u) : g_slots;
            gu32[a] = AllocSharedMetalBuf(uw * 4u); gu64[a] = AllocSharedMetalBuf(static_cast<size_t>(g_slots) * 8u); gcnt[a] = AllocSharedMetalBuf(static_cast<size_t>(g_slots) * 8u);
            if (!gu32[a] || !gu64[a] || !gcnt[a]) return TENZZA_PRIM_ERR_DEVICE_ALLOC;
            std::memset(gu32[a].contents, (op == TENZZA_AGG_OP_MIN) ? 0xFF : 0x00, uw * 4u);
            std::memset(gu64[a].contents, 0, static_cast<size_t>(g_slots) * 8u); std::memset(gcnt[a].contents, 0, static_cast<size_t>(g_slots) * 8u);
            sp[a] = {gu32[a].gpuAddress, gu64[a].gpuAddress, gcnt[a].gpuAddress};
            g_ind.insert(g_ind.end(), {gu32[a], gu64[a], gcnt[a]});
        }
        g_ind.push_back(g_as);
    }

    for (uint32_t rg = 0u; rg < desc->num_rgs; ++rg) {
        if (IsUmaCancelled(desc->cancel_token_handle)) return TENZZA_PRIM_ERR_CANCELLED;
        uint32_t rg_rows = 0u, rps = TZDB_SUBPAGE_ROWS, nsp = 1u;
        ResolveRgSpLayoutUma(desc->num_filter_cols ? desc->filter_chunks[rg] : desc->payload_chunks[rg],
                             desc->payload_chunks, desc->num_rgs, desc->num_payload_cols, rg, rg_rows, rps, nsp);
        if (desc->num_preds && !RgZoneMapMayMatchUma(desc->preds, desc->num_preds, desc->filter_chunks, desc->num_rgs, rg)) { qstats.subpages_skipped += nsp; continue; }
        ++qstats.waves_executed; qstats.subpages_read += nsp;
        const uint32_t si = rg & 1u; bool ok = true;
        ScopedWaveSlot slot(ring, si, ok);
        if (!ok || a0_flag_err) return a0_flag_err ? TENZZA_PRIM_ERR_OVERFLOW : TENZZA_PRIM_ERR_KERNEL_LAUNCH;
        const uint32_t vw = (rg_rows + 63u) / 64u, ntg = std::min<uint32_t>(256u, std::max<uint32_t>(1u, (rg_rows + 255u) / 256u));
        const size_t col_s = tzdb_align_up_u64(static_cast<uint64_t>(rg_rows) * 8ULL, 64ULL) + tzdb_align_up_u64(static_cast<uint64_t>(vw) * 8ULL, 64ULL);
        const size_t pb = static_cast<size_t>(ntg) * s_aggs * sizeof(MetalStageA0Partial);
        if (!slot->ensureBuf(slot->wave_vals, std::max<size_t>(1u, plan.num_cols) * col_s) || !slot->ensureBuf(slot->wave_mask, pb + 64u) ||
            !slot->ensureBuf(slot->wave_meta, 128u + std::max<size_t>(1u, plan.num_cols) * sizeof(StageFlatColArg))) {
            return TENZZA_PRIM_ERR_DEVICE_ALLOC;
        }
        auto *fa = reinterpret_cast<StageFlatColArg *>(static_cast<uint8_t *>(slot->wave_meta.contents) + 128u);
        auto *vb = static_cast<uint8_t *>(slot->wave_vals.contents);
        for (uint32_t c = 0u; c < plan.num_cols; ++c) {
            const uint16_t orig = plan.canon_ir.col_loads.entries[c].orig_col_idx;
            if (orig >= plan.col_from_filter.size() || orig >= plan.col_src_idx.size()) return TENZZA_PRIM_ERR_INVALID_ARG;
            const auto &m = plan.col_from_filter[orig] ? desc->filter_chunks[plan.col_src_idx[orig] * desc->num_rgs + rg]
                                                       : desc->payload_chunks[plan.col_src_idx[orig] * desc->num_rgs + rg];
            std::vector<uint8_t> dec;
            if (!ReadAndDecodeWholeRgUma(m, dec)) { ++qstats.io_error_count; return TENZZA_PRIM_ERR_IO; }
            const size_t co = static_cast<size_t>(c) * col_s, vo = co + tzdb_align_up_u64(static_cast<uint64_t>(rg_rows) * 8ULL, 64ULL);
            std::memset(vb + vo, 0, static_cast<size_t>(vw) * 8u);
            StageTypedColumnForStageIR(dec.data(), m, rg_rows, vb + co, reinterpret_cast<uint64_t *>(vb + vo));
            fa[c] = {reinterpret_cast<const void *>(slot->wave_vals.gpuAddress + co), reinterpret_cast<const void *>(slot->wave_vals.gpuAddress + vo)};
        }
        StageKernelCols kc{}; kc.d_flat = reinterpret_cast<const StageFlatColArg *>(slot->wave_meta.gpuAddress + 128u); kc.num_flat = plan.num_cols;
        std::memcpy(slot->wave_meta.contents, &kc, sizeof(kc)); std::memset(slot->wave_mask.contents, 0, pb + 64u);

        id<MTLCommandBuffer> cmd = [ring.queue() commandBuffer];
        id<MTLComputeCommandEncoder> enc = cmd ? [cmd computeCommandEncoder] : nil;
        if (!cmd || !enc) return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
        EncodeUseIndirectResources(enc, {slot->wave_vals, slot->wave_meta, slot->wave_mask});
        BindStageCommonBuffers(enc, plan.kernel.pipeline, slot->wave_meta, consts_buf, dummy_buf, rg_rows);
        if (plan.is_ungrouped) {
            [enc setBuffer:slot->wave_mask offset:0 atIndex:4]; [enc setBuffer:slot->wave_mask offset:pb atIndex:5];
            [enc setBuffer:dummy_buf offset:0 atIndex:6]; [enc setBuffer:dummy_buf offset:0 atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(ntg, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)]; [enc endEncoding];
            id<MTLBuffer> partBuf = slot->wave_mask;
            slot.submitAsync(cmd, [&, partBuf, ntg, pb, s_aggs]() {
                const auto *fl = reinterpret_cast<const uint32_t *>(static_cast<const uint8_t *>(partBuf.contents) + pb);
                if (fl[0] || fl[1]) { a0_flag_err = true; return; }
                const auto *pts = static_cast<const MetalStageA0Partial *>(partBuf.contents);
                for (uint32_t b = 0u; b < ntg; ++b) for (uint32_t a = 0u; a < s_aggs; ++a) {
                    const auto &pt = pts[static_cast<size_t>(b) * s_aggs + a];
                    if (!pt.cnt) continue;
                    total_cnt[a] += pt.cnt;
                    if (a >= desc->num_aggs) { matched_rows += pt.lo; continue; }
                    const uint32_t op = desc->aggs[a].agg_op;
                    if (op == TENZZA_GPUSCHED_AGG_COUNT_STAR || op == TENZZA_GPUSCHED_AGG_COUNT_COL) total.agg_lo[a] += pt.lo;
                    else if (op == TENZZA_GPUSCHED_AGG_SUM_I128) {
                        const int64_t sv = static_cast<int64_t>(pt.lo); const uint64_t pv = total.agg_lo[a];
                        total.agg_lo[a] += static_cast<uint64_t>(sv); if (total.agg_lo[a] < pv) ++total.agg_hi[a]; if (sv < 0LL) --total.agg_hi[a];
                    } else if (op == TENZZA_GPUSCHED_AGG_MIN_I64 && static_cast<int64_t>(pt.lo) < static_cast<int64_t>(total.agg_lo[a])) total.agg_lo[a] = pt.lo;
                    else if (op == TENZZA_GPUSCHED_AGG_MAX_I64 && static_cast<int64_t>(pt.lo) > static_cast<int64_t>(total.agg_lo[a])) total.agg_lo[a] = pt.lo;
                }
            });
        } else {
            EncodeUseIndirectResources(enc, g_ind);
            [enc setBytes:&g_cap length:4 atIndex:4]; [enc setBuffer:g_ht offset:0 atIndex:5]; [enc setBuffer:g_su offset:0 atIndex:6];
            [enc setBuffer:g_as offset:0 atIndex:7]; [enc setBuffer:g_fl offset:0 atIndex:8]; [enc setBuffer:dummy_buf offset:0 atIndex:9]; [enc setBuffer:dummy_buf offset:0 atIndex:10];
            [enc dispatchThreadgroups:MTLSizeMake(ntg, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)]; [enc endEncoding];
            slot.submitAsync(cmd);
        }
    }
    cancel_guard.disarm();
    if (!ring.drainAll(true) || !m8::flush()) return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
    if (a0_flag_err) return TENZZA_PRIM_ERR_OVERFLOW;
    if (plan.is_ungrouped) {
        for (uint32_t a = 0u; a < desc->num_aggs; ++a) {
            const bool ic = (desc->aggs[a].agg_op == TENZZA_GPUSCHED_AGG_COUNT_STAR || desc->aggs[a].agg_op == TENZZA_GPUSCHED_AGG_COUNT_COL);
            total.agg_valid[a] = (ic || total_cnt[a]) ? 1u : 0u;
            if (!plan.has_hidden_row_count && desc->aggs[a].agg_op == TENZZA_GPUSCHED_AGG_COUNT_STAR) matched_rows = total.agg_lo[a];
        }
        final_rows.push_back(total); return TENZZA_PRIM_OK;
    }
    const auto *fl = static_cast<const uint32_t *>(g_fl.contents);
    if (fl[0] || fl[1]) return TENZZA_PRIM_ERR_OVERFLOW;
    const auto *hk = static_cast<const uint32_t *>(g_ht.contents), *su = static_cast<const uint32_t *>(g_su.contents);
    auto emit_sl = [&](uint32_t sl, bool vk, uint32_t ok_v) {
        MaterializedGroupRow r{}; r.valid_mask = vk ? 1u : 0u; r.keys[0] = vk ? DecodeMslOrd32Back(plan.key_dtype, ok_v) : 0LL;
        if (plan.has_hidden_row_count) matched_rows += static_cast<const uint64_t *>(gu64[desc->num_aggs].contents)[sl];
        for (uint32_t a = 0u; a < desc->num_aggs; ++a) {
            const uint32_t op = desc->aggs[a].agg_op; const bool ic = (op == TENZZA_GPUSCHED_AGG_COUNT_STAR || op == TENZZA_GPUSCHED_AGG_COUNT_COL);
            const uint64_t cnt = ic ? static_cast<const uint64_t *>(gu64[a].contents)[sl] : static_cast<const uint64_t *>(gcnt[a].contents)[sl];
            r.agg_valid[a] = (ic || cnt) ? 1u : 0u;
            if (!r.agg_valid[a]) continue;
            if (ic) { r.agg_lo[a] = cnt; if (!plan.has_hidden_row_count && op == TENZZA_GPUSCHED_AGG_COUNT_STAR) matched_rows += cnt; }
            else if (op == TENZZA_GPUSCHED_AGG_SUM_I128) {
                const auto *w = static_cast<const uint32_t *>(gu32[a].contents) + static_cast<size_t>(sl) * 4u;
                r.agg_lo[a] = static_cast<uint64_t>(w[0]) | (static_cast<uint64_t>(w[1]) << 32u);
                r.agg_hi[a] = static_cast<int64_t>(static_cast<uint64_t>(w[2]) | (static_cast<uint64_t>(w[3]) << 32u));
            } else r.agg_lo[a] = static_cast<uint64_t>(DecodeMslOrd32Back(plan.canon_ir.sink.aggs[a].val_dtype, static_cast<const uint32_t *>(gu32[a].contents)[sl]));
        }
        final_rows.push_back(r);
    };
    for (uint32_t sl = 0u; sl < g_cap; ++sl) if (hk[sl] != 0xFFFFFFFFu) emit_sl(sl, true, hk[sl]);
    if (su[0]) emit_sl(g_cap, true, 0xFFFFFFFFu);
    if (su[1]) emit_sl(g_cap + 1u, false, 0u);
    return (final_rows.size() > desc->max_groups) ? TENZZA_PRIM_ERR_OVERFLOW : TENZZA_PRIM_OK;
}

int32_t ExecuteScanAggMetalWaves(MetalSchedHandle &inst, const TenzzaGpuSchedScanAggDesc *desc, bool force_whole_rg,
                                 uint32_t fd_strip_mask, TenzzaGpuSchedScanAggResult *result_out, uint32_t *stage_flags_out = nullptr) {
    result_out->stats.transport_kind = TENZZA_GPUSCHED_TRANSPORT_METAL_UMA;
    if (!desc->max_groups || desc->max_groups > (1u << 26) || desc->num_filter_cols > kMetalMaxFilterCols ||
        desc->num_payload_cols > kMetalMaxPayloadCols || desc->num_preds > kMetalMaxPreds ||
        desc->num_group_keys > kMetalMaxGroupKeys || !desc->num_aggs || desc->num_aggs > kMetalMaxAggs ||
        (desc->limit_k && desc->order_agg_slot >= desc->num_aggs) || (desc->num_rgs && !desc->num_filter_cols && !desc->num_payload_cols) ||
        (desc->num_filter_cols && !desc->filter_chunks) || (desc->num_payload_cols && !desc->payload_chunks) ||
        (desc->num_preds && !desc->preds) || !desc->aggs || !desc->out_agg_lo ||
        (desc->num_group_keys && (!desc->group_key_payload_slots || !desc->out_group_keys))) return result_out->status = TENZZA_PRIM_ERR_INVALID_ARG;
    for (uint32_t k = 0u; k < desc->num_group_keys; ++k)
        if (desc->group_key_payload_slots[k] >= desc->num_payload_cols || !desc->out_group_keys[k]) return result_out->status = TENZZA_PRIM_ERR_INVALID_ARG;
    uint32_t order_agg_idx = 0u;
    if (int32_t rc = ValidateAggSlots(desc->aggs, desc->num_aggs, desc->num_payload_cols, false, desc->out_agg_lo, desc->order_agg_slot, order_agg_idx)) return result_out->status = rc;
    if (int32_t rc = ValidatePredSpecs(desc->preds, desc->num_preds, desc->num_filter_cols)) return result_out->status = rc;
    if (IsUmaCancelled(desc->cancel_token_handle)) return result_out->status = TENZZA_PRIM_ERR_CANCELLED;
    if (!m8::flush()) return result_out->status = TENZZA_PRIM_ERR_KERNEL_LAUNCH;
    if (!desc->num_rgs) {
        if (!desc->num_group_keys) { result_out->out_group_count = 1ULL; WriteEmptyScalarOutputsUma(desc->num_aggs, desc->aggs, desc->out_agg_lo, desc->out_agg_hi, desc->out_agg_valid); }
        return result_out->status = TENZZA_PRIM_OK;
    }
    const MetalWavePipelines &pipes = GetMetalWavePipelines();
    if (!pipes.ok || !inst.wave_queue) return result_out->status = TENZZA_PRIM_ERR_KERNEL_LAUNCH;

    std::vector<uint8_t> eff_layouts; uint64_t pool_need = 0ULL;
    if (int32_t rc = PlanRgWavePool(desc->filter_chunks, desc->num_filter_cols, desc->payload_chunks, desc->num_payload_cols,
                                    desc->num_rgs, force_whole_rg, false, inst.cfg.vram_pool_budget_bytes, eff_layouts, pool_need)) return result_out->status = rc;

    TenzzaGpuSchedulerStats qstats{}; qstats.transport_kind = TENZZA_GPUSCHED_TRANSPORT_METAL_UMA; qstats.vram_pool_bytes = pool_need * kMetalWaveRingSlots;
    uint64_t matched_rows = 0ULL;
    auto finish_err = [&](int32_t c) { inst.last_stats = qstats; result_out->stats = qstats; return result_out->status = c; };
    MetalWaveRing ring(inst.wave_queue);
    if (stage_flags_out) *stage_flags_out |= kMetalStageFlagAsyncDoubleBuffered;
    std::vector<MaterializedGroupRow> final_rows;

    MetalStageIrPlan stage_plan{};
    if ((force_whole_rg || !desc->num_preds || !desc->num_payload_cols) && TryBuildScanAggMetalStagePlan(desc, fd_strip_mask, stage_plan)) {
        if (stage_flags_out) *stage_flags_out |= kMetalStageFlagMetalDialectJit;
        if (int32_t rc = ExecuteScanAggStageIRWaves(ring, desc, stage_plan, qstats, matched_rows, final_rows)) return finish_err(rc);
    } else {
        MetalGpuAggTable tbl; id<MTLBuffer> dummy_buf = AllocSharedMetalBuf(64u);
        if (!tbl.init(desc->num_group_keys, desc->num_aggs, desc->max_groups, desc->aggs,
                      BuildMetalAggSpecs(desc->aggs, desc->num_aggs, desc->payload_chunks, desc->num_rgs, desc->num_payload_cols)) || !dummy_buf)
            return finish_err(TENZZA_PRIM_ERR_DEVICE_ALLOC);
        ScopedRingCancelGuard gen_guard(ring);
        std::memset(dummy_buf.contents, 0, 64u);
        const uint32_t max_c = std::max<uint32_t>(1u, std::max<uint32_t>(desc->num_filter_cols, desc->num_payload_cols));
        for (uint32_t rg = 0u; rg < desc->num_rgs; ++rg) {
            if (IsUmaCancelled(desc->cancel_token_handle)) return finish_err(TENZZA_PRIM_ERR_CANCELLED);
            uint32_t rg_rows = 0u, rps = TZDB_SUBPAGE_ROWS, nsp = 1u;
            ResolveRgSpLayoutUma(desc->num_filter_cols ? desc->filter_chunks[rg] : desc->payload_chunks[rg],
                                 desc->payload_chunks, desc->num_rgs, desc->num_payload_cols, rg, rg_rows, rps, nsp);
            if (desc->num_preds && !RgZoneMapMayMatchUma(desc->preds, desc->num_preds, desc->filter_chunks, desc->num_rgs, rg)) { qstats.subpages_skipped += nsp; continue; }
            ++qstats.waves_executed;
            const uint32_t si = rg & 1u; bool ok = true;
            ScopedWaveSlot slot(ring, si, ok);
            if (!ok) return finish_err(TENZZA_PRIM_ERR_KERNEL_LAUNCH);
            const uint32_t vw = (rg_rows + 63u) / 64u;
            const size_t cstr = tzdb_align_up_u64(static_cast<uint64_t>(rg_rows) * 16ULL, 64ULL) + tzdb_align_up_u64(static_cast<uint64_t>(vw) * 8ULL, 64ULL);
            const size_t moff = tzdb_align_up_u64(rg_rows, 64ULL);
            if (!slot->ensureBuf(slot->uma_staging, pool_need) || !slot->ensureBuf(slot->wave_vals, static_cast<size_t>(max_c) * cstr) ||
                !slot->ensureBuf(slot->wave_mask, moff + 256u) || !slot->ensureBuf(slot->wave_meta, 4096u)) {
                return finish_err(TENZZA_PRIM_ERR_DEVICE_ALLOC);
            }
            auto *rm = static_cast<uint8_t *>(slot->wave_mask.contents); auto *sph = reinterpret_cast<uint32_t *>(rm + moff);
            std::memset(rm, 1, rg_rows); std::memset(sph, 0, TZDB_SUBPAGES_PER_RG * 4u);
            uint64_t cursor = 0ULL; id<MTLBuffer> pb = nil, ib = nil; uint32_t gp_cnt = 0u; bool any_e3 = false;
            if (int32_t rc = StageWaveFilterColsUma(desc->filter_chunks, desc->num_filter_cols, desc->num_rgs, desc->preds, desc->num_preds,
                                                    rg, rg_rows, vw, cstr, pool_need, *slot, cursor, pb, ib, gp_cnt, any_e3, qstats)) {
                return finish_err(rc);
            }
            if (gp_cnt || any_e3) {
                id<MTLCommandBuffer> fc = [ring.queue() commandBuffer];
                id<MTLComputeCommandEncoder> fe = fc ? [fc computeCommandEncoder] : nil;
                if (!fc || !fe) return finish_err(TENZZA_PRIM_ERR_KERNEL_LAUNCH);
                EncodeUseIndirectResources(fe, {slot->wave_vals, slot->wave_meta});
                EncodeEvalPredsPass(fe, pipes.eval_preds, *slot, pb, ib, moff, MetalSchedPredCfg{rg_rows, gp_cnt, rps, nsp, any_e3 ? 1u : 0u, 0u});
                [fe endEncoding]; [fc commit]; [fc waitUntilCompleted];
                if (fc.status != MTLCommandBufferStatusCompleted) return finish_err(TENZZA_PRIM_ERR_KERNEL_LAUNCH);
            } else {
                for (uint32_t s = 0u; s < nsp; ++s) { const uint32_t r0 = s * rps, r1 = (s + 1u == nsp) ? rg_rows : std::min<uint32_t>(rg_rows, r0 + rps); sph[s] = (r1 > r0) ? (r1 - r0) : 0u; }
            }
            std::vector<uint32_t> hits;
            for (uint32_t s = 0u; s < nsp; ++s) { matched_rows += sph[s]; if (!sph[s]) ++qstats.subpages_skipped; else hits.push_back(s); }
            if (hits.empty()) continue;
            if (int32_t rc = LoadAndStagePayloadWaveUma(desc->payload_chunks, eff_layouts, desc->num_rgs, desc->num_payload_cols, rg, rg_rows,
                                                        rps, nsp, vw, cstr, hits, inst.cfg.enable_coalescing != 0u, *slot, pool_need, cursor, qstats)) {
                return finish_err(rc);
            }
            MetalSchedAggCfg acfg{rg_rows, desc->num_group_keys, desc->num_aggs, tbl.ht_cap, desc->max_groups, 0u, {0u, 0u, 0u, 0u}, fd_strip_mask, 0u};
            for (uint32_t k = 0u; k < desc->num_group_keys; ++k) acfg.key_slots[k] = desc->group_key_payload_slots[k];
            id<MTLCommandBuffer> ac = [ring.queue() commandBuffer];
            id<MTLComputeCommandEncoder> ae = ac ? [ac computeCommandEncoder] : nil;
            if (!ac || !ae) return finish_err(TENZZA_PRIM_ERR_KERNEL_LAUNCH);
            tbl.encodePass(ae, pipes.agg_grouped, slot->wave_meta, slot->wave_vals, slot->wave_mask, dummy_buf, dummy_buf, dummy_buf, acfg);
            [ae endEncoding]; slot.submitAsync(ac);
        }
        gen_guard.disarm();
        if (!ring.drainAll(true) || !m8::flush()) return finish_err(TENZZA_PRIM_ERR_KERNEL_LAUNCH);
        if (tbl.overflowed()) return finish_err(TENZZA_PRIM_ERR_OVERFLOW);
        tbl.extractRows(desc->aggs, final_rows);
    }

    std::vector<uint32_t> ord(final_rows.size());
    for (size_t i = 0u; i < final_rows.size(); ++i) ord[i] = static_cast<uint32_t>(i);
    if (desc->limit_k && !final_rows.empty()) {
        const auto &os = desc->aggs[order_agg_idx];
        const bool ic = (os.agg_op == TENZZA_GPUSCHED_AGG_COUNT_STAR || os.agg_op == TENZZA_GPUSCHED_AGG_COUNT_COL);
        bool osgn = true, ou64 = false;
        if (!ic && desc->num_rgs) {
            const auto &pm0 = desc->payload_chunks[os.payload_col_slot * desc->num_rgs];
            osgn = pm0.is_signed != 0u; ou64 = (!pm0.is_signed && !pm0.is_floating && pm0.elem_bytes == 8u);
        }
        TopNKeyTypeInfo kt[4]{};
        for (uint32_t k = 0u; k < desc->num_group_keys; ++k) {
            const auto &km0 = desc->payload_chunks[desc->group_key_payload_slots[k] * desc->num_rgs];
            kt[k] = {static_cast<uint8_t>(IsVarcharInnerCodec(km0.inner_codec) ? 0u : km0.is_signed),
                     static_cast<uint8_t>(IsVarcharInnerCodec(km0.inner_codec) ? 0u : km0.is_floating),
                     static_cast<uint8_t>(IsVarcharInnerCodec(km0.inner_codec) ? 8u : km0.elem_bytes)};
        }
        std::vector<TopNGroupRow> tr(final_rows.size());
        for (size_t i = 0u; i < final_rows.size(); ++i) {
            tr[i].orig_index = static_cast<uint32_t>(i); tr[i].key_valid_mask = final_rows[i].valid_mask;
            for (uint32_t k = 0u; k < desc->num_group_keys; ++k) tr[i].keys[k] = final_rows[i].keys[k];
            tr[i].order_valid = final_rows[i].agg_valid[order_agg_idx];
            tr[i].order_lo = final_rows[i].agg_lo[order_agg_idx]; tr[i].order_hi = final_rows[i].agg_hi[order_agg_idx];
        }
        SortAndTruncateTopN(tr, desc->limit_k, desc->order_desc != 0u, os.agg_op, osgn, ou64, desc->num_group_keys, kt);
        ord.resize(tr.size());
        for (size_t i = 0u; i < tr.size(); ++i) ord[i] = tr[i].orig_index;
    }
    WriteMaterializedRows(final_rows, ord, desc->num_group_keys, desc->num_aggs, desc->aggs,
                          desc->out_group_keys, desc->out_group_key_valid, desc->out_agg_lo, desc->out_agg_hi, desc->out_agg_valid);
    inst.last_stats = qstats; result_out->out_group_count = static_cast<uint64_t>(ord.size());
    result_out->matched_rows = matched_rows; result_out->stats = qstats;
    return result_out->status = TENZZA_PRIM_OK;
}

int32_t ExecuteSipProbeMetalWaves(MetalSchedHandle &inst, const TenzzaGpuSchedSipProbeDesc *desc,
                                  uint32_t fd_strip_mask, TenzzaGpuSchedSipProbeResult *result_out) {
    result_out->stats.transport_kind = TENZZA_GPUSCHED_TRANSPORT_METAL_UMA;
    const bool pair_mode = (!desc->num_aggs && !desc->num_group_keys), bloom_on = (desc->d_bloom_bits && desc->bloom_num_bits);
    if (desc->join_kind > TENZZA_GPUSCHED_JOIN_LEFT || !desc->max_groups || desc->max_groups > (1u << 26) ||
        desc->num_probe_key_cols > kMetalMaxFilterCols || desc->num_probe_payload_cols > kMetalMaxPayloadCols ||
        desc->num_probe_preds > kMetalMaxPreds || desc->num_group_keys > kMetalMaxGroupKeys || desc->num_aggs > kMetalMaxAggs ||
        (!desc->num_aggs && desc->num_group_keys) || (desc->num_rgs && (!desc->num_probe_key_cols || !desc->probe_key_chunks)) ||
        (desc->num_rgs && desc->num_probe_payload_cols && !desc->probe_payload_chunks) || (desc->num_probe_preds && !desc->probe_preds) ||
        (!desc->d_bloom_bits && desc->bloom_num_bits) ||
        (bloom_on && (desc->bloom_num_bits < 64ULL || (desc->bloom_num_bits & (desc->bloom_num_bits - 1ULL)))) ||
        (desc->ht_slot_count && ((desc->ht_slot_count & (desc->ht_slot_count - 1ULL)) || !desc->d_ht_keys || !desc->d_ht_occupied)))
        return result_out->status = TENZZA_PRIM_ERR_INVALID_ARG;
    if (!pair_mode) {
        if ((desc->num_group_keys && (!desc->group_key_payload_slots || !desc->out_group_keys)) || !desc->aggs || !desc->out_agg_lo) return result_out->status = TENZZA_PRIM_ERR_INVALID_ARG;
        for (uint32_t k = 0u; k < desc->num_group_keys; ++k) {
            const uint32_t s = desc->group_key_payload_slots[k];
            if ((s >= desc->num_probe_payload_cols && !(s == TENZZA_NO_COL && desc->d_ht_payloads)) || !desc->out_group_keys[k]) return result_out->status = TENZZA_PRIM_ERR_INVALID_ARG;
        }
        uint32_t d_ord = 0u;
        if (int32_t rc = ValidateAggSlots(desc->aggs, desc->num_aggs, desc->num_probe_payload_cols, desc->d_ht_payloads != nullptr, desc->out_agg_lo, 0u, d_ord)) return result_out->status = rc;
    }
    if (int32_t rc = ValidatePredSpecs(desc->probe_preds, desc->num_probe_preds, desc->num_probe_key_cols)) return result_out->status = rc;
    if (IsUmaCancelled(desc->cancel_token_handle)) return result_out->status = TENZZA_PRIM_ERR_CANCELLED;
    if (!m8::flush()) return result_out->status = TENZZA_PRIM_ERR_KERNEL_LAUNCH;
    if (!desc->num_rgs) {
        if (!pair_mode && !desc->num_group_keys) { result_out->out_row_or_group_count = 1ULL; WriteEmptyScalarOutputsUma(desc->num_aggs, desc->aggs, desc->out_agg_lo, desc->out_agg_hi, desc->out_agg_valid); }
        return result_out->status = TENZZA_PRIM_OK;
    }
    const MetalWavePipelines &pipes = GetMetalWavePipelines();
    if (!pipes.ok || !inst.wave_queue) return result_out->status = TENZZA_PRIM_ERR_KERNEL_LAUNCH;

    const uint32_t nr = desc->num_rgs, K = desc->num_probe_key_cols, P = desc->num_probe_payload_cols;
    std::vector<uint8_t> eff_layouts; uint64_t pool_need = 0ULL;
    if (int32_t rc = PlanRgWavePool(desc->probe_key_chunks, K, desc->probe_payload_chunks, P, nr, false, true, inst.cfg.vram_pool_budget_bytes, eff_layouts, pool_need)) return result_out->status = rc;

    auto bind_ro = [](const void *ptr, size_t b, id<MTLBuffer> &bo, size_t &oo) -> bool {
        oo = 0u;
        if (!ptr || !b) { bo = AllocSharedMetalBuf(64u); if (bo) std::memset(bo.contents, 0, 64u); return bo != nil; }
        m8::ResolvedAlloc ra{};
        if (m8::resolveAlloc(ptr, ra, b)) { bo = ra.buffer; oo = ra.offset; return true; }
        if ((bo = AllocSharedMetalBuf(b))) std::memcpy(bo.contents, ptr, b);
        return bo != nil;
    };
    id<MTLBuffer> b_buf = nil, hk_buf = nil, ho_buf = nil, hp_buf = nil; size_t b_off = 0u, hk_off = 0u, ho_off = 0u, hp_off = 0u;
    if (!bind_ro(desc->d_bloom_bits, bloom_on ? (desc->bloom_num_bits / 8ULL) : 0u, b_buf, b_off) ||
        !bind_ro(desc->d_ht_keys, desc->ht_slot_count * 8ULL, hk_buf, hk_off) ||
        !bind_ro(desc->d_ht_occupied, desc->ht_slot_count, ho_buf, ho_off) ||
        !bind_ro(desc->d_ht_payloads, desc->d_ht_payloads ? desc->ht_slot_count * 8ULL : 0u, hp_buf, hp_off)) return result_out->status = TENZZA_PRIM_ERR_DEVICE_ALLOC;

    MetalGpuAggTable tbl;
    if (!pair_mode && !tbl.init(desc->num_group_keys, desc->num_aggs, desc->max_groups, desc->aggs,
                                BuildMetalAggSpecs(desc->aggs, desc->num_aggs, desc->probe_payload_chunks, nr, P))) return result_out->status = TENZZA_PRIM_ERR_DEVICE_ALLOC;

    std::vector<int64_t> out_rids; std::vector<uint64_t> out_bpay; std::vector<uint8_t> out_bval;
    TenzzaGpuSchedulerStats qstats{}; qstats.transport_kind = TENZZA_GPUSCHED_TRANSPORT_METAL_UMA; qstats.vram_pool_bytes = pool_need * kMetalWaveRingSlots;
    uint64_t matched = 0ULL, bloom_pruned = 0ULL;
    auto finish_err = [&](int32_t c) { inst.last_stats = qstats; result_out->stats = qstats; result_out->bloom_pruned_subpages = bloom_pruned; return result_out->status = c; };
    MetalWaveRing ring(inst.wave_queue);
    const uint32_t max_c = std::max<uint32_t>(1u, std::max<uint32_t>(K, P));

    for (uint32_t rg = 0u; rg < nr; ++rg) {
        if (IsUmaCancelled(desc->cancel_token_handle)) return finish_err(TENZZA_PRIM_ERR_CANCELLED);
        uint32_t rg_rows = 0u, rps = TZDB_SUBPAGE_ROWS, nsp = 1u;
        ResolveRgSpLayoutUma(desc->probe_key_chunks[rg], desc->probe_payload_chunks, nr, P, rg, rg_rows, rps, nsp);
        if (desc->num_probe_preds && !RgZoneMapMayMatchUma(desc->probe_preds, desc->num_probe_preds, desc->probe_key_chunks, nr, rg)) { qstats.subpages_skipped += nsp; continue; }
        ++qstats.waves_executed;
        const uint32_t si = rg & 1u; bool ok = true;
        ScopedWaveSlot slot(ring, si, ok);
        if (!ok) return finish_err(TENZZA_PRIM_ERR_KERNEL_LAUNCH);
        const uint32_t vw = (rg_rows + 63u) / 64u, max_wp = pair_mode ? desc->max_groups : std::max<uint32_t>(rg_rows * 4u, 4096u);
        const size_t cstr = tzdb_align_up_u64(static_cast<uint64_t>(rg_rows) * 16ULL, 64ULL) + tzdb_align_up_u64(static_cast<uint64_t>(vw) * 8ULL, 64ULL);
        const size_t moff = tzdb_align_up_u64(rg_rows, 64ULL);
        id<MTLBuffer> pr_b = AllocSharedMetalBuf(static_cast<size_t>(max_wp) * 4u), bp_b = AllocSharedMetalBuf(static_cast<size_t>(max_wp) * 8u);
        id<MTLBuffer> bv_b = AllocSharedMetalBuf(max_wp), pm_b = AllocSharedMetalBuf(16u);
        if (!pr_b || !bp_b || !bv_b || !pm_b || !slot->ensureBuf(slot->uma_staging, pool_need) ||
            !slot->ensureBuf(slot->wave_vals, static_cast<size_t>(max_c) * cstr) || !slot->ensureBuf(slot->wave_mask, moff + 512u) ||
            !slot->ensureBuf(slot->wave_meta, 4096u)) return finish_err(TENZZA_PRIM_ERR_DEVICE_ALLOC);
        std::memset(pm_b.contents, 0, 16u);
        auto *rm = static_cast<uint8_t *>(slot->wave_mask.contents); auto *sps = reinterpret_cast<uint32_t *>(rm + moff);
        std::memset(rm, 1, rg_rows); std::memset(sps, 0, TZDB_SUBPAGES_PER_RG * 12u);
        uint64_t cursor = 0ULL; id<MTLBuffer> pb = nil, ib = nil; uint32_t gp_cnt = 0u; bool any_e3 = false;
        if (int32_t rc = StageWaveFilterColsUma(desc->probe_key_chunks, K, nr, desc->probe_preds, desc->num_probe_preds,
                                                rg, rg_rows, vw, cstr, pool_need, *slot, cursor, pb, ib, gp_cnt, any_e3, qstats)) {
            return finish_err(rc);
        }
        auto run_sip = [&](uint32_t cap_pairs, uint32_t track_sps, bool run_preds) -> int32_t {
            id<MTLCommandBuffer> pc_cmd = [ring.queue() commandBuffer];
            id<MTLComputeCommandEncoder> pe = pc_cmd ? [pc_cmd computeCommandEncoder] : nil;
            if (!pc_cmd || !pe) return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
            EncodeUseIndirectResources(pe, {slot->wave_vals, slot->wave_meta});
            if (run_preds && gp_cnt) EncodeEvalPredsPass(pe, pipes.eval_preds, *slot, pb, ib, moff, MetalSchedPredCfg{rg_rows, gp_cnt, 0u, nsp, any_e3 ? 1u : 0u, 0u});
            MetalSchedSipCfg scfg{bloom_on ? (desc->bloom_num_bits - 1ULL) : 0ULL, desc->bloom_hash_seed, desc->ht_slot_count,
                                  desc->probe_key_chunks[rg].row_start, rg_rows, rps, track_sps, desc->join_kind, bloom_on ? 1u : 0u,
                                  desc->d_ht_payloads ? 1u : 0u, pair_mode ? 1u : 0u, cap_pairs};
            [pe setComputePipelineState:pipes.sip_probe];
            [pe setBuffer:slot->wave_meta offset:0 atIndex:0]; [pe setBuffer:b_buf offset:b_off atIndex:1];
            [pe setBuffer:hk_buf offset:hk_off atIndex:2]; [pe setBuffer:ho_buf offset:ho_off atIndex:3];
            [pe setBuffer:hp_buf offset:hp_off atIndex:4]; [pe setBuffer:slot->wave_mask offset:0 atIndex:5];
            [pe setBuffer:slot->wave_mask offset:moff atIndex:6]; [pe setBuffer:pr_b offset:0 atIndex:7];
            [pe setBuffer:bp_b offset:0 atIndex:8]; [pe setBuffer:bv_b offset:0 atIndex:9];
            [pe setBuffer:pm_b offset:0 atIndex:10]; [pe setBytes:&scfg length:sizeof(scfg) atIndex:11];
            const uint32_t nt = std::max<uint32_t>(1u, (rg_rows + kMetalWaveThreadsPerTg - 1u) / kMetalWaveThreadsPerTg);
            [pe dispatchThreadgroups:MTLSizeMake(nt, 1, 1) threadsPerThreadgroup:MTLSizeMake(kMetalWaveThreadsPerTg, 1, 1)];
            [pe endEncoding]; [pc_cmd commit]; [pc_cmd waitUntilCompleted];
            return (pc_cmd.status == MTLCommandBufferStatusCompleted) ? TENZZA_PRIM_OK : TENZZA_PRIM_ERR_KERNEL_LAUNCH;
        };
        if (int32_t rc = run_sip(max_wp, nsp, true)) return finish_err(rc);
        const auto *pm = static_cast<const uint32_t *>(pm_b.contents);
        const uint32_t npairs = pm[0];
        if (pm[1]) {
            if (pair_mode) return finish_err(TENZZA_PRIM_ERR_OVERFLOW);
            // Agg mode: high build-side fanout (>4x) — resize pair staging buffers to exact count and re-probe.
            if (!npairs) return finish_err(TENZZA_PRIM_ERR_OVERFLOW);
            pr_b = AllocSharedMetalBuf(static_cast<size_t>(npairs) * 4u);
            bp_b = AllocSharedMetalBuf(static_cast<size_t>(npairs) * 8u);
            bv_b = AllocSharedMetalBuf(npairs);
            if (!pr_b || !bp_b || !bv_b) return finish_err(TENZZA_PRIM_ERR_DEVICE_ALLOC);
            std::memset(pm_b.contents, 0, 16u);
            if (int32_t rc = run_sip(npairs, 0u, false)) return finish_err(rc);
            if (pm[1] || pm[0] != npairs) return finish_err(TENZZA_PRIM_ERR_OVERFLOW);
        }
        matched += npairs;
        std::vector<uint32_t> hits;
        for (uint32_t s = 0u; s < nsp; ++s) {
            if (!sps[s * 3u + 2u]) {
                ++qstats.subpages_skipped;
                if (bloom_on && (desc->join_kind == TENZZA_GPUSCHED_JOIN_INNER || desc->join_kind == TENZZA_GPUSCHED_JOIN_SEMI) &&
                    sps[s * 3u] && !sps[s * 3u + 1u]) ++bloom_pruned;
            } else hits.push_back(s);
        }
        if (hits.empty() || !npairs) continue;
        if (pair_mode) {
            if (out_rids.size() + npairs > desc->max_groups) return finish_err(TENZZA_PRIM_ERR_OVERFLOW);
            const auto *rids = static_cast<const uint32_t *>(pr_b.contents); const auto *bp = static_cast<const uint64_t *>(bp_b.contents);
            const auto *bv = static_cast<const uint8_t *>(bv_b.contents); const uint64_t rb = desc->probe_key_chunks[rg].row_start;
            for (uint32_t i = 0u; i < npairs; ++i) { out_rids.push_back(static_cast<int64_t>(rb + rids[i])); out_bpay.push_back(bp[i]); out_bval.push_back(bv[i]); }
            continue;
        }
        if (int32_t rc = LoadAndStagePayloadWaveUma(desc->probe_payload_chunks, eff_layouts, nr, P, rg, rg_rows, rps, nsp, vw, cstr,
                                                    hits, inst.cfg.enable_coalescing != 0u, *slot, pool_need, cursor, qstats)) {
            return finish_err(rc);
        }
        slot->keep_alive.insert(slot->keep_alive.end(), {pr_b, bp_b, bv_b});
        MetalSchedAggCfg acfg{npairs, desc->num_group_keys, desc->num_aggs, tbl.ht_cap, desc->max_groups, 1u, {0u, 0u, 0u, 0u}, fd_strip_mask, 0u};
        for (uint32_t k = 0u; k < desc->num_group_keys; ++k) acfg.key_slots[k] = desc->group_key_payload_slots[k];
        id<MTLCommandBuffer> ac = [ring.queue() commandBuffer];
        id<MTLComputeCommandEncoder> ae = ac ? [ac computeCommandEncoder] : nil;
        if (!ac || !ae) return finish_err(TENZZA_PRIM_ERR_KERNEL_LAUNCH);
        tbl.encodePass(ae, pipes.agg_grouped, slot->wave_meta, slot->wave_vals, slot->wave_mask, pr_b, bp_b, bv_b, acfg);
        [ae endEncoding]; slot.submitAsync(ac);
    }
    if (!ring.drainAll() || !m8::flush()) return finish_err(TENZZA_PRIM_ERR_KERNEL_LAUNCH);
    if (pair_mode) {
        const size_t n = out_rids.size();
        if (n) {
            if (desc->out_group_keys && desc->out_group_keys[0]) std::memcpy(desc->out_group_keys[0], out_rids.data(), n * 8u);
            if (desc->out_agg_lo && desc->out_agg_lo[0]) std::memcpy(desc->out_agg_lo[0], out_bpay.data(), n * 8u);
            if (desc->out_agg_valid && desc->out_agg_valid[0]) std::memcpy(desc->out_agg_valid[0], out_bval.data(), n);
        }
        result_out->out_row_or_group_count = static_cast<uint64_t>(n);
    } else {
        if (tbl.overflowed()) return finish_err(TENZZA_PRIM_ERR_OVERFLOW);
        std::vector<MaterializedGroupRow> rows; tbl.extractRows(desc->aggs, rows);
        WriteMaterializedRowsIdentity(rows, desc->num_group_keys, desc->num_aggs, desc->aggs, desc->out_group_keys,
                                      desc->out_group_key_valid, desc->out_agg_lo, desc->out_agg_hi, desc->out_agg_valid);
        result_out->out_row_or_group_count = static_cast<uint64_t>(rows.size());
    }
    inst.last_stats = qstats; result_out->matched_rows = matched; result_out->bloom_pruned_subpages = bloom_pruned;
    result_out->stats = qstats; return result_out->status = TENZZA_PRIM_OK;
}

bool IsSupportedResidentDTypeUma(int32_t dt) noexcept {
    return (dt >= TENZZA_DTYPE_I8 && dt <= TENZZA_DTYPE_F64) || dt == TENZZA_DTYPE_BOOL || dt == TENZZA_DTYPE_VARCHAR;
}

void StageResidentSliceForGpu(const TenzzaColumnView &v, uint64_t off, uint32_t cnt,
                              uint64_t *vals, uint64_t *vbits, bool as_group_key = false) {
    for (uint32_t i = 0u; i < cnt; ++i) {
        const uint64_t r = off + i;
        if (v.d_valid_bits && !((v.d_valid_bits[r >> 6u] >> (r & 63u)) & 1ULL)) { vals[i] = 0ULL; continue; }
        vbits[i >> 6u] |= (1ULL << (i & 63u));
        switch (v.dtype) {
            case TENZZA_DTYPE_I8: vals[i] = static_cast<uint64_t>(static_cast<int64_t>(static_cast<const int8_t *>(v.d_data)[r])); break;
            case TENZZA_DTYPE_I16: vals[i] = static_cast<uint64_t>(static_cast<int64_t>(static_cast<const int16_t *>(v.d_data)[r])); break;
            case TENZZA_DTYPE_I32: vals[i] = static_cast<uint64_t>(static_cast<int64_t>(static_cast<const int32_t *>(v.d_data)[r])); break;
            case TENZZA_DTYPE_I64: vals[i] = static_cast<uint64_t>(static_cast<const int64_t *>(v.d_data)[r]); break;
            case TENZZA_DTYPE_U8: vals[i] = static_cast<const uint8_t *>(v.d_data)[r]; break;
            case TENZZA_DTYPE_BOOL: vals[i] = static_cast<const uint8_t *>(v.d_data)[r] ? 1ULL : 0ULL; break;
            case TENZZA_DTYPE_U16: vals[i] = static_cast<const uint16_t *>(v.d_data)[r]; break;
            case TENZZA_DTYPE_U32: vals[i] = static_cast<const uint32_t *>(v.d_data)[r]; break;
            case TENZZA_DTYPE_U64: vals[i] = static_cast<const uint64_t *>(v.d_data)[r]; break;
            case TENZZA_DTYPE_F32: {
                const float fv32 = static_cast<const float *>(v.d_data)[r];
                vals[i] = as_group_key
                              ? static_cast<uint64_t>(tenzza::common::semantics::FloatToBits(
                                    tenzza::common::semantics::CanonicalizeF32(fv32)))
                              : tenzza::common::semantics::DoubleToBits(static_cast<double>(fv32));
                break;
            }
            case TENZZA_DTYPE_F64: {
                const double fv64 = static_cast<const double *>(v.d_data)[r];
                vals[i] = tenzza::common::semantics::DoubleToBits(
                    as_group_key ? tenzza::common::semantics::CanonicalizeF64(fv64) : fv64);
                break;
            }
            case TENZZA_DTYPE_VARCHAR: vals[i] = SpHashTwoPieceBytes64(static_cast<const uint8_t *>(v.d_data) + v.d_offs[r], v.d_offs[r + 1u] - v.d_offs[r], nullptr, 0u); break;
            default: vals[i] = 0ULL; break;
        }
    }
}

struct UmaSpillStore {
    struct Rec { uint64_t bytes = 0ULL, tmp_offset = 0ULL; uint32_t num_rows = 0u; std::vector<uint8_t> mem; bool on_disk = false; };
    uint64_t host_cap = 256ULL << 20, host_used = 0ULL, tmp_off = 0ULL;
    int tmp_fd = -1; std::string dir;
    std::vector<std::vector<Rec>> parts;

    UmaSpillStore(uint32_t P, const TenzzaGpuSchedulerConfig &cfg) : parts(P) {
        if (cfg.host_spill_cap_bytes) host_cap = cfg.host_spill_cap_bytes;
        const char *ed = std::getenv("TENZZA_SPILL_DIR");
        dir = (cfg.spill_temp_dir && cfg.spill_temp_dir[0]) ? cfg.spill_temp_dir : ((ed && ed[0]) ? ed : "/tmp");
    }
    ~UmaSpillStore() { closeAll(); }
    void closeAll() { if (tmp_fd >= 0) { ::close(tmp_fd); tmp_fd = -1; } for (auto &v : parts) v.clear(); }

    bool put(uint32_t p, const uint8_t *src, uint32_t rows, uint32_t rbytes, TenzzaGpuSchedulerStats &qs) {
        if (!rows) return true;
        const uint64_t bytes = static_cast<uint64_t>(rows) * rbytes;
        Rec rec{bytes, 0ULL, rows, {}, false};
        if (bytes <= host_cap && host_used <= host_cap - bytes) { rec.mem.assign(src, src + bytes); host_used += bytes; }
        else {
            if (tmp_fd < 0) {
                std::string tmpl = dir + "/tenzza_metal_spill_XXXXXX";
                std::vector<char> pb(tmpl.begin(), tmpl.end()); pb.push_back('\0');
                if ((tmp_fd = ::mkstemp(pb.data())) < 0) { ++qs.io_error_count; return false; }
                (void)::unlink(pb.data()); tmp_off = 0ULL;
            }
            if (!PwriteExactFd(tmp_fd, tmp_off, src, static_cast<size_t>(bytes))) { ++qs.io_error_count; return false; }
            rec.tmp_offset = tmp_off; rec.on_disk = true; tmp_off += tzdb_align_up_u64(bytes, 4096ULL);
        }
        parts[p].push_back(std::move(rec)); qs.spill_bytes += bytes; return true;
    }
};

int32_t ExecuteSpillAggMetalWaves(MetalSchedHandle &inst, const TenzzaGpuSchedSpillAggDesc *desc,
                                  uint32_t fd_strip_mask, TenzzaGpuSchedSpillAggResult *result_out) {
    result_out->stats.transport_kind = TENZZA_GPUSCHED_TRANSPORT_METAL_UMA;
    if (!desc->max_groups || desc->max_groups > (1u << 26) || desc->num_input_cols > kMetalMaxPayloadCols ||
        desc->num_group_keys > kMetalMaxGroupKeys || !desc->num_aggs || desc->num_aggs > kMetalMaxAggs ||
        (desc->input_chunks && desc->resident_cols) || !desc->aggs || !desc->out_agg_lo ||
        (desc->num_group_keys && (!desc->group_key_col_slots || !desc->out_group_keys))) return result_out->status = TENZZA_PRIM_ERR_INVALID_ARG;
    const bool is_res = (desc->resident_cols != nullptr);
    if ((!is_res && desc->num_rgs && (!desc->input_chunks || !desc->num_input_cols)) || (is_res && !desc->num_input_cols)) return result_out->status = TENZZA_PRIM_ERR_INVALID_ARG;
    for (uint32_t k = 0u; k < desc->num_group_keys; ++k)
        if (desc->group_key_col_slots[k] >= desc->num_input_cols || !desc->out_group_keys[k]) return result_out->status = TENZZA_PRIM_ERR_INVALID_ARG;
    uint32_t d_ord = 0u;
    if (int32_t rc = ValidateAggSlots(desc->aggs, desc->num_aggs, desc->num_input_cols, false, desc->out_agg_lo, 0u, d_ord)) return result_out->status = rc;

    uint64_t res_rows = 0ULL;
    if (is_res) {
        res_rows = desc->resident_cols[0].row_count;
        for (uint32_t c = 0u; c < desc->num_input_cols; ++c) {
            const auto &v = desc->resident_cols[c];
            if (v.storage_kind != TENZZA_STORAGE_FLAT || !IsSupportedResidentDTypeUma(v.dtype)) return result_out->status = TENZZA_PRIM_ERR_UNSUPPORTED;
            if (v.row_count != res_rows || (res_rows && !v.d_data) || (res_rows && v.dtype == TENZZA_DTYPE_VARCHAR && !v.d_offs)) return result_out->status = TENZZA_PRIM_ERR_INVALID_ARG;
        }
    }
    if (IsUmaCancelled(desc->cancel_token_handle)) return result_out->status = TENZZA_PRIM_ERR_CANCELLED;
    if (!m8::flush()) return result_out->status = TENZZA_PRIM_ERR_KERNEL_LAUNCH;
    if (is_res ? !res_rows : !desc->num_rgs) {
        if (!desc->num_group_keys) { result_out->out_group_count = 1ULL; WriteEmptyScalarOutputsUma(desc->num_aggs, desc->aggs, desc->out_agg_lo, desc->out_agg_hi, desc->out_agg_valid); }
        return result_out->status = TENZZA_PRIM_OK;
    }
    const MetalWavePipelines &pipes = GetMetalWavePipelines();
    if (!pipes.ok || !inst.wave_queue) return result_out->status = TENZZA_PRIM_ERR_KERNEL_LAUNCH;

    const uint32_t K = desc->num_group_keys, C = desc->num_input_cols, nr = is_res ? 0u : desc->num_rgs;
    uint32_t P = K ? std::max<uint32_t>(4u, std::min<uint32_t>(256u, NextPow2Uma(desc->num_radix_partitions ? desc->num_radix_partitions : 32u))) : 1u;
    std::vector<uint32_t> val_cols;
    std::vector<MetalSchedAggSpecGpu> gaggs = is_res ? std::vector<MetalSchedAggSpecGpu>(desc->num_aggs) : BuildMetalAggSpecs(desc->aggs, desc->num_aggs, desc->input_chunks, nr, C);
    for (uint32_t a = 0u; a < desc->num_aggs; ++a) {
        gaggs[a].agg_op = desc->aggs[a].agg_op;
        if (desc->aggs[a].agg_op == TENZZA_GPUSCHED_AGG_COUNT_STAR) continue;
        const uint32_t cs = desc->aggs[a].payload_col_slot;
        auto it = std::find(val_cols.begin(), val_cols.end(), cs);
        gaggs[a].col_slot = K + static_cast<uint32_t>(it - val_cols.begin());
        if (it == val_cols.end()) val_cols.push_back(cs);
        if (is_res) {
            const int32_t dt = desc->resident_cols[cs].dtype;
            gaggs[a].is_u64 = (dt == TENZZA_DTYPE_U64) ? 1u : 0u; gaggs[a].is_signed = (dt >= TENZZA_DTYPE_I8 && dt <= TENZZA_DTYPE_I64) ? 1u : 0u;
        }
    }
    const uint32_t U = static_cast<uint32_t>(val_cols.size()), rstr = 1u + K + U, rbytes = rstr * 8u;
    uint64_t rg_max = 0ULL;
    if (!is_res) {
        for (uint32_t rg = 0u; rg < nr; ++rg) {
            const uint32_t rr = desc->input_chunks[rg].row_count; uint64_t rn = 0ULL;
            for (uint32_t c = 0u; c < C; ++c) {
                const auto &m = desc->input_chunks[c * nr + rg];
                if (m.row_count != rr) return result_out->status = TENZZA_PRIM_ERR_INVALID_ARG;
                if (!IsSupportedScanAggChunk(m)) return result_out->status = TENZZA_PRIM_ERR_UNSUPPORTED;
                rn = tzdb_align_up_u64(rn + ComputeWholeRgSlotUpperBound(m), 16ULL);
            }
            rg_max = std::max<uint64_t>(rg_max, rn);
        }
    }
    const uint64_t budget = desc->vram_budget_bytes ? desc->vram_budget_bytes : (inst.cfg.vram_pool_budget_bytes ? inst.cfg.vram_pool_budget_bytes : (256ULL << 20));
    if (rg_max + static_cast<uint64_t>(P) * 8192ULL + 4096ULL > budget) return result_out->status = TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS;

    UmaSpillStore store(P, inst.cfg);
    TenzzaGpuSchedulerStats qstats{}; qstats.transport_kind = TENZZA_GPUSCHED_TRANSPORT_METAL_UMA;
    qstats.vram_pool_bytes = std::max<uint64_t>(rg_max, 4096ULL) + static_cast<uint64_t>(P) * 8192ULL;
    bool io_fail = false;
    MetalWaveRing ring(inst.wave_queue);
    ScopedRingCancelGuard cancel_guard(ring);
    auto finish_err = [&](int32_t c) {
        cancel_guard.disarm();
        (void)ring.drainAll(false);
        store.closeAll();
        inst.last_stats = qstats;
        result_out->stats = qstats;
        return result_out->status = c;
    };

    // Phase A: Double-Buffered Async GPU Radix Partition Waves
    const uint32_t nwaves = is_res ? static_cast<uint32_t>((res_rows + kMetalWarmWaveRows - 1ULL) / kMetalWarmWaveRows) : nr;
    for (uint32_t w = 0u; w < nwaves; ++w) {
        if (IsUmaCancelled(desc->cancel_token_handle)) return finish_err(TENZZA_PRIM_ERR_CANCELLED);
        if (io_fail) return finish_err(TENZZA_PRIM_ERR_IO);
        ++qstats.waves_executed; if (!is_res) ++qstats.subpages_read;
        const uint32_t si = w & 1u; bool ok = true;
        ScopedWaveSlot slot(ring, si, ok);
        if (!ok || io_fail) return finish_err(io_fail ? TENZZA_PRIM_ERR_IO : TENZZA_PRIM_ERR_KERNEL_LAUNCH);
        const uint32_t wr = is_res ? static_cast<uint32_t>(std::min<uint64_t>(kMetalWarmWaveRows, res_rows - static_cast<uint64_t>(w) * kMetalWarmWaveRows)) : desc->input_chunks[w].row_count;
        const uint32_t vw = (wr + 63u) / 64u, nku = std::max<uint32_t>(1u, K + U);
        const size_t cstr = tzdb_align_up_u64(static_cast<uint64_t>(wr) * 8ULL, 64ULL) + tzdb_align_up_u64(static_cast<uint64_t>(vw) * 8ULL, 64ULL);
        id<MTLBuffer> rp = AllocSharedMetalBuf(static_cast<size_t>(wr) * 4u), rs = AllocSharedMetalBuf(static_cast<size_t>(wr) * 4u);
        id<MTLBuffer> pc = AllocSharedMetalBuf(static_cast<size_t>(P + 1u) * 4u), po = AllocSharedMetalBuf(static_cast<size_t>(P + 1u) * 4u);
        id<MTLBuffer> orec = AllocSharedMetalBuf(static_cast<size_t>(wr) * rbytes);
        if (!rp || !rs || !pc || !po || !orec || !slot->ensureBuf(slot->wave_vals, static_cast<size_t>(nku) * cstr) || !slot->ensureBuf(slot->wave_meta, 2048u)) {
            return finish_err(TENZZA_PRIM_ERR_DEVICE_ALLOC);
        }
        std::memset(pc.contents, 0, pc.length); std::memset(po.contents, 0, po.length);
        auto *vp = static_cast<uint8_t *>(slot->wave_vals.contents);
        auto *kd = static_cast<MetalSchedColGpu *>(slot->wave_meta.contents), *vd = kd + std::max<uint32_t>(1u, K);
        auto stage_c = [&](uint32_t ds, uint32_t ci, bool as_gkey, MetalSchedColGpu &od) -> bool {
            const size_t b = static_cast<size_t>(ds) * cstr, vo = b + tzdb_align_up_u64(static_cast<uint64_t>(wr) * 8ULL, 64ULL);
            std::memset(vp + vo, 0, static_cast<size_t>(vw) * 8u);
            if (is_res) StageResidentSliceForGpu(desc->resident_cols[ci], static_cast<uint64_t>(w) * kMetalWarmWaveRows, wr, reinterpret_cast<uint64_t *>(vp + b), reinterpret_cast<uint64_t *>(vp + vo), as_gkey);
            else {
                std::vector<uint8_t> dec;
                if (!ReadAndDecodeWholeRgUma(desc->input_chunks[ci * nr + w], dec)) return false;
                StageDecodedColumnForGpu(dec.data(), desc->input_chunks[ci * nr + w], TZDB_SP_LAYOUT_WHOLE_RG, 0u, wr, reinterpret_cast<uint64_t *>(vp + b), nullptr, reinterpret_cast<uint64_t *>(vp + vo), as_gkey);
            }
            od = {slot->wave_vals.gpuAddress + b, 0ULL, slot->wave_vals.gpuAddress + vo}; return true;
        };
        for (uint32_t k = 0u; k < K; ++k) if (!stage_c(k, desc->group_key_col_slots[k], true, kd[k])) { ++qstats.io_error_count; return finish_err(TENZZA_PRIM_ERR_IO); }
        for (uint32_t u = 0u; u < U; ++u) if (!stage_c(K + u, val_cols[u], false, vd[u])) { ++qstats.io_error_count; return finish_err(TENZZA_PRIM_ERR_IO); }

        id<MTLCommandBuffer> cmd = [ring.queue() commandBuffer];
        id<MTLComputeCommandEncoder> enc = cmd ? [cmd computeCommandEncoder] : nil;
        if (!cmd || !enc) return finish_err(TENZZA_PRIM_ERR_KERNEL_LAUNCH);
        EncodeUseIndirectResources(enc, {slot->wave_vals, slot->wave_meta});
        const uint32_t nt = std::max<uint32_t>(1u, (wr + kMetalWaveThreadsPerTg - 1u) / kMetalWaveThreadsPerTg);
        const size_t vdo = std::max<uint32_t>(1u, K) * sizeof(MetalSchedColGpu);
        MetalSchedRadixCfg rcfg{wr, K, U, P, rstr, 0u, 0u, 0u};
        for (uint32_t ph = 0u; ph < 2u; ++ph) {
            if (ph == 1u) {
                [enc setComputePipelineState:pipes.radix_prefix];
                [enc setBuffer:pc offset:0 atIndex:0]; [enc setBuffer:po offset:0 atIndex:1]; [enc setBytes:&P length:4 atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                rcfg.phase = 1u;
            }
            [enc setComputePipelineState:pipes.radix_partition];
            [enc setBuffer:slot->wave_meta offset:0 atIndex:0]; [enc setBuffer:slot->wave_meta offset:vdo atIndex:1];
            [enc setBuffer:rp offset:0 atIndex:2]; [enc setBuffer:rs offset:0 atIndex:3];
            [enc setBuffer:pc offset:0 atIndex:4]; [enc setBuffer:po offset:0 atIndex:5];
            [enc setBuffer:orec offset:0 atIndex:6]; [enc setBytes:&rcfg length:sizeof(rcfg) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(nt, 1, 1) threadsPerThreadgroup:MTLSizeMake(kMetalWaveThreadsPerTg, 1, 1)];
        }
        [enc endEncoding]; slot->keep_alive.insert(slot->keep_alive.end(), {rp, rs, pc, po, orec});
        slot.submitAsync(cmd, [&, pc, po, orec]() {
            const auto *cnts = static_cast<const uint32_t *>(pc.contents), *offs = static_cast<const uint32_t *>(po.contents);
            const auto *recs = static_cast<const uint8_t *>(orec.contents);
            for (uint32_t p = 0u; p < P; ++p)
                if (cnts[p] && !store.put(p, recs + static_cast<size_t>(offs[p]) * rbytes, cnts[p], rbytes, qstats)) { io_fail = true; break; }
        });
    }
    cancel_guard.disarm();
    if (!ring.drainAll(true) || !m8::flush()) return finish_err(TENZZA_PRIM_ERR_KERNEL_LAUNCH);
    if (io_fail) return finish_err(TENZZA_PRIM_ERR_IO);

    // Phase B: Per-Partition Unspill & GPU Aggregation
    id<MTLBuffer> dummy_buf = AllocSharedMetalBuf(64u);
    if (!dummy_buf) return finish_err(TENZZA_PRIM_ERR_DEVICE_ALLOC);
    std::memset(dummy_buf.contents, 0, 64u);
    uint32_t parts_spilled = 0u; std::vector<MaterializedGroupRow> all_rows;
    for (uint32_t p = 0u; p < P; ++p) {
        if (store.parts[p].empty()) continue;
        ++parts_spilled; ++qstats.waves_executed;
        if (IsUmaCancelled(desc->cancel_token_handle)) return finish_err(TENZZA_PRIM_ERR_CANCELLED);
        uint32_t pr = 0u; for (const auto &r : store.parts[p]) pr += r.num_rows;
        if (!pr) continue;
        const uint32_t vw = (pr + 63u) / 64u, nku = std::max<uint32_t>(1u, K + U);
        const size_t cstr = tzdb_align_up_u64(static_cast<uint64_t>(pr) * 8ULL, 64ULL) + tzdb_align_up_u64(static_cast<uint64_t>(vw) * 8ULL, 64ULL);
        id<MTLBuffer> pvb = AllocSharedMetalBuf(static_cast<size_t>(nku) * cstr), pmb = AllocSharedMetalBuf(static_cast<size_t>(nku) * sizeof(MetalSchedColGpu)), pmk = AllocSharedMetalBuf(pr);
        if (!pvb || !pmb || !pmk) return finish_err(TENZZA_PRIM_ERR_DEVICE_ALLOC);
        std::memset(pvb.contents, 0, pvb.length); std::memset(pmk.contents, 1, pr);
        auto *pv = static_cast<uint8_t *>(pvb.contents); auto *cd = static_cast<MetalSchedColGpu *>(pmb.contents);
        for (uint32_t c = 0u; c < K + U; ++c) { const size_t b = static_cast<size_t>(c) * cstr; cd[c] = {pvb.gpuAddress + b, 0ULL, pvb.gpuAddress + b + tzdb_align_up_u64(static_cast<uint64_t>(pr) * 8ULL, 64ULL)}; }
        uint32_t rc_cur = 0u; std::vector<uint8_t> dtmp;
        for (auto &rec : store.parts[p]) {
            const uint8_t *src = !rec.mem.empty() ? rec.mem.data() : nullptr;
            if (!src) {
                dtmp.resize(static_cast<size_t>(rec.bytes));
                if (!rec.on_disk || store.tmp_fd < 0 || !PreadExact(store.tmp_fd, rec.tmp_offset, rec.bytes, dtmp.data())) { ++qstats.io_error_count; return finish_err(TENZZA_PRIM_ERR_IO); }
                src = dtmp.data();
            }
            qstats.unspill_bytes += rec.bytes;
            const auto *u64s = reinterpret_cast<const uint64_t *>(src);
            for (uint32_t i = 0u; i < rec.num_rows; ++i) {
                const uint32_t r = rc_cur + i; const uint64_t fl = u64s[static_cast<size_t>(i) * rstr];
                for (uint32_t c = 0u; c < K + U; ++c) {
                    const size_t b = static_cast<size_t>(c) * cstr, vo = b + tzdb_align_up_u64(static_cast<uint64_t>(pr) * 8ULL, 64ULL);
                    reinterpret_cast<uint64_t *>(pv + b)[r] = u64s[static_cast<size_t>(i) * rstr + 1u + c];
                    if ((c < K) ? (((fl >> c) & 1ULL) != 0ULL) : (((fl >> (32u + (c - K))) & 1ULL) != 0ULL))
                        reinterpret_cast<uint64_t *>(pv + vo)[r >> 6u] |= (1ULL << (r & 63u));
                }
            }
            rc_cur += rec.num_rows; rec.mem.clear();
        }
        store.parts[p].clear();
        const uint32_t rem = (all_rows.size() < desc->max_groups) ? static_cast<uint32_t>(desc->max_groups - all_rows.size()) : 1u;
        MetalGpuAggTable ptbl;
        if (!ptbl.init(K, desc->num_aggs, std::min<uint32_t>(rem, pr), desc->aggs, gaggs)) return finish_err(TENZZA_PRIM_ERR_DEVICE_ALLOC);
        MetalSchedAggCfg acfg{pr, K, desc->num_aggs, ptbl.ht_cap, rem, 0u, {0u, 1u, 2u, 3u}, fd_strip_mask, 0u};
        id<MTLCommandBuffer> pcmd = [inst.wave_queue commandBuffer];
        id<MTLComputeCommandEncoder> penc = pcmd ? [pcmd computeCommandEncoder] : nil;
        if (!pcmd || !penc) return finish_err(TENZZA_PRIM_ERR_KERNEL_LAUNCH);
        ptbl.encodePass(penc, pipes.agg_grouped, pmb, pvb, pmk, dummy_buf, dummy_buf, dummy_buf, acfg);
        [penc endEncoding]; [pcmd commit]; [pcmd waitUntilCompleted];
        if (pcmd.status != MTLCommandBufferStatusCompleted) return finish_err(TENZZA_PRIM_ERR_KERNEL_LAUNCH);
        if (ptbl.overflowed()) return finish_err(TENZZA_PRIM_ERR_OVERFLOW);
        std::vector<MaterializedGroupRow> prows; ptbl.extractRows(desc->aggs, prows);
        if (all_rows.size() + prows.size() > desc->max_groups) return finish_err(TENZZA_PRIM_ERR_OVERFLOW);
        all_rows.insert(all_rows.end(), prows.begin(), prows.end());
    }
    store.closeAll();
    if (!K && all_rows.empty()) {
        WriteEmptyScalarOutputsUma(desc->num_aggs, desc->aggs, desc->out_agg_lo, desc->out_agg_hi, desc->out_agg_valid);
        result_out->out_group_count = 1ULL;
    } else {
        WriteMaterializedRowsIdentity(all_rows, K, desc->num_aggs, desc->aggs, desc->out_group_keys,
                                      desc->out_group_key_valid, desc->out_agg_lo, desc->out_agg_hi, desc->out_agg_valid);
        result_out->out_group_count = static_cast<uint64_t>(all_rows.size());
    }
    if (!m8::flush()) return finish_err(TENZZA_PRIM_ERR_KERNEL_LAUNCH);
    inst.last_stats = qstats; result_out->partitions_spilled = parts_spilled; result_out->stats = qstats;
    return result_out->status = TENZZA_PRIM_OK;
}

int32_t ExecuteWarmStoreStageIRWaves(MetalSchedHandle &inst, const TenzzaGpuSchedulerStageReq *req,
                                     TenzzaGpuSchedulerStageResult *out) {
    if (!req->stage_plan_desc || req->stage_plan_bytes != sizeof(TenzzaTableDesc) ||
        !req->stage_ir_blob || req->stage_ir_blob_bytes != sizeof(TenzzaExprProgramDesc) || !req->aux_desc) return out->status = TENZZA_PRIM_ERR_INVALID_ARG;
    const auto *table = static_cast<const TenzzaTableDesc *>(req->stage_plan_desc);
    const auto *prog = static_cast<const TenzzaExprProgramDesc *>(req->stage_ir_blob);
    if (!table->num_cols || !table->cols) return out->status = TENZZA_PRIM_ERR_INVALID_ARG;
    if (!m8::flush()) return out->status = TENZZA_PRIM_ERR_KERNEL_LAUNCH;
    if (!table->row_count) return out->status = TENZZA_PRIM_OK;

    StageIR raw_ir{}, canon_ir{}; StageLiteralBindings raw_lits{}, bindings{}; StageSignature sig{}; std::string err;
    if (!LowerExprProgramToStageIR(*prog, table->cols, table->num_cols, prog->output_dtype, raw_ir, raw_lits, err)) return out->status = TENZZA_PRIM_ERR_UNSUPPORTED;
    const bool is_filter = (prog->output_dtype == TENZZA_DTYPE_BOOL && (req->stage_op_kind & TENZZA_SCHED_STAGE_OP_SCAN_FILTER_AGG) != 0u);
    if (is_filter) {
        if (raw_ir.sink.num_project_cols == 0u) return out->status = TENZZA_PRIM_ERR_UNSUPPORTED;
        const uint8_t pred_ssa = raw_ir.sink.project_regs[0];
        raw_ir.kind = raw_ir.sink.kind = StageKind::FILTER_BITMASK; raw_ir.sink.num_project_cols = 0u;
        raw_ir.filters.push_back({static_cast<uint8_t>(StageFilterKind::EXPR_PRED), 0u, pred_ssa, kStageNoSlot, 0u, 0u});
    }
    if (!CanonicalizeStageIR(raw_ir, &raw_lits, canon_ir, bindings, sig, err) ||
        !ValidateMetalStageSupport(canon_ir, err) ||
        canon_ir.num_string_preds > 0u || !canon_ir.inline_str_preds.empty() || !canon_ir.probes.empty()) {
        return out->status = TENZZA_PRIM_ERR_UNSUPPORTED;
    }
    MetalStageKernelEntry kernel{};
    if (!MetalStageKernelCache::Instance().GetOrCompile(canon_ir, sig, kernel, err)) return out->status = TENZZA_PRIM_ERR_KERNEL_LAUNCH;

    auto elem_b = [](int32_t dt) -> uint64_t {
        return (dt == TENZZA_DTYPE_BOOL || dt == TENZZA_DTYPE_I8 || dt == TENZZA_DTYPE_U8) ? 1ULL
             : (dt == TENZZA_DTYPE_I16 || dt == TENZZA_DTYPE_U16) ? 2ULL
             : (dt == TENZZA_DTYPE_I32 || dt == TENZZA_DTYPE_U32 || dt == TENZZA_DTYPE_F32) ? 4ULL : 8ULL;
    };
    const size_t mask_bytes = static_cast<size_t>(((table->row_count + 63ULL) / 64ULL) * 8ULL);
    std::vector<id<MTLBuffer>> ind_res; std::vector<StageFlatColArg> fargs(canon_ir.col_loads.entries.size());
    for (size_t i = 0u; i < canon_ir.col_loads.entries.size(); ++i) {
        const uint16_t ci = canon_ir.col_loads.entries[i].orig_col_idx;
        if (ci >= table->num_cols) return out->status = TENZZA_PRIM_ERR_INVALID_ARG;
        const size_t in_bytes = static_cast<size_t>(table->row_count * elem_b(canon_ir.col_loads.entries[i].dtype));
        m8::ResolvedAlloc dra{}, vra{};
        if (!m8::resolveAlloc(table->cols[ci].d_data, dra, std::max<size_t>(in_bytes, 1u))) return out->status = TENZZA_PRIM_ERR_INVALID_ARG;
        ind_res.push_back(dra.buffer); fargs[i].data = reinterpret_cast<const void *>(dra.buffer.gpuAddress + dra.offset);
        if (table->cols[ci].d_valid_bits) {
            if (!m8::resolveAlloc(table->cols[ci].d_valid_bits, vra, std::max<size_t>(mask_bytes, 1u))) return out->status = TENZZA_PRIM_ERR_INVALID_ARG;
            ind_res.push_back(vra.buffer); fargs[i].valid = reinterpret_cast<const void *>(vra.buffer.gpuAddress + vra.offset);
        }
    }
    id<MTLBuffer> cb = AllocSharedMetalBuf(std::max<size_t>(1u, bindings.words.size()) * 8u), db = AllocSharedMetalBuf(64u), popb = AllocSharedMetalBuf(64u), flb = AllocSharedMetalBuf(64u);
    if (!cb || !db || !popb || !flb) return out->status = TENZZA_PRIM_ERR_DEVICE_ALLOC;
    if (!bindings.words.empty()) std::memcpy(cb.contents, bindings.words.data(), bindings.words.size() * 8u);
    for (id<MTLBuffer> b : {db, popb, flb}) std::memset(b.contents, 0, 64u);

    m8::ResolvedAlloc dst_ra{}, ov_ra{}; bool has_ov = false; uint64_t oeb = 8ULL;
    if (is_filter) {
        if (!m8::resolveAlloc(req->aux_desc, dst_ra, std::max<size_t>(mask_bytes, 1u))) return out->status = TENZZA_PRIM_ERR_INVALID_ARG;
    } else {
        const auto *ov = static_cast<const TenzzaColumnView *>(req->aux_desc);
        oeb = elem_b(ov->dtype);
        const size_t out_bytes = static_cast<size_t>(table->row_count * oeb);
        if (!m8::resolveAlloc(ov->d_data, dst_ra, std::max<size_t>(out_bytes, 1u))) return out->status = TENZZA_PRIM_ERR_INVALID_ARG;
        ind_res.push_back(dst_ra.buffer);
        if (ov->d_valid_bits != nullptr) {
            if (!m8::resolveAlloc(ov->d_valid_bits, ov_ra, std::max<size_t>(mask_bytes, 1u))) return out->status = TENZZA_PRIM_ERR_INVALID_ARG;
            ind_res.push_back(ov_ra.buffer); has_ov = true;
        }
    }
    MetalWaveRing ring(inst.wave_queue);
    const uint32_t nw = static_cast<uint32_t>((table->row_count + kMetalWarmWaveRows - 1ULL) / kMetalWarmWaveRows);
    const size_t po = 128u + std::max<size_t>(1u, fargs.size()) * sizeof(StageFlatColArg), msz = po + sizeof(StageProjectOutArg) + 64u;
    for (uint32_t w = 0u; w < nw; ++w) {
        const uint32_t si = w & 1u; bool ok = true;
        ScopedWaveSlot slot(ring, si, ok);
        if (!ok || !slot->ensureBuf(slot->wave_meta, msz)) return out->status = ok ? TENZZA_PRIM_ERR_DEVICE_ALLOC : TENZZA_PRIM_ERR_KERNEL_LAUNCH;
        const uint64_t ro = static_cast<uint64_t>(w) * kMetalWarmWaveRows, wr = std::min<uint64_t>(kMetalWarmWaveRows, table->row_count - ro);
        auto *wf = reinterpret_cast<StageFlatColArg *>(static_cast<uint8_t *>(slot->wave_meta.contents) + 128u);
        for (size_t i = 0u; i < fargs.size(); ++i) {
            wf[i].data = reinterpret_cast<const void *>(reinterpret_cast<uintptr_t>(fargs[i].data) + ro * elem_b(canon_ir.col_loads.entries[i].dtype));
            wf[i].valid = fargs[i].valid ? reinterpret_cast<const void *>(reinterpret_cast<uintptr_t>(fargs[i].valid) + (ro >> 6u) * 8ULL) : nullptr;
        }
        StageKernelCols kc{}; kc.d_flat = reinterpret_cast<const StageFlatColArg *>(slot->wave_meta.gpuAddress + 128u); kc.num_flat = static_cast<uint32_t>(fargs.size());
        std::memcpy(slot->wave_meta.contents, &kc, sizeof(kc));
        if (!is_filter) {
            StageProjectOutArg oa{}; oa.data = reinterpret_cast<void *>(dst_ra.buffer.gpuAddress + dst_ra.offset + ro * oeb);
            if (has_ov) oa.valid_bits = reinterpret_cast<uint64_t *>(ov_ra.buffer.gpuAddress + ov_ra.offset + (ro >> 6u) * 8ULL);
            std::memcpy(static_cast<uint8_t *>(slot->wave_meta.contents) + po, &oa, sizeof(oa));
        }
        id<MTLCommandBuffer> cmd = [ring.queue() commandBuffer];
        id<MTLComputeCommandEncoder> enc = cmd ? [cmd computeCommandEncoder] : nil;
        if (!cmd || !enc) return out->status = TENZZA_PRIM_ERR_KERNEL_LAUNCH;
        EncodeUseIndirectResources(enc, ind_res);
        [enc useResource:slot->wave_meta usage:(MTLResourceUsageRead | MTLResourceUsageWrite)];
        BindStageCommonBuffers(enc, kernel.pipeline, slot->wave_meta, cb, db, wr);
        if (is_filter) { [enc setBuffer:dst_ra.buffer offset:(dst_ra.offset + (ro >> 6u) * 8ULL) atIndex:4]; [enc setBuffer:popb offset:0 atIndex:5]; }
        else { [enc setBuffer:slot->wave_meta offset:po atIndex:4]; [enc setBuffer:db offset:0 atIndex:5]; }
        [enc setBuffer:flb offset:0 atIndex:6]; [enc setBuffer:db offset:0 atIndex:7]; [enc setBuffer:db offset:0 atIndex:8];
        const uint32_t ntg = std::min<uint32_t>(256u, std::max<uint32_t>(1u, static_cast<uint32_t>((wr + 1023ULL) / 1024ULL)));
        [enc dispatchThreadgroups:MTLSizeMake(ntg, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding]; slot.submitAsync(cmd);
    }
    if (!ring.drainAll(true) || !m8::flush()) return out->status = TENZZA_PRIM_ERR_KERNEL_LAUNCH;
    const auto *fl = static_cast<const uint32_t *>(flb.contents);
    if (fl[0] != 0u) return out->status = TENZZA_PRIM_ERR_OVERFLOW;
    if (fl[1] != 0u) return out->status = TENZZA_PRIM_ERR_UNSUPPORTED;
    out->rows_processed = table->row_count; out->rows_emitted = is_filter ? *static_cast<const uint64_t *>(popb.contents) : table->row_count;
    out->stats.waves_executed = nw; out->stats.transport_kind = TENZZA_GPUSCHED_TRANSPORT_METAL_UMA;
    out->executed_morsel_kind = TENZZA_MORSEL_WARM_STORE_REF;
    out->flags_out = kMetalStageFlagMetalDialectJit | kMetalStageFlagAsyncDoubleBuffered;
    inst.last_stats = out->stats; return out->status = TENZZA_PRIM_OK;
}

} // namespace

// ============================================================================
// Pure-C11 GPU-Based Scheduler Exports (exact 8 symbols)
// ============================================================================

extern "C" {

int32_t tenzza_gpu_scheduler_probe(int32_t device_id, TenzzaGpuSchedulerCaps *caps_out) {
    if (!caps_out) return TENZZA_PRIM_ERR_INVALID_ARG;
    std::memset(caps_out, 0, sizeof(*caps_out));
    id<MTLDevice> dev = m8::device();
    if (device_id != 0 || !dev) return TENZZA_PRIM_ERR_INVALID_ARG;
    caps_out->abi_version = TENZZA_PRIMITIVES_ABI_VERSION; caps_out->transport_kind = TENZZA_GPUSCHED_TRANSPORT_METAL_UMA;
    caps_out->available = caps_out->mapped_ring_ok = caps_out->uma_zero_dma = 1u;
    caps_out->recommended_pool_bytes = std::min<uint64_t>(static_cast<uint64_t>([dev recommendedMaxWorkingSetSize]) / 4ULL, 512ULL << 20);
    return TENZZA_PRIM_OK;
}

int32_t tenzza_gpu_scheduler_create(int32_t device_id, const TenzzaGpuSchedulerConfig *cfg, uint64_t *handle_out) {
    if (!handle_out || device_id != 0 || !m8::device()) return TENZZA_PRIM_ERR_INVALID_ARG;
    *handle_out = 0ULL;
    id<MTLCommandQueue> q = [m8::device() newCommandQueue];
    if (!q) return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
    auto inst = std::make_shared<MetalSchedHandle>(); inst->device_id = device_id; inst->wave_queue = q;
    if (cfg) inst->cfg = *cfg; else { inst->cfg.enable_coalescing = 1u; inst->cfg.wave_budget_ms = 3u; }
    inst->last_stats.transport_kind = TENZZA_GPUSCHED_TRANSPORT_METAL_UMA;
    auto &reg = GetMetalSchedRegistry();
    const uint64_t h = reg.next_handle.fetch_add(1ULL, std::memory_order_relaxed);
    { std::lock_guard<std::mutex> lk(reg.mu); reg.handles[h] = std::move(inst); }
    *handle_out = h; return TENZZA_PRIM_OK;
}

int32_t tenzza_gpu_scheduler_destroy(uint64_t handle) {
    if (!handle) return TENZZA_PRIM_OK;
    auto &reg = GetMetalSchedRegistry(); std::lock_guard<std::mutex> lk(reg.mu); reg.handles.erase(handle);
    return TENZZA_PRIM_OK;
}

int32_t tenzza_gpu_scheduler_stats(uint64_t handle, TenzzaGpuSchedulerStats *stats_out) {
    if (!stats_out) return TENZZA_PRIM_ERR_INVALID_ARG;
    auto inst = LookupMetalHandle(handle); if (!inst) return TENZZA_PRIM_ERR_INVALID_ARG;
    std::lock_guard<std::mutex> lk(inst->mu); *stats_out = inst->last_stats;
    return TENZZA_PRIM_OK;
}

int32_t tenzza_gpu_scheduler_exec_scan_agg(uint64_t handle, const TenzzaGpuSchedScanAggDesc *desc, TenzzaGpuSchedScanAggResult *result_out) {
    if (!desc || !result_out) return TENZZA_PRIM_ERR_INVALID_ARG;
    std::memset(result_out, 0, sizeof(*result_out));
    auto inst = LookupMetalHandle(handle); if (!inst) return result_out->status = TENZZA_PRIM_ERR_INVALID_ARG;
    std::lock_guard<std::mutex> lk(inst->mu); return ExecuteScanAggMetalWaves(*inst, desc, false, 0u, result_out);
}

int32_t tenzza_gpu_scheduler_exec_sip_probe(uint64_t handle, const TenzzaGpuSchedSipProbeDesc *desc, TenzzaGpuSchedSipProbeResult *result_out) {
    if (!desc || !result_out) return TENZZA_PRIM_ERR_INVALID_ARG;
    std::memset(result_out, 0, sizeof(*result_out));
    auto inst = LookupMetalHandle(handle); if (!inst) return result_out->status = TENZZA_PRIM_ERR_INVALID_ARG;
    std::lock_guard<std::mutex> lk(inst->mu); return ExecuteSipProbeMetalWaves(*inst, desc, 0u, result_out);
}

int32_t tenzza_gpu_scheduler_exec_spill_agg(uint64_t handle, const TenzzaGpuSchedSpillAggDesc *desc, TenzzaGpuSchedSpillAggResult *result_out) {
    if (!desc || !result_out) return TENZZA_PRIM_ERR_INVALID_ARG;
    std::memset(result_out, 0, sizeof(*result_out));
    auto inst = LookupMetalHandle(handle); if (!inst) return result_out->status = TENZZA_PRIM_ERR_INVALID_ARG;
    std::lock_guard<std::mutex> lk(inst->mu); return ExecuteSpillAggMetalWaves(*inst, desc, 0u, result_out);
}

int32_t tenzza_gpu_scheduler_exec_stage(uint64_t handle, const TenzzaGpuSchedulerStageReq *req, TenzzaGpuSchedulerStageResult *out) {
    if (out) { std::memset(out, 0, sizeof(*out)); out->struct_size = static_cast<uint32_t>(sizeof(*out)); }
    if (!req || !out) { if (out) out->status = TENZZA_PRIM_ERR_INVALID_ARG; return TENZZA_PRIM_ERR_INVALID_ARG; }
    out->stats.transport_kind = TENZZA_GPUSCHED_TRANSPORT_METAL_UMA;
    if (req->struct_size != sizeof(TenzzaGpuSchedulerStageReq) || req->device_id != 0 ||
        req->morsel_kind > TENZZA_MORSEL_SPILL_SLAB || (req->num_fd_stripped_groups && !req->fd_stripped_group_indices))
        return out->status = TENZZA_PRIM_ERR_INVALID_ARG;
    auto inst = LookupMetalHandle(handle); if (!inst) return out->status = TENZZA_PRIM_ERR_INVALID_ARG;
    std::lock_guard<std::mutex> lk(inst->mu);
    out->executed_morsel_kind = req->morsel_kind;
    auto build_fd = [&](uint32_t ngk, uint32_t &mask_o) -> bool {
        mask_o = 0u;
        for (uint32_t i = 0u; i < req->num_fd_stripped_groups; ++i) {
            if (req->fd_stripped_group_indices[i] >= ngk || req->fd_stripped_group_indices[i] >= kMetalMaxGroupKeys) return false;
            mask_o |= (1u << req->fd_stripped_group_indices[i]);
        }
        if (mask_o) out->flags_out |= kMetalStageFlagFdStripped;
        return true;
    };
    if (req->morsel_kind == TENZZA_MORSEL_WARM_STORE_REF && (req->stage_op_kind & TENZZA_SCHED_STAGE_OP_WARM_STORE_STAGE) &&
        req->stage_plan_bytes == sizeof(TenzzaTableDesc)) return ExecuteWarmStoreStageIRWaves(*inst, req, out);
    if (req->morsel_kind == TENZZA_MORSEL_SPILL_SLAB || (req->stage_op_kind & TENZZA_SCHED_STAGE_OP_SPILL_RADIX_AGG) ||
        (req->morsel_kind == TENZZA_MORSEL_WARM_STORE_REF && req->stage_plan_bytes == sizeof(TenzzaGpuSchedSpillAggDesc))) {
        if (!req->stage_plan_desc || req->stage_plan_bytes != sizeof(TenzzaGpuSchedSpillAggDesc)) return out->status = TENZZA_PRIM_ERR_INVALID_ARG;
        const auto *sd = static_cast<const TenzzaGpuSchedSpillAggDesc *>(req->stage_plan_desc);
        uint32_t fm = 0u; if (!build_fd(sd->num_group_keys, fm)) return out->status = TENZZA_PRIM_ERR_INVALID_ARG;
        TenzzaGpuSchedSpillAggResult sr{}; const int32_t rc = ExecuteSpillAggMetalWaves(*inst, sd, fm, &sr);
        out->out_num_groups = out->rows_emitted = sr.out_group_count; out->stats = sr.stats;
        out->flags_out |= kMetalStageFlagAsyncDoubleBuffered; return out->status = rc;
    }
    if (req->stage_op_kind & TENZZA_SCHED_STAGE_OP_SIP_PROBE_AGG) {
        if (!req->stage_plan_desc || req->stage_plan_bytes != sizeof(TenzzaGpuSchedSipProbeDesc)) return out->status = TENZZA_PRIM_ERR_INVALID_ARG;
        const auto *pd = static_cast<const TenzzaGpuSchedSipProbeDesc *>(req->stage_plan_desc);
        uint32_t fm = 0u; if (!build_fd(pd->num_group_keys, fm)) return out->status = TENZZA_PRIM_ERR_INVALID_ARG;
        TenzzaGpuSchedSipProbeResult pr{}; const int32_t rc = ExecuteSipProbeMetalWaves(*inst, pd, fm, &pr);
        out->rows_processed = pr.matched_rows; out->rows_emitted = out->out_num_groups = pr.out_row_or_group_count;
        out->stats = pr.stats; out->flags_out |= kMetalStageFlagAsyncDoubleBuffered; return out->status = rc;
    }
    if (req->stage_op_kind & TENZZA_SCHED_STAGE_OP_SCAN_FILTER_AGG) {
        if (!req->stage_plan_desc || req->stage_plan_bytes != sizeof(TenzzaGpuSchedScanAggDesc)) return out->status = TENZZA_PRIM_ERR_INVALID_ARG;
        TenzzaGpuSchedScanAggDesc ld = *static_cast<const TenzzaGpuSchedScanAggDesc *>(req->stage_plan_desc);
        if (req->limit_k && !ld.limit_k && req->limit_k <= static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) ld.limit_k = static_cast<uint32_t>(req->limit_k);
        uint32_t fm = 0u; if (!build_fd(ld.num_group_keys, fm)) return out->status = TENZZA_PRIM_ERR_INVALID_ARG;
        TenzzaGpuSchedScanAggResult sr{};
        const int32_t rc = ExecuteScanAggMetalWaves(*inst, &ld, req->morsel_kind == TENZZA_MORSEL_COLD_WHOLE_RG, fm, &sr, &out->flags_out);
        out->rows_processed = sr.matched_rows; out->rows_emitted = out->out_num_groups = sr.out_group_count;
        out->stats = sr.stats; return out->status = rc;
    }
    return out->status = TENZZA_PRIM_ERR_UNSUPPORTED;
}

} // extern "C"
