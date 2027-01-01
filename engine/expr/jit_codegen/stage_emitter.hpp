// SPDX-License-Identifier: Apache-2.0
// Pure host C++20/C++23 structured StageIR kernel assembler.
// Ships built-in EXPR_PROJECT and FILTER_BITMASK assembly plus a clean StageSinkEmitterFn
// plug-in hook for Slice J3 sinks (AGG_UNGROUPED, AGG_GROUPED, TOPN_BLOCK, RADIX_SCATTER).
#pragma once

#include "expr/jit_codegen/dialect_ops.hpp"
#include "expr/jit_codegen/stage_bricks_core.hpp"
#include "expr/jit_codegen/stage_ir.hpp"

#include <array>
#include <cstdint>
#include <functional>
#include <string>

namespace tenzza::jit {

// Host-side ABI mirrors matching emitted device structs in CudaHipDialect bit-for-bit.
struct StageFlatColArg {
    const void *data = nullptr;
    const void *valid = nullptr;
};
static_assert(sizeof(StageFlatColArg) == 16u, "StageFlatColArg ABI size");

struct StageCompColArg {
    const void *d_segs = nullptr;
    const uint8_t *d_payload = nullptr;
    const uint64_t *d_valid = nullptr;
    const uint32_t *d_rle_prefix = nullptr;
    uint32_t num_segs = 0u;
    uint32_t _pad = 0u;
};
static_assert(sizeof(StageCompColArg) == 40u, "StageCompColArg ABI size");

struct StageKernelCols {
    const StageFlatColArg *d_flat = nullptr;
    const StageCompColArg *d_comp = nullptr;
    const uint64_t *const *d_agg_filter = nullptr;
    const uint32_t *d_sip_bloom_words = nullptr;
    uint64_t sip_bloom_num_blocks = 0ULL;
    int64_t sip_min_i64 = 0LL;
    int64_t sip_max_i64 = 0LL;
    uint32_t num_flat = 0u;
    uint32_t num_comp = 0u;
    uint32_t num_agg_filters = 0u;
    uint32_t sip_has_zonemap = 0u;
};
static_assert(sizeof(StageKernelCols) == 72u, "StageKernelCols ABI size");

struct StageProjectOutArg {
    void *data = nullptr;
    uint64_t *valid_bits = nullptr;
    uint8_t *valid_u8 = nullptr;
};
static_assert(sizeof(StageProjectOutArg) == 24u, "StageProjectOutArg ABI size");

inline constexpr uint32_t kStageFlagOverflow = 0u;
inline constexpr uint32_t kStageFlagFallback = 1u;
inline constexpr uint32_t kStageFlagAnyNull = 2u;

struct StageEmitResult {
    bool ok = false;
    std::string source;
    std::string entry_name;
    std::string error;
    uint32_t approx_smem_bytes = 0u;
};

// Pluggable sink emitter callback used by Slice J3 for Agg / TopK / RadixScatter sinks.
using StageSinkEmitterFn = std::function<bool(BrickEmitContext &ctx,
                                              uint32_t &approx_smem_bytes_out,
                                              std::string &error_out)>;

struct StageEmitOptions {
    uint32_t block_threads = 256u;
    StageCompEmitConfig comp_cfg_override{};
    bool use_comp_cfg_override = false;
    bool emit_persistent_wave_loop = false;
    StageSinkEmitterFn custom_sink_emitter;
};

class StageEmitter {
public:
    explicit StageEmitter(const DialectOps &dialect);

    // Registers a pluggable sink emitter callback for a specific StageKind (Slice J3 hook).
    void RegisterSinkEmitter(StageKind kind, StageSinkEmitterFn fn);

    // Assembles a complete, self-contained kernel from canonical StageIR + StageSignature.
    StageEmitResult Emit(const StageIR &canonical_ir,
                         const StageSignature &sig,
                         const StageEmitOptions &opts = {}) const;

    // Wraps any StageIR pipeline inside a persistent work-stealing ReadyMorselQueue wave
    // loop (when emit_persistent_wave_loop == true) or emits single-shot non-persistent mode.
    StageEmitResult EmitWaveKernel(const StageIR &canonical_ir,
                                   const StageSignature &sig,
                                   bool emit_persistent_wave_loop = true,
                                   const StageEmitOptions &opts = {}) const;

    // Convenience overload accepting raw or canonical StageIR with an explicit DialectOps.
    static bool EmitWaveKernel(const StageIR &ir,
                               const DialectOps &dialect,
                               StageEmitResult &out,
                               bool emit_persistent_wave_loop = true);

private:
    bool EmitExprProject(BrickEmitContext &ctx,
                         uint32_t block_threads,
                         const std::string &entry_name,
                         std::string &kernel_body_out,
                         uint32_t &approx_smem_bytes_out,
                         std::string &error_out) const;

    bool EmitFilterBitmask(BrickEmitContext &ctx,
                           uint32_t block_threads,
                           const std::string &entry_name,
                           std::string &kernel_body_out,
                           uint32_t &approx_smem_bytes_out,
                           std::string &error_out) const;

    const DialectOps &dialect_;
    std::array<StageSinkEmitterFn, 8u> sink_emitters_{};
};

} // namespace tenzza::jit
