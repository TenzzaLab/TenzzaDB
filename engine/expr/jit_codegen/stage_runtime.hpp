// SPDX-License-Identifier: Apache-2.0
// Pure host C++20/C++23 unified StageIR JIT runtime:
//   - Process-lifetime StageModuleCache singleton backed by StageEmitter + CudaHipDialect +
//     rtc_loader + v8 persistent disk/seed cache (B5 clear/isolation contract)
//   - Pure-host StageIR builders for EXPR_PROJECT, FILTER_BITMASK (+IN_LIST/SIP),
//     AGG_UNGROUPED/AGG_GROUPED, and TOPN_BLOCK
// Zero CUDA/HIP/Metal runtime headers.
#pragma once

#include "expr/jit_codegen/stage_bricks_agg_sink.hpp"
#include "expr/jit_codegen/stage_cache.hpp"
#include "expr/jit_codegen/stage_ir.hpp"
#include "tenzza_agg_api.h"
#include "tenzza_expr_api.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace tenzza::jit {

class CompiledJitModule;

struct StageResolvedInput {
    StageColumnInput col;
    bool has_bounds = false;
    bool is_dict_card = false;
    int64_t min_val = 0LL;
    int64_t max_val = 0LL;
    uint32_t dict_max_code = 0u;
    uint64_t dedup_a = 0ULL;
    uint64_t dedup_b = 0ULL;
    uint64_t dedup_c = 0ULL;
    uint64_t dedup_d = 0ULL;
};

struct StageBuiltPlan {
    StageIR canonical_ir;
    StageLiteralBindings bindings;
    StageSignature signature;
    // Maps canonical_ir.col_loads.entries[load_id] -> index into caller's resolved_cols array.
    std::vector<uint32_t> load_to_resolved_idx;
};

struct StageAggBuildInput {
    StageKind kind = StageKind::AGG_UNGROUPED;
    StageAggMode agg_mode = StageAggMode::UNGROUPED_A0;
    bool has_global_filter_bitmask = false;
    bool has_sip_bloom = false;
    uint32_t sip_resolved_idx = 0u;
    bool sip_has_zonemap = false;

    const TenzzaExprProgramDesc *filter_prog = nullptr;
    std::vector<uint32_t> filter_col_map;

    uint32_t num_keys = 0u;
    const TenzzaExprProgramDesc *key_progs[kStageMaxKeys]{};
    std::vector<uint32_t> key_col_maps[kStageMaxKeys];
    uint32_t key_resolved_idx[kStageMaxKeys]{};
    int32_t key_dtypes[kStageMaxKeys]{};
    uint8_t key_is_dict_u32[kStageMaxKeys]{};
    uint8_t key_is_short_str128[kStageMaxKeys]{};

    uint32_t num_aggs = 0u;
    int32_t agg_ops[kStageMaxAggs]{};
    int32_t agg_out_dtypes[kStageMaxAggs]{};
    uint8_t agg_has_filter[kStageMaxAggs]{};
    uint8_t agg_checked_i128[kStageMaxAggs]{};
    const TenzzaExprProgramDesc *agg_progs[kStageMaxAggs]{};
    std::vector<uint32_t> agg_col_maps[kStageMaxAggs];
    uint32_t agg_resolved_idx[kStageMaxAggs]{};
    int32_t agg_val_dtypes[kStageMaxAggs]{};
};

struct StageProbeBuildStep {
    StageProbeKind kind = StageProbeKind::UNIQUE_INNER;
    uint8_t build_table_id = 1u;
    uint8_t is_build_key_unique = 1u;
    uint8_t is_dict_preprobe = 0u;
    uint8_t is_signed_key = 0u;
    uint8_t max_chain_inline = 16u;
    uint8_t null_aware_anti = 0u;
    const TenzzaExprProgramDesc *key_prog = nullptr;
    std::vector<uint32_t> key_col_map;
    uint32_t key_resolved_idx = 0u;
    int32_t key_dtype = TENZZA_DTYPE_I64;
    const TenzzaExprProgramDesc *residual_prog = nullptr;
    std::vector<uint32_t> residual_col_map;
};

struct StageProbeBuildInput {
    StageAggBuildInput agg;
    std::vector<StageProbeBuildStep> probes;
    uint32_t mark_col_resolved_idx[kStageMaxProbes] = {
        UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX};
};

struct StageTopKBuildInput {
    bool has_input_filter_bitmask = false;
    bool has_sip_bloom = false;
    uint32_t sip_resolved_idx = 0u;
    bool sip_has_zonemap = false;
    const TenzzaExprProgramDesc *filter_prog = nullptr;
    std::vector<uint32_t> filter_col_map;
    uint32_t limit_k = 0u;
    uint32_t offset_m = 0u;
    uint8_t stable_tiebreak = 1u;
    uint32_t num_keys = 0u;
    const TenzzaExprProgramDesc *key_progs[kStageMaxTopKKeys]{};
    std::vector<uint32_t> key_col_maps[kStageMaxTopKKeys];
    uint32_t key_resolved_idx[kStageMaxTopKKeys]{};
    int32_t key_dtypes[kStageMaxTopKKeys]{};
    uint8_t key_desc[kStageMaxTopKKeys]{};
    uint8_t key_nulls_first[kStageMaxTopKKeys]{};
};

// Runtime threshold & forced-variant / sync-compile policy helpers.
inline constexpr uint64_t kStageCacheHitMinRows = 4096ULL;
inline constexpr uint64_t kStageColdCompileMinRows = 65536ULL;
uint64_t StageMinRowsThreshold() noexcept;
uint64_t StageColdCompileMinRowsThreshold() noexcept;
bool ShouldBlockStageCompile() noexcept;
bool IsStageExprTinyAluForced() noexcept;
bool IsStageTopNForced() noexcept;

// Fast pure-host check that canonical StageIR is emittable by CudaHipDialect + StageEmitter
// without hitting an emit-time failure (prevents bogus async enqueues / COMPILE_FAILED).
bool CanEmitStageIR(const StageIR &canonical_ir, std::string &error_out);

// Acquires a compiled StageIR module via the unified StageModuleCache (LRU -> disk/seed ->
// async background compile or blocking sync compile). When !block && !allow_async_enqueue,
// returns a cached RAM/disk/seed module on hit and STOPPED without compiling on miss.
StageCacheStatus AcquireStageModule(const StageIR &canonical_ir,
                                    const StageSignature &sig,
                                    int device_id,
                                    const std::string &arch_hint,
                                    bool block,
                                    std::shared_ptr<CompiledJitModule> &module_out,
                                    bool allow_seed = true,
                                    bool allow_async_enqueue = true);

// Populates frozen TenzzaExprJitStats telemetry from the unified StageModuleCache.
void GetStageJitStats(TenzzaExprJitStats &stats_out) noexcept;

// Clears the unified StageModuleCache (honoring B5 seed-bypass & optional user disk clear).
void ClearStageRuntimeCache(bool clear_disk) noexcept;

// Builds canonical EXPR_PROJECT StageIR from TenzzaExprProgramDesc + resolved column inputs.
bool BuildExprProjectStage(const TenzzaExprProgramDesc &program,
                           const std::vector<StageResolvedInput> &resolved_cols,
                           const std::vector<uint32_t> &input_col_map,
                           int32_t output_dtype,
                           bool has_input_filter_bitmask,
                           StageBuiltPlan &plan_out,
                           std::string &error_out);

// Builds canonical FILTER_BITMASK StageIR with conjunctive AND splitting, IN_LIST bitset/scan
// extraction, and optional SIP Blocked Bloom + ZoneMap pushdown.
bool BuildFilterBitmaskStage(const TenzzaExprProgramDesc &filter_prog,
                             const std::vector<StageResolvedInput> &resolved_cols,
                             const std::vector<uint32_t> &filter_col_map,
                             bool has_input_filter_bitmask,
                             bool has_sip_bloom,
                             uint32_t sip_resolved_idx,
                             bool sip_has_zonemap,
                             StageBuiltPlan &plan_out,
                             std::string &error_out);

// Builds canonical AGG_UNGROUPED / AGG_GROUPED StageIR (filter + 0..8 keys + 1..16 aggs + SIP).
bool BuildAggStage(const StageAggBuildInput &spec,
                   const std::vector<StageResolvedInput> &resolved_cols,
                   StageBuiltPlan &plan_out,
                   std::string &error_out);

// Builds canonical probed AGG_UNGROUPED / AGG_GROUPED StageIR (1..6 chained probes +
// INDEXED_GATHER build columns + optional filter/residuals + LEFT+COALESCE + 0..8 keys + 1..16 aggs).
bool BuildProbeAggStage(const StageProbeBuildInput &spec,
                        const std::vector<StageResolvedInput> &resolved_cols,
                        StageBuiltPlan &plan_out,
                        std::string &error_out);

// Builds canonical TOPN_BLOCK StageIR (filter_bitmask + 1..4 fixed order keys, K+M <= 512).
bool BuildTopKStage(const StageTopKBuildInput &spec,
                    const std::vector<StageResolvedInput> &resolved_cols,
                    StageBuiltPlan &plan_out,
                    std::string &error_out);

struct StageRadixScatterBuildInput {
    bool has_input_filter_bitmask = false;
    uint32_t num_radix_bits = 6u;
    uint32_t num_hash_keys = 0u;
    uint32_t key_resolved_idx[kStageMaxKeys]{};
    int32_t key_dtypes[kStageMaxKeys]{};
};

// Builds canonical RADIX_SCATTER StageIR (optional filter_bitmask + 1..8 fixed/dict hash keys).
bool BuildRadixScatterStage(const StageRadixScatterBuildInput &spec,
                            const std::vector<StageResolvedInput> &resolved_cols,
                            StageBuiltPlan &plan_out,
                            std::string &error_out);

struct StageMultiSinkBuildInput {
    bool has_global_filter_bitmask = false;
    const TenzzaExprProgramDesc *filter_prog = nullptr;
    std::vector<uint32_t> filter_col_map;
    uint32_t num_keys = 0u;
    uint32_t key_resolved_idx[kStageMaxKeys]{};
    int32_t key_dtypes[kStageMaxKeys]{};
    uint8_t key_is_dict_u32[kStageMaxKeys]{};
    uint32_t num_aggs = 0u;
    int32_t agg_ops[kStageMaxGroupedAggs]{};
    int32_t agg_out_dtypes[kStageMaxGroupedAggs]{};
    uint8_t agg_has_filter[kStageMaxGroupedAggs]{};
    uint8_t agg_checked_i128[kStageMaxGroupedAggs]{};
    uint32_t agg_resolved_idx[kStageMaxGroupedAggs]{};
    int32_t agg_val_dtypes[kStageMaxGroupedAggs]{};
    uint32_t num_sub_sinks = 0u;
    StageMultiSubSinkSpec sub_sinks[kStageMaxMultiSinks]{};
};

// Builds canonical MULTI_SINK StageIR (shared scan/filter + 2..8 ROLLUP/CUBE/GROUPING SETS sub-sinks).
bool BuildMultiSinkStage(const StageMultiSinkBuildInput &spec,
                         const std::vector<StageResolvedInput> &resolved_cols,
                         StageBuiltPlan &plan_out,
                         std::string &error_out);

} // namespace tenzza::jit
