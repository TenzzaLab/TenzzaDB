// SPDX-License-Identifier: Apache-2.0
// Unified GPU launch & runtime orchestration interface for StageIR JIT pipelines:
//   - EXPR_PROJECT   (TryRunStageExprProject)
//   - FILTER_BITMASK (TryRunStageFilterBitmask, incl. IN_LIST bitset + SIP Bloom)
//   - AGG_UNGROUPED / AGG_GROUPED (TryRunStageAggFused: A0/SMEM/GLOBAL/DIRECT, 8-agg batching)
//   - TOPN_BLOCK     (TryRunStageBlockTopK: bounded K+M<=512, <=4 keys, GPU 2nd-pass merge)
// Host-safe header: zero vendor CUDA/HIP runtime includes.
#pragma once

#include "expr/jit_codegen/stage_bricks_probe.hpp"
#include "expr/jit_codegen/stage_bricks_string_pred.hpp"
#include "expr/jit_codegen/stage_emitter.hpp"
#include "expr/jit_codegen/stage_runtime.hpp"
#include "tenzza_agg_api.h"
#include "tenzza_expr_api.h"
#include "tenzza_sort_api.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace tenzza::jit {

// Optional live Join SIP 512-bit Blocked Bloom + signed-I64 ZoneMap pushdown descriptor.
struct StageSipBloomDesc {
    const uint32_t *d_bloom_words = nullptr;
    uint64_t num_blocks = 0ULL;
    int64_t min_i64 = 0LL;
    int64_t max_i64 = 0LL;
    uint32_t key_col_idx = TENZZA_NO_COL;
    uint32_t has_zonemap = 0u;
};

// Plan descriptor for whole-stage StageIR fused aggregation with optional SIP Bloom pushdown.
struct StageAggPlanDesc {
    const TenzzaTableDesc *input_table = nullptr;
    const TenzzaAggPlanDesc *plan = nullptr;
    const TenzzaAggFusedExprInput *fused_expr_or_null = nullptr;
    const uint32_t *d_sip_bloom_words_or_null = nullptr;
    uint64_t sip_bloom_num_blocks = 0ULL;
    int64_t sip_min_i64 = 0LL;
    int64_t sip_max_i64 = 0LL;
    uint32_t sip_key_col_idx = TENZZA_NO_COL;
    uint32_t sip_has_zonemap = 0u;
};

// Variable-length host-side descriptor matching StageKernelCols device ABI.
struct StageKernelColsHost {
    std::vector<StageFlatColArg> flat;
    std::vector<StageCompColArg> comp;
    std::vector<const uint64_t *> agg_filter;
    const uint32_t *d_sip_bloom_words = nullptr;
    uint64_t sip_bloom_num_blocks = 0ULL;
    int64_t sip_min_i64 = 0LL;
    int64_t sip_max_i64 = 0LL;
    uint32_t sip_has_zonemap = 0u;
};

// Shared column resolver & deduplicator (FLAT + FIXED_COMP_REF + lazy_flat) across StageIR runners.
struct StageGpuColTable {
    uint64_t row_count = 0ULL;
    int32_t device_id = 0;
    uint8_t active_source_table_id = 0u; // 0 = primary scan, 1..6 = build table INDEXED_GATHER
    std::vector<StageResolvedInput> host_inputs;
    std::vector<StageFlatColArg> flat_args;
    std::vector<StageCompColArg> comp_args;
    std::vector<std::shared_ptr<void>> pins;

    bool RegisterResolved(const StageResolvedInput &ri, const StageFlatColArg &flat_arg,
                          const StageCompColArg &comp_arg, uint32_t &idx_out);
    bool ResolveScalarView(const TenzzaColumnView &v, int32_t want_dtype, uint32_t &idx_out);
    bool ResolveProgramInputs(const TenzzaExprProgramDesc &prog,
                              const TenzzaColumnView *views, uint32_t num_views,
                              std::vector<uint32_t> &col_map_out);
    void PopulateKernelColsHost(const StageBuiltPlan &plan, StageKernelColsHost &out) const;
};

// Device staging helpers shared by jit_api.hip, sort_tiny_alu_topn.hip, and stage_launch_gpu.hip.
size_t StageKernelColsStageBytes(const StageKernelColsHost &h) noexcept;
bool StageKernelColsUploadAsync(const StageKernelColsHost &h,
                                uint8_t *d_base, size_t d_cap, size_t &d_off,
                                uint8_t *h_stage, size_t &h_off,
                                void *stream_handle,
                                StageKernelCols *&d_kcols_out);

// Executes a single-output StageIR EXPR_PROJECT kernel (FLAT, FIXED_COMP_REF, optional
// input filter bitmask, optional string predicate array).
int32_t TryRunStageExprProject(const TenzzaExprProgramDesc *program,
                               const TenzzaColumnView *inputs,
                               uint32_t num_inputs,
                               const uint64_t *d_in_filter_bits_or_null,
                               const uint8_t *d_string_preds_or_null,
                               uint32_t num_string_preds,
                               bool block_for_compile,
                               TenzzaColumnView *dst_out,
                               int32_t device_id,
                               bool enforce_row_floors = true);

// Executes a StageIR FILTER_BITMASK kernel over FLAT and/or FIXED_COMP_REF columns with
// conjunctive AND splitting, IN_LIST bitset/scan, and optional SIP Bloom + ZoneMap pushdown.
TenzzaExprStatus TryRunStageFilterBitmask(const TenzzaExprProgramDesc *prog,
                                          const TenzzaColumnView *cols,
                                          uint32_t num_cols,
                                          uint64_t row_count,
                                          const uint64_t *in_filter_bits_or_null,
                                          uint64_t *dst_bits,
                                          int32_t device_id,
                                          uint64_t *out_popcount_or_null,
                                          bool *out_handled,
                                          const StageSipBloomDesc *sip_bloom_or_null = nullptr,
                                          bool ignore_min_rows = false,
                                          void *caller_stream_or_null = nullptr,
                                          const uint8_t *d_string_preds_or_null = nullptr,
                                          uint32_t num_string_preds = 0u);

// Executes a StageIR fused aggregation pipeline (Ungrouped A0, DirectArray, SmemHash, GlobalHash)
// with transparent 8-agg chunked batching, 8K NDV sampling, DictCodeU32 materialization,
// -0.0-exact float rep-row gather, 192-bit/I128 keys, d_overflow_flag, and caller_stream support.
TenzzaAggStatus TryRunStageAggFused(const StageAggPlanDesc *agg_plan,
                                    TenzzaAggResultDesc *result_inout,
                                    int32_t device_id,
                                    bool *out_handled);

// Runtime binding for one ProbeBrick step (1..kStageMaxProbes) in TryRunStageProbeAgg.
struct StageProbeTableInput {
    StageProbeKind kind = StageProbeKind::UNIQUE_INNER;
    uint8_t is_build_key_unique = 1u;
    uint8_t is_dict_preprobe = 0u;
    uint8_t is_signed_key = 0u;
    uint8_t max_chain_inline = 16u;
    uint8_t null_aware_anti = 0u;
    uint8_t probe_key_table_id = 0u; // 0 = primary probe table, 1..pi = chained prior build table
    uint32_t probe_key_col_idx = 0u;
    const TenzzaExprProgramDesc *probe_key_expr_or_null = nullptr;
    const TenzzaExprProgramDesc *residual_expr_or_null = nullptr;
    StageDeviceHashTableView ht{};
};

// Whole-stage ProbeBrick -> [Filter] -> [Compute] -> AggSink descriptor.
// tables[0] = primary probe/fact table; tables[1..num_probes] = build/dim tables.
// Combined column indices span tables[0], tables[1..P], followed by optional MARK slots [total + pi].
struct StageProbeAggPlanDesc {
    const TenzzaTableDesc *tables = nullptr;
    uint32_t num_probes = 0u;
    const StageProbeTableInput *probes = nullptr;
    const TenzzaAggPlanDesc *agg_plan = nullptr;
    const TenzzaAggFusedExprInput *fused_expr_or_null = nullptr;
    bool ignore_min_rows = false;
};

// Executes a fused StageIR ProbeBrick -> [Filter] -> [Compute] -> AggSink pipeline on GPU.
TenzzaAggStatus TryRunStageProbeAgg(const StageProbeAggPlanDesc *probe_agg_plan,
                                    TenzzaAggResultDesc *result_inout,
                                    int32_t device_id,
                                    bool *out_handled);

// Executes a StageIR BlockTopKSink + GPU 2nd-pass global merge for bounded Top-N
// (limit_k + offset_m <= 512, 1..4 fixed numeric keys, optional inline key exprs & filter mask).
int32_t TryRunStageBlockTopK(const TenzzaTableDesc *input_table,
                             const TenzzaSortPlanDesc *plan,
                             const TenzzaExprProgramDesc *const *key_expr_progs_or_null,
                             const uint64_t *d_filter_bitmask_or_null,
                             uint32_t *d_out_row_ids,
                             uint64_t *h_out_count,
                             int32_t device_id,
                             bool *out_handled);

struct StageRadixScatterPlanDesc {
    const TenzzaColumnView *key_cols = nullptr;
    uint32_t num_keys = 0u;
    uint64_t row_count = 0ULL;
    const uint64_t *d_in_filter_bitmask_or_null = nullptr;
    uint32_t num_radix_bits = 6u;
    void *caller_stream_or_null = nullptr;
    bool ignore_min_rows = false;
};

// Executes 2-pass StageIR RADIX_SCATTER (pass 0 block histogram -> bucket-major exclusive scan
// -> pass 1 scatter into caller's d_out_rids_u32 & optional d_out_hashes_u64).
bool TryRunStageRadixScatter(const StageRadixScatterPlanDesc &desc,
                             int32_t device_id,
                             uint32_t *d_out_rids_u32,
                             uint64_t *d_out_hashes_u64_or_null,
                             std::vector<uint32_t> &h_part_offsets_out,
                             bool *out_handled,
                             bool *out_cancelled = nullptr);

struct StageInlineStrPredRunDesc {
    const StageIR *canonical_ir = nullptr;
    const StageLiteralBindings *bindings = nullptr;
    StageSignature signature{};
    const StageInlineStrPredDev *inline_spreds = nullptr;
    const TenzzaTableDesc *input_table = nullptr;
    const uint64_t *d_in_filter_bits_or_null = nullptr;
    uint64_t *d_dst_bits_or_null = nullptr;
    uint64_t *out_popcount_or_null = nullptr;
    TenzzaAggResultDesc *agg_result_or_null = nullptr;
    void *caller_stream_or_null = nullptr;
    bool force_sync_compile = true;
};

// Executes canonical FILTER_BITMASK / AGG_UNGROUPED / AGG_GROUPED StageIR with inline string predicates.
bool TryRunStageInlineStrPredFilterAgg(const StageInlineStrPredRunDesc &desc, int32_t device_id,
                                       bool *out_handled, int32_t *out_status = nullptr);

} // namespace tenzza::jit
