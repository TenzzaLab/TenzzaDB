// SPDX-License-Identifier: Apache-2.0
// Lazy dlsym runtime bridge for zero-LibTorch GPU Grouped Aggregation (A0..A8),
// Hash/Range/NLJ Join (J1..J6), Multi-Key Sort/TopN, and TCR Window/SetOps C ABIs
// in libtqex_rocm_fast.so, plus idempotent KernelRegistry variant registration,
// DuckDB exception status mapping, and GPU LibTorch retirement policy helpers.
// Strict -std=c++11; gracefully reports unavailable on CPU-only environments.
#pragma once

#include "runtime/kernel_registry.hpp"
#include "tqex_grouped_agg_v2_c_api.h"
#include "tqex_hash_join_v2_c_api.h"
#include "tqex_sort_v2_c_api.h"
#include "tqex_tcr_ra_c_api.h"

#include <cstdint>
#include <string>

namespace duckdb {
namespace tqex {

// ---------------------------------------------------------------------------
// Function pointer typedefs matching frozen pure-C11 ABI headers
// ---------------------------------------------------------------------------

typedef uint32_t (*TqexGroupedAggV2AbiVersionFn)(void);
typedef int32_t (*TqexGroupedAggV2EvalFn)(const TqexTcrTableDesc *,
                                          const TqexGroupAggPlanDesc *,
                                          TqexGroupAggResultDesc *, int32_t);
typedef int32_t (*TqexGroupedAggV2EvalFusedFn)(const TqexTcrTableDesc *,
                                               const TqexGroupAggPlanDesc *,
                                               const TqexGroupFusedExprInput *,
                                               TqexGroupAggResultDesc *, int32_t);
typedef int32_t (*TqexGroupedAggV2EvalExtFn)(const TqexTcrTableDesc *,
                                             const TqexGroupAggPlanDesc *,
                                             const TqexGroupAggExtSpec *,
                                             TqexGroupAggResultDesc *, int32_t);

typedef uint32_t (*TqexHashJoinV2AbiVersionFn)(void);
typedef int32_t (*TqexHashJoinV2CoreEvalFn)(const TqexTcrTableDesc *,
                                            const TqexTcrTableDesc *,
                                            const TqexJoinPlanDesc *,
                                            TqexJoinResultDesc *, int32_t);
typedef int32_t (*TqexHashJoinV2ChainedProbeFn)(const TqexTcrTableDesc *, uint32_t,
                                                const TqexTcrTableDesc *,
                                                const TqexJoinPlanDesc *,
                                                TqexJoinResultDesc *, int32_t);
typedef int32_t (*TqexHashJoinV2SpecEvalFn)(const TqexTcrTableDesc *,
                                            const TqexTcrTableDesc *,
                                            const TqexJoinPlanDesc *,
                                            TqexJoinResultDesc *, int32_t);
typedef int32_t (*TqexHashJoinV2BuildBloomFn)(const TqexTcrTableDesc *,
                                              const TqexJoinKeySpec *, uint32_t,
                                              TqexJoinBloomFilterHandle *, int32_t);
typedef int32_t (*TqexHashJoinV2DestroyBloomFn)(TqexJoinBloomFilterHandle *);
typedef int32_t (*TqexHashJoinV2ProbeBloomBitmaskFn)(const TqexJoinBloomFilterHandle *,
                                                     const TqexTcrTableDesc *,
                                                     const TqexJoinKeySpec *, uint32_t,
                                                     const uint64_t *, uint64_t *,
                                                     uint64_t *, int32_t);

typedef uint32_t (*TqexSortV2AbiVersionFn)(void);
typedef int32_t (*TqexSortV2MultiKeyFn)(const TqexTcrTableDesc *,
                                        const TqexSortPlanDesc *, uint32_t *,
                                        uint64_t *, int32_t);
typedef int32_t (*TqexSortV2MultiKeyExprFilteredFn)(const TqexTcrTableDesc *,
                                                    const TqexSortPlanDesc *,
                                                    const TqexExprProgramDesc *const *,
                                                    const uint64_t *, uint32_t *,
                                                    uint64_t *, int32_t);

typedef uint32_t (*TqexTcrRaAbiVersionFn)(void);
typedef int32_t (*TqexTcrWindowEvalFn)(const TqexTcrTableDesc *,
                                       const TqexTcrWindowSpec *,
                                       TqexTcrColumnView *, int32_t);
typedef int32_t (*TqexTcrWindowEvalBatchFn)(const TqexTcrTableDesc *,
                                            const TqexTcrWindowSpec *, uint32_t,
                                            TqexTcrColumnView *, int32_t);
typedef int32_t (*TqexTcrWindowEvalFramesFn)(const TqexTcrTableDesc *,
                                             const TqexTcrWindowSpec *,
                                             const TqexTcrWindowBoundedFrameSpec *, uint32_t,
                                             TqexTcrColumnView *, int32_t);
typedef int32_t (*TqexTcrWindowEvalBoundedFn)(const TqexTcrTableDesc *,
                                              const TqexTcrWindowSpec *,
                                              const TqexTcrWindowBoundedFrameSpec *,
                                              TqexTcrColumnView *, int32_t);
typedef int32_t (*TqexTcrWindowQualifyTopKFn)(const TqexTcrTableDesc *,
                                              const TqexTcrWindowSpec *, int64_t,
                                              uint8_t, uint32_t *, uint64_t *,
                                              TqexTcrColumnView *, int32_t);
typedef int32_t (*TqexTcrSetOpEvalFn)(const TqexTcrTableDesc *,
                                      const TqexTcrTableDesc *,
                                      const TqexTcrSetOpSpec *,
                                      TqexTcrSetOpResult *, int32_t);
typedef int32_t (*TqexTcrRaFilterProjectFn)(const TqexTcrTableDesc *,
                                            const TqexExprProgramDesc *,
                                            const uint32_t *, uint32_t,
                                            uint32_t *, uint64_t *, int32_t);

typedef int (*TqexFastDeviceAvailableFn)(int, char *, size_t);
typedef int (*TqexFastDeviceCountFn)(int *);

struct NativeAnalyticalApiTable {
    bool library_loaded;
    std::string library_path;

    uint32_t grouped_agg_v2_abi_version;
    uint32_t hash_join_v2_abi_version;
    uint32_t sort_v2_abi_version;
    uint32_t tcr_ra_abi_version;

    TqexFastDeviceAvailableFn device_available;
    TqexFastDeviceCountFn device_count;

    // Grouped Agg v2 (A0..A8 + F1/F2 inline E3 expression fusion + extended ops 12..22)
    TqexGroupedAggV2AbiVersionFn grouped_agg_v2_abi_version_fn;
    TqexGroupedAggV2EvalFn grouped_agg_v2_eval;
    TqexGroupedAggV2EvalFusedFn grouped_agg_v2_eval_fused;
    TqexGroupedAggV2EvalExtFn grouped_agg_v2_eval_ext;

    // Hash / Range / NLJ Join v2 (J1..J6 + F5 SIP Bloom bitmask pushdown)
    TqexHashJoinV2AbiVersionFn hash_join_v2_abi_version_fn;
    TqexHashJoinV2CoreEvalFn hash_join_v2_core_eval;
    TqexHashJoinV2ChainedProbeFn hash_join_v2_chained_probe;
    TqexHashJoinV2SpecEvalFn hash_join_v2_spec_eval;
    TqexHashJoinV2BuildBloomFn hash_join_v2_build_bloom;
    TqexHashJoinV2DestroyBloomFn hash_join_v2_destroy_bloom;
    TqexHashJoinV2ProbeBloomBitmaskFn hash_join_v2_probe_bloom_bitmask;

    // Multi-Key Sort & Bounded TopN v2 (+ F12 inline E3 expr sort keys)
    TqexSortV2AbiVersionFn sort_v2_abi_version_fn;
    TqexSortV2MultiKeyFn sort_v2_multi_key;
    TqexSortV2MultiKeyExprFilteredFn sort_v2_multi_key_expr_filtered;

    // Native TCR Relational Algebra (Window + Bounded/QUALIFY, SetOps, Filter/Project)
    TqexTcrRaAbiVersionFn tcr_ra_abi_version_fn;
    TqexTcrWindowEvalFn tcr_window_eval;
    TqexTcrWindowEvalBatchFn tcr_window_eval_batch;
    TqexTcrWindowEvalFramesFn tcr_window_eval_frames;
    TqexTcrWindowEvalBoundedFn tcr_window_eval_bounded;
    TqexTcrWindowQualifyTopKFn tcr_window_qualify_topk;
    TqexTcrSetOpEvalFn tcr_setop_eval;
    TqexTcrRaFilterProjectFn tcr_ra_filter_project;

    NativeAnalyticalApiTable()
        : library_loaded(false),
          grouped_agg_v2_abi_version(0),
          hash_join_v2_abi_version(0),
          sort_v2_abi_version(0),
          tcr_ra_abi_version(0),
          device_available(nullptr),
          device_count(nullptr),
          grouped_agg_v2_abi_version_fn(nullptr),
          grouped_agg_v2_eval(nullptr),
          grouped_agg_v2_eval_fused(nullptr),
          grouped_agg_v2_eval_ext(nullptr),
          hash_join_v2_abi_version_fn(nullptr),
          hash_join_v2_core_eval(nullptr),
          hash_join_v2_chained_probe(nullptr),
          hash_join_v2_spec_eval(nullptr),
          hash_join_v2_build_bloom(nullptr),
          hash_join_v2_destroy_bloom(nullptr),
          hash_join_v2_probe_bloom_bitmask(nullptr),
          sort_v2_abi_version_fn(nullptr),
          sort_v2_multi_key(nullptr),
          sort_v2_multi_key_expr_filtered(nullptr),
          tcr_ra_abi_version_fn(nullptr),
          tcr_window_eval(nullptr),
          tcr_window_eval_batch(nullptr),
          tcr_window_eval_frames(nullptr),
          tcr_window_eval_bounded(nullptr),
          tcr_window_qualify_topk(nullptr),
          tcr_setop_eval(nullptr),
          tcr_ra_filter_project(nullptr) {}

    bool HasGroupedAggV2() const {
        return library_loaded && grouped_agg_v2_eval != nullptr;
    }

    bool HasGroupedAggV2Fused() const {
        return library_loaded && grouped_agg_v2_eval_fused != nullptr;
    }

    bool HasGroupedAggV2Ext() const {
        return library_loaded && grouped_agg_v2_eval_ext != nullptr;
    }

    bool HasHashJoinV2() const {
        return library_loaded && hash_join_v2_core_eval != nullptr &&
               hash_join_v2_chained_probe != nullptr &&
               hash_join_v2_spec_eval != nullptr &&
               hash_join_v2_build_bloom != nullptr &&
               hash_join_v2_destroy_bloom != nullptr;
    }

    bool HasHashJoinV2ProbeBloomBitmask() const {
        return library_loaded && hash_join_v2_probe_bloom_bitmask != nullptr;
    }

    bool HasSortV2() const {
        return library_loaded && sort_v2_multi_key != nullptr;
    }

    bool HasSortV2MultiKeyExprFiltered() const {
        return library_loaded && sort_v2_multi_key_expr_filtered != nullptr;
    }

    bool HasTcrRa() const {
        return library_loaded && tcr_window_eval != nullptr &&
               tcr_setop_eval != nullptr && tcr_ra_filter_project != nullptr;
    }

    bool HasTcrWindowBounded() const {
        return library_loaded && tcr_window_eval_bounded != nullptr;
    }

    bool HasTcrWindowQualifyTopK() const {
        return library_loaded && tcr_window_qualify_topk != nullptr;
    }

    bool HasExtendedAnalyticalSymbols() const {
        return HasGroupedAggV2Ext() && HasHashJoinV2ProbeBloomBitmask() &&
               HasSortV2MultiKeyExprFiltered() && HasTcrWindowBounded() &&
               HasTcrWindowQualifyTopK();
    }

    bool HasAllNativeAnalyticalSymbols() const {
        return HasGroupedAggV2() && HasHashJoinV2() && HasSortV2() && HasTcrRa();
    }
};

// Idempotently registers all analytical GPU physical kernel variants
// (A0..A8, J1..J6, Sort v2, Window, SetOps) under the bounded <= 10 LogicalOpClasses.
void EnsureWave4KernelVariantsRegistered(KernelRegistry &registry);

// Lazily resolves all zero-LibTorch analytical v2 & TCR RA symbols from libtqex_rocm_fast.so.
// Returns an empty/unavailable table cleanly on CPU-only environments.
const NativeAnalyticalApiTable &GetNativeAnalyticalApi();

// Resets and re-probes the lazy dlsym cache (for unit tests verifying absent-library paths).
void ReloadNativeAnalyticalApiForTesting();

// GPU-mode LibTorch retirement policy helpers.
// Reports true iff libtqex_rocm_fast.so is loaded and provides complete native GPU analytical
// execution (Grouped Agg v2 + Hash Join v2 + Sort v2 + TCR Window/SetOps) on an active GPU.
bool IsFastOnlyGpuRuntimeReady();

// Reports true iff libtqex_rocm_fast.so was loaded successfully (even before full v2 linkage).
bool IsFastLibraryLoaded();

// Policy gate determining whether the legacy LibTorch bridge is allowed for a given device.
// Strictly preserves LibTorch exclusively when device == "cpu", when libtqex_rocm_fast.so is
// absent (CPU-only CI), or when a transitional legacy stage-graph path requires it before full
// native analytical v2 symbol availability.
bool ShouldUseLibTorchBridge(const std::string &device, bool requires_legacy_stage_graph);

// Exact DuckDB exception mapping for native C ABI status codes.
// Explicitly maps TQEX_JOIN_SINGLE_MULTI_MATCH (-5) to:
//   duckdb::InvalidInputException("More than one row returned by a subquery used as an expression")
void ThrowOnJoinV2Status(int32_t status);
void ThrowOnGroupedAggV2Status(int32_t status);
void ThrowOnSortV2Status(int32_t status);
void ThrowOnTcrRaStatus(int32_t status);

// Checked dispatch wrappers invoking resolved libtqex_rocm_fast.so C ABI symbols.
void DispatchGroupedAggV2(const TqexTcrTableDesc &input_table,
                          const TqexGroupAggPlanDesc &plan,
                          TqexGroupAggResultDesc &result_inout,
                          int32_t device_id);

void DispatchGroupedAggV2Fused(const TqexTcrTableDesc &input_table,
                               const TqexGroupAggPlanDesc &plan,
                               const TqexGroupFusedExprInput *fused_expr_or_null,
                               TqexGroupAggResultDesc &result_inout,
                               int32_t device_id);

void DispatchGroupedAggV2Ext(const TqexTcrTableDesc &input_table,
                             const TqexGroupAggPlanDesc &plan,
                             const TqexGroupAggExtSpec *ext_specs_or_null,
                             TqexGroupAggResultDesc &result_inout,
                             int32_t device_id);

void DispatchHashJoinV2Core(const TqexTcrTableDesc &build_table,
                            const TqexTcrTableDesc &probe_table,
                            const TqexJoinPlanDesc &plan,
                            TqexJoinResultDesc &result_inout,
                            int32_t device_id);

void DispatchHashJoinV2Chained(const TqexTcrTableDesc *build_tables,
                               uint32_t num_build_tables,
                               const TqexTcrTableDesc &probe_table,
                               const TqexJoinPlanDesc *stage_plans,
                               TqexJoinResultDesc &result_inout,
                               int32_t device_id);

void DispatchHashJoinV2Spec(const TqexTcrTableDesc &build_table,
                            const TqexTcrTableDesc &probe_table,
                            const TqexJoinPlanDesc &plan,
                            TqexJoinResultDesc &result_inout,
                            int32_t device_id);

void DispatchHashJoinV2ProbeBloomBitmask(const TqexJoinBloomFilterHandle &bloom,
                                         const TqexTcrTableDesc &probe_table,
                                         const TqexJoinKeySpec *probe_keys,
                                         uint32_t num_keys,
                                         const uint64_t *d_in_filter_bitmask_or_null,
                                         uint64_t *d_out_bitmask,
                                         uint64_t *h_surviving_count_out,
                                         int32_t device_id);

void DispatchSortV2MultiKey(const TqexTcrTableDesc &input_table,
                            const TqexSortPlanDesc &plan,
                            uint32_t *d_out_row_ids,
                            uint64_t *h_out_count,
                            int32_t device_id);

void DispatchSortV2MultiKeyExprFiltered(const TqexTcrTableDesc &input_table,
                                        const TqexSortPlanDesc &plan,
                                        const TqexExprProgramDesc *const *key_expr_progs_or_null,
                                        const uint64_t *d_filter_bitmask_or_null,
                                        uint32_t *d_out_row_ids,
                                        uint64_t *h_out_count,
                                        int32_t device_id);

int32_t TryDispatchSortV2MultiKeyExprFiltered(
    const TqexTcrTableDesc &input_table,
    const TqexSortPlanDesc &plan,
    const TqexExprProgramDesc *const *key_expr_progs_or_null,
    const uint64_t *d_filter_bitmask_or_null,
    uint32_t *d_out_row_ids,
    uint64_t *h_out_count,
    int32_t device_id);

void DispatchTcrWindow(const TqexTcrTableDesc &input_table,
                       const TqexTcrWindowSpec &spec,
                       TqexTcrColumnView &dst_out,
                       int32_t device_id);

void DispatchTcrWindowBounded(const TqexTcrTableDesc &input_table,
                              const TqexTcrWindowSpec &spec,
                              const TqexTcrWindowBoundedFrameSpec *bounds_or_null,
                              TqexTcrColumnView &dst_out,
                              int32_t device_id);

void DispatchTcrWindowQualifyTopK(const TqexTcrTableDesc &input_table,
                                  const TqexTcrWindowSpec &spec,
                                  int64_t qualify_k,
                                  uint8_t strict_lt,
                                  uint32_t *d_out_row_ids,
                                  uint64_t *h_out_count,
                                  TqexTcrColumnView *out_rank_col_or_null,
                                  int32_t device_id);

void DispatchTcrSetOp(const TqexTcrTableDesc &lhs_table,
                      const TqexTcrTableDesc &rhs_table,
                      const TqexTcrSetOpSpec &spec,
                      TqexTcrSetOpResult &result_inout,
                      int32_t device_id);

void DispatchTcrRaFilterProject(const TqexTcrTableDesc &input_table,
                                const TqexExprProgramDesc *filter_pred_or_null,
                                const uint32_t *project_col_idxs,
                                uint32_t num_project_cols,
                                uint32_t *d_surviving_row_ids_out,
                                uint64_t *h_out_count,
                                int32_t device_id);

} // namespace tqex
} // namespace duckdb
