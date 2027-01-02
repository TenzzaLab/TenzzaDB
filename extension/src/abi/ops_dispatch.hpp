// SPDX-License-Identifier: Apache-2.0 AND LicenseRef-MITNAR-1.0
// Original code: Apache-2.0. Window status handling: MITNAR-1.0, TenzzaLab 2026.
// Lazy runtime bridge for native GPU Grouped Aggregation (A0..A8),
// Hash/Range/NLJ Join (J1..J6), Multi-Key Sort/TopN, and Window/SetOps C ABIs
// via the central engine_loader manager, plus idempotent KernelRegistry variant
// registration and DuckDB exception status mapping (strict -std=c++11).
#pragma once

#include "planner/kernel_registry.hpp"
#include "tenzza_agg_api.h"
#include "tenzza_expr_api.h"
#include "tenzza_join_api.h"
#include "tenzza_setop_api.h"
#include "tenzza_sort_api.h"
#include "tenzza_window_api.h"

#include <cstdint>
#include <string>

namespace duckdb {
namespace tenzza {

typedef uint32_t (*TenzzaAggAbiVersionFn)(void);
typedef int32_t (*TenzzaAggEvalFn)(const TenzzaTableDesc *, const TenzzaAggPlanDesc *,
                                   TenzzaAggResultDesc *, int32_t);
typedef int32_t (*TenzzaAggEvalFusedFn)(const TenzzaTableDesc *, const TenzzaAggPlanDesc *,
                                        const TenzzaAggFusedExprInput *, TenzzaAggResultDesc *,
                                        int32_t);
typedef int32_t (*TenzzaAggEvalFusedSipFn)(const TenzzaTableDesc *, const TenzzaAggPlanDesc *,
                                           const TenzzaAggFusedExprInput *,
                                           const TenzzaJoinBloomFilterHandle *, uint32_t,
                                           TenzzaAggResultDesc *, int32_t);
typedef int32_t (*TenzzaExprEvalBitmaskSipFn)(const TenzzaExprProgramDesc *,
                                              const TenzzaColumnView *, uint32_t, uint64_t,
                                              const uint64_t *,
                                              const TenzzaJoinBloomFilterHandle *, uint32_t,
                                              uint64_t *, uint64_t *, int32_t);
typedef int32_t (*TenzzaAggEvalExtFn)(const TenzzaTableDesc *, const TenzzaAggPlanDesc *,
                                      const TenzzaAggExtSpec *, TenzzaAggResultDesc *, int32_t);
typedef int32_t (*TenzzaAggResFixedMultiFn)(uint64_t, uint64_t, const TenzzaResAggFilter *,
                                            int32_t, const TenzzaResAggKey *, int32_t,
                                            const TenzzaResAggSpec *, int32_t, int64_t *,
                                            uint8_t *, uint64_t *, int64_t *, int64_t *, int32_t,
                                            int32_t *);
typedef int32_t (*TenzzaAggResFixedCountTopNFn)(uint64_t, uint64_t, uint32_t, int32_t, int64_t,
                                                uint32_t, TenzzaFixedCountRow *, uint32_t *);
typedef int32_t (*TenzzaAggResDistinctI64Fn)(uint64_t, uint64_t, uint32_t, uint64_t *);
typedef int32_t (*TenzzaAggStringListEvalFn)(const TenzzaStringListAggSpec *, TenzzaColumnView *,
                                             int32_t);
typedef int32_t (*TenzzaAggMultiQuantileModeEvalFn)(const TenzzaMultiQuantileModeSpec *,
                                                    TenzzaColumnView *, int32_t);
typedef void (*TenzzaAggFreeNestedOutputFn)(TenzzaColumnView *, int32_t);
typedef int32_t (*TenzzaAggL2RadixBitmaskEvalFn)(const TenzzaTableDesc *,
                                                 const TenzzaAggPlanDesc *,
                                                 const TenzzaBitmaskDistinctHint *,
                                                 uint32_t, TenzzaAggResultDesc *, int32_t);

typedef uint32_t (*TenzzaJoinAbiVersionFn)(void);
typedef int32_t (*TenzzaJoinCoreEvalFn)(const TenzzaTableDesc *, const TenzzaTableDesc *,
                                        const TenzzaJoinPlanDesc *, TenzzaJoinResultDesc *,
                                        int32_t);
typedef int32_t (*TenzzaJoinChainedProbeFn)(const TenzzaTableDesc *, uint32_t,
                                            const TenzzaTableDesc *, const TenzzaJoinPlanDesc *,
                                            TenzzaJoinResultDesc *, int32_t);
typedef int32_t (*TenzzaJoinSpecEvalFn)(const TenzzaTableDesc *, const TenzzaTableDesc *,
                                        const TenzzaJoinPlanDesc *, TenzzaJoinResultDesc *,
                                        int32_t);
typedef int32_t (*TenzzaJoinBloomBuildFn)(const TenzzaTableDesc *, const TenzzaJoinKeySpec *,
                                          uint32_t, TenzzaJoinBloomFilterHandle *, int32_t);
typedef int32_t (*TenzzaJoinBloomDestroyFn)(TenzzaJoinBloomFilterHandle *);
typedef int32_t (*TenzzaJoinBloomProbeBitmaskFn)(const TenzzaJoinBloomFilterHandle *,
                                                 const TenzzaTableDesc *,
                                                 const TenzzaJoinKeySpec *, uint32_t,
                                                 const uint64_t *, uint64_t *, uint64_t *, int32_t);
typedef int32_t (*TenzzaJoinRangeSortMergeFn)(const TenzzaTableDesc *, const TenzzaTableDesc *,
                                              const TenzzaJoinPlanDesc *, TenzzaJoinResultDesc *,
                                              int32_t);
typedef int32_t (*TenzzaJoinAsofEvalFn)(const TenzzaTableDesc *, const TenzzaTableDesc *,
                                        const TenzzaAsofJoinPlanDesc *, TenzzaJoinResultDesc *,
                                        int32_t);
typedef int32_t (*TenzzaJoinSkewExpandEvalFn)(const uint32_t *, const uint64_t *, const int32_t *,
                                              const uint32_t *, uint64_t, uint64_t, int32_t *,
                                              int32_t *, int32_t);
typedef int32_t (*TenzzaJoinPartitionedZeroMatEvalFn)(const TenzzaTableDesc *,
                                                      const TenzzaTableDesc *,
                                                      const TenzzaJoinPlanDesc *,
                                                      const TenzzaAggPlanDesc *,
                                                      TenzzaAggResultDesc *, int32_t);

typedef uint32_t (*TenzzaSortAbiVersionFn)(void);
typedef int32_t (*TenzzaSortMultiKeyFn)(const TenzzaTableDesc *, const TenzzaSortPlanDesc *,
                                        uint32_t *, uint64_t *, int32_t);
typedef int32_t (*TenzzaSortMultiKeyExprFilteredFn)(const TenzzaTableDesc *,
                                                    const TenzzaSortPlanDesc *,
                                                    const TenzzaExprProgramDesc *const *,
                                                    const uint64_t *, uint32_t *, uint64_t *,
                                                    int32_t);
typedef int32_t (*TenzzaSortTinyAluTopNFn)(const TenzzaTableDesc *, const TenzzaSortPlanDesc *,
                                           const TenzzaExprProgramDesc *const *,
                                           const uint64_t *, uint32_t *, uint64_t *, int32_t);

typedef uint32_t (*TenzzaWindowAbiVersionFn)(void);
typedef int32_t (*TenzzaWindowEvalFn)(const TenzzaTableDesc *, const TenzzaWindowSpec *,
                                      TenzzaColumnView *, int32_t);
typedef int32_t (*TenzzaWindowEvalBatchFn)(const TenzzaTableDesc *, const TenzzaWindowSpec *,
                                           uint32_t, TenzzaColumnView *, int32_t);
typedef int32_t (*TenzzaWindowEvalFramesFn)(const TenzzaTableDesc *, const TenzzaWindowSpec *,
                                            const TenzzaWindowBoundedFrameSpec *, uint32_t,
                                            TenzzaColumnView *, int32_t);
typedef int32_t (*TenzzaWindowEvalBoundedFn)(const TenzzaTableDesc *, const TenzzaWindowSpec *,
                                             const TenzzaWindowBoundedFrameSpec *,
                                             TenzzaColumnView *, int32_t);
typedef int32_t (*TenzzaWindowQualifyTopKFn)(const TenzzaTableDesc *, const TenzzaWindowSpec *,
                                             int64_t, uint8_t, uint32_t *, uint64_t *,
                                             TenzzaColumnView *, int32_t);
typedef int32_t (*TenzzaWindowEvalGeneralFn)(const TenzzaTableDesc *, const TenzzaWindowSpec *,
                                             const TenzzaWindowExtFrameSpec *, TenzzaColumnView *,
                                             int32_t);
typedef uint32_t (*TenzzaSetOpAbiVersionFn)(void);
typedef int32_t (*TenzzaSetOpEvalFn)(const TenzzaTableDesc *, const TenzzaTableDesc *,
                                     const TenzzaSetOpSpec *, TenzzaSetOpResult *, int32_t);
typedef int32_t (*TenzzaRaFilterProjectFn)(const TenzzaTableDesc *, const TenzzaExprProgramDesc *,
                                           const uint32_t *, uint32_t, uint32_t *, uint64_t *,
                                           int32_t);

typedef int32_t (*TenzzaDeviceAvailableFn)(int32_t, char *, size_t);
typedef int32_t (*TenzzaDeviceCountFn)(int32_t *);

struct NativeAnalyticalApiTable {
    bool library_loaded;
    std::string library_path;

    uint32_t agg_abi_version;
    uint32_t join_abi_version;
    uint32_t sort_abi_version;
    uint32_t window_abi_version;
    uint32_t setop_abi_version;

    TenzzaDeviceAvailableFn device_available;
    TenzzaDeviceCountFn device_count;

    // Grouped Agg (A0..A8 + inline E3 expression fusion + extended ops + resident fast paths)
    TenzzaAggAbiVersionFn agg_abi_version_fn;
    TenzzaAggEvalFn agg_eval;
    TenzzaAggEvalFusedFn agg_eval_fused;
    TenzzaAggEvalFusedSipFn agg_eval_fused_sip;
    TenzzaAggEvalExtFn agg_eval_ext;
    TenzzaAggResFixedMultiFn agg_res_fixed_multi;
    TenzzaAggResFixedCountTopNFn agg_res_fixed_count_topn;
    TenzzaAggResDistinctI64Fn agg_res_distinct_i64;
    TenzzaAggStringListEvalFn agg_string_list_eval;
    TenzzaAggMultiQuantileModeEvalFn agg_multi_quantile_mode_eval;
    TenzzaAggFreeNestedOutputFn agg_free_nested_output;
    TenzzaAggL2RadixBitmaskEvalFn agg_l2_radix_bitmask_eval;

    // Hash / Range / NLJ / ASOF Join (J1..J8 + SIP Bloom + Skew Expand + M5 ZeroMat)
    TenzzaJoinAbiVersionFn join_abi_version_fn;
    TenzzaJoinCoreEvalFn join_core_eval;
    TenzzaJoinChainedProbeFn join_chained_probe;
    TenzzaJoinSpecEvalFn join_spec_eval;
    TenzzaJoinBloomBuildFn join_bloom_build;
    TenzzaJoinBloomDestroyFn join_bloom_destroy;
    TenzzaJoinBloomProbeBitmaskFn join_bloom_probe_bitmask;
    TenzzaJoinRangeSortMergeFn join_range_sort_merge;
    TenzzaJoinAsofEvalFn join_asof_eval;
    TenzzaJoinSkewExpandEvalFn join_skew_expand_eval;
    TenzzaJoinPartitionedZeroMatEvalFn join_partitioned_zeromat_eval;

    // Multi-Key Sort & Bounded TopN (+ inline E3 expr sort keys + M5 TinyAlu Top-N)
    TenzzaSortAbiVersionFn sort_abi_version_fn;
    TenzzaSortMultiKeyFn sort_multi_key;
    TenzzaSortMultiKeyExprFilteredFn sort_multi_key_expr_filtered;
    TenzzaSortTinyAluTopNFn sort_tiny_alu_topn;

    // Native Relational Algebra (Window + Bounded/QUALIFY/General, SetOps, Filter/Project)
    TenzzaWindowAbiVersionFn window_abi_version_fn;
    TenzzaWindowEvalFn window_eval;
    TenzzaWindowEvalBatchFn window_eval_batch;
    TenzzaWindowEvalFramesFn window_eval_frames;
    TenzzaWindowEvalBoundedFn window_eval_bounded;
    TenzzaWindowQualifyTopKFn window_qualify_topk;
    TenzzaWindowEvalGeneralFn window_eval_general;
    TenzzaSetOpAbiVersionFn setop_abi_version_fn;
    TenzzaSetOpEvalFn setop_eval;
    TenzzaRaFilterProjectFn ra_filter_project;

    NativeAnalyticalApiTable()
        : library_loaded(false),
          agg_abi_version(0),
          join_abi_version(0),
          sort_abi_version(0),
          window_abi_version(0),
          setop_abi_version(0),
          device_available(nullptr),
          device_count(nullptr),
          agg_abi_version_fn(nullptr),
          agg_eval(nullptr),
          agg_eval_fused(nullptr),
          agg_eval_fused_sip(nullptr),
          agg_eval_ext(nullptr),
          agg_res_fixed_multi(nullptr),
          agg_res_fixed_count_topn(nullptr),
          agg_res_distinct_i64(nullptr),
          agg_string_list_eval(nullptr),
          agg_multi_quantile_mode_eval(nullptr),
          agg_free_nested_output(nullptr),
          agg_l2_radix_bitmask_eval(nullptr),
          join_abi_version_fn(nullptr),
          join_core_eval(nullptr),
          join_chained_probe(nullptr),
          join_spec_eval(nullptr),
          join_bloom_build(nullptr),
          join_bloom_destroy(nullptr),
          join_bloom_probe_bitmask(nullptr),
          join_range_sort_merge(nullptr),
          join_asof_eval(nullptr),
          join_skew_expand_eval(nullptr),
          join_partitioned_zeromat_eval(nullptr),
          sort_abi_version_fn(nullptr),
          sort_multi_key(nullptr),
          sort_multi_key_expr_filtered(nullptr),
          sort_tiny_alu_topn(nullptr),
          window_abi_version_fn(nullptr),
          window_eval(nullptr),
          window_eval_batch(nullptr),
          window_eval_frames(nullptr),
          window_eval_bounded(nullptr),
          window_qualify_topk(nullptr),
          window_eval_general(nullptr),
          setop_abi_version_fn(nullptr),
          setop_eval(nullptr),
          ra_filter_project(nullptr) {}

    bool HasGroupedAgg() const {
        return library_loaded && agg_eval != nullptr;
    }

    bool HasGroupedAggFused() const {
        return library_loaded && agg_eval_fused != nullptr;
    }

    bool HasGroupedAggFusedSip() const {
        return library_loaded && agg_eval_fused_sip != nullptr;
    }

    bool HasGroupedAggExt() const {
        return library_loaded && agg_eval_ext != nullptr;
    }

    bool HasGroupedAggResFixedMulti() const {
        return library_loaded && agg_res_fixed_multi != nullptr;
    }

    bool HasGroupedAggResFixedCountTopN() const {
        return library_loaded && agg_res_fixed_count_topn != nullptr;
    }

    bool HasGroupedAggResDistinctI64() const {
        return library_loaded && agg_res_distinct_i64 != nullptr;
    }

    bool HasHashJoin() const {
        return library_loaded && join_core_eval != nullptr &&
               join_chained_probe != nullptr &&
               join_spec_eval != nullptr &&
               join_bloom_build != nullptr &&
               join_bloom_destroy != nullptr;
    }

    bool HasHashJoinProbeBloomBitmask() const {
        return library_loaded && join_bloom_probe_bitmask != nullptr;
    }

    bool HasSort() const {
        return library_loaded && sort_multi_key != nullptr;
    }

    bool HasSortMultiKeyExprFiltered() const {
        return library_loaded && sort_multi_key_expr_filtered != nullptr;
    }

    bool HasWindowSetOp() const {
        return library_loaded && window_eval != nullptr &&
               setop_eval != nullptr && ra_filter_project != nullptr;
    }

    bool HasWindowBounded() const {
        return library_loaded && window_eval_bounded != nullptr;
    }

    bool HasWindowQualifyTopK() const {
        return library_loaded && window_qualify_topk != nullptr;
    }

    bool HasWindowGeneral() const {
        return library_loaded && window_eval_general != nullptr;
    }

    bool HasAggStringList() const {
        return library_loaded && agg_string_list_eval != nullptr &&
               agg_free_nested_output != nullptr;
    }

    bool HasAggMultiQuantileMode() const {
        return library_loaded && agg_multi_quantile_mode_eval != nullptr &&
               agg_free_nested_output != nullptr;
    }

    bool HasJoinRangeSortMerge() const {
        return library_loaded && join_range_sort_merge != nullptr;
    }

    bool HasJoinAsof() const {
        return library_loaded && join_asof_eval != nullptr;
    }

    bool HasJoinSkewExpand() const {
        return library_loaded && join_skew_expand_eval != nullptr;
    }

    bool HasAggL2RadixBitmask() const {
        return library_loaded && agg_l2_radix_bitmask_eval != nullptr;
    }

    bool HasJoinPartitionedZeroMat() const {
        return library_loaded && join_partitioned_zeromat_eval != nullptr;
    }

    bool HasSortTinyAluTopN() const {
        return library_loaded && sort_tiny_alu_topn != nullptr;
    }

    bool HasExtendedAnalyticalSymbols() const {
        return HasGroupedAggExt() && HasHashJoinProbeBloomBitmask() &&
               HasSortMultiKeyExprFiltered() && HasWindowBounded() &&
               HasWindowQualifyTopK();
    }

    bool HasAllNativeAnalyticalSymbols() const {
        return HasGroupedAgg() && HasHashJoin() && HasSort() && HasWindowSetOp();
    }
};

// Lock-free atomic checks for tenzza_status(): NEVER trigger dlopen.
bool IsAnalyticalEngineLoadedNow();
bool IsAnalyticalGpuAvailableNow();
uint32_t CachedAnalyticalGpuDeviceCountNow();

// Idempotently registers all analytical GPU physical kernel variants
// (A0..A8, J1..J6, Sort, Window, SetOps) under the bounded <= 10 LogicalOpClasses.
void EnsureAnalyticalKernelVariantsRegistered(KernelRegistry &registry);

// Lazily resolves all native analytical C ABI symbols from libtenzza_engine.{so,dylib}.
const NativeAnalyticalApiTable &GetNativeAnalyticalApi();

// Resets and re-probes the lazy dlsym cache (for unit tests verifying absent-library paths).
void ReloadNativeAnalyticalApiForTesting();

// Reports true iff libtenzza_engine is loaded with complete native analytical symbols on an active GPU.
bool IsEngineRuntimeReady();

// Reports true iff libtenzza_engine was loaded successfully.
bool IsEngineLibraryLoaded();

// Exact DuckDB exception mapping for native C ABI status codes.
void ThrowOnJoinStatus(int32_t status);
void ThrowOnAggStatus(int32_t status);
void ThrowOnSortStatus(int32_t status);
void ThrowOnWindowStatus(int32_t status);
void ThrowOnWindowStatus(int32_t status, const TenzzaWindowSpec *specs, uint32_t count = 1u);
void ThrowOnSetOpStatus(int32_t status);

// Checked dispatch wrappers invoking resolved libtenzza_engine C ABI symbols.
void DispatchAggEval(const TenzzaTableDesc &input_table,
                     const TenzzaAggPlanDesc &plan,
                     TenzzaAggResultDesc &result_inout,
                     int32_t device_id);

void DispatchAggEvalFused(const TenzzaTableDesc &input_table,
                          const TenzzaAggPlanDesc &plan,
                          const TenzzaAggFusedExprInput *fused_expr_or_null,
                          TenzzaAggResultDesc &result_inout,
                          int32_t device_id);

// Whole-stage E5 fused aggregation with optional live Join SIP Bloom pushdown.
// Returns TENZZA_AGG_ERR_UNSUPPORTED if the symbol is unavailable or E5 declines.
int32_t DispatchAggEvalFusedSip(const TenzzaTableDesc &input_table,
                                const TenzzaAggPlanDesc &plan,
                                const TenzzaAggFusedExprInput *fused_expr_or_null,
                                const TenzzaJoinBloomFilterHandle *sip_bloom_or_null,
                                uint32_t sip_key_col_idx,
                                TenzzaAggResultDesc &result_inout,
                                int32_t device_id);

// Mode F0 E5 filter bitmask evaluation with optional live Join SIP Bloom pushdown.
// Returns TENZZA_EXPR_ERR_UNSUPPORTED if the symbol is unavailable or E5 declines.
bool HasExprEvalBitmaskSip();
int32_t DispatchExprEvalBitmaskSip(const TenzzaExprProgramDesc &program,
                                   const TenzzaColumnView *inputs,
                                   uint32_t num_inputs,
                                   uint64_t row_count,
                                   const uint64_t *d_in_filter_bits_or_null,
                                   const TenzzaJoinBloomFilterHandle *sip_bloom_or_null,
                                   uint32_t sip_key_col_idx,
                                   uint64_t *d_dst_bits,
                                   uint64_t *h_popcount_out_or_null,
                                   int32_t device_id);

void DispatchAggEvalExt(const TenzzaTableDesc &input_table,
                        const TenzzaAggPlanDesc &plan,
                        const TenzzaAggExtSpec *ext_specs_or_null,
                        TenzzaAggResultDesc &result_inout,
                        int32_t device_id);

bool HasAggResFixedMultiApi();
bool HasAggResFixedCountTopNApi();
bool HasAggResDistinctI64Api();

int32_t DispatchAggResFixedMulti(
    uint64_t table_hash, uint64_t row_count,
    const TenzzaResAggFilter *filters, int32_t num_filters,
    const TenzzaResAggKey *keys, int32_t num_keys,
    const TenzzaResAggSpec *aggs, int32_t num_aggs,
    int64_t *out_keys, uint8_t *out_key_nulls,
    uint64_t *out_agg_lo, int64_t *out_agg_hi, int64_t *out_agg_cnt,
    int32_t max_out, int32_t *out_num_groups);

int32_t DispatchAggResFixedCountTopN(
    uint64_t table_hash, uint64_t row_count,
    uint32_t col_idx, int32_t has_filter_ne, int64_t filter_ne_val,
    uint32_t window, TenzzaFixedCountRow *out, uint32_t *written);

int32_t DispatchAggResDistinctI64(
    uint64_t table_hash, uint64_t row_count,
    uint32_t col_idx, uint64_t *distinct_out);

void DispatchJoinCore(const TenzzaTableDesc &build_table,
                      const TenzzaTableDesc &probe_table,
                      const TenzzaJoinPlanDesc &plan,
                      TenzzaJoinResultDesc &result_inout,
                      int32_t device_id);

void DispatchJoinChained(const TenzzaTableDesc *build_tables,
                         uint32_t num_build_tables,
                         const TenzzaTableDesc &probe_table,
                         const TenzzaJoinPlanDesc *stage_plans,
                         TenzzaJoinResultDesc &result_inout,
                         int32_t device_id);

void DispatchJoinSpec(const TenzzaTableDesc &build_table,
                      const TenzzaTableDesc &probe_table,
                      const TenzzaJoinPlanDesc &plan,
                      TenzzaJoinResultDesc &result_inout,
                      int32_t device_id);

void DispatchJoinProbeBloomBitmask(const TenzzaJoinBloomFilterHandle &bloom,
                                   const TenzzaTableDesc &probe_table,
                                   const TenzzaJoinKeySpec *probe_keys,
                                   uint32_t num_keys,
                                   const uint64_t *d_in_filter_bitmask_or_null,
                                   uint64_t *d_out_bitmask,
                                   uint64_t *h_surviving_count_out,
                                   int32_t device_id);

void DispatchSortMultiKey(const TenzzaTableDesc &input_table,
                          const TenzzaSortPlanDesc &plan,
                          uint32_t *d_out_row_ids,
                          uint64_t *h_out_count,
                          int32_t device_id);

void DispatchSortMultiKeyExprFiltered(const TenzzaTableDesc &input_table,
                                      const TenzzaSortPlanDesc &plan,
                                      const TenzzaExprProgramDesc *const *key_expr_progs_or_null,
                                      const uint64_t *d_filter_bitmask_or_null,
                                      uint32_t *d_out_row_ids,
                                      uint64_t *h_out_count,
                                      int32_t device_id);

int32_t TryDispatchSortMultiKeyExprFiltered(
    const TenzzaTableDesc &input_table,
    const TenzzaSortPlanDesc &plan,
    const TenzzaExprProgramDesc *const *key_expr_progs_or_null,
    const uint64_t *d_filter_bitmask_or_null,
    uint32_t *d_out_row_ids,
    uint64_t *h_out_count,
    int32_t device_id);

void DispatchWindow(const TenzzaTableDesc &input_table,
                    const TenzzaWindowSpec &spec,
                    TenzzaColumnView &dst_out,
                    int32_t device_id);

void DispatchWindowBounded(const TenzzaTableDesc &input_table,
                           const TenzzaWindowSpec &spec,
                           const TenzzaWindowBoundedFrameSpec *bounds_or_null,
                           TenzzaColumnView &dst_out,
                           int32_t device_id);

void DispatchWindowQualifyTopK(const TenzzaTableDesc &input_table,
                               const TenzzaWindowSpec &spec,
                               int64_t qualify_k,
                               uint8_t strict_lt,
                               uint32_t *d_out_row_ids,
                               uint64_t *h_out_count,
                               TenzzaColumnView *out_rank_col_or_null,
                               int32_t device_id);

void DispatchSetOp(const TenzzaTableDesc &lhs_table,
                   const TenzzaTableDesc &rhs_table,
                   const TenzzaSetOpSpec &spec,
                   TenzzaSetOpResult &result_inout,
                   int32_t device_id);

void DispatchRaFilterProject(const TenzzaTableDesc &input_table,
                             const TenzzaExprProgramDesc *filter_pred_or_null,
                             const uint32_t *project_col_idxs,
                             uint32_t num_project_cols,
                             uint32_t *d_surviving_row_ids_out,
                             uint64_t *h_out_count,
                             int32_t device_id);

void DispatchWindowGeneral(const TenzzaTableDesc &input_table,
                           const TenzzaWindowSpec &spec,
                           const TenzzaWindowExtFrameSpec &ext_frame,
                           TenzzaColumnView &dst_out,
                           int32_t device_id);

void DispatchAggStringList(const TenzzaStringListAggSpec &spec,
                           TenzzaColumnView &dst_out,
                           int32_t device_id);

void DispatchAggMultiQuantileMode(const TenzzaMultiQuantileModeSpec &spec,
                                  TenzzaColumnView &dst_out,
                                  int32_t device_id);

void DispatchJoinRangeSortMerge(const TenzzaTableDesc &build_table,
                                const TenzzaTableDesc &probe_table,
                                const TenzzaJoinPlanDesc &plan,
                                TenzzaJoinResultDesc &result_inout,
                                int32_t device_id);

void DispatchJoinAsof(const TenzzaTableDesc &build_table,
                      const TenzzaTableDesc &probe_table,
                      const TenzzaAsofJoinPlanDesc &plan,
                      TenzzaJoinResultDesc &result_inout,
                      int32_t device_id);

int32_t TryDispatchAggL2RadixBitmask(const TenzzaTableDesc &input_table,
                                     const TenzzaAggPlanDesc &plan,
                                     const TenzzaBitmaskDistinctHint *hints,
                                     uint32_t num_hints,
                                     TenzzaAggResultDesc &result_inout,
                                     int32_t device_id);

int32_t TryDispatchJoinPartitionedZeroMat(const TenzzaTableDesc &build_table,
                                          const TenzzaTableDesc &probe_table,
                                          const TenzzaJoinPlanDesc &join_plan,
                                          const TenzzaAggPlanDesc &agg_plan,
                                          TenzzaAggResultDesc &agg_result_inout,
                                          int32_t device_id);

int32_t TryDispatchSortTinyAluTopN(const TenzzaTableDesc &input_table,
                                   const TenzzaSortPlanDesc &plan,
                                   const TenzzaExprProgramDesc *const *key_expr_progs_or_null,
                                   const uint64_t *d_filter_bitmask_or_null,
                                   uint32_t *d_out_row_ids,
                                   uint64_t *h_out_count,
                                   int32_t device_id);

bool HasStageExecPostAggTopk();
bool HasStageExecHashBuild();
bool HasStageExecMultiSink();

int32_t DispatchStagePostAggTopk(const TenzzaStagePostAggTopkDesc &desc,
                                 TenzzaStagePostAggTopkResult &result_out);
int32_t DispatchStageHashBuild(const TenzzaStageHashBuildDesc &desc,
                               TenzzaStageHashBuildResult &result_out);
int32_t DispatchStageMultiSink(const TenzzaStageMultiSinkDesc &desc,
                               TenzzaStageMultiSinkResult &result_out);

} // namespace tenzza
} // namespace duckdb
