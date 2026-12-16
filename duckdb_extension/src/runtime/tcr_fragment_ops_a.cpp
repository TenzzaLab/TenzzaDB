// SPDX-License-Identifier: Apache-2.0
// Zero-LibTorch GPU relational execution operators (Part A):
//   Scan, Filter, Projection, Grouped/Ungrouped Aggregate (A0..A8),
//   Multi-Key Sort & Bounded TopN (SortV2), Limit/Offset, and Distinct.
// Strict -std=c++11.

#include "planner/fragment_tpch_ops.hpp"
#include "runtime/exec_agg_join_sort_tcr.hpp"
#include "runtime/legacy_scans/gpu_column_store_loader_internal.hpp"
#include "runtime/tcr_column_bridge.hpp"
#include "runtime/tcr_expr_eval.hpp"
#include "runtime/tcr_fragment_executor.hpp"
#include "runtime/tcr_primitives_api.hpp"
#include "storage/tzdb_store.hpp"
#include "storage/tzdb_table_function.hpp"
#include "tqex/execution/duckdb_storage_stats.hpp"
#include "tqex/execution/row_group_pruner.hpp"
#include "tqex_gpu_column_store_c_api.h"
#include "tqex_tcr_fused_c_api.h"

#include "duckdb/catalog/catalog_entry/duck_table_entry.hpp"
#include "duckdb/function/table/table_scan.hpp"

#include "duckdb/common/allocator.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/common/exception/conversion_exception.hpp"
#include "duckdb/common/operator/add.hpp"
#include "duckdb/common/operator/multiply.hpp"
#include "duckdb/common/operator/subtract.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/common/types/column/column_data_collection.hpp"
#include "duckdb/common/types/data_chunk.hpp"
#include "duckdb/common/types/decimal.hpp"
#include "duckdb/common/types/hugeint.hpp"
#include "duckdb/execution/expression_executor.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/planner/expression/bound_aggregate_expression.hpp"
#include "duckdb/planner/expression/bound_between_expression.hpp"
#include "duckdb/planner/expression/bound_cast_expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_comparison_expression.hpp"
#include "duckdb/planner/expression/bound_conjunction_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/planner/expression/bound_operator_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"
#include "duckdb/planner/filter/conjunction_filter.hpp"
#include "duckdb/planner/filter/constant_filter.hpp"
#include "duckdb/planner/filter/optional_filter.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <functional>
#include <limits>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#if !defined(_WIN32)
#include <dlfcn.h>
#endif

namespace duckdb {
namespace tqex {

// Implemented in tcr_fragment_executor.cpp (zero-GPU-roundtrip tiny host-backed tables).
bool IsHostBackedTcrTable(const TcrDeviceTable &tbl);
shared_ptr<ColumnDataCollection> GetHostBackedCollection(const TcrExecRuntimeState &state,
                                                         const TcrDeviceTable &tbl);
TcrDeviceTable MakeHostBackedTcrTable(TcrExecRuntimeState &state,
                                      shared_ptr<ColumnDataCollection> collection,
                                      const vector<ColumnBinding> &bindings);
void EnsureHostTableUploadedToGpu(TcrExecRuntimeState &state, TcrDeviceTable &tbl);

// Implemented in tcr_expr_eval.cpp (direct selectivity-ordered conjunction -> compacted row IDs).
bool TryEvaluateConjunctionToRowIdsOnGpu(TcrExecRuntimeState &state, const TcrDeviceTable &input,
                                         const vector<unique_ptr<Expression>> &predicates,
                                         ExprLoweringSite site,
                                         const TcrDeviceBuffer *d_init_row_ids_or_null,
                                         uint64_t init_row_count,
                                         TcrDeviceBuffer &d_surv_ids_out,
                                         uint64_t &surviving_out);

namespace {

typedef int32_t (*TqexSortV2MultiKeyFilteredFn)(const TqexTcrTableDesc *,
                                                const TqexSortPlanDesc *,
                                                const uint64_t *,
                                                uint32_t *,
                                                uint64_t *,
                                                int32_t);

struct SortV2FilteredApi {
    bool resolved;
    TqexSortV2MultiKeyFilteredFn multi_key_filtered;

    SortV2FilteredApi() : resolved(false), multi_key_filtered(nullptr) {}
    bool Available() const { return multi_key_filtered != nullptr; }
};

const SortV2FilteredApi &GetSortV2FilteredApi() {
    static std::mutex mu;
    static SortV2FilteredApi api;
    std::lock_guard<std::mutex> lk(mu);
    if (api.resolved) {
        return api;
    }
#if !defined(_WIN32)
    void *h = nullptr;
    const NativeAnalyticalApiTable &ana_api = GetNativeAnalyticalApi();
    if (ana_api.library_loaded && !ana_api.library_path.empty()) {
        h = dlopen(ana_api.library_path.c_str(), RTLD_LAZY | RTLD_LOCAL | RTLD_NOLOAD);
        if (!h) {
            h = dlopen(ana_api.library_path.c_str(), RTLD_LAZY | RTLD_LOCAL);
        }
    }
    if (!h) {
        const TcrPrimitivesApiTable &papi = GetTcrPrimitivesApi();
        if (papi.library_loaded && !papi.library_path.empty()) {
            h = dlopen(papi.library_path.c_str(), RTLD_LAZY | RTLD_LOCAL | RTLD_NOLOAD);
            if (!h) {
                h = dlopen(papi.library_path.c_str(), RTLD_LAZY | RTLD_LOCAL);
            }
        }
    }
    if (h) {
        void *p = dlsym(h, "tqex_sort_v2_multi_key_filtered_v1");
        if (p) {
            std::memcpy(&api.multi_key_filtered, &p, sizeof(api.multi_key_filtered));
        }
        api.resolved = true;
    }
#else
    api.resolved = true;
#endif
    return api;
}

// ABI-exact local mirror of TqexLocalDictSliceAggSpec and flags for lazy dlsym dispatch to
// zero-copy S1 LocalDict slice-group-agg and count-pred entrypoints.
static const uint32_t kS1LdAggFlagSumLenUtf8 = 1u;
static const uint32_t kS1LdAggFlagSumLenBytes = 2u;
static const uint32_t kS1LdAggFlagMinSrc = 4u;
static const uint32_t kS1LdAggFlagMaxSrc = 8u;
static const uint32_t kS1LdAggFlagFilterNeqEmpty = 16u;

struct S1LocalDictSliceAggSpecAbi {
    int32_t xform_op_kind;
    uint32_t agg_flags;
    uint64_t min_group_count;
    const TqexDelimitedCaptureSpec *capture_or_null;
    const TqexStringSliceDesc *slice_or_null;
    int32_t pred_op_kind;
    uint32_t _pad;
    const TqexLikePatternDesc *pred_pattern_or_null;
    uint8_t collation_is_non_binary;
    uint8_t _pad2[7];
};

static_assert(sizeof(S1LocalDictSliceAggSpecAbi) == 56u,
              "S1LocalDictSliceAggSpecAbi must match TqexLocalDictSliceAggSpec C ABI size");
static_assert(offsetof(S1LocalDictSliceAggSpecAbi, agg_flags) == 4u,
              "S1LocalDictSliceAggSpecAbi::agg_flags offset mismatch");
static_assert(offsetof(S1LocalDictSliceAggSpecAbi, min_group_count) == 8u,
              "S1LocalDictSliceAggSpecAbi::min_group_count offset mismatch");
static_assert(offsetof(S1LocalDictSliceAggSpecAbi, capture_or_null) == 16u,
              "S1LocalDictSliceAggSpecAbi::capture_or_null offset mismatch");
static_assert(offsetof(S1LocalDictSliceAggSpecAbi, slice_or_null) == 24u,
              "S1LocalDictSliceAggSpecAbi::slice_or_null offset mismatch");
static_assert(offsetof(S1LocalDictSliceAggSpecAbi, pred_op_kind) == 32u,
              "S1LocalDictSliceAggSpecAbi::pred_op_kind offset mismatch");
static_assert(offsetof(S1LocalDictSliceAggSpecAbi, pred_pattern_or_null) == 40u,
              "S1LocalDictSliceAggSpecAbi::pred_pattern_or_null offset mismatch");
static_assert(offsetof(S1LocalDictSliceAggSpecAbi, collation_is_non_binary) == 48u,
              "S1LocalDictSliceAggSpecAbi::collation_is_non_binary offset mismatch");

typedef int32_t (*TqexS1LocalDictSliceGroupAggFn)(const TqexTcrColumnView *,
                                                  const S1LocalDictSliceAggSpecAbi *,
                                                  uint64_t *,
                                                  TqexTcrColumnView *,
                                                  uint64_t **,
                                                  uint64_t **,
                                                  TqexTcrColumnView *,
                                                  TqexTcrColumnView *,
                                                  int32_t);

typedef int32_t (*TqexS1LocalDictCountPredFn)(const TqexTcrColumnView *,
                                              int32_t,
                                              const TqexLikePatternDesc *,
                                              uint64_t *,
                                              int32_t);

struct S1LocalDictAggApi {
    bool resolved;
    TqexS1LocalDictSliceGroupAggFn slice_group_agg;
    TqexS1LocalDictCountPredFn count_pred;

    S1LocalDictAggApi()
        : resolved(false), slice_group_agg(nullptr), count_pred(nullptr) {}

    bool HasSliceGroupAgg() const { return slice_group_agg != nullptr; }
    bool HasCountPred() const { return count_pred != nullptr; }
};

const S1LocalDictAggApi &GetS1LocalDictAggApi() {
    static std::mutex mu;
    static S1LocalDictAggApi api;
    std::lock_guard<std::mutex> lk(mu);
    if (api.resolved) {
        return api;
    }
#if !defined(_WIN32)
    void *h = nullptr;
    const StringExprEngineApiTable &sapi = GetStringExprEngineApi();
    if (sapi.library_loaded && !sapi.library_path.empty()) {
        h = dlopen(sapi.library_path.c_str(), RTLD_LAZY | RTLD_LOCAL | RTLD_NOLOAD);
        if (!h) {
            h = dlopen(sapi.library_path.c_str(), RTLD_LAZY | RTLD_LOCAL);
        }
    }
    if (!h) {
        const TcrPrimitivesApiTable &papi = GetTcrPrimitivesApi();
        if (papi.library_loaded && !papi.library_path.empty()) {
            h = dlopen(papi.library_path.c_str(), RTLD_LAZY | RTLD_LOCAL | RTLD_NOLOAD);
            if (!h) {
                h = dlopen(papi.library_path.c_str(), RTLD_LAZY | RTLD_LOCAL);
            }
        }
    }
#ifdef TQEX_PACKED_VARCHAR_130
    if (!h) {
        const tqex_gpu_store::GpuColumnStoreAPI *store_api =
            NativeAggregateBackend::FastGpuColumnStoreAPI();
        if (store_api && store_api->has_col) {
            Dl_info info;
            std::memset(&info, 0, sizeof(info));
            void *fn_addr = nullptr;
            std::memcpy(&fn_addr, &store_api->has_col, sizeof(fn_addr));
            if (dladdr(fn_addr, &info) && info.dli_fname != nullptr) {
                h = dlopen(info.dli_fname, RTLD_LAZY | RTLD_LOCAL | RTLD_NOLOAD);
                if (!h) {
                    h = dlopen(info.dli_fname, RTLD_LAZY | RTLD_LOCAL);
                }
            }
        }
    }
#endif
    if (h) {
        void *p0 = dlsym(h, "tqex_string_s1_local_dict_slice_group_agg_v1");
        void *p1 = dlsym(h, "tqex_string_s1_local_dict_count_pred_v1");
        if (p0) {
            std::memcpy(&api.slice_group_agg, &p0, sizeof(api.slice_group_agg));
        }
        if (p1) {
            std::memcpy(&api.count_pred, &p1, sizeof(api.count_pred));
        }
        api.resolved = true;
    }
#else
    api.resolved = true;
#endif
    return api;
}

TcrDeviceTable MakeEmptyTableFromSchema(const vector<LogicalType> &types,
                                        const vector<ColumnBinding> &bindings,
                                        int32_t device_id) {
    TcrDeviceTable tbl;
    tbl.row_count = 0ULL;
    tbl.device_id = device_id;
    tbl.bindings = bindings;
    tbl.columns.reserve(types.size());
    for (size_t i = 0; i < types.size(); ++i) {
        TqexTcrDType dt = TQEX_TCR_I64;
        if (!TryMapLogicalTypeToBridgeDType(types[i], dt)) {
            throw NotImplementedException("Unsupported column type in empty GPU table: " +
                                          types[i].ToString());
        }
        tbl.columns.push_back(AllocateDeviceColumn(types[i], dt, 0ULL, 0ULL, true, device_id));
    }
    return tbl;
}

const char *AggVariantEnumToId(int32_t variant_enum) {
    switch (variant_enum) {
    case TQEX_GAGG_VARIANT_A0_TREE_RLE:
        return "agg.a0_tree_rle";
    case TQEX_GAGG_VARIANT_A1_SMEM_DIRECT:
        return "agg.a1_smem_direct";
    case TQEX_GAGG_VARIANT_A2_SMEM_SPILL:
        return "agg.a2_smem_spill";
    case TQEX_GAGG_VARIANT_A3_COMPRESSED_PREAGG:
        return "agg.a3_compressed_preagg";
    case TQEX_GAGG_VARIANT_A4_GLOBAL_HASH:
        return "agg.a4_global_hash";
    case TQEX_GAGG_VARIANT_A5_RADIX_PARTITIONED:
        return "agg.a5_radix_partitioned";
    case TQEX_GAGG_VARIANT_A6_SORT_RADIX257:
        return "agg.a6_sort_radix257";
    case TQEX_GAGG_VARIANT_A7_BLOOM_TOPK:
        return "agg.a7_bloom_topk";
    case TQEX_GAGG_VARIANT_A8_UNORDERED_LIMIT:
        return "agg.a8_unordered_limit";
    default:
        return "agg.a4_global_hash";
    }
}

const char *AggVariantEnumToFamily(int32_t variant_enum) {
    switch (variant_enum) {
    case TQEX_GAGG_VARIANT_A0_TREE_RLE:
        return "ungrouped_fixed_aggregate";
    case TQEX_GAGG_VARIANT_A1_SMEM_DIRECT:
        return "grouped_fixed_count_topn";
    case TQEX_GAGG_VARIANT_A2_SMEM_SPILL:
        return "grouped_agg_smem_spill";
    case TQEX_GAGG_VARIANT_A3_COMPRESSED_PREAGG:
        return "grouped_agg_compressed_preagg";
    case TQEX_GAGG_VARIANT_A5_RADIX_PARTITIONED:
        return "grouped_pair_heavy_agg";
    case TQEX_GAGG_VARIANT_A6_SORT_RADIX257:
        return "grouped_agg_sort_radix257";
    case TQEX_GAGG_VARIANT_A7_BLOOM_TOPK:
        return "grouped_agg_bloom_topk";
    case TQEX_GAGG_VARIANT_A8_UNORDERED_LIMIT:
        return "grouped_agg_unordered_limit";
    default:
        return "tcr_grouped_aggregate_scan";
    }
}

bool TryParseForcedAggVariant(const std::string &forced, int32_t &out_hint) {
    if (forced == "agg.a0_tree_rle") {
        out_hint = TQEX_GAGG_VARIANT_A0_TREE_RLE;
        return true;
    }
    if (forced == "agg.a1_smem_direct") {
        out_hint = TQEX_GAGG_VARIANT_A1_SMEM_DIRECT;
        return true;
    }
    if (forced == "agg.a2_smem_spill") {
        out_hint = TQEX_GAGG_VARIANT_A2_SMEM_SPILL;
        return true;
    }
    if (forced == "agg.a3_compressed_preagg") {
        out_hint = TQEX_GAGG_VARIANT_A3_COMPRESSED_PREAGG;
        return true;
    }
    if (forced == "agg.a4_global_hash") {
        out_hint = TQEX_GAGG_VARIANT_A4_GLOBAL_HASH;
        return true;
    }
    if (forced == "agg.a5_radix_partitioned") {
        out_hint = TQEX_GAGG_VARIANT_A5_RADIX_PARTITIONED;
        return true;
    }
    if (forced == "agg.a6_sort_radix257") {
        out_hint = TQEX_GAGG_VARIANT_A6_SORT_RADIX257;
        return true;
    }
    if (forced == "agg.a7_bloom_topk") {
        out_hint = TQEX_GAGG_VARIANT_A7_BLOOM_TOPK;
        return true;
    }
    if (forced == "agg.a8_unordered_limit") {
        out_hint = TQEX_GAGG_VARIANT_A8_UNORDERED_LIMIT;
        return true;
    }
    return false;
}

struct PreparedAggItem {
    TqexGroupAggOpKind agg_op;
    uint32_t value_col_idx;
    bool has_value_col;
    bool has_filter_mask;
    uint8_t decimal_post_scale;
    LogicalType return_type;
    TqexTcrDType kernel_out_dtype;
    uint64_t varchar_out_cap;
    TcrDeviceBuffer filter_bitmask;

    PreparedAggItem()
        : agg_op(TQEX_GAGG_OP_COUNT_STAR),
          value_col_idx(0u),
          has_value_col(false),
          has_filter_mask(false),
          decimal_post_scale(0u),
          return_type(LogicalType::BIGINT),
          kernel_out_dtype(TQEX_TCR_I64),
          varchar_out_cap(0ULL) {}
};

struct GroupedAggExecOptions {
    uint64_t estimated_ndv;
    bool has_limit;
    uint64_t limit_k;
    uint64_t offset_m;
    uint32_t order_by_agg_idx;
    bool order_desc;
    uint64_t min_group_count;

    GroupedAggExecOptions()
        : estimated_ndv(0ULL),
          has_limit(false),
          limit_k(0ULL),
          offset_m(0ULL),
          order_by_agg_idx(std::numeric_limits<uint32_t>::max()),
          order_desc(false),
          min_group_count(0ULL) {}
};

struct CapturedAggWorkTable {
    TcrDeviceTable work_table;
    std::vector<PreparedAggItem> items;
    bool valid;

    CapturedAggWorkTable() : valid(false) {}
};

// Executes GPU grouped aggregation over `work_table` returning key/agg outputs and rep row IDs.
void RunGroupedAggWithRetry(TcrExecRuntimeState &state, const TcrDeviceTable &work_table,
                            const std::vector<TqexGroupKeySpec> &key_specs,
                            const std::vector<TqexGroupAggSpec> &agg_specs,
                            const std::vector<LogicalType> &out_agg_types,
                            const std::vector<TqexTcrDType> &out_agg_dtypes,
                            const std::vector<uint64_t> &out_agg_varchar_caps,
                            int32_t variant_hint, bool materialize_keys,
                            const GroupedAggExecOptions *opts_or_null,
                            TcrDeviceBuffer &d_rep_row_ids_out,
                            std::vector<TcrDeviceColumn> &out_key_cols,
                            std::vector<TcrDeviceColumn> &out_agg_cols,
                            TqexGroupAggResultDesc &final_res) {
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    if (!api.HasGroupedAggV2()) {
        throw NotImplementedException(
            "Zero-LibTorch grouped_agg_v2 symbol unavailable in libtqex_rocm_fast.so");
    }

    const GroupedAggExecOptions default_opts;
    const GroupedAggExecOptions &opts = opts_or_null ? *opts_or_null : default_opts;

    // grouped_agg_v2_eval natively consumes FLAT, FIXED_COMP_REF, VARCHAR_NATIVE_REF, and
    // VARCHAR_DICT_REF columns directly on GPU without >4 GiB flat VARCHAR materialization.
    std::vector<const TcrDeviceColumn *> eff_cols(work_table.columns.size(), nullptr);
    std::vector<TqexTcrColumnView> work_views;
    work_views.reserve(work_table.columns.size());
    for (size_t c = 0; c < work_table.columns.size(); ++c) {
        eff_cols[c] = &work_table.columns[c];
        work_views.push_back(work_table.columns[c].MakeView());
    }
    TqexTcrTableDesc work_desc;
    std::memset(&work_desc, 0, sizeof(work_desc));
    work_desc.num_cols = static_cast<uint32_t>(work_views.size());
    work_desc.row_count = work_table.row_count;
    work_desc.cols = work_views.empty() ? nullptr : &work_views[0];

    TqexGroupAggPlanDesc plan;
    std::memset(&plan, 0, sizeof(plan));
    plan.variant_hint = variant_hint;
    plan.num_keys = static_cast<uint32_t>(key_specs.size());
    plan.num_aggs = static_cast<uint32_t>(agg_specs.size());
    plan.has_limit = opts.has_limit ? 1u : 0u;
    plan.limit_k = opts.has_limit ? opts.limit_k : 0ULL;
    plan.offset_m = opts.has_limit ? opts.offset_m : 0ULL;
    plan.order_by_agg_idx = opts.has_limit ? opts.order_by_agg_idx
                                           : std::numeric_limits<uint32_t>::max();
    plan.order_desc = (opts.has_limit && opts.order_desc) ? 1u : 0u;
    plan.d_global_filter_bitmask_or_null =
        work_table.has_filter_bitmask ? work_table.filter_bitmask.As<uint64_t>() : nullptr;
    plan.keys = key_specs.empty() ? nullptr : &key_specs[0];
    plan.aggs = agg_specs.empty() ? nullptr : &agg_specs[0];

    const uint64_t max_possible_groups =
        (plan.num_keys == 0u) ? 1ULL : std::max<uint64_t>(1ULL, work_table.row_count);
    const bool limit_bounds_output =
        opts.has_limit && opts.limit_k > 0ULL &&
        (variant_hint == TQEX_GAGG_VARIANT_AUTO ||
         variant_hint == TQEX_GAGG_VARIANT_A7_BLOOM_TOPK ||
         variant_hint == TQEX_GAGG_VARIANT_A8_UNORDERED_LIMIT);

    uint64_t cap_groups = 1ULL;
    if (plan.num_keys == 0u) {
        cap_groups = 1ULL;
    } else if (limit_bounds_output) {
        cap_groups = std::min<uint64_t>(max_possible_groups, opts.limit_k);
    } else if (opts.estimated_ndv > 0ULL) {
        const uint64_t with_headroom =
            (opts.estimated_ndv <= (std::numeric_limits<uint64_t>::max() / 5ULL) * 4ULL)
                ? (opts.estimated_ndv + (opts.estimated_ndv >> 2u))
                : max_possible_groups;
        // Cap attempt-0 output allocation at 32M groups to stay VRAM-safe if optimizer overestimates,
        // while still eliminating 6-9 hash-table resizes on high-cardinality 100M-row queries.
        const uint64_t kMaxInitCap = 33554432ULL;
        cap_groups = std::min<uint64_t>(
            max_possible_groups,
            std::max<uint64_t>(64ULL, std::min<uint64_t>(with_headroom, kMaxInitCap)));
    } else {
        const uint64_t default_cap =
            (work_table.row_count >= 2000000ULL) ? 4194304ULL : 1048576ULL;
        cap_groups = std::min<uint64_t>(
            max_possible_groups,
            std::max<uint64_t>(64ULL, std::min<uint64_t>(work_table.row_count, default_cap)));
    }

    const uint64_t kMaxFlatVarcharCap = 0xF0000000ULL;
    const uint64_t kInitVarcharCap = 256ULL << 20;
    uint64_t varchar_out_boost = 1ULL;
    for (int attempt = 0; attempt < 24; ++attempt) {
        if (attempt > 0) {
            plan.ndv_hint = cap_groups;
        } else if (opts.estimated_ndv > 0ULL) {
            plan.ndv_hint = std::min<uint64_t>(max_possible_groups, opts.estimated_ndv);
        } else {
            plan.ndv_hint = 0ULL;
        }
        d_rep_row_ids_out.Allocate(cap_groups * sizeof(uint32_t), state.device_id);

        auto compute_varchar_out_cap = [&](const TcrDeviceColumn *src_col_or_null,
                                           uint64_t explicit_cap) -> uint64_t {
            const bool src_has_exact =
                (src_col_or_null != nullptr && !src_col_or_null->IsStoreRef() &&
                 src_col_or_null->byte_count > 0ULL);
            const uint64_t base_per_group = 128ULL;
            uint64_t est = (cap_groups <= kMaxFlatVarcharCap / base_per_group)
                               ? std::max<uint64_t>(1048576ULL, cap_groups * base_per_group)
                               : kMaxFlatVarcharCap;
            if (varchar_out_boost == 1ULL) {
                if (est > kInitVarcharCap) {
                    est = kInitVarcharCap;
                }
            } else {
                est = (est <= kMaxFlatVarcharCap / varchar_out_boost)
                          ? (est * varchar_out_boost)
                          : kMaxFlatVarcharCap;
            }
            if (src_has_exact) {
                const uint64_t exact_cap = std::max<uint64_t>(
                    16ULL, (explicit_cap > 0ULL) ? explicit_cap : src_col_or_null->byte_count);
                if (varchar_out_boost >= 64ULL ||
                    (!limit_bounds_output && exact_cap <= kInitVarcharCap)) {
                    return std::min<uint64_t>(kMaxFlatVarcharCap, exact_cap);
                }
                return std::max<uint64_t>(16ULL, std::min<uint64_t>(exact_cap, est));
            }
            return std::max<uint64_t>(16ULL, std::min<uint64_t>(kMaxFlatVarcharCap, est));
        };

        bool any_out_varchar = false;
        uint64_t max_vcap_allocated = 0ULL;

        out_key_cols.clear();
        std::vector<TqexTcrColumnView> out_key_views;
        if (materialize_keys && plan.num_keys > 0u) {
            out_key_cols.reserve(plan.num_keys);
            out_key_views.reserve(plan.num_keys);
            for (uint32_t k = 0u; k < plan.num_keys; ++k) {
                const TcrDeviceColumn &src_k = *eff_cols[key_specs[k].col_idx];
                uint64_t vcap = 0ULL;
                if (src_k.dtype == TQEX_TCR_VARCHAR) {
                    any_out_varchar = true;
                    vcap = compute_varchar_out_cap(&src_k, 0ULL);
                    if (vcap > max_vcap_allocated) {
                        max_vcap_allocated = vcap;
                    }
                }
                out_key_cols.push_back(AllocateDeviceColumn(src_k.logical_type, src_k.dtype,
                                                            cap_groups, vcap, true,
                                                            state.device_id));
                out_key_views.push_back(out_key_cols.back().MakeMutableView());
            }
        }

        out_agg_cols.clear();
        std::vector<TqexTcrColumnView> out_agg_views;
        out_agg_cols.reserve(plan.num_aggs);
        out_agg_views.reserve(plan.num_aggs);
        for (uint32_t a = 0u; a < plan.num_aggs; ++a) {
            uint64_t avcap = 0ULL;
            if (out_agg_dtypes[a] == TQEX_TCR_VARCHAR) {
                any_out_varchar = true;
                const TcrDeviceColumn *src_a =
                    (agg_specs[a].agg_op != TQEX_GAGG_OP_COUNT_STAR &&
                     agg_specs[a].value_col_idx < eff_cols.size())
                        ? eff_cols[agg_specs[a].value_col_idx]
                        : nullptr;
                avcap = compute_varchar_out_cap(src_a, out_agg_varchar_caps[a]);
                if (avcap > max_vcap_allocated) {
                    max_vcap_allocated = avcap;
                }
            }
            out_agg_cols.push_back(AllocateDeviceColumn(out_agg_types[a], out_agg_dtypes[a],
                                                        cap_groups, avcap, true,
                                                        state.device_id));
            out_agg_views.push_back(out_agg_cols.back().MakeMutableView());
        }

        std::memset(&final_res, 0, sizeof(final_res));
        final_res.capacity_groups = cap_groups;
        final_res.d_rep_row_ids_out = d_rep_row_ids_out.As<uint32_t>();
        final_res.out_key_cols = out_key_views.empty() ? nullptr : &out_key_views[0];
        final_res.out_agg_cols = out_agg_views.empty() ? nullptr : &out_agg_views[0];

        const int32_t rc =
            api.grouped_agg_v2_eval(&work_desc, &plan, &final_res, state.device_id);
        if (rc == TQEX_GAGG_ERR_BUFFER_TOO_SMALL) {
            const bool varchar_shortage =
                any_out_varchar &&
                ((final_res.out_num_groups > 0ULL && final_res.out_num_groups <= cap_groups) ||
                 limit_bounds_output);
            if (varchar_shortage) {
                if (max_vcap_allocated < kMaxFlatVarcharCap && varchar_out_boost < 4096ULL) {
                    varchar_out_boost *= 4ULL;
                    continue;
                }
                ThrowOnGroupedAggV2Status(rc);
            }
            uint64_t next_cap = std::max<uint64_t>(cap_groups * 2ULL, final_res.out_num_groups);
            if (next_cap <= cap_groups) {
                next_cap = cap_groups + 1024ULL;
            }
            if (next_cap > max_possible_groups && max_possible_groups > cap_groups) {
                next_cap = max_possible_groups;
            }
            if (next_cap <= cap_groups) {
                ThrowOnGroupedAggV2Status(rc);
            }
            cap_groups = next_cap;
            continue;
        }
        if (rc != TQEX_GAGG_OK) {
            ThrowOnGroupedAggV2Status(rc);
        }

        const uint64_t out_n = final_res.out_num_groups;
        for (size_t k = 0; k < out_key_cols.size(); ++k) {
            out_key_cols[k].row_count = out_n;
            out_key_cols[k].byte_count = out_key_views[k].byte_count;
            out_key_cols[k].has_nulls = (out_key_views[k].has_nulls != 0u);
            if (out_key_cols[k].dtype == TQEX_TCR_VARCHAR) {
                EnsureVarcharLengthsOnGpu(out_key_cols[k], state.device_id);
            }
        }
        for (size_t a = 0; a < out_agg_cols.size(); ++a) {
            out_agg_cols[a].row_count = out_n;
            out_agg_cols[a].byte_count = out_agg_views[a].byte_count;
            out_agg_cols[a].has_nulls = (out_agg_views[a].has_nulls != 0u);
            if (out_agg_cols[a].dtype == TQEX_TCR_VARCHAR) {
                EnsureVarcharLengthsOnGpu(out_agg_cols[a], state.device_id);
            }
        }

        if (final_res.spill_triggered != 0u) {
            state.RecordVariant("agg.a2_smem_spill", "grouped_agg_smem_spill");
        }
        state.RecordVariant(AggVariantEnumToId(final_res.executed_variant),
                            AggVariantEnumToFamily(final_res.executed_variant));
        state.RecordKernelLaunch(1ULL);
        return;
    }

    throw InternalException("Grouped aggregation exceeded maximum buffer resize attempts");
}

// ============================================================================
// Zero-Copy VRAM GpuColumnStore Scan & Late Materialization (Base Columns ONLY)
// ============================================================================

inline uint64_t PackBindingKey(const ColumnBinding &b) {
    return (static_cast<uint64_t>(b.table_index) << 32u) |
           static_cast<uint64_t>(b.column_index);
}

bool CollectExprRefsRecursive(const Expression &expr,
                              std::unordered_set<uint64_t> &bindings_out,
                              std::unordered_set<idx_t> &ref_indices_out,
                              bool &has_outer_or_bad_ref) {
    const ExpressionClass cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COLUMN_REF) {
        const BoundColumnRefExpression &cr = expr.Cast<BoundColumnRefExpression>();
        if (cr.depth != 0) {
            has_outer_or_bad_ref = true;
            return false;
        }
        bindings_out.insert(PackBindingKey(cr.binding));
        return true;
    }
    if (cls == ExpressionClass::BOUND_REF) {
        const BoundReferenceExpression &br = expr.Cast<BoundReferenceExpression>();
        ref_indices_out.insert(br.index);
        return true;
    }
    if (cls == ExpressionClass::BOUND_SUBQUERY || cls == ExpressionClass::BOUND_LAMBDA ||
        cls == ExpressionClass::BOUND_LAMBDA_REF || cls == ExpressionClass::BOUND_PARAMETER) {
        has_outer_or_bad_ref = true;
        return false;
    }
    bool ok = true;
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) {
        if (ok && !CollectExprRefsRecursive(child, bindings_out, ref_indices_out,
                                            has_outer_or_bad_ref)) {
            ok = false;
        }
    });
    return ok;
}

bool RemapBoundRefsInPlace(Expression &expr,
                           const std::unordered_map<idx_t, idx_t> &ref_remap) {
    const ExpressionClass cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_REF) {
        BoundReferenceExpression &br = expr.Cast<BoundReferenceExpression>();
        std::unordered_map<idx_t, idx_t>::const_iterator it = ref_remap.find(br.index);
        if (it == ref_remap.end()) {
            return false;
        }
        br.index = it->second;
        return true;
    }
    if (cls == ExpressionClass::BOUND_COLUMN_REF) {
        return false;
    }
    bool ok = true;
    ExpressionIterator::EnumerateChildren(expr, [&](unique_ptr<Expression> &child) {
        if (ok && child && !RemapBoundRefsInPlace(*child, ref_remap)) {
            ok = false;
        }
    });
    return ok;
}

bool IsTableFilterGpuExprSafe(const TableFilter &tf, int depth) {
    if (depth > 8) {
        return false;
    }
    switch (tf.filter_type) {
    case TableFilterType::CONSTANT_COMPARISON:
    case TableFilterType::IS_NULL:
    case TableFilterType::IS_NOT_NULL:
    case TableFilterType::IN_FILTER:
    case TableFilterType::EXPRESSION_FILTER:
    case TableFilterType::OPTIONAL_FILTER:
        return true;
    case TableFilterType::CONJUNCTION_AND: {
        const ConjunctionAndFilter &conj = tf.Cast<ConjunctionAndFilter>();
        for (size_t i = 0; i < conj.child_filters.size(); ++i) {
            if (conj.child_filters[i] &&
                !IsTableFilterGpuExprSafe(*conj.child_filters[i], depth + 1)) {
                return false;
            }
        }
        return true;
    }
    case TableFilterType::CONJUNCTION_OR: {
        const ConjunctionOrFilter &conj = tf.Cast<ConjunctionOrFilter>();
        for (size_t i = 0; i < conj.child_filters.size(); ++i) {
            if (conj.child_filters[i] &&
                !IsTableFilterGpuExprSafe(*conj.child_filters[i], depth + 1)) {
                return false;
            }
        }
        return true;
    }
    default:
        return false;
    }
}

// Returns true iff `tf` reduces to tautologically TRUE once strictly optional filters are skipped.
bool IsTableFilterNoOpOptional(const TableFilter &tf, int depth) {
    if (depth > 8) {
        return false;
    }
    switch (tf.filter_type) {
    case TableFilterType::OPTIONAL_FILTER:
        return true;
    case TableFilterType::CONJUNCTION_AND: {
        const ConjunctionAndFilter &conj = tf.Cast<ConjunctionAndFilter>();
        for (size_t i = 0; i < conj.child_filters.size(); ++i) {
            if (conj.child_filters[i] &&
                !IsTableFilterNoOpOptional(*conj.child_filters[i], depth + 1)) {
                return false;
            }
        }
        return true;
    }
    case TableFilterType::CONJUNCTION_OR: {
        const ConjunctionOrFilter &conj = tf.Cast<ConjunctionOrFilter>();
        for (size_t i = 0; i < conj.child_filters.size(); ++i) {
            if (conj.child_filters[i] &&
                IsTableFilterNoOpOptional(*conj.child_filters[i], depth + 1)) {
                return true;
            }
        }
        return false;
    }
    default:
        return false;
    }
}

// Converts a GPU-safe TableFilter into a DuckDB Expression while skipping `OPTIONAL_FILTER`
// hints (including inside `CONJUNCTION_AND` / `CONJUNCTION_OR`). Returns `nullptr` with
// `is_noop_out = true` when the filter reduces to tautologically TRUE, or `nullptr` with
// `is_noop_out = false` on error.
unique_ptr<Expression> TableFilterToGpuExpression(const TableFilter &tf, const Expression &col_ref,
                                                  int depth, bool &is_noop_out) {
    is_noop_out = false;
    if (depth > 8) {
        return nullptr;
    }
    switch (tf.filter_type) {
    case TableFilterType::OPTIONAL_FILTER:
        is_noop_out = true;
        return nullptr;
    case TableFilterType::CONJUNCTION_AND: {
        const ConjunctionAndFilter &conj = tf.Cast<ConjunctionAndFilter>();
        vector<unique_ptr<Expression>> kept;
        kept.reserve(conj.child_filters.size());
        for (size_t i = 0; i < conj.child_filters.size(); ++i) {
            if (!conj.child_filters[i]) {
                continue;
            }
            bool child_noop = false;
            unique_ptr<Expression> cexpr =
                TableFilterToGpuExpression(*conj.child_filters[i], col_ref, depth + 1, child_noop);
            if (child_noop) {
                continue;
            }
            if (!cexpr) {
                return nullptr;
            }
            kept.push_back(std::move(cexpr));
        }
        if (kept.empty()) {
            is_noop_out = true;
            return nullptr;
        }
        if (kept.size() == 1u) {
            return std::move(kept[0]);
        }
        unique_ptr<BoundConjunctionExpression> out =
            make_uniq<BoundConjunctionExpression>(ExpressionType::CONJUNCTION_AND);
        out->children = std::move(kept);
        return unique_ptr<Expression>(std::move(out));
    }
    case TableFilterType::CONJUNCTION_OR: {
        const ConjunctionOrFilter &conj = tf.Cast<ConjunctionOrFilter>();
        if (conj.child_filters.empty()) {
            return tf.ToExpression(col_ref);
        }
        vector<unique_ptr<Expression>> kept;
        kept.reserve(conj.child_filters.size());
        for (size_t i = 0; i < conj.child_filters.size(); ++i) {
            if (!conj.child_filters[i]) {
                continue;
            }
            bool child_noop = false;
            unique_ptr<Expression> cexpr =
                TableFilterToGpuExpression(*conj.child_filters[i], col_ref, depth + 1, child_noop);
            if (child_noop) {
                is_noop_out = true;
                return nullptr;
            }
            if (!cexpr) {
                return nullptr;
            }
            kept.push_back(std::move(cexpr));
        }
        if (kept.empty()) {
            return tf.ToExpression(col_ref);
        }
        if (kept.size() == 1u) {
            return std::move(kept[0]);
        }
        unique_ptr<BoundConjunctionExpression> out =
            make_uniq<BoundConjunctionExpression>(ExpressionType::CONJUNCTION_OR);
        out->children = std::move(kept);
        return unique_ptr<Expression>(std::move(out));
    }
    default:
        return tf.ToExpression(col_ref);
    }
}

#ifdef TQEX_PACKED_VARCHAR_130

struct StoreScanSource {
    std::shared_ptr<TzdbTableHandle> tz;
    DuckTableEntry *dt;
    uint64_t table_hash;
    uint64_t total_rows;
    const tqex_gpu_store::GpuColumnStoreAPI *store;

    StoreScanSource() : dt(nullptr), table_hash(0ULL), total_rows(0ULL), store(nullptr) {}
};

struct StoreColSpec {
    StorageIndex storage_idx;
    uint32_t cidx;
    LogicalType logical_type;
    TqexTcrDType dtype;
    bool is_varchar;
    bool is_row_id;

    StoreColSpec() : cidx(0u), dtype(TQEX_TCR_I64), is_varchar(false), is_row_id(false) {}
};

bool TryResolveStoreScanSource(TcrExecRuntimeState &state, const TcrExecNode &scan_node,
                               StoreScanSource &out) {
    out = StoreScanSource();
    if (state.device_id != 0 || scan_node.kind != TcrExecNodeKind::SEQ_SCAN ||
        !scan_node.bind_data || !TqexGpuStoreEnabled()) {
        return false;
    }
    const tqex_gpu_store::GpuColumnStoreAPI *store =
        NativeAggregateBackend::FastGpuColumnStoreAPI();
    if (!store || !store->has_col) {
        return false;
    }
    out.store = store;

    std::shared_ptr<TzdbTableHandle> tz = GetTzdbHandleFromBindData(scan_node.bind_data.get());
    if (tz) {
        out.tz = tz;
        out.table_hash = tz->table_hash();
        out.total_rows = tz->total_rows();
    } else if (scan_node.table_function.name == "seq_scan") {
        TableScanBindData &bind = scan_node.bind_data->Cast<TableScanBindData>();
        if (!bind.table.IsDuckTable()) {
            return false;
        }
        DuckTableEntry &dt = bind.table.Cast<DuckTableEntry>();
        if (!TqexIsReadOnlyCheckpointedTable(state.exec_ctx.client, dt)) {
            return false;
        }
        std::shared_ptr<TzdbTableHandle> companion =
            TzdbRegistry::Instance().FindForDuckTable(state.exec_ctx.client, dt);
        if (companion) {
            out.tz = companion;
            out.table_hash = companion->table_hash();
            out.total_rows = companion->total_rows();
        } else {
            out.dt = &dt;
            out.table_hash = TqexGpuTableHash(dt);
            out.total_rows = TqexGetTableTotalRows(state.exec_ctx.client, dt);
        }
    } else {
        return false;
    }

    if (out.total_rows == 0ULL || out.total_rows > (1ULL << 30)) {
        return false;
    }
    return true;
}

bool TryResolveStoreColSpec(const StoreScanSource &src, const ColumnIndex &ci,
                            StoreColSpec &out) {
    if (ci.IsRowIdColumn()) {
        out = StoreColSpec();
        out.cidx = 0xFFFFFFFFu;
        out.logical_type = LogicalType::BIGINT;
        out.dtype = TQEX_TCR_I64;
        out.is_varchar = false;
        out.is_row_id = true;
        return true;
    }
    if (ci.IsVirtualColumn()) {
        return false;
    }
    if (src.tz) {
        const uint32_t cidx = static_cast<uint32_t>(ci.GetPrimaryIndex());
        if (cidx >= src.tz->num_cols()) {
            return false;
        }
        const uint8_t tz_lt = src.tz->col_schema(cidx).logical_type;
        if (tz_lt == TZDB_TYPE_HUGEINT) {
            return false;
        }
        const LogicalType &lt = src.tz->duckdb_types()[cidx];
        std::string coll;
        if (HasNonBinaryVarcharCollationInType(lt, coll)) {
            return false;
        }
        TqexTcrDType dt = TQEX_TCR_I64;
        if (!TryMapLogicalTypeToBridgeDType(lt, dt) || dt == TQEX_TCR_I128) {
            return false;
        }
        out.storage_idx = StorageIndex(cidx);
        out.cidx = cidx;
        out.logical_type = lt;
        out.dtype = dt;
        out.is_varchar = (tz_lt == TZDB_TYPE_VARCHAR || dt == TQEX_TCR_VARCHAR);
        return true;
    }
    if (src.dt) {
        const LogicalType &lt = src.dt->GetColumn(ci.ToLogical()).GetType();
        std::string coll;
        if (HasNonBinaryVarcharCollationInType(lt, coll)) {
            return false;
        }
        const LogicalTypeId id = lt.id();
        const bool ok_fixed =
            (id == LogicalTypeId::TINYINT || id == LogicalTypeId::SMALLINT ||
             id == LogicalTypeId::INTEGER || id == LogicalTypeId::BIGINT ||
             id == LogicalTypeId::UTINYINT || id == LogicalTypeId::USMALLINT ||
             id == LogicalTypeId::UINTEGER || id == LogicalTypeId::UBIGINT ||
             id == LogicalTypeId::DATE || id == LogicalTypeId::TIMESTAMP ||
             id == LogicalTypeId::TIMESTAMP_TZ);
        const bool ok_str = (id == LogicalTypeId::VARCHAR);
        if (!ok_fixed && !ok_str) {
            return false;
        }
        TqexTcrDType dt = TQEX_TCR_I64;
        if (!TryMapLogicalTypeToBridgeDType(lt, dt) || dt == TQEX_TCR_I128) {
            return false;
        }
        out.storage_idx = ResolveLateFetchStorageIndex(*src.dt, ci);
        out.cidx = static_cast<uint32_t>(out.storage_idx.GetPrimaryIndex());
        out.logical_type = lt;
        out.dtype = dt;
        out.is_varchar = ok_str;
        return true;
    }
    return false;
}

bool TryResolveStoreColByPrimaryIdx(const StoreScanSource &src, idx_t primary_idx,
                                    StoreColSpec &out) {
    return TryResolveStoreColSpec(src, ColumnIndex(primary_idx), out);
}

bool MapStoreLayoutToStorageKind(int32_t layout, bool is_varchar, TqexTcrStorageKind &out_kind) {
    if (is_varchar) {
        if (layout == tqex_gpu_store::COL_VARCHAR_NATIVE_COMP) {
            out_kind = TQEX_TCR_STORAGE_VARCHAR_NATIVE_REF;
            return true;
        }
        if (layout == tqex_gpu_store::COL_VARCHAR_DICT) {
            out_kind = TQEX_TCR_STORAGE_VARCHAR_DICT_REF;
            return true;
        }
        return false;
    }
    if (layout == tqex_gpu_store::COL_FIXED || layout == tqex_gpu_store::COL_FIXED_COMP) {
        out_kind = TQEX_TCR_STORAGE_FIXED_COMP_REF;
        return true;
    }
    return false;
}

// Loads ONLY the requested base columns into GpuColumnStore (hitting VRAM directly on warm runs
// with zero disk I/O and zero PCIe upload). Strictly ZERO derived query caching.
bool EnsureStoreBaseColumnRefs(TcrExecRuntimeState &state, const StoreScanSource &src,
                               const std::vector<StoreColSpec> &specs,
                               std::unordered_map<uint32_t, TcrDeviceColumn> &refs_out) {
    std::vector<StoreColSpec> missing_fixed;
    std::vector<StoreColSpec> missing_str;
    std::unordered_set<uint32_t> checked_cidx;

    for (size_t i = 0; i < specs.size(); ++i) {
        const StoreColSpec &sp = specs[i];
        if (sp.is_row_id) {
            continue;
        }
        if (refs_out.find(sp.cidx) != refs_out.end() ||
            checked_cidx.find(sp.cidx) != checked_cidx.end()) {
            continue;
        }
        checked_cidx.insert(sp.cidx);
        const tqex_gpu_store::ColKey key{src.table_hash, src.total_rows, sp.cidx, 0u};
        const int32_t layout = src.store->has_col(key);
        TqexTcrStorageKind sk = TQEX_TCR_STORAGE_FLAT;
        if (MapStoreLayoutToStorageKind(layout, sp.is_varchar, sk)) {
            refs_out[sp.cidx] = MakeStoreRefColumn(sp.logical_type, sp.dtype, sk, src.table_hash,
                                                   src.total_rows, sp.cidx, true, state.device_id);
        } else {
            if (sp.is_varchar) {
                missing_str.push_back(sp);
            } else {
                missing_fixed.push_back(sp);
            }
        }
    }

    if (!missing_fixed.empty() || !missing_str.empty()) {
        CheckQueryCancelled(state.exec_ctx.client);
        if (src.tz) {
            for (size_t i = 0; i < missing_fixed.size(); ++i) {
                if (!EnsureGpuTzdbFixedCompColumn(*src.tz, src.table_hash, missing_fixed[i].cidx,
                                                  src.store)) {
                    return false;
                }
            }
            for (size_t i = 0; i < missing_str.size(); ++i) {
                if (!EnsureGpuTzdbVarcharNativeCompColumn(*src.tz, src.table_hash,
                                                          missing_str[i].cidx, src.store)) {
                    return false;
                }
            }
        } else if (src.dt) {
            std::vector<GpuFixedCompColSpec> fspecs;
            fspecs.reserve(missing_fixed.size());
            for (size_t i = 0; i < missing_fixed.size(); ++i) {
                fspecs.push_back(
                    GpuFixedCompColSpec(missing_fixed[i].storage_idx, missing_fixed[i].logical_type));
            }
            std::vector<StorageIndex> sspecs;
            sspecs.reserve(missing_str.size());
            for (size_t i = 0; i < missing_str.size(); ++i) {
                sspecs.push_back(missing_str[i].storage_idx);
            }
            if (!fspecs.empty() && !sspecs.empty()) {
                if (!EnsureGpuMixedCompColumns(state.exec_ctx.client, *src.dt, src.table_hash,
                                               src.total_rows, fspecs, sspecs, src.store,
                                               /*allow_fallback=*/true)) {
                    return false;
                }
            } else if (!fspecs.empty()) {
                if (!EnsureGpuFixedCompColumns(state.exec_ctx.client, *src.dt, src.table_hash,
                                               src.total_rows, fspecs, src.store,
                                               /*allow_fallback=*/true)) {
                    return false;
                }
            } else if (!sspecs.empty()) {
                if (!EnsureGpuVarcharNativeCompColumns(state.exec_ctx.client, *src.dt,
                                                       src.table_hash, src.total_rows, sspecs,
                                                       src.store, /*allow_fallback=*/true)) {
                    return false;
                }
            }
        } else {
            return false;
        }

        // Populate zero-copy refs for newly loaded base columns.
        std::vector<StoreColSpec> loaded;
        loaded.reserve(missing_fixed.size() + missing_str.size());
        for (size_t i = 0; i < missing_fixed.size(); ++i) loaded.push_back(missing_fixed[i]);
        for (size_t i = 0; i < missing_str.size(); ++i) loaded.push_back(missing_str[i]);
        for (size_t i = 0; i < loaded.size(); ++i) {
            const StoreColSpec &sp = loaded[i];
            const tqex_gpu_store::ColKey key{src.table_hash, src.total_rows, sp.cidx, 0u};
            const int32_t layout = src.store->has_col(key);
            TqexTcrStorageKind sk = TQEX_TCR_STORAGE_FLAT;
            if (!MapStoreLayoutToStorageKind(layout, sp.is_varchar, sk)) {
                return false;
            }
            refs_out[sp.cidx] = MakeStoreRefColumn(sp.logical_type, sp.dtype, sk, src.table_hash,
                                                   src.total_rows, sp.cidx, true, state.device_id);
        }
    }

    if (src.tz) {
        SetStorageBackend("tzdb");
        SetStorageIoTransport(IoTransportKindToName(src.tz->transport_kind()));
    }
    return true;
}

// Late-materializes requested output columns for either:
//  - `d_row_ids_or_null == nullptr` (unfiltered / 100% surviving -> zero-copy store refs!), OR
//  - `d_row_ids_or_null != nullptr` with `out_rows` selected IDs:
//      * Already-resident VRAM columns -> GPU gather of ONLY `out_rows` rows.
//      * Cold `.tzdb` columns when `out_rows <= 4096` -> point-fetch ONLY touched RGs via
//        `TzdbTableHandle::FetchRowsByIds` (avoiding multi-GB cold column loads for point queries!).
//      * Otherwise -> load into GpuColumnStore and GPU gather ONLY `out_rows` rows.
TcrDeviceColumn BuildStoreRowIdColumnOnGpu(TcrExecRuntimeState &state,
                                           const TcrDeviceBuffer *d_row_ids_buf_or_null,
                                           uint64_t out_rows) {
    if (out_rows == 0ULL) {
        return AllocateDeviceColumn(LogicalType::BIGINT, TQEX_TCR_I64, 0ULL, 0ULL, false,
                                    state.device_id);
    }
    if (d_row_ids_buf_or_null != nullptr) {
        TcrDeviceColumn u32_col;
        u32_col.logical_type = LogicalType::UINTEGER;
        u32_col.dtype = TQEX_TCR_U32;
        u32_col.row_count = out_rows;
        u32_col.byte_count = out_rows * sizeof(uint32_t);
        u32_col.has_nulls = false;
        u32_col.device_id = state.device_id;
        u32_col.storage_kind = TQEX_TCR_STORAGE_FLAT;
        u32_col.data = d_row_ids_buf_or_null->Share();
        return CastColumnOnGpu(state, u32_col, LogicalType::BIGINT);
    }
    TcrDeviceColumn ones =
        MakeConstantColumnOnGpu(Value::BIGINT(1), LogicalType::BIGINT, out_rows, state.device_id);
    TcrDeviceColumn dst =
        AllocateDeviceColumn(LogicalType::BIGINT, TQEX_TCR_I64, out_rows, 0ULL, false,
                             state.device_id);
    TqexTcrColumnView sv = ones.MakeView();
    TqexTcrColumnView dv = dst.MakeMutableView();
    const TcrPrimitivesApiTable &papi = GetTcrPrimitivesApi();
    CheckTcrStatus(papi.prefix_sum(&sv, nullptr, 1u, &dv, state.device_id),
                   "BuildStoreRowIdColumnOnGpu:prefix_sum");
    state.RecordKernelLaunch(1ULL);
    dst.has_nulls = false;
    dst.row_count = out_rows;
    return dst;
}

bool MaterializeSelectedStoreColsOnGpu(
    TcrExecRuntimeState &state, const StoreScanSource &src,
    const std::vector<StoreColSpec> &out_specs, const int32_t *d_row_ids_or_null, uint64_t out_rows,
    std::unordered_map<uint32_t, TcrDeviceColumn> &resident_refs,
    std::vector<TcrDeviceColumn> &cols_out,
    const TcrDeviceBuffer *d_row_ids_buf_or_null = nullptr) {
    cols_out.clear();
    cols_out.reserve(out_specs.size());

    if (out_specs.empty()) {
        return true;
    }

    // Empty output: allocate 0-row columns without ever loading cold payload columns.
    if (d_row_ids_or_null != nullptr && out_rows == 0ULL) {
        for (size_t i = 0; i < out_specs.size(); ++i) {
            cols_out.push_back(AllocateDeviceColumn(out_specs[i].logical_type, out_specs[i].dtype,
                                                    0ULL, 0ULL, true, state.device_id));
        }
        return true;
    }

    // Unfiltered (or 100% surviving): return zero-copy VRAM store refs directly!
    if (d_row_ids_or_null == nullptr) {
        if (!EnsureStoreBaseColumnRefs(state, src, out_specs, resident_refs)) {
            return false;
        }
        TcrDeviceColumn cached_rowid_col;
        bool built_rowid_col = false;
        for (size_t i = 0; i < out_specs.size(); ++i) {
            if (out_specs[i].is_row_id) {
                if (!built_rowid_col) {
                    cached_rowid_col = BuildStoreRowIdColumnOnGpu(state, nullptr, out_rows);
                    built_rowid_col = true;
                }
                TcrDeviceColumn c = ShareTcrColumn(cached_rowid_col);
                c.logical_type = out_specs[i].logical_type;
                cols_out.push_back(std::move(c));
                continue;
            }
            std::unordered_map<uint32_t, TcrDeviceColumn>::const_iterator it =
                resident_refs.find(out_specs[i].cidx);
            if (it == resident_refs.end()) {
                return false;
            }
            TcrDeviceColumn c = ShareTcrColumn(it->second);
            c.logical_type = out_specs[i].logical_type;
            cols_out.push_back(std::move(c));
        }
        return true;
    }

    // Selective gather (`out_rows` rows): partition into already-resident vs cold columns.
    std::vector<StoreColSpec> cold_specs;
    std::unordered_set<uint32_t> cold_seen;
    for (size_t i = 0; i < out_specs.size(); ++i) {
        const StoreColSpec &sp = out_specs[i];
        if (sp.is_row_id) {
            continue;
        }
        if (resident_refs.find(sp.cidx) != resident_refs.end()) {
            continue;
        }
        const tqex_gpu_store::ColKey key{src.table_hash, src.total_rows, sp.cidx, 0u};
        const int32_t layout = src.store->has_col(key);
        TqexTcrStorageKind sk = TQEX_TCR_STORAGE_FLAT;
        if (MapStoreLayoutToStorageKind(layout, sp.is_varchar, sk)) {
            resident_refs[sp.cidx] = MakeStoreRefColumn(
                sp.logical_type, sp.dtype, sk, src.table_hash, src.total_rows, sp.cidx, true,
                state.device_id);
        } else if (cold_seen.find(sp.cidx) == cold_seen.end()) {
            cold_seen.insert(sp.cidx);
            cold_specs.push_back(sp);
        }
    }

    std::unordered_map<uint32_t, TcrDeviceColumn> gathered_by_cidx;

    // Tiny selective point-fetch shortcut for cold .tzdb columns (<= 4096 rows):
    // fetches ONLY touched RGs on CPU and uploads <= 4096 rows to GPU without loading 100M rows!
    if (src.tz && !cold_specs.empty() && out_rows <= 4096ULL) {
        const TcrPrimitivesApiTable &papi = GetTcrPrimitivesApi();
        std::vector<uint32_t> h_row_ids(static_cast<size_t>(out_rows), 0u);
        CheckTcrStatus(papi.memcpy_d2h(&h_row_ids[0], d_row_ids_or_null,
                                       out_rows * sizeof(uint32_t), state.device_id),
                       "MaterializeSelectedStoreColsOnGpu:row_ids_d2h");
        std::vector<uint32_t> cold_cidxs;
        cold_cidxs.reserve(cold_specs.size());
        for (size_t i = 0; i < cold_specs.size(); ++i) {
            cold_cidxs.push_back(cold_specs[i].cidx);
        }
        DataChunk fetched;
        std::string ferr;
        if (src.tz->FetchRowsByIds(h_row_ids, cold_cidxs, fetched, ferr) &&
            fetched.size() == static_cast<idx_t>(out_rows)) {
            for (size_t i = 0; i < cold_specs.size(); ++i) {
                gathered_by_cidx[cold_specs[i].cidx] = UploadVectorToTcrColumn(
                    fetched.data[i], out_rows, cold_specs[i].logical_type, state.device_id);
            }
            cold_specs.clear();
        }
    }

    if (!cold_specs.empty()) {
        if (!EnsureStoreBaseColumnRefs(state, src, cold_specs, resident_refs)) {
            return false;
        }
    }

    TcrDeviceColumn cached_rowid_col;
    bool built_rowid_col = false;
    for (size_t i = 0; i < out_specs.size(); ++i) {
        const StoreColSpec &sp = out_specs[i];
        if (sp.is_row_id) {
            if (!built_rowid_col) {
                if (d_row_ids_buf_or_null == nullptr) {
                    return false;
                }
                cached_rowid_col =
                    BuildStoreRowIdColumnOnGpu(state, d_row_ids_buf_or_null, out_rows);
                built_rowid_col = true;
            }
            TcrDeviceColumn c = ShareTcrColumn(cached_rowid_col);
            c.logical_type = sp.logical_type;
            cols_out.push_back(std::move(c));
            continue;
        }
        std::unordered_map<uint32_t, TcrDeviceColumn>::const_iterator git =
            gathered_by_cidx.find(sp.cidx);
        if (git != gathered_by_cidx.end()) {
            TcrDeviceColumn c = ShareTcrColumn(git->second);
            c.logical_type = sp.logical_type;
            cols_out.push_back(std::move(c));
            continue;
        }
        std::unordered_map<uint32_t, TcrDeviceColumn>::const_iterator rit =
            resident_refs.find(sp.cidx);
        if (rit == resident_refs.end()) {
            return false;
        }
        TcrDeviceColumn g =
            GatherTcrColumn(rit->second, d_row_ids_or_null, out_rows, false, state.device_id);
        state.RecordKernelLaunch(1ULL);
        g.logical_type = sp.logical_type;
        gathered_by_cidx[sp.cidx] = ShareTcrColumn(g);
        cols_out.push_back(std::move(g));
    }
    return true;
}

struct TzdbGpuPredPruneItem {
    enum Kind { CMP = 0, IS_NULL = 1, IS_NOT_NULL = 2, IN_LIST = 3 };
    Kind kind;
    uint32_t cidx;
    LogicalType col_type;
    ExpressionType cmp_type;
    Value cmp_val;
    std::vector<Value> in_vals;

    TzdbGpuPredPruneItem()
        : kind(CMP), cidx(0u), col_type(LogicalType::INVALID), cmp_type(ExpressionType::INVALID) {}
};

ExpressionType FlipGpuComparisonType(ExpressionType et) {
    switch (et) {
    case ExpressionType::COMPARE_LESSTHAN:
        return ExpressionType::COMPARE_GREATERTHAN;
    case ExpressionType::COMPARE_LESSTHANOREQUALTO:
        return ExpressionType::COMPARE_GREATERTHANOREQUALTO;
    case ExpressionType::COMPARE_GREATERTHAN:
        return ExpressionType::COMPARE_LESSTHAN;
    case ExpressionType::COMPARE_GREATERTHANOREQUALTO:
        return ExpressionType::COMPARE_LESSTHANOREQUALTO;
    default:
        return et;
    }
}

void FlattenAndExprsForPrune(const Expression &expr, std::vector<const Expression *> &out) {
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_CONJUNCTION &&
        expr.GetExpressionType() == ExpressionType::CONJUNCTION_AND) {
        const BoundConjunctionExpression &conj = expr.Cast<BoundConjunctionExpression>();
        for (size_t i = 0u; i < conj.children.size(); ++i) {
            if (conj.children[i]) {
                FlattenAndExprsForPrune(*conj.children[i], out);
            }
        }
        return;
    }
    out.push_back(&expr);
}

// Evaluates exact per-RG `.tzdb` ZoneMaps across all flattened scan/filter conjunction predicates
// (zero data reads). Returns false if no pruneable predicate exists or pruning must be skipped.
bool TryPruneTzdbRowGroupsFromGpuPreds(const TzdbTableHandle &tz,
                                       const std::vector<StoreColSpec> &filter_specs,
                                       const vector<ColumnBinding> &filter_bindings,
                                       const vector<unique_ptr<Expression>> &all_preds,
                                       RowGroupPruneResult &pr_out) {
    pr_out.Clear();
    if (tz.rg_count() == 0u || all_preds.empty()) {
        return false;
    }

    std::vector<const Expression *> flat;
    flat.reserve(all_preds.size());
    for (size_t i = 0u; i < all_preds.size(); ++i) {
        if (all_preds[i]) {
            FlattenAndExprsForPrune(*all_preds[i], flat);
        }
    }
    if (flat.empty()) {
        return false;
    }

    std::unordered_map<uint64_t, size_t> bind_to_fslot;
    bind_to_fslot.reserve(filter_bindings.size());
    for (size_t i = 0u; i < filter_bindings.size() && i < filter_specs.size(); ++i) {
        bind_to_fslot[PackBindingKey(filter_bindings[i])] = i;
    }

    auto is_lossless_int_widening = [](const LogicalType &src_t, const LogicalType &dst_t) -> bool {
        switch (src_t.id()) {
        case LogicalTypeId::TINYINT:
            return dst_t.id() == LogicalTypeId::SMALLINT || dst_t.id() == LogicalTypeId::INTEGER ||
                   dst_t.id() == LogicalTypeId::BIGINT;
        case LogicalTypeId::SMALLINT:
            return dst_t.id() == LogicalTypeId::INTEGER || dst_t.id() == LogicalTypeId::BIGINT;
        case LogicalTypeId::INTEGER:
            return dst_t.id() == LogicalTypeId::BIGINT;
        case LogicalTypeId::UTINYINT:
            return dst_t.id() == LogicalTypeId::USMALLINT ||
                   dst_t.id() == LogicalTypeId::UINTEGER || dst_t.id() == LogicalTypeId::UBIGINT ||
                   dst_t.id() == LogicalTypeId::SMALLINT || dst_t.id() == LogicalTypeId::INTEGER ||
                   dst_t.id() == LogicalTypeId::BIGINT;
        case LogicalTypeId::USMALLINT:
            return dst_t.id() == LogicalTypeId::UINTEGER || dst_t.id() == LogicalTypeId::UBIGINT ||
                   dst_t.id() == LogicalTypeId::INTEGER || dst_t.id() == LogicalTypeId::BIGINT;
        case LogicalTypeId::UINTEGER:
            return dst_t.id() == LogicalTypeId::UBIGINT || dst_t.id() == LogicalTypeId::BIGINT;
        default:
            return false;
        }
    };

    auto try_narrow_const_value = [](const Value &in_val, const LogicalType &dst_type,
                                     Value &out_val) -> bool {
        if (in_val.IsNull()) {
            return false;
        }
        if (in_val.type() == dst_type) {
            out_val = in_val;
            return true;
        }
        try {
            Value narrowed = in_val.DefaultCastAs(dst_type);
            Value roundtrip = narrowed.DefaultCastAs(in_val.type());
            if (!narrowed.IsNull() && !roundtrip.IsNull() && roundtrip == in_val) {
                out_val = std::move(narrowed);
                return true;
            }
        } catch (...) {
            return false;
        }
        return false;
    };

    auto resolve_direct_col = [&](const Expression &e, size_t &fslot_out,
                                  bool &was_widened_cast) -> bool {
        was_widened_cast = false;
        const Expression *cur = &e;
        if (cur->GetExpressionClass() == ExpressionClass::BOUND_CAST) {
            const BoundCastExpression &ce = cur->Cast<BoundCastExpression>();
            if (!ce.try_cast && ce.child &&
                is_lossless_int_widening(ce.child->return_type, ce.return_type)) {
                cur = ce.child.get();
                was_widened_cast = true;
            }
        }
        const ExpressionClass cls = cur->GetExpressionClass();
        if (cls == ExpressionClass::BOUND_REF) {
            const BoundReferenceExpression &br = cur->Cast<BoundReferenceExpression>();
            if (br.index < filter_specs.size() && !filter_specs[br.index].is_row_id &&
                filter_specs[br.index].cidx < tz.num_cols()) {
                fslot_out = static_cast<size_t>(br.index);
                return true;
            }
            return false;
        }
        if (cls == ExpressionClass::BOUND_COLUMN_REF) {
            const BoundColumnRefExpression &cr = cur->Cast<BoundColumnRefExpression>();
            if (cr.depth != 0) {
                return false;
            }
            std::unordered_map<uint64_t, size_t>::const_iterator it =
                bind_to_fslot.find(PackBindingKey(cr.binding));
            if (it != bind_to_fslot.end() && !filter_specs[it->second].is_row_id &&
                filter_specs[it->second].cidx < tz.num_cols()) {
                fslot_out = it->second;
                return true;
            }
        }
        return false;
    };

    std::vector<TzdbGpuPredPruneItem> items;
    items.reserve(flat.size());
    for (size_t i = 0u; i < flat.size(); ++i) {
        const Expression *e = flat[i];
        if (!e || e->IsVolatile() || e->HasSubquery() || ExprContainsErrorFunction(*e)) {
            return false;
        }
        const ExpressionClass cls = e->GetExpressionClass();
        if (cls == ExpressionClass::BOUND_COMPARISON) {
            const BoundComparisonExpression &cmp = e->Cast<BoundComparisonExpression>();
            const ExpressionType et = cmp.GetExpressionType();
            if (et != ExpressionType::COMPARE_EQUAL && et != ExpressionType::COMPARE_NOTEQUAL &&
                et != ExpressionType::COMPARE_LESSTHAN &&
                et != ExpressionType::COMPARE_LESSTHANOREQUALTO &&
                et != ExpressionType::COMPARE_GREATERTHAN &&
                et != ExpressionType::COMPARE_GREATERTHANOREQUALTO) {
                continue;
            }
            if (!cmp.left || !cmp.right) {
                continue;
            }
            size_t fslot = 0u;
            bool was_widened = false;
            ExpressionType eff_op = et;
            const Value *cval = nullptr;
            if (resolve_direct_col(*cmp.left, fslot, was_widened) &&
                cmp.right->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
                cval = &cmp.right->Cast<BoundConstantExpression>().value;
            } else if (resolve_direct_col(*cmp.right, fslot, was_widened) &&
                       cmp.left->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
                eff_op = FlipGpuComparisonType(et);
                cval = &cmp.left->Cast<BoundConstantExpression>().value;
            }
            if (cval != nullptr && !cval->IsNull()) {
                Value eff_val = *cval;
                if (!was_widened ||
                    try_narrow_const_value(*cval, filter_specs[fslot].logical_type, eff_val)) {
                    TzdbGpuPredPruneItem it;
                    it.kind = TzdbGpuPredPruneItem::CMP;
                    it.cidx = filter_specs[fslot].cidx;
                    it.col_type = filter_specs[fslot].logical_type;
                    it.cmp_type = eff_op;
                    it.cmp_val = std::move(eff_val);
                    items.push_back(std::move(it));
                }
            }
        } else if (cls == ExpressionClass::BOUND_BETWEEN) {
            const BoundBetweenExpression &bt = e->Cast<BoundBetweenExpression>();
            size_t fslot = 0u;
            bool was_widened = false;
            if (bt.input && bt.lower && bt.upper &&
                resolve_direct_col(*bt.input, fslot, was_widened) &&
                bt.lower->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT &&
                bt.upper->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
                const Value &lv = bt.lower->Cast<BoundConstantExpression>().value;
                const Value &uv = bt.upper->Cast<BoundConstantExpression>().value;
                if (!lv.IsNull()) {
                    Value eff_lv = lv;
                    if (!was_widened ||
                        try_narrow_const_value(lv, filter_specs[fslot].logical_type, eff_lv)) {
                        TzdbGpuPredPruneItem lo_it;
                        lo_it.kind = TzdbGpuPredPruneItem::CMP;
                        lo_it.cidx = filter_specs[fslot].cidx;
                        lo_it.col_type = filter_specs[fslot].logical_type;
                        lo_it.cmp_type = bt.lower_inclusive
                                             ? ExpressionType::COMPARE_GREATERTHANOREQUALTO
                                             : ExpressionType::COMPARE_GREATERTHAN;
                        lo_it.cmp_val = std::move(eff_lv);
                        items.push_back(std::move(lo_it));
                    }
                }
                if (!uv.IsNull()) {
                    Value eff_uv = uv;
                    if (!was_widened ||
                        try_narrow_const_value(uv, filter_specs[fslot].logical_type, eff_uv)) {
                        TzdbGpuPredPruneItem hi_it;
                        hi_it.kind = TzdbGpuPredPruneItem::CMP;
                        hi_it.cidx = filter_specs[fslot].cidx;
                        hi_it.col_type = filter_specs[fslot].logical_type;
                        hi_it.cmp_type = bt.upper_inclusive
                                             ? ExpressionType::COMPARE_LESSTHANOREQUALTO
                                             : ExpressionType::COMPARE_LESSTHAN;
                        hi_it.cmp_val = std::move(eff_uv);
                        items.push_back(std::move(hi_it));
                    }
                }
            }
        } else if (cls == ExpressionClass::BOUND_OPERATOR) {
            const BoundOperatorExpression &op = e->Cast<BoundOperatorExpression>();
            const ExpressionType et = op.GetExpressionType();
            if ((et == ExpressionType::OPERATOR_IS_NULL ||
                 et == ExpressionType::OPERATOR_IS_NOT_NULL) &&
                op.children.size() == 1u && op.children[0]) {
                size_t fslot = 0u;
                bool was_widened = false;
                if (resolve_direct_col(*op.children[0], fslot, was_widened)) {
                    TzdbGpuPredPruneItem it;
                    it.kind = (et == ExpressionType::OPERATOR_IS_NULL)
                                  ? TzdbGpuPredPruneItem::IS_NULL
                                  : TzdbGpuPredPruneItem::IS_NOT_NULL;
                    it.cidx = filter_specs[fslot].cidx;
                    it.col_type = filter_specs[fslot].logical_type;
                    items.push_back(std::move(it));
                }
            } else if (et == ExpressionType::COMPARE_IN && op.children.size() >= 2u &&
                       op.children[0]) {
                size_t fslot = 0u;
                bool was_widened = false;
                if (resolve_direct_col(*op.children[0], fslot, was_widened)) {
                    bool all_nonnull_const = true;
                    std::vector<Value> vals;
                    vals.reserve(op.children.size() - 1u);
                    for (size_t c = 1u; c < op.children.size(); ++c) {
                        if (!op.children[c] ||
                            op.children[c]->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) {
                            all_nonnull_const = false;
                            break;
                        }
                        const Value &cv = op.children[c]->Cast<BoundConstantExpression>().value;
                        if (cv.IsNull()) {
                            all_nonnull_const = false;
                            break;
                        }
                        Value eff_cv = cv;
                        if (was_widened &&
                            !try_narrow_const_value(cv, filter_specs[fslot].logical_type, eff_cv)) {
                            all_nonnull_const = false;
                            break;
                        }
                        vals.push_back(std::move(eff_cv));
                    }
                    if (all_nonnull_const && !vals.empty()) {
                        TzdbGpuPredPruneItem it;
                        it.kind = TzdbGpuPredPruneItem::IN_LIST;
                        it.cidx = filter_specs[fslot].cidx;
                        it.col_type = filter_specs[fslot].logical_type;
                        it.in_vals = std::move(vals);
                        items.push_back(std::move(it));
                    }
                }
            }
        }
    }

    if (items.empty()) {
        return false;
    }

    const uint32_t num_rgs = tz.rg_count();
    pr_out.total_rgs = num_rgs;
    pr_out.total_rows = tz.total_rows();
    pr_out.surviving.reserve(num_rgs);

    for (uint32_t rg = 0u; rg < num_rgs; ++rg) {
        const uint32_t rc = tz.row_count(rg);
        if (rc == 0u) {
            pr_out.pruned_rgs += 1u;
            continue;
        }
        bool keep = true;
        for (size_t k = 0u; k < items.size(); ++k) {
            const TzdbGpuPredPruneItem &it = items[k];
            const TzdbChunkDesc &cd = tz.chunk(it.cidx, rg);
            const TzdbColSchema &sc = tz.col_schema(it.cidx);
            if (it.kind == TzdbGpuPredPruneItem::CMP) {
                if (!RowGroupPruner::EvalTzdbComparisonValue(sc, cd, it.cmp_type, it.cmp_val,
                                                             it.col_type)) {
                    keep = false;
                    break;
                }
            } else if (it.kind == TzdbGpuPredPruneItem::IS_NULL) {
                if (cd.zone_map.null_count == 0ULL) {
                    keep = false;
                    break;
                }
            } else if (it.kind == TzdbGpuPredPruneItem::IS_NOT_NULL) {
                if (cd.row_count == 0u || cd.validity_mode == TZDB_VAL_ALL_NULL ||
                    cd.zone_map.null_count >= cd.row_count) {
                    keep = false;
                    break;
                }
            } else {
                bool any_match = false;
                for (size_t j = 0u; j < it.in_vals.size(); ++j) {
                    if (RowGroupPruner::EvalTzdbComparisonValue(
                            sc, cd, ExpressionType::COMPARE_EQUAL, it.in_vals[j], it.col_type)) {
                        any_match = true;
                        break;
                    }
                }
                if (!any_match) {
                    keep = false;
                    break;
                }
            }
        }
        if (keep) {
            RowGroupInfo info;
            info.rg_idx = rg;
            info.row_start = tz.row_start(rg);
            info.row_count = rc;
            pr_out.surviving.push_back(info);
            pr_out.surviving_rows += static_cast<uint64_t>(rc);
        } else {
            pr_out.pruned_rgs += 1u;
        }
    }
    return true;
}

// Evaluates all pushed table_filters, scan residual expressions, and optional stacked FILTER node
// over ONLY the filter-referenced GpuColumnStore columns, producing a compact selection vector.
bool TryEvalStoreScanFiltersToSelection(
    TcrExecRuntimeState &state, const StoreScanSource &src, const TcrExecNode &scan_node,
    const TcrExecNode *extra_filter_or_null,
    const std::vector<StoreColSpec> &scan_out_specs,
    std::unordered_map<uint32_t, TcrDeviceColumn> &resident_refs,
    bool &has_selection_out, TcrDeviceBuffer &d_surv_ids_out, uint64_t &surviving_out,
    TcrDeviceColumn *pred_out_or_null = nullptr, bool skip_select_nonzero = false,
    bool allow_varchar_over_1m_pred = true) {
    has_selection_out = false;
    surviving_out = src.total_rows;

    const bool has_tf = (scan_node.table_filters && !scan_node.table_filters->filters.empty());
    const bool has_scan_exprs = !scan_node.expressions.empty();
    const bool has_extra_exprs =
        (extra_filter_or_null != nullptr && !extra_filter_or_null->expressions.empty());
    if (!has_tf && !has_scan_exprs && !has_extra_exprs) {
        return true;
    }

    const bool pushdown_proj = scan_node.table_function.projection_pushdown;

    // Build a minimal filter_table containing ONLY the columns referenced by predicates.
    std::vector<StoreColSpec> filter_specs;
    vector<ColumnBinding> filter_bindings;
    std::unordered_map<idx_t, idx_t> scan_out_ref_to_fslot;
    std::unordered_map<idx_t, idx_t> tf_rel_to_fslot;

    auto add_filter_col = [&](const StoreColSpec &sp, const ColumnBinding &cb) -> idx_t {
        const idx_t slot = static_cast<idx_t>(filter_specs.size());
        filter_specs.push_back(sp);
        filter_bindings.push_back(cb);
        return slot;
    };

    const idx_t kDummyTableIdx = std::numeric_limits<idx_t>::max();
    vector<unique_ptr<Expression>> all_preds;

    // 1. Convert DuckDB TableFilterSet entries into GPU predicate expressions.
    if (has_tf) {
        for (auto it = scan_node.table_filters->filters.begin();
             it != scan_node.table_filters->filters.end(); ++it) {
            if (!it->second) {
                continue;
            }
            if (IsTableFilterNoOpOptional(*it->second, 0)) {
                continue;
            }
            if (!IsTableFilterGpuExprSafe(*it->second, 0)) {
                return false;
            }
            const idx_t rel_col = it->first;
            if (rel_col >= scan_node.column_ids.size()) {
                return false;
            }
            StoreColSpec sp;
            if (!TryResolveStoreColSpec(src, scan_node.column_ids[rel_col], sp) || sp.is_row_id) {
                return false;
            }
            idx_t fslot = 0;
            std::unordered_map<idx_t, idx_t>::const_iterator fit = tf_rel_to_fslot.find(rel_col);
            if (fit != tf_rel_to_fslot.end()) {
                fslot = fit->second;
            } else {
                fslot = add_filter_col(sp, ColumnBinding(kDummyTableIdx, filter_specs.size()));
                tf_rel_to_fslot[rel_col] = fslot;
            }
            unique_ptr<Expression> ref = make_uniq<BoundReferenceExpression>(sp.logical_type, fslot);
            bool tf_noop = false;
            unique_ptr<Expression> fexpr =
                TableFilterToGpuExpression(*it->second, *ref, 0, tf_noop);
            if (tf_noop) {
                continue;
            }
            if (!fexpr) {
                return false;
            }
            CheckNonBinaryCollationOrThrow(*fexpr);
            all_preds.push_back(std::move(fexpr));
        }
    }

    // 2. Clone & remap residual scan expressions (BoundReferenceExpression -> filter_table slot).
    if (has_scan_exprs) {
        std::unordered_set<uint64_t> dummy_b;
        std::unordered_set<idx_t> ref_idxs;
        bool bad = false;
        for (size_t i = 0; i < scan_node.expressions.size(); ++i) {
            if (!scan_node.expressions[i] ||
                !CollectExprRefsRecursive(*scan_node.expressions[i], dummy_b, ref_idxs, bad) ||
                bad || !dummy_b.empty()) {
                return false;
            }
        }
        for (std::unordered_set<idx_t>::const_iterator it = ref_idxs.begin(); it != ref_idxs.end();
             ++it) {
            const idx_t scan_out_col = *it;
            StoreColSpec sp;
            if (!pushdown_proj) {
                if (!TryResolveStoreColByPrimaryIdx(src, scan_out_col, sp) || sp.is_row_id) {
                    return false;
                }
            } else if (!scan_node.projection_ids.empty()) {
                if (scan_out_col >= scan_node.projection_ids.size()) {
                    return false;
                }
                const idx_t rel_col = scan_node.projection_ids[scan_out_col];
                if (rel_col >= scan_node.column_ids.size() ||
                    !TryResolveStoreColSpec(src, scan_node.column_ids[rel_col], sp) ||
                    sp.is_row_id) {
                    return false;
                }
            } else {
                if (scan_out_col >= scan_node.column_ids.size() ||
                    !TryResolveStoreColSpec(src, scan_node.column_ids[scan_out_col], sp) ||
                    sp.is_row_id) {
                    return false;
                }
            }
            const idx_t fslot =
                add_filter_col(sp, ColumnBinding(kDummyTableIdx, filter_specs.size()));
            scan_out_ref_to_fslot[scan_out_col] = fslot;
        }
        for (size_t i = 0; i < scan_node.expressions.size(); ++i) {
            unique_ptr<Expression> cp = scan_node.expressions[i]->Copy();
            if (!RemapBoundRefsInPlace(*cp, scan_out_ref_to_fslot)) {
                return false;
            }
            all_preds.push_back(std::move(cp));
        }
    }

    // 3. Collect BoundColumnRefExpression predicates from optional stacked FILTER node.
    if (has_extra_exprs) {
        std::unordered_map<uint64_t, size_t> scan_bind_to_out;
        for (size_t i = 0; i < scan_node.output_bindings.size() && i < scan_out_specs.size(); ++i) {
            scan_bind_to_out[PackBindingKey(scan_node.output_bindings[i])] = i;
        }
        std::unordered_set<uint64_t> extra_binds;
        std::unordered_set<idx_t> extra_refs;
        bool bad = false;
        for (size_t i = 0; i < extra_filter_or_null->expressions.size(); ++i) {
            if (!extra_filter_or_null->expressions[i] ||
                !CollectExprRefsRecursive(*extra_filter_or_null->expressions[i], extra_binds,
                                          extra_refs, bad) ||
                bad || !extra_refs.empty()) {
                return false;
            }
        }
        for (std::unordered_set<uint64_t>::const_iterator it = extra_binds.begin();
             it != extra_binds.end(); ++it) {
            std::unordered_map<uint64_t, size_t>::const_iterator oit = scan_bind_to_out.find(*it);
            if (oit == scan_bind_to_out.end()) {
                return false;
            }
            const size_t out_i = oit->second;
            if (scan_out_specs[out_i].is_row_id) {
                return false;
            }
            (void)add_filter_col(scan_out_specs[out_i], scan_node.output_bindings[out_i]);
        }
        for (size_t i = 0; i < extra_filter_or_null->expressions.size(); ++i) {
            all_preds.push_back(extra_filter_or_null->expressions[i]->Copy());
        }
    }

    if (all_preds.empty()) {
        return true;
    }

    // Per-RG `.tzdb` ZoneMap pruning before loading any GPU columns: proves empty tables in O(1)
    // and clamps selective scans to ONLY surviving RowGroup row spans!
    TcrDeviceBuffer d_zm_row_ids;
    uint64_t zm_surviving_rows = 0ULL;
    bool has_zm_ids = false;
    if (src.tz) {
        RowGroupPruneResult zm_pr;
        if (TryPruneTzdbRowGroupsFromGpuPreds(*src.tz, filter_specs, filter_bindings, all_preds,
                                              zm_pr)) {
            if (zm_pr.pruned_rgs > 0u) {
                AddStorageRgPruned(static_cast<int64_t>(zm_pr.pruned_rgs));
            }
            if (zm_pr.surviving.empty()) {
                SetStorageBackend("tzdb");
                SetStorageIoTransport(IoTransportKindToName(src.tz->transport_kind()));
                has_selection_out = true;
                surviving_out = 0ULL;
                d_surv_ids_out.Reset();
                if (pred_out_or_null != nullptr) {
                    *pred_out_or_null = TcrDeviceColumn();
                }
                return true;
            }
            if (zm_pr.pruned_rgs > 0u && zm_pr.surviving_rows > 0ULL &&
                src.total_rows >= 262144ULL &&
                src.total_rows <= static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
                std::vector<std::pair<uint64_t, uint64_t>> spans;
                spans.reserve(zm_pr.surviving.size());
                for (size_t i = 0u; i < zm_pr.surviving.size(); ++i) {
                    const uint64_t rs = zm_pr.surviving[i].row_start;
                    const uint64_t rc = static_cast<uint64_t>(zm_pr.surviving[i].row_count);
                    if (!spans.empty() && spans.back().first + spans.back().second == rs) {
                        spans.back().second += rc;
                    } else {
                        spans.push_back(std::make_pair(rs, rc));
                    }
                }
                if (spans.size() == 1u && zm_pr.surviving_rows * 2ULL < src.total_rows) {
                    d_zm_row_ids = MakeArangeI32OnGpu(static_cast<int64_t>(spans[0].first),
                                                      spans[0].second, state.device_id);
                    state.RecordKernelLaunch(1ULL);
                    zm_surviving_rows = spans[0].second;
                    has_zm_ids = true;
                } else if (spans.size() > 1u && zm_pr.surviving_rows * 4ULL < src.total_rows &&
                           zm_pr.surviving_rows <= 16000000ULL) {
                    std::vector<uint32_t> h_zm_ids;
                    h_zm_ids.reserve(static_cast<size_t>(zm_pr.surviving_rows));
                    for (size_t s = 0u; s < spans.size(); ++s) {
                        const uint32_t start_u32 = static_cast<uint32_t>(spans[s].first);
                        const uint32_t len_u32 = static_cast<uint32_t>(spans[s].second);
                        for (uint32_t k = 0u; k < len_u32; ++k) {
                            h_zm_ids.push_back(start_u32 + k);
                        }
                    }
                    if (!h_zm_ids.empty()) {
                        d_zm_row_ids.Allocate(
                            static_cast<uint64_t>(h_zm_ids.size()) * sizeof(uint32_t),
                            state.device_id);
                        d_zm_row_ids.CopyFromHost(
                            &h_zm_ids[0],
                            static_cast<uint64_t>(h_zm_ids.size()) * sizeof(uint32_t));
                        zm_surviving_rows = static_cast<uint64_t>(h_zm_ids.size());
                        has_zm_ids = true;
                    }
                }
            }
        }
    }

    // Staged cold-VARCHAR filter avoidance: when a conjunction mixes fixed-column predicates
    // and cold (non-resident) VARCHAR predicates, load ONLY fixed filter columns first so zero
    // or <= 4096 surviving rows never upload full 100M-row VARCHAR columns to GPU VRAM.
    if (!skip_select_nonzero && state.forced_variant.empty() && src.total_rows >= 100000ULL &&
        src.total_rows <= static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
        std::vector<StoreColSpec> fixed_fspecs;
        bool has_cold_varchar_filter = false;
        for (size_t i = 0u; i < filter_specs.size(); ++i) {
            if (filter_specs[i].is_varchar) {
                if (resident_refs.find(filter_specs[i].cidx) == resident_refs.end()) {
                    const tqex_gpu_store::ColKey key{
                        src.table_hash, src.total_rows, filter_specs[i].cidx, 0u};
                    TqexTcrStorageKind sk = TQEX_TCR_STORAGE_FLAT;
                    if (!MapStoreLayoutToStorageKind(src.store->has_col(key), true, sk)) {
                        has_cold_varchar_filter = true;
                    }
                }
            } else {
                fixed_fspecs.push_back(filter_specs[i]);
            }
        }

        if (has_cold_varchar_filter && !fixed_fspecs.empty()) {
            std::unordered_map<uint64_t, size_t> fbind_to_slot;
            fbind_to_slot.reserve(filter_bindings.size());
            for (size_t i = 0u; i < filter_bindings.size() && i < filter_specs.size(); ++i) {
                fbind_to_slot[PackBindingKey(filter_bindings[i])] = i;
            }
            std::vector<const Expression *> flat_all;
            flat_all.reserve(all_preds.size());
            for (size_t i = 0u; i < all_preds.size(); ++i) {
                if (all_preds[i]) {
                    FlattenAndExprsForPrune(*all_preds[i], flat_all);
                }
            }
            vector<unique_ptr<Expression>> fixed_only_preds;
            vector<unique_ptr<Expression>> varchar_rem_preds;
            bool split_safe = true;
            for (size_t i = 0u; i < flat_all.size(); ++i) {
                const Expression *pe = flat_all[i];
                if (!pe || pe->IsVolatile() || pe->HasSubquery() || ExprContainsErrorFunction(*pe)) {
                    split_safe = false;
                    break;
                }
                std::unordered_set<uint64_t> pbinds;
                std::unordered_set<idx_t> prefs;
                bool bad = false;
                if (!CollectExprRefsRecursive(*pe, pbinds, prefs, bad) || bad) {
                    split_safe = false;
                    break;
                }
                bool touches_varchar = false;
                for (std::unordered_set<uint64_t>::const_iterator it = pbinds.begin();
                     it != pbinds.end(); ++it) {
                    std::unordered_map<uint64_t, size_t>::const_iterator sit =
                        fbind_to_slot.find(*it);
                    if (sit == fbind_to_slot.end()) {
                        split_safe = false;
                        break;
                    }
                    if (filter_specs[sit->second].is_varchar) {
                        touches_varchar = true;
                    }
                }
                for (std::unordered_set<idx_t>::const_iterator it = prefs.begin();
                     split_safe && it != prefs.end(); ++it) {
                    if (*it >= filter_specs.size()) {
                        split_safe = false;
                        break;
                    }
                    if (filter_specs[*it].is_varchar) {
                        touches_varchar = true;
                    }
                }
                if (!split_safe) {
                    break;
                }
                if (touches_varchar) {
                    varchar_rem_preds.push_back(pe->Copy());
                } else {
                    fixed_only_preds.push_back(pe->Copy());
                }
            }

            if (split_safe && !fixed_only_preds.empty() && !varchar_rem_preds.empty()) {
                for (size_t i = 0u; i < all_preds.size(); ++i) {
                    if (all_preds[i]) {
                        CheckNonBinaryCollationOrThrow(*all_preds[i]);
                    }
                }
                if (!EnsureStoreBaseColumnRefs(state, src, fixed_fspecs, resident_refs)) {
                    return false;
                }
                TcrDeviceTable fixed_tbl;
                fixed_tbl.row_count = src.total_rows;
                fixed_tbl.device_id = state.device_id;
                fixed_tbl.bindings = filter_bindings;
                fixed_tbl.columns.resize(filter_specs.size());
                for (size_t i = 0u; i < filter_specs.size(); ++i) {
                    if (!filter_specs[i].is_varchar) {
                        std::unordered_map<uint32_t, TcrDeviceColumn>::const_iterator rit =
                            resident_refs.find(filter_specs[i].cidx);
                        if (rit == resident_refs.end()) {
                            return false;
                        }
                        TcrDeviceColumn c = ShareTcrColumn(rit->second);
                        c.logical_type = filter_specs[i].logical_type;
                        fixed_tbl.columns[i] = std::move(c);
                    } else {
                        fixed_tbl.columns[i].logical_type = filter_specs[i].logical_type;
                        fixed_tbl.columns[i].dtype = filter_specs[i].dtype;
                        fixed_tbl.columns[i].row_count = src.total_rows;
                        fixed_tbl.columns[i].device_id = state.device_id;
                    }
                }

                TcrDeviceBuffer d_fixed_ids;
                uint64_t fixed_surv = 0ULL;
                bool got_fixed_ids = TryEvaluateConjunctionToRowIdsOnGpu(
                    state, fixed_tbl, fixed_only_preds, ExprLoweringSite::WHERE_FILTER,
                    has_zm_ids ? &d_zm_row_ids : nullptr, zm_surviving_rows, d_fixed_ids,
                    fixed_surv);
                if (!got_fixed_ids) {
                    TcrDeviceColumn fpred = EvaluateConjunctionOnGpu(
                        state, fixed_tbl, fixed_only_preds, ExprLoweringSite::WHERE_FILTER);
                    if (fpred.IsStoreRef()) {
                        EnsureFlatOnGpu(fpred, state.device_id);
                    }
                    d_fixed_ids.Allocate(src.total_rows * sizeof(uint32_t), state.device_id);
                    const TcrPrimitivesApiTable &papi = GetTcrPrimitivesApi();
                    CheckTcrStatus(
                        papi.select_nonzero(fpred.data.As<uint8_t>(),
                                            fpred.valid_bits.As<uint64_t>(), src.total_rows,
                                            d_fixed_ids.As<uint32_t>(), &fixed_surv,
                                            state.device_id),
                        "StoreScanStagedFixed:select_nonzero");
                    state.RecordKernelLaunch(1ULL);
                }

                if (fixed_surv == 0ULL) {
                    has_selection_out = true;
                    surviving_out = 0ULL;
                    d_surv_ids_out.Reset();
                    if (pred_out_or_null != nullptr) {
                        *pred_out_or_null = TcrDeviceColumn();
                    }
                    return true;
                }

                if (src.tz && fixed_surv <= 4096ULL) {
                    std::vector<TcrDeviceColumn> tiny_filter_cols;
                    if (MaterializeSelectedStoreColsOnGpu(state, src, filter_specs,
                                                          d_fixed_ids.As<int32_t>(), fixed_surv,
                                                          resident_refs, tiny_filter_cols,
                                                          &d_fixed_ids)) {
                        TcrDeviceTable tiny_tbl;
                        tiny_tbl.row_count = fixed_surv;
                        tiny_tbl.device_id = state.device_id;
                        tiny_tbl.bindings = filter_bindings;
                        tiny_tbl.columns = std::move(tiny_filter_cols);
                        TcrDeviceColumn vpred = EvaluateConjunctionOnGpu(
                            state, tiny_tbl, varchar_rem_preds, ExprLoweringSite::WHERE_FILTER);
                        if (vpred.IsStoreRef()) {
                            EnsureFlatOnGpu(vpred, state.device_id);
                        }
                        if (vpred.dtype != TQEX_TCR_BOOL) {
                            vpred = CastColumnOnGpu(state, vpred, LogicalType::BOOLEAN);
                        }
                        TcrDeviceBuffer d_sub_ids(fixed_surv * sizeof(uint32_t), state.device_id);
                        uint64_t final_surv = 0ULL;
                        const TcrPrimitivesApiTable &papi = GetTcrPrimitivesApi();
                        CheckTcrStatus(
                            papi.select_nonzero(vpred.data.As<uint8_t>(),
                                                vpred.valid_bits.As<uint64_t>(), fixed_surv,
                                                d_sub_ids.As<uint32_t>(), &final_surv,
                                                state.device_id),
                            "StoreScanStagedVarchar:select_nonzero");
                        state.RecordKernelLaunch(1ULL);
                        has_selection_out = true;
                        surviving_out = final_surv;
                        if (final_surv == 0ULL) {
                            d_surv_ids_out.Reset();
                        } else if (final_surv == fixed_surv) {
                            d_surv_ids_out = std::move(d_fixed_ids);
                        } else {
                            d_surv_ids_out.Allocate(final_surv * sizeof(uint32_t),
                                                    state.device_id);
                            TqexTcrColumnView src_ids_v;
                            std::memset(&src_ids_v, 0, sizeof(src_ids_v));
                            src_ids_v.data = d_fixed_ids.Data();
                            src_ids_v.row_count = fixed_surv;
                            src_ids_v.dtype = TQEX_TCR_U32;
                            src_ids_v.storage_kind = TQEX_TCR_STORAGE_FLAT;
                            TqexTcrColumnView dst_ids_v;
                            std::memset(&dst_ids_v, 0, sizeof(dst_ids_v));
                            dst_ids_v.data = d_surv_ids_out.Data();
                            dst_ids_v.row_count = final_surv;
                            dst_ids_v.dtype = TQEX_TCR_U32;
                            dst_ids_v.storage_kind = TQEX_TCR_STORAGE_FLAT;
                            CheckTcrStatus(papi.gather(&src_ids_v, d_sub_ids.As<int32_t>(),
                                                       final_surv, 0u, &dst_ids_v,
                                                       state.device_id),
                                           "StoreScanStagedVarchar:map_ids");
                            state.RecordKernelLaunch(1ULL);
                        }
                        if (pred_out_or_null != nullptr) {
                            *pred_out_or_null = TcrDeviceColumn();
                        }
                        return true;
                    }
                }

                // Fixed predicates already narrowed the scan: carry d_fixed_ids forward so we
                // never re-evaluate fixed predicates when finishing VARCHAR predicates below.
                if (fixed_surv * 2ULL < src.total_rows) {
                    d_zm_row_ids = std::move(d_fixed_ids);
                    zm_surviving_rows = fixed_surv;
                    has_zm_ids = true;
                    all_preds = std::move(varchar_rem_preds);
                }
            }
        }
    }

    // Load ONLY filter columns into GpuColumnStore (non-filter payload columns untouched!).
    if (!EnsureStoreBaseColumnRefs(state, src, filter_specs, resident_refs)) {
        return false;
    }

    TcrDeviceTable filter_table;
    filter_table.row_count = src.total_rows;
    filter_table.device_id = state.device_id;
    filter_table.bindings = filter_bindings;
    filter_table.columns.reserve(filter_specs.size());
    for (size_t i = 0; i < filter_specs.size(); ++i) {
        std::unordered_map<uint32_t, TcrDeviceColumn>::const_iterator rit =
            resident_refs.find(filter_specs[i].cidx);
        if (rit == resident_refs.end()) {
            return false;
        }
        TcrDeviceColumn c = ShareTcrColumn(rit->second);
        c.logical_type = filter_specs[i].logical_type;
        filter_table.columns.push_back(std::move(c));
    }

    // Direct selectivity-ordered conjunction -> compacted surviving row IDs (skips 100 MB BOOL
    // scatter and redundant 100M-row select_nonzero on selective multi-predicate / ZoneMap scans).
    {
        TcrDeviceBuffer d_direct_ids;
        uint64_t direct_surv = 0ULL;
        if (TryEvaluateConjunctionToRowIdsOnGpu(
                state, filter_table, all_preds, ExprLoweringSite::WHERE_FILTER,
                has_zm_ids ? &d_zm_row_ids : nullptr, zm_surviving_rows, d_direct_ids,
                direct_surv)) {
            if (direct_surv == 0ULL) {
                has_selection_out = true;
                surviving_out = 0ULL;
                d_surv_ids_out.Reset();
                if (pred_out_or_null != nullptr) {
                    *pred_out_or_null = TcrDeviceColumn();
                }
                return true;
            }
            if (direct_surv == src.total_rows) {
                has_selection_out = false;
                surviving_out = src.total_rows;
                d_surv_ids_out.Reset();
                if (pred_out_or_null != nullptr) {
                    *pred_out_or_null = MakeConstantColumnOnGpu(
                        Value::BOOLEAN(true), LogicalType::BOOLEAN, src.total_rows,
                        state.device_id);
                }
                return true;
            }
            has_selection_out = true;
            surviving_out = direct_surv;
            d_surv_ids_out = std::move(d_direct_ids);
            if (pred_out_or_null != nullptr) {
                if (direct_surv > src.total_rows / 4ULL ||
                    (allow_varchar_over_1m_pred && direct_surv > 1000000ULL)) {
                    TcrDeviceColumn all_true = MakeConstantColumnOnGpu(
                        Value::BOOLEAN(true), LogicalType::BOOLEAN, direct_surv, state.device_id);
                    TcrDeviceColumn scattered;
                    if (TryScatterBoolMaskOnGpu(all_true, d_surv_ids_out.As<uint32_t>(),
                                                direct_surv, src.total_rows, state.device_id,
                                                scattered)) {
                        state.RecordKernelLaunch(1ULL);
                        *pred_out_or_null = std::move(scattered);
                    } else {
                        *pred_out_or_null = TcrDeviceColumn();
                    }
                } else {
                    *pred_out_or_null = TcrDeviceColumn();
                }
            }
            return true;
        }
    }

    // Evaluate predicates on GPU (VARCHAR LIKE/CONTAINS/EQ runs directly on VARCHAR_NATIVE_REF via S1!).
    TcrDeviceColumn pred = EvaluateConjunctionOnGpu(state, filter_table, all_preds,
                                                    ExprLoweringSite::WHERE_FILTER);
    if (pred.IsStoreRef()) {
        EnsureFlatOnGpu(pred, state.device_id);
    }

    if (skip_select_nonzero && pred_out_or_null != nullptr) {
        has_selection_out = true;
        surviving_out = src.total_rows;
        *pred_out_or_null = std::move(pred);
        return true;
    }

    d_surv_ids_out.Allocate(src.total_rows * sizeof(uint32_t), state.device_id);
    uint64_t surviving = 0ULL;
    const TcrPrimitivesApiTable &papi = GetTcrPrimitivesApi();
    CheckTcrStatus(papi.select_nonzero(pred.data.As<uint8_t>(), pred.valid_bits.As<uint64_t>(),
                                       src.total_rows, d_surv_ids_out.As<uint32_t>(), &surviving,
                                       state.device_id),
                   "StoreScanLateMat:select_nonzero");
    state.RecordKernelLaunch(1ULL);

    surviving_out = surviving;
    // If all rows survived in-order, keep selection unset so downstream gets zero-copy store refs!
    has_selection_out = (surviving < src.total_rows);
    if (pred_out_or_null != nullptr) {
        *pred_out_or_null = std::move(pred);
    }
    return true;
}

bool ResolveScanOutputSpecs(const StoreScanSource &src, const TcrExecNode &scan_node,
                            std::vector<StoreColSpec> &scan_out_specs) {
    scan_out_specs.clear();
    const size_t n_out = scan_node.output_bindings.size();
    scan_out_specs.reserve(n_out);
    const bool pushdown_proj = scan_node.table_function.projection_pushdown;
    const bool use_proj_ids = (pushdown_proj && !scan_node.projection_ids.empty());
    for (size_t i = 0; i < n_out; ++i) {
        idx_t rel_col = static_cast<idx_t>(i);
        if (use_proj_ids) {
            if (i >= scan_node.projection_ids.size()) {
                return false;
            }
            rel_col = scan_node.projection_ids[i];
        }
        if (rel_col >= scan_node.column_ids.size()) {
            return false;
        }
        StoreColSpec sp;
        if (!TryResolveStoreColSpec(src, scan_node.column_ids[rel_col], sp)) {
            return false;
        }
        if (i < scan_node.output_types.size()) {
            sp.logical_type = scan_node.output_types[i];
        }
        scan_out_specs.push_back(sp);
    }
    return true;
}

bool TryMaterializeTinyTzdbRowsToHostTable(TcrExecRuntimeState &state, const StoreScanSource &src,
                                           const std::vector<StoreColSpec> &final_specs,
                                           const vector<LogicalType> &out_types,
                                           const vector<ColumnBinding> &out_bindings,
                                           const void *d_row_ids_u32, uint64_t out_count,
                                           const char *d2h_label, TcrDeviceTable &out_table) {
    if (!src.tz || out_count == 0ULL || out_count > 4096ULL || final_specs.empty() ||
        final_specs.size() != out_types.size()) {
        return false;
    }
    if (final_specs.size() < 8u) {
        bool any_cold_col = false;
        for (size_t i = 0u; i < final_specs.size(); ++i) {
            if (final_specs[i].is_row_id) {
                continue;
            }
            const tqex_gpu_store::ColKey key{
                src.table_hash, src.total_rows, final_specs[i].cidx, 0u};
            TqexTcrStorageKind sk = TQEX_TCR_STORAGE_FLAT;
            if (!src.store || !MapStoreLayoutToStorageKind(src.store->has_col(key),
                                                           final_specs[i].is_varchar, sk)) {
                any_cold_col = true;
                break;
            }
        }
        if (!any_cold_col) {
            return false;
        }
    }
    std::vector<uint32_t> col_indices;
    col_indices.reserve(final_specs.size());
    for (size_t i = 0u; i < final_specs.size(); ++i) {
        if (final_specs[i].is_row_id) {
            if (out_types[i].id() != LogicalTypeId::BIGINT &&
                out_types[i].id() != LogicalTypeId::UBIGINT) {
                return false;
            }
            col_indices.push_back(TzdbTableHandle::kRowIdColSentinel);
        } else {
            col_indices.push_back(final_specs[i].cidx);
        }
    }
    const TcrPrimitivesApiTable &papi = GetTcrPrimitivesApi();
    std::vector<uint32_t> h_row_ids(static_cast<size_t>(out_count), 0u);
    CheckTcrStatus(papi.memcpy_d2h(&h_row_ids[0], d_row_ids_u32, out_count * sizeof(uint32_t),
                                   state.device_id),
                   d2h_label);
    std::vector<uint64_t> rids64(h_row_ids.size());
    for (size_t i = 0u; i < h_row_ids.size(); ++i) {
        rids64[i] = static_cast<uint64_t>(h_row_ids[i]);
    }
    shared_ptr<ColumnDataCollection> host_coll =
        make_shared_ptr<ColumnDataCollection>(state.exec_ctx.client, out_types);
    std::string rerr;
    if (!src.tz->ReadRowsByRowIds(col_indices, out_types, rids64, *host_coll, rerr) ||
        static_cast<uint64_t>(host_coll->Count()) != out_count) {
        return false;
    }
    SetStorageBackend("tzdb");
    SetStorageIoTransport(IoTransportKindToName(src.tz->transport_kind()));
    out_table = MakeHostBackedTcrTable(state, host_coll, out_bindings);
    return true;
}

// Unified Zero-Copy GpuColumnStore Scan + Late-Materialization Filter entrypoint.
bool TryExecuteStoreScanOrFilter(TcrExecRuntimeState &state, const TcrExecNode &scan_node,
                                 const TcrExecNode *extra_filter_or_null,
                                 TcrDeviceTable &out_table) {
    StoreScanSource src;
    if (!TryResolveStoreScanSource(state, scan_node, src)) {
        return false;
    }

    std::vector<StoreColSpec> scan_out_specs;
    if (!ResolveScanOutputSpecs(src, scan_node, scan_out_specs)) {
        return false;
    }

    // Determine final output specs (applying optional FILTER projection_map).
    std::vector<StoreColSpec> final_out_specs;
    const vector<ColumnBinding> &final_bindings =
        extra_filter_or_null ? extra_filter_or_null->output_bindings : scan_node.output_bindings;
    if (extra_filter_or_null && !extra_filter_or_null->projection_map.empty()) {
        final_out_specs.reserve(extra_filter_or_null->projection_map.size());
        for (size_t i = 0; i < extra_filter_or_null->projection_map.size(); ++i) {
            const idx_t src_i = extra_filter_or_null->projection_map[i];
            if (src_i >= scan_out_specs.size()) {
                return false;
            }
            final_out_specs.push_back(scan_out_specs[src_i]);
        }
    } else {
        final_out_specs = scan_out_specs;
    }

    bool any_varchar_out = false;
    bool any_rowid_out = false;
    for (size_t i = 0; i < final_out_specs.size(); ++i) {
        if (final_out_specs[i].is_varchar) {
            any_varchar_out = true;
        }
        if (final_out_specs[i].is_row_id) {
            any_rowid_out = true;
        }
    }

    std::unordered_map<uint32_t, TcrDeviceColumn> resident_refs;
    bool has_sel = false;
    TcrDeviceBuffer d_surv_ids;
    uint64_t surviving = src.total_rows;
    TcrDeviceColumn pred_col;
    if (!TryEvalStoreScanFiltersToSelection(
            state, src, scan_node, extra_filter_or_null, scan_out_specs, resident_refs, has_sel,
            d_surv_ids, surviving, any_rowid_out ? nullptr : &pred_col, false, any_varchar_out)) {
        return false;
    }

    if (has_sel && surviving == 0ULL) {
        const vector<LogicalType> &final_types =
            extra_filter_or_null ? extra_filter_or_null->output_types : scan_node.output_types;
        out_table = MakeEmptyTableFromSchema(final_types, final_bindings, state.device_id);
        return true;
    }

    // High-selectivity filter or large surviving VARCHAR store-ref set: keep zero-copy compressed
    // store-ref columns attached to a packed 1-bit/row filter bitmask rather than eagerly unpacking
    // potentially >4 GiB of flat VARCHAR bytes!
    const bool keep_lazy_bitmask =
        has_sel && !any_rowid_out && surviving > 0ULL && pred_col.row_count == src.total_rows &&
        pred_col.dtype == TQEX_TCR_BOOL &&
        (surviving > src.total_rows / 4ULL || (any_varchar_out && surviving > 1000000ULL));

    if (keep_lazy_bitmask) {
        std::vector<TcrDeviceColumn> out_cols;
        if (!MaterializeSelectedStoreColsOnGpu(state, src, final_out_specs, nullptr,
                                               src.total_rows, resident_refs, out_cols)) {
            return false;
        }
        out_table = TcrDeviceTable();
        out_table.row_count = src.total_rows;
        out_table.device_id = state.device_id;
        out_table.bindings = final_bindings;
        out_table.columns = std::move(out_cols);
        out_table.filter_bitmask = PackBoolColumnToBitmaskOnGpu(pred_col, state.device_id);
        out_table.has_filter_bitmask = true;
        state.RecordKernelLaunch(1ULL);
        return true;
    }

    if (has_sel && !keep_lazy_bitmask) {
        const vector<LogicalType> &final_types =
            extra_filter_or_null ? extra_filter_or_null->output_types : scan_node.output_types;
        if (TryMaterializeTinyTzdbRowsToHostTable(
                state, src, final_out_specs, final_types, final_bindings, d_surv_ids.Data(),
                surviving, "TryExecuteStoreScanOrFilter:host_point_row_ids_d2h", out_table)) {
            return true;
        }
    }

    std::vector<TcrDeviceColumn> out_cols;
    if (!MaterializeSelectedStoreColsOnGpu(
            state, src, final_out_specs, has_sel ? d_surv_ids.As<int32_t>() : nullptr,
            has_sel ? surviving : src.total_rows, resident_refs, out_cols,
            has_sel ? &d_surv_ids : nullptr)) {
        return false;
    }

    out_table = TcrDeviceTable();
    out_table.row_count = has_sel ? surviving : src.total_rows;
    out_table.device_id = state.device_id;
    out_table.bindings = final_bindings;
    out_table.columns = std::move(out_cols);
    return true;
}

#endif // TQEX_PACKED_VARCHAR_130

// Forward declarations for fused Top-N / Limit / Aggregate helpers within ops_a.
TcrDeviceTable ExecuteAggregateNodeImpl(TcrExecRuntimeState &state, const TcrExecNode &node,
                                        const GroupedAggExecOptions *override_opts,
                                        CapturedAggWorkTable *captured_work_out = nullptr);
TcrDeviceTable ExecuteSortOrTopNOnTable(TcrExecRuntimeState &state, const TcrExecNode &node,
                                        TcrDeviceTable input);

// Extracts a mathematically exact lower bound on group multiplicity (`COUNT(*) >= min_out`)
// from a HAVING filter conjunction above a grouped AGGREGATE (with optional pass-through
// PROJECTION). Since `COUNT(x) <= COUNT(*)` universally holds, any `COUNT(*) > K` / `>= K`
// (or `COUNT(x) > K` / `>= K`) predicate safely implies `COUNT(*) >= lb` as a pre-filter while
// ExecuteFilterNode still evaluates all residual predicates on the pruned output groups.
uint64_t ExtractHavingMinGroupCount(const TcrExecNode &agg_node,
                                    const TcrExecNode *mid_proj_or_null,
                                    const vector<unique_ptr<Expression>> &filter_exprs) {
    if (agg_node.groups.empty() || agg_node.expressions.empty() || filter_exprs.empty()) {
        return 0ULL;
    }

    const size_t num_keys = agg_node.groups.size();
    std::vector<const Expression *> flat;
    flat.reserve(filter_exprs.size());
    for (size_t i = 0u; i < filter_exprs.size(); ++i) {
        if (filter_exprs[i]) {
            FlattenAndExprsForPrune(*filter_exprs[i], flat);
        }
    }

    auto peel_widening_num_cast = [](const Expression *e) -> const Expression * {
        for (int depth = 0; depth < 4 && e != nullptr; ++depth) {
            if (e->GetExpressionClass() != ExpressionClass::BOUND_CAST) {
                break;
            }
            const BoundCastExpression &ce = e->Cast<BoundCastExpression>();
            if (ce.try_cast || !ce.child) {
                break;
            }
            const LogicalTypeId src_id = ce.child->return_type.id();
            const LogicalTypeId dst_id = ce.return_type.id();
            const bool safe_widen =
                (src_id == LogicalTypeId::BIGINT &&
                 (dst_id == LogicalTypeId::HUGEINT || dst_id == LogicalTypeId::DOUBLE ||
                  dst_id == LogicalTypeId::DECIMAL)) ||
                (src_id == LogicalTypeId::INTEGER &&
                 (dst_id == LogicalTypeId::BIGINT || dst_id == LogicalTypeId::HUGEINT ||
                  dst_id == LogicalTypeId::DOUBLE));
            if (!safe_widen) {
                break;
            }
            e = ce.child.get();
        }
        return e;
    };

    auto resolves_to_count_agg = [&](const Expression *e) -> bool {
        e = peel_widening_num_cast(e);
        if (!e) {
            return false;
        }
        if (mid_proj_or_null != nullptr) {
            const Expression *mapped = nullptr;
            if (e->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
                const BoundColumnRefExpression &cr = e->Cast<BoundColumnRefExpression>();
                for (size_t i = 0u; i < mid_proj_or_null->output_bindings.size() &&
                                    i < mid_proj_or_null->expressions.size();
                     ++i) {
                    if (mid_proj_or_null->output_bindings[i] == cr.binding) {
                        mapped = mid_proj_or_null->expressions[i].get();
                        break;
                    }
                }
            } else if (e->GetExpressionClass() == ExpressionClass::BOUND_REF) {
                const BoundReferenceExpression &br = e->Cast<BoundReferenceExpression>();
                if (br.index < mid_proj_or_null->expressions.size()) {
                    mapped = mid_proj_or_null->expressions[br.index].get();
                }
            }
            e = peel_widening_num_cast(mapped);
            if (!e) {
                return false;
            }
        }
        size_t agg_idx = agg_node.expressions.size();
        if (e->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
            const BoundColumnRefExpression &cr = e->Cast<BoundColumnRefExpression>();
            for (size_t a = 0u; a < agg_node.expressions.size(); ++a) {
                const size_t slot = num_keys + a;
                if (slot < agg_node.output_bindings.size() &&
                    agg_node.output_bindings[slot] == cr.binding) {
                    agg_idx = a;
                    break;
                }
            }
        } else if (e->GetExpressionClass() == ExpressionClass::BOUND_REF) {
            const BoundReferenceExpression &br = e->Cast<BoundReferenceExpression>();
            if (br.index >= num_keys && br.index < num_keys + agg_node.expressions.size()) {
                agg_idx = static_cast<size_t>(br.index - num_keys);
            }
        }
        if (agg_idx >= agg_node.expressions.size() || !agg_node.expressions[agg_idx] ||
            agg_node.expressions[agg_idx]->GetExpressionClass() !=
                ExpressionClass::BOUND_AGGREGATE) {
            return false;
        }
        const BoundAggregateExpression &agg =
            agg_node.expressions[agg_idx]->Cast<BoundAggregateExpression>();
        const std::string lname = StringUtil::Lower(agg.function.name);
        return (lname == "count_star" || lname == "count");
    };

    uint64_t best_lb = 0ULL;
    for (size_t i = 0u; i < flat.size(); ++i) {
        const Expression *e = flat[i];
        if (!e || e->GetExpressionClass() != ExpressionClass::BOUND_COMPARISON) {
            continue;
        }
        const BoundComparisonExpression &cmp = e->Cast<BoundComparisonExpression>();
        if (!cmp.left || !cmp.right) {
            continue;
        }
        ExpressionType op = cmp.GetExpressionType();
        const BoundConstantExpression *ce = nullptr;
        if (resolves_to_count_agg(cmp.left.get()) &&
            cmp.right->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
            ce = &cmp.right->Cast<BoundConstantExpression>();
        } else if (resolves_to_count_agg(cmp.right.get()) &&
                   cmp.left->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
            op = FlipGpuComparisonType(op);
            ce = &cmp.left->Cast<BoundConstantExpression>();
        }
        if (!ce || ce->value.IsNull()) {
            continue;
        }
        if (op != ExpressionType::COMPARE_GREATERTHAN &&
            op != ExpressionType::COMPARE_GREATERTHANOREQUALTO &&
            op != ExpressionType::COMPARE_EQUAL) {
            continue;
        }

        const bool strict_gt = (op == ExpressionType::COMPARE_GREATERTHAN);
        uint64_t lb = 0ULL;
        const LogicalTypeId vid = ce->value.type().id();
        if (vid == LogicalTypeId::TINYINT || vid == LogicalTypeId::SMALLINT ||
            vid == LogicalTypeId::INTEGER || vid == LogicalTypeId::BIGINT) {
            const int64_t kv = ce->value.GetValue<int64_t>();
            if (kv < 0LL) {
                lb = 0ULL;
            } else if (strict_gt) {
                if (kv < std::numeric_limits<int64_t>::max()) {
                    lb = static_cast<uint64_t>(kv) + 1ULL;
                }
            } else {
                lb = static_cast<uint64_t>(kv);
            }
        } else if (vid == LogicalTypeId::UTINYINT || vid == LogicalTypeId::USMALLINT ||
                   vid == LogicalTypeId::UINTEGER || vid == LogicalTypeId::UBIGINT) {
            const uint64_t kv = ce->value.GetValue<uint64_t>();
            if (kv <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
                if (strict_gt) {
                    if (kv < static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
                        lb = kv + 1ULL;
                    }
                } else {
                    lb = kv;
                }
            }
        } else if (vid == LogicalTypeId::HUGEINT) {
            const hugeint_t hv = HugeIntValue::Get(ce->value);
            int64_t kv = 0LL;
            if (Hugeint::TryCast<int64_t>(hv, kv) && kv >= 0LL) {
                if (strict_gt) {
                    if (kv < std::numeric_limits<int64_t>::max()) {
                        lb = static_cast<uint64_t>(kv) + 1ULL;
                    }
                } else {
                    lb = static_cast<uint64_t>(kv);
                }
            }
        } else if (vid == LogicalTypeId::DOUBLE || vid == LogicalTypeId::FLOAT) {
            const double dv = ce->value.GetValue<double>();
            if (std::isfinite(dv) && dv > 0.0 && dv <= 4503599627370496.0) {
                if (strict_gt) {
                    lb = static_cast<uint64_t>(std::floor(dv)) + 1ULL;
                } else {
                    lb = static_cast<uint64_t>(std::ceil(dv));
                }
            }
        }
        if (lb > best_lb) {
            best_lb = lb;
        }
    }
    return best_lb;
}

} // namespace

TcrDeviceTable ExecuteProjectionNodeWithInput(TcrExecRuntimeState &state, const TcrExecNode &node,
                                              TcrDeviceTable input);

// ============================================================================
// Scan Execution (SEQ_SCAN, DIRECT_STORAGE_SCAN, CHUNK_GET, DUMMY_SCAN,
// EMPTY_RESULT, EXPRESSION_GET)
// ============================================================================

TcrDeviceTable ExecuteScanNode(TcrExecRuntimeState &state, const TcrExecNode &node) {
    switch (node.kind) {
    case TcrExecNodeKind::EMPTY_RESULT:
        return MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id);

    case TcrExecNodeKind::DUMMY_SCAN: {
        TcrDeviceTable tbl;
        tbl.row_count = 1ULL;
        tbl.device_id = state.device_id;
        tbl.bindings = node.output_bindings;
        tbl.columns.reserve(node.output_types.size());
        for (size_t i = 0; i < node.output_types.size(); ++i) {
            Value zero_val = Value::INTEGER(0);
            if (node.output_types[i].id() == LogicalTypeId::BOOLEAN) {
                zero_val = Value::BOOLEAN(false);
            } else if (node.output_types[i].id() == LogicalTypeId::VARCHAR) {
                zero_val = Value("");
            } else if (node.output_types[i].id() != LogicalTypeId::INTEGER) {
                zero_val = Value(node.output_types[i]);
            }
            tbl.columns.push_back(
                MakeConstantColumnOnGpu(zero_val, node.output_types[i], 1ULL, state.device_id));
        }
        return tbl;
    }

    case TcrExecNodeKind::CHUNK_GET: {
        if (!node.inline_collection) {
            return MakeEmptyTableFromSchema(node.output_types, node.output_bindings,
                                            state.device_id);
        }
        return UploadCollectionToTcrTable(*node.inline_collection, node.output_bindings,
                                          state.device_id);
    }

    case TcrExecNodeKind::EXPRESSION_GET: {
        uint64_t repeat_count = 1ULL;
        if (!node.children.empty()) {
            TcrDeviceTable child_tbl = ExecuteTcrExecNode(state, *node.children[0]);
            if (!IsHostBackedTcrTable(child_tbl)) {
                EnsureCompactedOnGpu(child_tbl, state.device_id);
            }
            repeat_count = child_tbl.row_count;
            if (repeat_count == 0ULL) {
                return MakeEmptyTableFromSchema(node.output_types, node.output_bindings,
                                                state.device_id);
            }
        }
        ColumnDataCollection coll(state.exec_ctx.client, node.output_types);
        ColumnDataAppendState append_state;
        coll.InitializeAppend(append_state);

        DataChunk dummy_in;
        dummy_in.SetCardinality(1);
        DataChunk row_out;
        row_out.Initialize(Allocator::Get(state.exec_ctx.client), node.output_types);

        for (uint64_t rep = 0; rep < repeat_count; ++rep) {
            for (size_t r = 0; r < node.expression_rows.size(); ++r) {
                ExpressionExecutor executor(state.exec_ctx.client);
                for (size_t c = 0; c < node.expression_rows[r].size(); ++c) {
                    CheckNonBinaryCollationOrThrow(*node.expression_rows[r][c]);
                    executor.AddExpression(*node.expression_rows[r][c]);
                }
                row_out.Reset();
                executor.Execute(dummy_in, row_out);
                coll.Append(append_state, row_out);
            }
        }
        return UploadCollectionToTcrTable(coll, node.output_bindings, state.device_id);
    }

    case TcrExecNodeKind::DIRECT_STORAGE_SCAN: {
        vector<LogicalType> out_types = node.direct_storage.output_types;
        if (out_types.empty() && !node.output_types.empty()) {
            out_types = node.output_types;
        }
        ColumnDataCollection scanned(state.exec_ctx.client, out_types);
        DirectStorageScanTelemetry telemetry;
        std::string scan_err;
        if (!ScanDirectExternalStorage(state.exec_ctx.client, node.direct_storage, scanned,
                                       telemetry, scan_err)) {
            throw NotImplementedException("Direct storage GPU scan failed: " + scan_err);
        }
        state.stats.storage_backend = telemetry.backend;
        if (telemetry.used_gpu_codec && telemetry.gpu_decompressed_pages > 0ULL) {
            state.RecordKernelLaunch(telemetry.gpu_decompressed_pages);
        } else {
            state.RecordKernelLaunch(1ULL);
        }
        state.RecordVariant("scan.compressed_fixed", "point_select_fixed");
        if (out_types.empty()) {
            TcrDeviceTable empty_cols_tbl;
            empty_cols_tbl.row_count = telemetry.rows_emitted;
            empty_cols_tbl.device_id = state.device_id;
            empty_cols_tbl.bindings = node.output_bindings;
            return empty_cols_tbl;
        }
        return UploadCollectionToTcrTable(scanned, node.output_bindings, state.device_id);
    }

    case TcrExecNodeKind::SEQ_SCAN: {
        if (!node.table_function.function) {
            throw NotImplementedException("TableFunction without scan function is unsupported");
        }

#ifdef TQEX_PACKED_VARCHAR_130
        {
            TcrDeviceTable store_out;
            if (TryExecuteStoreScanOrFilter(state, node, nullptr, store_out)) {
                return store_out;
            }
            StoreScanSource fb_src;
            if (TryResolveStoreScanSource(state, node, fb_src) && fb_src.dt != nullptr &&
                !fb_src.tz) {
                bool has_physical_col = false;
                for (size_t ci = 0u; ci < node.column_ids.size(); ++ci) {
                    if (!node.column_ids[ci].IsVirtualColumn()) {
                        has_physical_col = true;
                        break;
                    }
                }
                if (has_physical_col) {
                    AddStorageRgScanFallback(1);
                }
            }
        }
#endif

        // Determine scan output chunk types matching DuckDB's PhysicalTableScan conventions.
        vector<LogicalType> scan_types;
        const bool pushdown_proj = node.table_function.projection_pushdown;
        if (!pushdown_proj) {
            scan_types = node.scan_returned_types;
        } else if (!node.projection_ids.empty()) {
            scan_types.reserve(node.projection_ids.size());
            for (size_t i = 0; i < node.projection_ids.size(); ++i) {
                const idx_t rel_idx = node.projection_ids[i];
                const ColumnIndex &ci = node.column_ids[rel_idx];
                if (ci.IsVirtualColumn()) {
                    scan_types.push_back(
                        (i < node.output_types.size()) ? node.output_types[i] : LogicalType::BIGINT);
                } else {
                    scan_types.push_back(node.scan_returned_types[ci.GetPrimaryIndex()]);
                }
            }
        } else {
            scan_types = node.output_types;
        }

        vector<idx_t> proj_for_init = pushdown_proj ? node.projection_ids : vector<idx_t>();
        TableFunctionInitInput init_input(node.bind_data.get(), node.column_ids, proj_for_init,
                                          node.table_filters.get());

        unique_ptr<GlobalTableFunctionState> global_state;
        if (node.table_function.init_global) {
            global_state = node.table_function.init_global(state.exec_ctx.client, init_input);
        }
        unique_ptr<LocalTableFunctionState> local_state;
        if (node.table_function.init_local) {
            local_state =
                node.table_function.init_local(state.exec_ctx, init_input, global_state.get());
        }

        TableFunctionInput tf_input(node.bind_data.get(), local_state.get(), global_state.get());
        ColumnDataCollection scanned(state.exec_ctx.client, scan_types);
        ColumnDataAppendState append_state;
        scanned.InitializeAppend(append_state);

        DataChunk scan_chunk;
        scan_chunk.Initialize(Allocator::Get(state.exec_ctx.client), scan_types);
        while (true) {
            CheckQueryCancelled(state.exec_ctx.client);
            scan_chunk.Reset();
            node.table_function.function(state.exec_ctx.client, tf_input, scan_chunk);
            if (scan_chunk.size() == 0) {
                break;
            }
            scanned.Append(append_state, scan_chunk);
        }

        vector<ColumnBinding> scan_bindings;
        if (scan_types.size() == node.output_bindings.size()) {
            scan_bindings = node.output_bindings;
        } else {
            scan_bindings.reserve(scan_types.size());
            for (idx_t c = 0; c < scan_types.size(); ++c) {
                scan_bindings.push_back(ColumnBinding(node.table_index, c));
            }
        }

        TcrDeviceTable table = UploadCollectionToTcrTable(scanned, scan_bindings, state.device_id);

        // Apply any residual table filters that could not be pushed down into the table function.
        if (!node.expressions.empty() && table.row_count > 0ULL) {
            TcrDeviceColumn pred = EvaluateConjunctionOnGpu(state, table, node.expressions,
                                                            ExprLoweringSite::WHERE_FILTER);
            if (pred.IsStoreRef()) {
                EnsureFlatOnGpu(pred, state.device_id);
            }
            TcrDeviceBuffer d_ids(table.row_count * sizeof(uint32_t), state.device_id);
            uint64_t out_n = 0ULL;
            const TcrPrimitivesApiTable &papi = GetTcrPrimitivesApi();
            CheckTcrStatus(papi.select_nonzero(pred.data.As<uint8_t>(),
                                               pred.valid_bits.As<uint64_t>(), table.row_count,
                                               d_ids.As<uint32_t>(), &out_n, state.device_id),
                           "ExecuteScanNode:select_nonzero");
            state.RecordKernelLaunch(1ULL);
            table = GatherTcrTable(table, d_ids.As<int32_t>(), out_n, false, state.device_id);
        }

        // Project requested columns if table_function lacked projection_pushdown or added filter cols.
        if (!pushdown_proj) {
            TcrDeviceTable projected;
            projected.row_count = table.row_count;
            projected.device_id = state.device_id;
            projected.bindings = node.output_bindings;
            projected.columns.reserve(node.column_ids.size());
            for (size_t i = 0; i < node.column_ids.size(); ++i) {
                const idx_t col_id = node.column_ids[i].GetPrimaryIndex();
                projected.columns.push_back(ShareTcrColumn(table.columns[col_id]));
            }
            return projected;
        }
        if (table.columns.size() > node.output_bindings.size()) {
            table.columns.resize(node.output_bindings.size());
            table.bindings = node.output_bindings;
        }
        return table;
    }

    default:
        throw InternalException("ExecuteScanNode called for non-scan node kind");
    }
}

// ============================================================================
// Filter & Projection
// ============================================================================

TcrDeviceTable ExecuteFilterNode(TcrExecRuntimeState &state, const TcrExecNode &node) {
#ifdef TQEX_PACKED_VARCHAR_130
    if (node.children.size() == 1u && node.children[0] &&
        node.children[0]->kind == TcrExecNodeKind::SEQ_SCAN) {
        TcrDeviceTable fused_out;
        if (TryExecuteStoreScanOrFilter(state, *node.children[0], &node, fused_out)) {
            return fused_out;
        }
    }
#endif

    // General HAVING COUNT(*) > K / >= K pushdown into grouped aggregation (still applies all
    // residual predicates below on the pruned G output groups for 100% SQL exactness).
    TcrDeviceTable input;
    bool executed_with_having_pushdown = false;
    if (node.children.size() == 1u && node.children[0] && !node.expressions.empty()) {
        if (node.children[0]->kind == TcrExecNodeKind::AGGREGATE) {
            const uint64_t min_cnt =
                ExtractHavingMinGroupCount(*node.children[0], nullptr, node.expressions);
            if (min_cnt > 1ULL) {
                GroupedAggExecOptions having_opts;
                having_opts.min_group_count = min_cnt;
                input = ExecuteAggregateNodeImpl(state, *node.children[0], &having_opts);
                executed_with_having_pushdown = true;
            }
        } else if (node.children[0]->kind == TcrExecNodeKind::PROJECTION &&
                   node.children[0]->children.size() == 1u && node.children[0]->children[0] &&
                   node.children[0]->children[0]->kind == TcrExecNodeKind::AGGREGATE) {
            const uint64_t min_cnt = ExtractHavingMinGroupCount(
                *node.children[0]->children[0], node.children[0].get(), node.expressions);
            if (min_cnt > 1ULL) {
                GroupedAggExecOptions having_opts;
                having_opts.min_group_count = min_cnt;
                TcrDeviceTable agg_out =
                    ExecuteAggregateNodeImpl(state, *node.children[0]->children[0], &having_opts);
                input = ExecuteProjectionNodeWithInput(state, *node.children[0],
                                                       std::move(agg_out));
                executed_with_having_pushdown = true;
            }
        }
    }
    if (!executed_with_having_pushdown) {
        input = ExecuteTcrExecNode(state, *node.children[0]);
    }
    EnsureHostTableUploadedToGpu(state, input);

    auto apply_proj_map = [&](TcrDeviceTable &src) -> TcrDeviceTable {
        if (node.projection_map.empty()) {
            src.bindings = node.output_bindings;
            return std::move(src);
        }
        TcrDeviceTable out;
        out.row_count = src.row_count;
        out.device_id = state.device_id;
        out.bindings = node.output_bindings;
        out.has_filter_bitmask = src.has_filter_bitmask;
        if (src.has_filter_bitmask) {
            out.filter_bitmask = std::move(src.filter_bitmask);
            src.has_filter_bitmask = false;
        }
        out.columns.reserve(node.projection_map.size());
        for (size_t i = 0; i < node.projection_map.size(); ++i) {
            out.columns.push_back(std::move(src.columns[node.projection_map[i]]));
        }
        return out;
    };

    if (input.row_count == 0ULL) {
        return MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id);
    }
    if (node.expressions.empty()) {
        return apply_proj_map(input);
    }

    if (input.has_filter_bitmask) {
        for (size_t i = 0; i < node.expressions.size(); ++i) {
            if (node.expressions[i] && ExprContainsErrorFunction(*node.expressions[i])) {
                EnsureCompactedOnGpu(input, state.device_id);
                break;
            }
        }
        if (input.row_count == 0ULL) {
            return MakeEmptyTableFromSchema(node.output_types, node.output_bindings,
                                            state.device_id);
        }
    }

    TcrDeviceColumn pred;
    if (input.has_filter_bitmask) {
        try {
            pred = EvaluateConjunctionOnGpu(state, input, node.expressions,
                                            ExprLoweringSite::WHERE_FILTER);
        } catch (const OutOfRangeException &) {
            EnsureCompactedOnGpu(input, state.device_id);
            if (input.row_count == 0ULL) {
                return MakeEmptyTableFromSchema(node.output_types, node.output_bindings,
                                                state.device_id);
            }
            pred = EvaluateConjunctionOnGpu(state, input, node.expressions,
                                            ExprLoweringSite::WHERE_FILTER);
        } catch (const ConversionException &) {
            EnsureCompactedOnGpu(input, state.device_id);
            if (input.row_count == 0ULL) {
                return MakeEmptyTableFromSchema(node.output_types, node.output_bindings,
                                                state.device_id);
            }
            pred = EvaluateConjunctionOnGpu(state, input, node.expressions,
                                            ExprLoweringSite::WHERE_FILTER);
        }
    } else {
        pred = EvaluateConjunctionOnGpu(state, input, node.expressions,
                                        ExprLoweringSite::WHERE_FILTER);
    }
    if (pred.IsStoreRef()) {
        EnsureFlatOnGpu(pred, state.device_id);
    }

    bool any_store_ref = false;
    bool any_varchar_ref = false;
    if (node.projection_map.empty()) {
        for (size_t c = 0; c < input.columns.size(); ++c) {
            if (input.columns[c].IsStoreRef()) {
                any_store_ref = true;
                if (input.columns[c].dtype == TQEX_TCR_VARCHAR) {
                    any_varchar_ref = true;
                }
            }
        }
    } else {
        for (size_t i = 0; i < node.projection_map.size(); ++i) {
            const TcrDeviceColumn &col = input.columns[node.projection_map[i]];
            if (col.IsStoreRef()) {
                any_store_ref = true;
                if (col.dtype == TQEX_TCR_VARCHAR) {
                    any_varchar_ref = true;
                }
            }
        }
    }

    TcrDeviceBuffer d_row_ids(input.row_count * sizeof(uint32_t), state.device_id);
    uint64_t surviving = 0ULL;
    const TcrPrimitivesApiTable &papi = GetTcrPrimitivesApi();
    TcrDeviceBuffer combined_bits;
    bool have_combined_bits = false;
    if (input.has_filter_bitmask) {
        TcrDeviceBuffer pred_bits = PackBoolColumnToBitmaskOnGpu(pred, state.device_id);
        combined_bits = IntersectBitmasksOnGpu(input.filter_bitmask, pred_bits, input.row_count,
                                               state.device_id);
        have_combined_bits = true;
        CheckTcrStatus(papi.select_nonzero(nullptr, combined_bits.As<uint64_t>(), input.row_count,
                                           d_row_ids.As<uint32_t>(), &surviving, state.device_id),
                       "ExecuteFilterNode:select_nonzero_masked");
        state.RecordKernelLaunch(2ULL);
    } else {
        CheckTcrStatus(papi.select_nonzero(pred.data.As<uint8_t>(), pred.valid_bits.As<uint64_t>(),
                                           input.row_count, d_row_ids.As<uint32_t>(), &surviving,
                                           state.device_id),
                       "ExecuteFilterNode:select_nonzero");
        state.RecordKernelLaunch(1ULL);
    }

    if (surviving == 0ULL) {
        return MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id);
    }
    if (surviving == input.row_count) {
        input.has_filter_bitmask = false;
        input.filter_bitmask.Reset();
        return apply_proj_map(input);
    }
    if ((any_store_ref && surviving > input.row_count / 4ULL) ||
        (any_varchar_ref && surviving > 1000000ULL)) {
        if (!have_combined_bits) {
            combined_bits = PackBoolColumnToBitmaskOnGpu(pred, state.device_id);
            state.RecordKernelLaunch(1ULL);
        }
        input.has_filter_bitmask = true;
        input.filter_bitmask = std::move(combined_bits);
        return apply_proj_map(input);
    }

    TcrDeviceTable out;
    out.row_count = surviving;
    out.device_id = state.device_id;
    out.bindings = node.output_bindings;
    if (node.projection_map.empty()) {
        out.columns.reserve(input.columns.size());
        for (size_t c = 0; c < input.columns.size(); ++c) {
            out.columns.push_back(GatherTcrColumn(input.columns[c], d_row_ids.As<int32_t>(),
                                                  surviving, false, state.device_id));
        }
    } else {
        out.columns.reserve(node.projection_map.size());
        for (size_t i = 0; i < node.projection_map.size(); ++i) {
            const idx_t src_col = node.projection_map[i];
            out.columns.push_back(GatherTcrColumn(input.columns[src_col], d_row_ids.As<int32_t>(),
                                                  surviving, false, state.device_id));
        }
    }
    return out;
}

namespace {

bool RewriteExprForHostBatchSchema(unique_ptr<Expression> &expr_ptr,
                                   const vector<ColumnBinding> &in_bindings,
                                   const vector<LogicalType> &in_types,
                                   std::unordered_map<idx_t, idx_t> &col_to_in_slot,
                                   std::vector<idx_t> &used_input_cols) {
    if (!expr_ptr) {
        return false;
    }
    const ExpressionClass cls = expr_ptr->GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COLUMN_REF) {
        const BoundColumnRefExpression &cr = expr_ptr->Cast<BoundColumnRefExpression>();
        bool found = false;
        idx_t col_idx = 0;
        for (idx_t i = 0; i < in_bindings.size(); ++i) {
            if (in_bindings[i] == cr.binding) {
                col_idx = i;
                found = true;
                break;
            }
        }
        if (!found || col_idx >= in_types.size() || in_types[col_idx] != cr.return_type) {
            return false;
        }
        idx_t slot = 0;
        std::unordered_map<idx_t, idx_t>::const_iterator it = col_to_in_slot.find(col_idx);
        if (it != col_to_in_slot.end()) {
            slot = it->second;
        } else {
            slot = static_cast<idx_t>(used_input_cols.size());
            used_input_cols.push_back(col_idx);
            col_to_in_slot[col_idx] = slot;
        }
        expr_ptr = make_uniq<BoundReferenceExpression>(cr.return_type, slot);
        return true;
    }
    if (cls == ExpressionClass::BOUND_REF) {
        const BoundReferenceExpression &br = expr_ptr->Cast<BoundReferenceExpression>();
        const idx_t col_idx = br.index;
        if (col_idx >= in_types.size() || in_types[col_idx] != br.return_type) {
            return false;
        }
        idx_t slot = 0;
        std::unordered_map<idx_t, idx_t>::const_iterator it = col_to_in_slot.find(col_idx);
        if (it != col_to_in_slot.end()) {
            slot = it->second;
        } else {
            slot = static_cast<idx_t>(used_input_cols.size());
            used_input_cols.push_back(col_idx);
            col_to_in_slot[col_idx] = slot;
        }
        expr_ptr = make_uniq<BoundReferenceExpression>(br.return_type, slot);
        return true;
    }
    switch (cls) {
    case ExpressionClass::BOUND_CONSTANT:
    case ExpressionClass::BOUND_CAST:
    case ExpressionClass::BOUND_FUNCTION:
    case ExpressionClass::BOUND_COMPARISON:
    case ExpressionClass::BOUND_CONJUNCTION:
    case ExpressionClass::BOUND_OPERATOR:
    case ExpressionClass::BOUND_BETWEEN:
    case ExpressionClass::BOUND_CASE:
        break;
    default:
        return false;
    }
    bool ok = true;
    ExpressionIterator::EnumerateChildren(*expr_ptr, [&](unique_ptr<Expression> &child) {
        if (ok && child &&
            !RewriteExprForHostBatchSchema(child, in_bindings, in_types, col_to_in_slot,
                                           used_input_cols)) {
            ok = false;
        }
    });
    return ok;
}

bool RewriteExprForHostBatch(unique_ptr<Expression> &expr_ptr, const TcrDeviceTable &input,
                             std::unordered_map<idx_t, idx_t> &col_to_in_slot,
                             std::vector<idx_t> &used_input_cols) {
    vector<LogicalType> in_types;
    in_types.reserve(input.columns.size());
    for (size_t i = 0; i < input.columns.size(); ++i) {
        in_types.push_back(input.columns[i].logical_type);
    }
    return RewriteExprForHostBatchSchema(expr_ptr, input.bindings, in_types, col_to_in_slot,
                                         used_input_cols);
}

} // namespace

// Evaluates a PROJECTION node directly over a tiny host-resident ColumnDataCollection using
// DuckDB's ExpressionExecutor (zero GPU allocations, zero H2D/D2H transfers).
bool TryExecuteHostProjectionOnCollection(TcrExecRuntimeState &state, const TcrExecNode &node,
                                          const ColumnDataCollection &in_coll,
                                          const vector<ColumnBinding> &in_bindings,
                                          ColumnDataCollection &out_collection) {
    if (state.forced_variant == "expr.e3_bytecode_vm" ||
        state.forced_variant == "expr.e4_microtile" ||
        state.forced_variant == "str.s2_tcr_flat") {
        return false;
    }
    if (out_collection.ColumnCount() != node.expressions.size() ||
        in_coll.ColumnCount() != in_bindings.size()) {
        return false;
    }

    const vector<LogicalType> &out_types = out_collection.Types();
    for (size_t i = 0; i < node.expressions.size(); ++i) {
        if (!node.expressions[i]) {
            return false;
        }
        CheckNonBinaryCollationOrThrow(*node.expressions[i]);
        if (out_types[i] != node.expressions[i]->return_type) {
            return false;
        }
    }

    if (in_coll.Count() == 0u) {
        return true;
    }

    const vector<LogicalType> &src_types = in_coll.Types();
    std::unordered_map<idx_t, idx_t> col_to_in_slot;
    std::vector<idx_t> used_input_cols;
    vector<unique_ptr<Expression>> rewritten;
    rewritten.reserve(node.expressions.size());
    for (size_t i = 0; i < node.expressions.size(); ++i) {
        unique_ptr<Expression> cp = node.expressions[i]->Copy();
        if (!RewriteExprForHostBatchSchema(cp, in_bindings, src_types, col_to_in_slot,
                                           used_input_cols)) {
            return false;
        }
        rewritten.push_back(std::move(cp));
    }

    vector<LogicalType> used_types;
    used_types.reserve(used_input_cols.size());
    for (size_t i = 0; i < used_input_cols.size(); ++i) {
        used_types.push_back(src_types[used_input_cols[i]]);
    }

    ExpressionExecutor executor(state.exec_ctx.client);
    for (size_t i = 0; i < rewritten.size(); ++i) {
        executor.AddExpression(*rewritten[i]);
    }

    ColumnDataScanState scan_state;
    in_coll.InitializeScan(scan_state);
    DataChunk src_chunk;
    in_coll.InitializeScanChunk(src_chunk);

    DataChunk in_chunk;
    if (!used_types.empty()) {
        in_chunk.InitializeEmpty(used_types);
    }

    DataChunk out_chunk;
    out_chunk.Initialize(Allocator::Get(state.exec_ctx.client), out_types);

    ColumnDataAppendState append_state;
    out_collection.InitializeAppend(append_state);
    while (in_coll.Scan(scan_state, src_chunk)) {
        if (!used_types.empty()) {
            for (size_t i = 0; i < used_input_cols.size(); ++i) {
                in_chunk.data[i].Reference(src_chunk.data[used_input_cols[i]]);
            }
        }
        in_chunk.SetCardinality(src_chunk.size());
        out_chunk.Reset();
        executor.Execute(in_chunk, out_chunk);
        out_collection.Append(append_state, out_chunk);
    }
    return true;
}

// Evaluates a projection directly on host for either:
//  (a) an already host-backed tiny table (any width/expression count, zero GPU roundtrips), or
//  (b) a wide multi-expression projection over a tiny materialized GPU table
//      (`1 <= row_count <= STANDARD_VECTOR_SIZE`, `>= 16` expressions with `>= 8` non-trivial).
bool TryExecuteTinyHostProjectionToCollection(TcrExecRuntimeState &state, const TcrExecNode &node,
                                              const TcrDeviceTable &input,
                                              ColumnDataCollection &out_collection) {
    if (IsHostBackedTcrTable(input)) {
        shared_ptr<ColumnDataCollection> in_coll = GetHostBackedCollection(state, input);
        if (!in_coll) {
            return false;
        }
        return TryExecuteHostProjectionOnCollection(state, node, *in_coll, input.bindings,
                                                    out_collection);
    }

    const uint64_t kMaxTinyProjRows = static_cast<uint64_t>(STANDARD_VECTOR_SIZE);
    if (input.has_filter_bitmask || input.row_count == 0ULL ||
        input.row_count > kMaxTinyProjRows || node.expressions.size() < 16u) {
        return false;
    }
    if (state.forced_variant == "expr.e3_bytecode_vm" ||
        state.forced_variant == "expr.e4_microtile" ||
        state.forced_variant == "str.s2_tcr_flat") {
        return false;
    }
    if (out_collection.ColumnCount() != node.expressions.size()) {
        return false;
    }

    const vector<LogicalType> &out_types = out_collection.Types();
    size_t non_trivial_count = 0u;
    for (size_t i = 0; i < node.expressions.size(); ++i) {
        if (!node.expressions[i]) {
            return false;
        }
        CheckNonBinaryCollationOrThrow(*node.expressions[i]);
        if (out_types[i] != node.expressions[i]->return_type) {
            return false;
        }
        const ExpressionClass cls = node.expressions[i]->GetExpressionClass();
        if (cls != ExpressionClass::BOUND_COLUMN_REF && cls != ExpressionClass::BOUND_REF) {
            ++non_trivial_count;
        }
    }
    if (non_trivial_count < 8u) {
        return false;
    }

    std::unordered_map<idx_t, idx_t> col_to_in_slot;
    std::vector<idx_t> used_input_cols;
    vector<unique_ptr<Expression>> rewritten;
    rewritten.reserve(node.expressions.size());
    for (size_t i = 0; i < node.expressions.size(); ++i) {
        unique_ptr<Expression> cp = node.expressions[i]->Copy();
        if (!RewriteExprForHostBatch(cp, input, col_to_in_slot, used_input_cols)) {
            return false;
        }
        rewritten.push_back(std::move(cp));
    }

    vector<LogicalType> in_types;
    in_types.reserve(used_input_cols.size());
    for (size_t i = 0; i < used_input_cols.size(); ++i) {
        in_types.push_back(input.columns[used_input_cols[i]].logical_type);
    }

    DataChunk in_chunk;
    if (!in_types.empty()) {
        in_chunk.Initialize(Allocator::Get(state.exec_ctx.client), in_types);
        for (size_t i = 0; i < used_input_cols.size(); ++i) {
            DownloadTcrColumnToVector(input.columns[used_input_cols[i]], 0ULL, input.row_count,
                                      state.device_id, in_chunk.data[i]);
        }
    }
    in_chunk.SetCardinality(static_cast<idx_t>(input.row_count));

    ExpressionExecutor executor(state.exec_ctx.client);
    for (size_t i = 0; i < rewritten.size(); ++i) {
        executor.AddExpression(*rewritten[i]);
    }

    DataChunk out_chunk;
    out_chunk.Initialize(Allocator::Get(state.exec_ctx.client), out_types);
    executor.Execute(in_chunk, out_chunk);

    ColumnDataAppendState append_state;
    out_collection.InitializeAppend(append_state);
    out_collection.Append(append_state, out_chunk);
    return true;
}

TcrDeviceTable ExecuteProjectionNodeWithInput(TcrExecRuntimeState &state, const TcrExecNode &node,
                                              TcrDeviceTable input) {
    const bool input_is_host = IsHostBackedTcrTable(input);
    const bool try_host_proj =
        input_is_host ||
        (!input.has_filter_bitmask && input.row_count > 0ULL &&
         input.row_count <= static_cast<uint64_t>(STANDARD_VECTOR_SIZE) &&
         node.expressions.size() >= 16u);
    if (try_host_proj) {
        vector<LogicalType> proj_types;
        proj_types.reserve(node.expressions.size());
        bool types_ok = true;
        for (size_t i = 0; i < node.expressions.size(); ++i) {
            if (!node.expressions[i]) {
                types_ok = false;
                break;
            }
            proj_types.push_back(node.expressions[i]->return_type);
        }
        if (types_ok) {
            shared_ptr<ColumnDataCollection> proj_coll =
                make_shared_ptr<ColumnDataCollection>(state.exec_ctx.client, proj_types);
            if (TryExecuteTinyHostProjectionToCollection(state, node, input, *proj_coll)) {
                return MakeHostBackedTcrTable(state, proj_coll, node.output_bindings);
            }
        }
    }

    if (input_is_host) {
        EnsureHostTableUploadedToGpu(state, input);
    }

    if (input.has_filter_bitmask) {
        for (size_t i = 0; i < node.expressions.size(); ++i) {
            if (node.expressions[i] && ExprContainsErrorFunction(*node.expressions[i])) {
                EnsureCompactedOnGpu(input, state.device_id);
                break;
            }
        }
    }

    auto eval_proj = [&]() -> TcrDeviceTable {
        TcrDeviceTable out;
        out.row_count = input.row_count;
        out.device_id = state.device_id;
        out.bindings = node.output_bindings;
        out.has_filter_bitmask = input.has_filter_bitmask;
        if (input.has_filter_bitmask) {
            out.filter_bitmask = input.filter_bitmask.Share();
        }
        out.columns.reserve(node.expressions.size());
        for (size_t i = 0; i < node.expressions.size(); ++i) {
            const Expression &e = *node.expressions[i];
            const ExpressionClass ecls = e.GetExpressionClass();
            if (ecls == ExpressionClass::BOUND_COLUMN_REF) {
                const BoundColumnRefExpression &cr = e.Cast<BoundColumnRefExpression>();
                idx_t col_idx = 0;
                if (input.FindColumnByBinding(cr.binding, col_idx) &&
                    col_idx < input.columns.size() &&
                    input.columns[col_idx].logical_type == cr.return_type) {
                    CheckNonBinaryCollationOrThrow(e);
                    TcrDeviceColumn shared = ShareTcrColumn(input.columns[col_idx]);
                    shared.logical_type = cr.return_type;
                    out.columns.push_back(std::move(shared));
                    continue;
                }
            } else if (ecls == ExpressionClass::BOUND_REF) {
                const BoundReferenceExpression &br = e.Cast<BoundReferenceExpression>();
                if (br.index < input.columns.size() &&
                    input.columns[br.index].logical_type == br.return_type) {
                    CheckNonBinaryCollationOrThrow(e);
                    TcrDeviceColumn shared = ShareTcrColumn(input.columns[br.index]);
                    shared.logical_type = br.return_type;
                    out.columns.push_back(std::move(shared));
                    continue;
                }
            }
            out.columns.push_back(
                EvaluateExprOnGpu(state, input, e, ExprLoweringSite::PROJECTION));
        }
        return out;
    };

    if (!input.has_filter_bitmask) {
        return eval_proj();
    }
    try {
        return eval_proj();
    } catch (const OutOfRangeException &) {
        EnsureCompactedOnGpu(input, state.device_id);
        return eval_proj();
    } catch (const ConversionException &) {
        EnsureCompactedOnGpu(input, state.device_id);
        return eval_proj();
    }
}

TcrDeviceTable ExecuteProjectionNode(TcrExecRuntimeState &state, const TcrExecNode &node) {
    TcrDeviceTable input = ExecuteTcrExecNode(state, *node.children[0]);
    return ExecuteProjectionNodeWithInput(state, node, std::move(input));
}

// ============================================================================
// Grouped / Ungrouped Aggregation (A0..A8) & GPU Deduplication
// ============================================================================

bool TryTzdbMetadataCountStar(TcrExecRuntimeState &state, const TcrExecNode &node,
                              TcrDeviceTable &out_table) {
    if (!state.forced_variant.empty() && state.forced_variant != "agg.a0_tree_rle") {
        return false;
    }
    if (!node.groups.empty() || node.expressions.size() != 1u || node.children.size() != 1u ||
        !node.children[0]) {
        return false;
    }
    if (node.expressions[0]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) {
        return false;
    }
    const BoundAggregateExpression &agg = node.expressions[0]->Cast<BoundAggregateExpression>();
    const std::string lname = StringUtil::Lower(agg.function.name);
    if (agg.IsDistinct() || agg.filter || (agg.order_bys && !agg.order_bys->orders.empty()) ||
        !(lname == "count_star" || (lname == "count" && agg.children.empty())) ||
        agg.return_type.id() != LogicalTypeId::BIGINT) {
        return false;
    }

    const TcrExecNode &scan_node = *node.children[0];
    if (scan_node.kind != TcrExecNodeKind::SEQ_SCAN || !scan_node.bind_data ||
        !scan_node.expressions.empty()) {
        return false;
    }

    std::shared_ptr<TzdbTableHandle> tz = GetTzdbHandleFromBindData(scan_node.bind_data.get());
    if (!tz && scan_node.table_function.name == "seq_scan") {
        auto &bind = scan_node.bind_data->Cast<TableScanBindData>();
        if (bind.table.IsDuckTable()) {
            auto &dt = bind.table.Cast<DuckTableEntry>();
            if (TqexIsReadOnlyCheckpointedTable(state.exec_ctx.client, dt)) {
                tz = TzdbRegistry::Instance().FindForDuckTable(state.exec_ctx.client, dt);
            }
        }
    }
    if (!tz) {
        return false;
    }

    uint64_t matched = 0ULL;
    uint32_t pruned_rgs = tz->rg_count();
    if (!scan_node.table_filters || scan_node.table_filters->filters.empty()) {
        matched = tz->total_rows();
    } else if (scan_node.table_filters->filters.size() == 1u) {
        const auto &tf_entry = *scan_node.table_filters->filters.begin();
        if (tf_entry.first >= scan_node.column_ids.size() ||
            scan_node.column_ids[tf_entry.first].IsVirtualColumn()) {
            return false;
        }
        int32_t pred_op = 0;
        int64_t cmp_val = 0LL;
        if (!TqexExtractSingleIntFilter(*tf_entry.second, pred_op, cmp_val)) {
            return false;
        }
        RgPredOp rg_op = RG_PRED_UNKNOWN_KEEP;
        if (pred_op == tqex_tcr_fused::PRED_NE) rg_op = RG_PRED_NE;
        else if (pred_op == tqex_tcr_fused::PRED_EQ) rg_op = RG_PRED_EQ;
        else if (pred_op == tqex_tcr_fused::PRED_GT) rg_op = RG_PRED_GT;
        else if (pred_op == tqex_tcr_fused::PRED_LT) rg_op = RG_PRED_LT;
        if (rg_op == RG_PRED_UNKNOWN_KEEP) {
            return false;
        }
        const idx_t col_idx = scan_node.column_ids[tf_entry.first].GetPrimaryIndex();
        if (col_idx >= tz->num_cols()) {
            return false;
        }
        if (!RowGroupPruner::ComputeFilteredCountTzdb(*tz, col_idx, tz->duckdb_types()[col_idx],
                                                      rg_op, cmp_val, matched, pruned_rgs)) {
            return false;
        }
    } else {
        return false;
    }

    AddStorageRgPruned(static_cast<int64_t>(pruned_rgs));
    SetStorageBackend("tzdb");
    SetStorageIoTransport(IoTransportKindToName(tz->transport_kind()));
    state.RecordVariant("agg.a0_tree_rle", "ungrouped_fixed_aggregate");

    vector<LogicalType> out_types(1u, LogicalType::BIGINT);
    shared_ptr<ColumnDataCollection> one_row =
        make_shared_ptr<ColumnDataCollection>(state.exec_ctx.client, out_types);
    DataChunk ch;
    ch.Initialize(Allocator::Get(state.exec_ctx.client), out_types);
    ch.SetCardinality(1u);
    ch.SetValue(0u, 0u, Value::BIGINT(static_cast<int64_t>(matched)));
    one_row->Append(ch);
    out_table = MakeHostBackedTcrTable(state, one_row, node.output_bindings);
    return true;
}

#ifdef TQEX_PACKED_VARCHAR_130
bool CseIsSignedFixedInt(const LogicalType &lt) {
    const LogicalTypeId id = lt.id();
    return id == LogicalTypeId::TINYINT || id == LogicalTypeId::SMALLINT ||
           id == LogicalTypeId::INTEGER || id == LogicalTypeId::BIGINT;
}

bool CseIsFilterFixedType(const LogicalType &lt) {
    const LogicalTypeId id = lt.id();
    return CseIsSignedFixedInt(lt) || id == LogicalTypeId::DATE ||
           id == LogicalTypeId::TIMESTAMP || id == LogicalTypeId::TIMESTAMP_TZ;
}

int CseSignedIntWidthRank(LogicalTypeId id) {
    switch (id) {
    case LogicalTypeId::TINYINT: return 1;
    case LogicalTypeId::SMALLINT: return 2;
    case LogicalTypeId::INTEGER: return 4;
    case LogicalTypeId::BIGINT: return 8;
    case LogicalTypeId::HUGEINT: return 16;
    default: return 0;
    }
}

bool CseValueFitsSignedType(const hugeint_t &v, LogicalTypeId id) {
    switch (id) {
    case LogicalTypeId::TINYINT:
        return v >= Hugeint::Convert(static_cast<int64_t>(std::numeric_limits<int8_t>::min())) &&
               v <= Hugeint::Convert(static_cast<int64_t>(std::numeric_limits<int8_t>::max()));
    case LogicalTypeId::SMALLINT:
        return v >= Hugeint::Convert(static_cast<int64_t>(std::numeric_limits<int16_t>::min())) &&
               v <= Hugeint::Convert(static_cast<int64_t>(std::numeric_limits<int16_t>::max()));
    case LogicalTypeId::INTEGER:
        return v >= Hugeint::Convert(static_cast<int64_t>(std::numeric_limits<int32_t>::min())) &&
               v <= Hugeint::Convert(static_cast<int64_t>(std::numeric_limits<int32_t>::max()));
    case LogicalTypeId::BIGINT:
        return v >= Hugeint::Convert(std::numeric_limits<int64_t>::min()) &&
               v <= Hugeint::Convert(std::numeric_limits<int64_t>::max());
    case LogicalTypeId::HUGEINT:
        return true;
    default:
        return false;
    }
}

bool CseExtractTableFilter(const TableFilter &tf, uint32_t col_id, const LogicalType &col_type,
                           std::vector<tqex_gpu_store::TqexGpuMultiAggFilter> &out, int depth) {
    if (depth > 8) return false;
    if (tf.filter_type == TableFilterType::OPTIONAL_FILTER) {
        return true;
    }
    if (tf.filter_type == TableFilterType::CONJUNCTION_AND) {
        const auto &conj = tf.Cast<ConjunctionAndFilter>();
        for (size_t i = 0u; i < conj.child_filters.size(); ++i) {
            if (!conj.child_filters[i]) continue;
            if (!CseExtractTableFilter(*conj.child_filters[i], col_id, col_type, out, depth + 1)) {
                return false;
            }
        }
        return true;
    }
    if (!CseIsFilterFixedType(col_type)) return false;
    if (tf.filter_type == TableFilterType::IS_NULL ||
        tf.filter_type == TableFilterType::IS_NOT_NULL) {
        tqex_gpu_store::TqexGpuMultiAggFilter f;
        f.col_id = col_id;
        f.pred_op = (tf.filter_type == TableFilterType::IS_NULL)
                        ? tqex_gpu_store::MA_PRED_IS_NULL
                        : tqex_gpu_store::MA_PRED_IS_NOT_NULL;
        f.val = 0LL;
        out.push_back(f);
        return true;
    }
    if (tf.filter_type == TableFilterType::CONSTANT_COMPARISON) {
        const auto &cf = tf.Cast<ConstantFilter>();
        int64_t cv = 0LL;
        if (!TqexExtractIntConstant(cf.constant, cv)) return false;
        int32_t op = -1;
        switch (cf.comparison_type) {
        case ExpressionType::COMPARE_EQUAL: op = tqex_gpu_store::MA_PRED_EQ; break;
        case ExpressionType::COMPARE_NOTEQUAL: op = tqex_gpu_store::MA_PRED_NE; break;
        case ExpressionType::COMPARE_LESSTHAN: op = tqex_gpu_store::MA_PRED_LT; break;
        case ExpressionType::COMPARE_LESSTHANOREQUALTO: op = tqex_gpu_store::MA_PRED_LE; break;
        case ExpressionType::COMPARE_GREATERTHAN: op = tqex_gpu_store::MA_PRED_GT; break;
        case ExpressionType::COMPARE_GREATERTHANOREQUALTO: op = tqex_gpu_store::MA_PRED_GE; break;
        default: return false;
        }
        tqex_gpu_store::TqexGpuMultiAggFilter f;
        f.col_id = col_id;
        f.pred_op = op;
        f.val = cv;
        out.push_back(f);
        return true;
    }
    return false;
}

// General algebraic CSE fast path for ungrouped fixed-column aggregates over resident GPU storage.
// Collapses arbitrary numbers of SUM(scale*col + c) / AVG(scale*col + c) / COUNT(col + c) /
// MIN(col + c) / MAX(col + c) / COUNT(*) referencing the same base integer column(s) into ONE
// genuine GPU scan per base column (strictly zero pre-aggregated metadata or result caching).
bool TryResidentAlgebraicCseUngroupedAgg(TcrExecRuntimeState &state, const TcrExecNode &node,
                                         TcrDeviceTable &out_table) {
    if (!state.forced_variant.empty() && state.forced_variant != "agg.a0_tree_rle") {
        return false;
    }
    if (!node.groups.empty() || node.expressions.empty() || node.children.size() != 1u ||
        !node.children[0]) {
        return false;
    }
    const auto *store = NativeAggregateBackend::FastGpuColumnStoreAPI();
    if (!store || !store->res_grouped_fixed_multi_agg || !TqexGpuStoreEnabled()) {
        return false;
    }

    // Walk down optional PROJECTION / FILTER chain to a SEQ_SCAN over a read-only table.
    std::vector<const TcrExecNode *> proj_chain;
    std::vector<std::pair<const TcrExecNode *, size_t>> filter_nodes;
    const TcrExecNode *cur = node.children[0].get();
    while (cur != nullptr) {
        if (cur->kind == TcrExecNodeKind::PROJECTION) {
            if (cur->children.size() != 1u || !cur->children[0]) return false;
            proj_chain.push_back(cur);
            cur = cur->children[0].get();
        } else if (cur->kind == TcrExecNodeKind::FILTER) {
            if (cur->children.size() != 1u || !cur->children[0]) return false;
            filter_nodes.push_back(std::make_pair(cur, proj_chain.size()));
            cur = cur->children[0].get();
        } else {
            break;
        }
    }
    if (!cur || cur->kind != TcrExecNodeKind::SEQ_SCAN || !cur->bind_data ||
        !cur->expressions.empty()) {
        return false;
    }
    const TcrExecNode &scan_node = *cur;
    std::shared_ptr<TzdbTableHandle> tz_direct =
        GetTzdbHandleFromBindData(scan_node.bind_data.get());
    DuckTableEntry *dt_ptr = nullptr;
    uint64_t total_rows = 0ULL;
    uint64_t th = 0ULL;
    if (tz_direct) {
        total_rows = tz_direct->total_rows();
        th = tz_direct->table_hash();
    } else if (scan_node.table_function.name == "seq_scan") {
        auto &bind = scan_node.bind_data->Cast<TableScanBindData>();
        if (!bind.table.IsDuckTable()) {
            return false;
        }
        dt_ptr = &bind.table.Cast<DuckTableEntry>();
        if (!TqexIsReadOnlyCheckpointedTable(state.exec_ctx.client, *dt_ptr)) {
            return false;
        }
        std::shared_ptr<TzdbTableHandle> companion =
            TzdbRegistry::Instance().FindForDuckTable(state.exec_ctx.client, *dt_ptr);
        if (companion) {
            tz_direct = companion;
            total_rows = tz_direct->total_rows();
            th = tz_direct->table_hash();
        } else {
            total_rows = TqexGetTableTotalRows(state.exec_ctx.client, *dt_ptr);
            th = TqexGpuTableHash(*dt_ptr);
        }
    } else {
        return false;
    }
    if (total_rows == 0ULL || total_rows > (1ULL << 30)) {
        return false;
    }

    auto resolve_scan_col = [&](const ColumnIndex &ci, StorageIndex &out_si, uint32_t &out_cidx,
                                LogicalType &out_type) -> bool {
        if (ci.IsVirtualColumn() || ci.IsRowIdColumn()) return false;
        if (tz_direct) {
            const uint32_t cidx = static_cast<uint32_t>(ci.GetPrimaryIndex());
            if (cidx >= tz_direct->num_cols()) return false;
            out_si = StorageIndex(cidx);
            out_cidx = cidx;
            out_type = tz_direct->duckdb_types()[cidx];
            return true;
        }
        out_si = ResolveLateFetchStorageIndex(*dt_ptr, ci);
        out_cidx = static_cast<uint32_t>(out_si.GetPrimaryIndex());
        out_type = dt_ptr->GetColumn(ci.ToLogical()).GetType();
        return true;
    };

    // Build binding & positional slot resolver from SEQ_SCAN up through each PROJECTION layer.
    struct ScanColTarget {
        StorageIndex si;
        uint32_t cidx;
        LogicalType col_type;
        bool valid;
        ScanColTarget() : cidx(0u), valid(false) {}
    };
    std::unordered_map<uint64_t, ScanColTarget> scan_bindings;
    std::vector<ScanColTarget> scan_out_targets(scan_node.output_bindings.size());
    auto bind_key = [](const ColumnBinding &b) -> uint64_t {
        return (static_cast<uint64_t>(b.table_index) << 32u) |
               static_cast<uint64_t>(b.column_index);
    };
    const bool use_proj_ids = !scan_node.projection_ids.empty();
    for (size_t i = 0u; i < scan_node.output_bindings.size(); ++i) {
        const idx_t cid_slot =
            use_proj_ids
                ? ((i < scan_node.projection_ids.size()) ? scan_node.projection_ids[i]
                                                         : scan_node.column_ids.size())
                : static_cast<idx_t>(i);
        if (cid_slot >= scan_node.column_ids.size()) continue;
        ScanColTarget tgt;
        if (!resolve_scan_col(scan_node.column_ids[cid_slot], tgt.si, tgt.cidx, tgt.col_type)) {
            continue;
        }
        tgt.valid = true;
        scan_out_targets[i] = tgt;
        scan_bindings[bind_key(scan_node.output_bindings[i])] = tgt;
    }

    struct ProjExprEntry {
        const Expression *expr;
        size_t next_proj_level;
        ProjExprEntry() : expr(nullptr), next_proj_level(0u) {}
        ProjExprEntry(const Expression *e, size_t lvl) : expr(e), next_proj_level(lvl) {}
    };
    std::unordered_map<uint64_t, ProjExprEntry> proj_expr_map;
    for (size_t p = proj_chain.size(); p > 0u; --p) {
        const size_t level = p - 1u;
        const TcrExecNode *pn = proj_chain[level];
        if (pn->output_bindings.size() != pn->expressions.size()) return false;
        for (size_t i = 0u; i < pn->output_bindings.size(); ++i) {
            proj_expr_map[bind_key(pn->output_bindings[i])] =
                ProjExprEntry(pn->expressions[i].get(), level + 1u);
        }
    }

    // Recursive affine expression parser: resolves `expr` to `scale * base_col + offset`.
    struct AffineRef {
        bool has_col;
        ScanColTarget col;
        int64_t scale;
        int64_t offset;
        LogicalTypeId narrowest_arith_type;
        bool has_arith;
        AffineRef()
            : has_col(false),
              scale(0LL),
              offset(0LL),
              narrowest_arith_type(LogicalTypeId::HUGEINT),
              has_arith(false) {}
    };

    auto update_narrowest = [](LogicalTypeId cur_t, LogicalTypeId cand_t) -> LogicalTypeId {
        const int r_cur = CseSignedIntWidthRank(cur_t);
        const int r_cand = CseSignedIntWidthRank(cand_t);
        if (r_cand > 0 && (r_cur == 0 || r_cand < r_cur)) {
            return cand_t;
        }
        return cur_t;
    };

    std::function<bool(const Expression &, size_t, AffineRef &, int)> parse_affine =
        [&](const Expression &e, size_t proj_level, AffineRef &out, int depth) -> bool {
        if (depth > 16) return false;
        const ExpressionClass cls = e.GetExpressionClass();
        if (cls == ExpressionClass::BOUND_CONSTANT) {
            const auto &ce = e.Cast<BoundConstantExpression>();
            int64_t cv = 0LL;
            if (!TqexExtractIntConstant(ce.value, cv)) return false;
            out.has_col = false;
            out.scale = 0LL;
            out.offset = cv;
            return true;
        }
        if (cls == ExpressionClass::BOUND_REF) {
            const auto &br = e.Cast<BoundReferenceExpression>();
            if (proj_level < proj_chain.size()) {
                const TcrExecNode *pn = proj_chain[proj_level];
                if (br.index >= pn->expressions.size() || !pn->expressions[br.index]) {
                    return false;
                }
                return parse_affine(*pn->expressions[br.index], proj_level + 1u, out, depth + 1);
            }
            if (br.index >= scan_out_targets.size() || !scan_out_targets[br.index].valid) {
                return false;
            }
            const ScanColTarget &tgt = scan_out_targets[br.index];
            if (!CseIsFilterFixedType(tgt.col_type)) return false;
            out.has_col = true;
            out.col = tgt;
            out.scale = 1LL;
            out.offset = 0LL;
            return true;
        }
        if (cls == ExpressionClass::BOUND_COLUMN_REF) {
            const auto &cr = e.Cast<BoundColumnRefExpression>();
            if (cr.depth != 0) return false;
            const uint64_t bk = bind_key(cr.binding);
            auto pit = proj_expr_map.find(bk);
            if (pit != proj_expr_map.end() && pit->second.expr != nullptr) {
                return parse_affine(*pit->second.expr, pit->second.next_proj_level, out, depth + 1);
            }
            auto sit = scan_bindings.find(bk);
            if (sit == scan_bindings.end()) return false;
            if (!CseIsFilterFixedType(sit->second.col_type)) return false;
            out.has_col = true;
            out.col = sit->second;
            out.scale = 1LL;
            out.offset = 0LL;
            return true;
        }
        if (cls == ExpressionClass::BOUND_CAST) {
            const auto &ca = e.Cast<BoundCastExpression>();
            if (ca.try_cast || !ca.child) return false;
            const int src_r = CseSignedIntWidthRank(ca.child->return_type.id());
            const int dst_r = CseSignedIntWidthRank(ca.return_type.id());
            if (src_r == 0 || dst_r < src_r) return false;
            return parse_affine(*ca.child, proj_level, out, depth + 1);
        }
        if (cls == ExpressionClass::BOUND_FUNCTION) {
            const auto &fn = e.Cast<BoundFunctionExpression>();
            const std::string lname = StringUtil::Lower(fn.function.name);
            if (fn.children.size() != 2u || !fn.children[0] || !fn.children[1]) return false;
            if (CseSignedIntWidthRank(fn.return_type.id()) == 0) return false;
            AffineRef lhs, rhs;
            if (!parse_affine(*fn.children[0], proj_level, lhs, depth + 1) ||
                !parse_affine(*fn.children[1], proj_level, rhs, depth + 1)) {
                return false;
            }
            const bool is_add = (lname == "+" || lname == "add");
            const bool is_sub = (lname == "-" || lname == "subtract");
            const bool is_mul = (lname == "*" || lname == "multiply");
            if (!is_add && !is_sub && !is_mul) return false;

            if (is_add || is_sub) {
                if (lhs.has_col && rhs.has_col) return false;
                if (!lhs.has_col && !rhs.has_col) return false;
                if (lhs.has_col) {
                    if (!CseIsSignedFixedInt(lhs.col.col_type)) return false;
                    int64_t new_off = 0LL;
                    if (is_add) {
                        if (!TryAddOperator::Operation(lhs.offset, rhs.offset, new_off)) return false;
                    } else {
                        if (!TrySubtractOperator::Operation(lhs.offset, rhs.offset, new_off))
                            return false;
                    }
                    out = lhs;
                    out.offset = new_off;
                    out.has_arith = true;
                    out.narrowest_arith_type =
                        update_narrowest(lhs.narrowest_arith_type, fn.return_type.id());
                    return true;
                } else {
                    if (!CseIsSignedFixedInt(rhs.col.col_type)) return false;
                    int64_t new_scale = rhs.scale;
                    int64_t new_off = 0LL;
                    if (is_add) {
                        if (!TryAddOperator::Operation(lhs.offset, rhs.offset, new_off)) return false;
                    } else {
                        if (!TryMultiplyOperator::Operation(rhs.scale, static_cast<int64_t>(-1),
                                                            new_scale) ||
                            !TrySubtractOperator::Operation(lhs.offset, rhs.offset, new_off)) {
                            return false;
                        }
                    }
                    out = rhs;
                    out.scale = new_scale;
                    out.offset = new_off;
                    out.has_arith = true;
                    out.narrowest_arith_type =
                        update_narrowest(rhs.narrowest_arith_type, fn.return_type.id());
                    return true;
                }
            } else {
                // Multiplication: exactly one side is constant, the other is affine over a column.
                if (lhs.has_col == rhs.has_col) return false;
                const AffineRef &col_side = lhs.has_col ? lhs : rhs;
                const int64_t mul_c = lhs.has_col ? rhs.offset : lhs.offset;
                if (!CseIsSignedFixedInt(col_side.col.col_type)) return false;
                int64_t new_scale = 0LL;
                int64_t new_off = 0LL;
                if (!TryMultiplyOperator::Operation(col_side.scale, mul_c, new_scale) ||
                    !TryMultiplyOperator::Operation(col_side.offset, mul_c, new_off)) {
                    return false;
                }
                out = col_side;
                out.scale = new_scale;
                out.offset = new_off;
                out.has_arith = true;
                out.narrowest_arith_type =
                    update_narrowest(col_side.narrowest_arith_type, fn.return_type.id());
                return true;
            }
        }
        return false;
    };

    // Parse filters from SEQ_SCAN table_filters and any stacked FILTER nodes.
    std::vector<tqex_gpu_store::TqexGpuMultiAggFilter> ma_filters;
    std::vector<GpuFixedCompColSpec> req_cols;
    std::unordered_map<uint32_t, bool> req_seen;
    auto add_req_col = [&](const StorageIndex &si, const LogicalType &lt) {
        const uint32_t cidx = static_cast<uint32_t>(si.GetPrimaryIndex());
        if (req_seen.find(cidx) == req_seen.end()) {
            req_seen[cidx] = true;
            req_cols.push_back(GpuFixedCompColSpec(si, lt));
        }
    };

    if (scan_node.table_filters && !scan_node.table_filters->filters.empty()) {
        for (auto it = scan_node.table_filters->filters.begin();
             it != scan_node.table_filters->filters.end(); ++it) {
            if (!it->second) continue;
            const idx_t tf_slot = it->first;
            if (tf_slot >= scan_node.column_ids.size() ||
                scan_node.column_ids[tf_slot].IsVirtualColumn()) {
                return false;
            }
            StorageIndex fsi;
            uint32_t fcidx = 0u;
            LogicalType ftype;
            if (!resolve_scan_col(scan_node.column_ids[tf_slot], fsi, fcidx, ftype)) {
                return false;
            }
            const size_t prev_filters = ma_filters.size();
            if (!CseExtractTableFilter(*it->second, fcidx, ftype, ma_filters, 0)) {
                return false;
            }
            if (ma_filters.size() > prev_filters) {
                add_req_col(fsi, ftype);
            }
        }
    }

    std::function<bool(const Expression &, size_t, int)> parse_filter_expr =
        [&](const Expression &e, size_t proj_level, int depth) -> bool {
        if (depth > 8) return false;
        const ExpressionClass cls = e.GetExpressionClass();
        if (cls == ExpressionClass::BOUND_CONJUNCTION) {
            const auto &conj = e.Cast<BoundConjunctionExpression>();
            if (conj.type != ExpressionType::CONJUNCTION_AND) return false;
            for (size_t i = 0u; i < conj.children.size(); ++i) {
                if (!conj.children[i] ||
                    !parse_filter_expr(*conj.children[i], proj_level, depth + 1)) {
                    return false;
                }
            }
            return true;
        }
        if (cls == ExpressionClass::BOUND_OPERATOR) {
            const auto &op = e.Cast<BoundOperatorExpression>();
            if ((op.type == ExpressionType::OPERATOR_IS_NULL ||
                 op.type == ExpressionType::OPERATOR_IS_NOT_NULL) &&
                op.children.size() == 1u && op.children[0]) {
                AffineRef ar;
                if (!parse_affine(*op.children[0], proj_level, ar, 0) || !ar.has_col ||
                    ar.has_arith) {
                    return false;
                }
                tqex_gpu_store::TqexGpuMultiAggFilter f;
                f.col_id = ar.col.cidx;
                f.pred_op = (op.type == ExpressionType::OPERATOR_IS_NULL)
                                ? tqex_gpu_store::MA_PRED_IS_NULL
                                : tqex_gpu_store::MA_PRED_IS_NOT_NULL;
                f.val = 0LL;
                ma_filters.push_back(f);
                add_req_col(ar.col.si, ar.col.col_type);
                return true;
            }
            return false;
        }
        if (cls == ExpressionClass::BOUND_COMPARISON) {
            const auto &cmp = e.Cast<BoundComparisonExpression>();
            if (!cmp.left || !cmp.right) return false;
            AffineRef lr, rr;
            if (!parse_affine(*cmp.left, proj_level, lr, 0) ||
                !parse_affine(*cmp.right, proj_level, rr, 0)) {
                return false;
            }
            if (lr.has_col == rr.has_col) return false;
            const bool col_on_left = lr.has_col;
            const AffineRef &col_r = col_on_left ? lr : rr;
            const int64_t cv = col_on_left ? rr.offset : lr.offset;
            if (col_r.has_arith || col_r.scale != 1LL || col_r.offset != 0LL) return false;
            ExpressionType et = cmp.type;
            if (!col_on_left) {
                switch (et) {
                case ExpressionType::COMPARE_LESSTHAN: et = ExpressionType::COMPARE_GREATERTHAN; break;
                case ExpressionType::COMPARE_LESSTHANOREQUALTO: et = ExpressionType::COMPARE_GREATERTHANOREQUALTO; break;
                case ExpressionType::COMPARE_GREATERTHAN: et = ExpressionType::COMPARE_LESSTHAN; break;
                case ExpressionType::COMPARE_GREATERTHANOREQUALTO: et = ExpressionType::COMPARE_LESSTHANOREQUALTO; break;
                default: break;
                }
            }
            int32_t op = -1;
            switch (et) {
            case ExpressionType::COMPARE_EQUAL: op = tqex_gpu_store::MA_PRED_EQ; break;
            case ExpressionType::COMPARE_NOTEQUAL: op = tqex_gpu_store::MA_PRED_NE; break;
            case ExpressionType::COMPARE_LESSTHAN: op = tqex_gpu_store::MA_PRED_LT; break;
            case ExpressionType::COMPARE_LESSTHANOREQUALTO: op = tqex_gpu_store::MA_PRED_LE; break;
            case ExpressionType::COMPARE_GREATERTHAN: op = tqex_gpu_store::MA_PRED_GT; break;
            case ExpressionType::COMPARE_GREATERTHANOREQUALTO: op = tqex_gpu_store::MA_PRED_GE; break;
            default: return false;
            }
            tqex_gpu_store::TqexGpuMultiAggFilter f;
            f.col_id = col_r.col.cidx;
            f.pred_op = op;
            f.val = cv;
            ma_filters.push_back(f);
            add_req_col(col_r.col.si, col_r.col.col_type);
            return true;
        }
        return false;
    };

    for (size_t fi = 0u; fi < filter_nodes.size(); ++fi) {
        const TcrExecNode *fn = filter_nodes[fi].first;
        const size_t flvl = filter_nodes[fi].second;
        for (size_t ei = 0u; ei < fn->expressions.size(); ++ei) {
            if (!fn->expressions[ei] || !parse_filter_expr(*fn->expressions[ei], flvl, 0)) {
                return false;
            }
        }
    }
    if (static_cast<int32_t>(ma_filters.size()) > tqex_gpu_store::TQEX_GPU_MULTI_AGG_MAX_FILTERS) {
        return false;
    }

    // Parse all N ungrouped aggregates and deduplicate by distinct base column.
    enum CseAggKind { CSE_COUNT_STAR, CSE_COUNT_VAL, CSE_SUM, CSE_AVG, CSE_MIN, CSE_MAX };
    struct CseOutAgg {
        CseAggKind kind;
        size_t base_col_slot;
        int64_t scale;
        int64_t offset;
        LogicalType return_type;
        LogicalTypeId narrowest_arith_type;
        bool check_arith_overflow;
        CseOutAgg()
            : kind(CSE_COUNT_STAR),
              base_col_slot(0u),
              scale(1LL),
              offset(0LL),
              narrowest_arith_type(LogicalTypeId::HUGEINT),
              check_arith_overflow(false) {}
    };
    struct CseBaseColState {
        ScanColTarget col;
        bool need_sum_cnt;
        bool need_min;
        bool need_max;
        hugeint_t sum128;
        int64_t count;
        int64_t min_val;
        int64_t max_val;
        CseBaseColState()
            : need_sum_cnt(false),
              need_min(false),
              need_max(false),
              sum128(0),
              count(0LL),
              min_val(0LL),
              max_val(0LL) {}
    };

    std::vector<CseOutAgg> out_aggs;
    out_aggs.reserve(node.expressions.size());
    std::vector<CseBaseColState> base_cols;
    std::unordered_map<uint32_t, size_t> cidx_to_base;
    bool need_count_star = false;

    auto get_base_slot = [&](const ScanColTarget &t) -> size_t {
        auto it = cidx_to_base.find(t.cidx);
        if (it != cidx_to_base.end()) return it->second;
        const size_t slot = base_cols.size();
        CseBaseColState bs;
        bs.col = t;
        base_cols.push_back(bs);
        cidx_to_base[t.cidx] = slot;
        add_req_col(t.si, t.col_type);
        return slot;
    };

    for (size_t a = 0u; a < node.expressions.size(); ++a) {
        if (!node.expressions[a] ||
            node.expressions[a]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) {
            return false;
        }
        const BoundAggregateExpression &agg = node.expressions[a]->Cast<BoundAggregateExpression>();
        if (agg.IsDistinct() || agg.filter || (agg.order_bys && !agg.order_bys->orders.empty())) {
            return false;
        }
        const std::string lname = StringUtil::Lower(agg.function.name);
        CseOutAgg oa;
        oa.return_type = agg.return_type;
        if (lname == "count_star" || (lname == "count" && agg.children.empty())) {
            if (agg.return_type.id() != LogicalTypeId::BIGINT) return false;
            oa.kind = CSE_COUNT_STAR;
            need_count_star = true;
            out_aggs.push_back(oa);
            continue;
        }
        if (agg.children.size() != 1u || !agg.children[0]) return false;
        AffineRef ar;
        if (!parse_affine(*agg.children[0], 0u, ar, 0) || !ar.has_col) return false;

        const size_t bslot = get_base_slot(ar.col);
        oa.base_col_slot = bslot;
        oa.scale = ar.scale;
        oa.offset = ar.offset;
        oa.narrowest_arith_type = ar.narrowest_arith_type;
        oa.check_arith_overflow = ar.has_arith;

        if (lname == "count") {
            if (agg.return_type.id() != LogicalTypeId::BIGINT) return false;
            oa.kind = CSE_COUNT_VAL;
            base_cols[bslot].need_sum_cnt = true;
        } else if (lname == "sum" || lname == "sum_no_overflow") {
            if (!CseIsSignedFixedInt(ar.col.col_type) ||
                (agg.return_type.id() != LogicalTypeId::HUGEINT &&
                 agg.return_type.id() != LogicalTypeId::BIGINT)) {
                return false;
            }
            oa.kind = CSE_SUM;
            base_cols[bslot].need_sum_cnt = true;
        } else if (lname == "avg") {
            if (!CseIsSignedFixedInt(ar.col.col_type) ||
                agg.return_type.id() != LogicalTypeId::DOUBLE) {
                return false;
            }
            oa.kind = CSE_AVG;
            base_cols[bslot].need_sum_cnt = true;
        } else if (lname == "min" || lname == "max") {
            if (ar.scale != 1LL) return false;
            if (ar.offset != 0LL && !CseIsSignedFixedInt(ar.col.col_type)) return false;
            if (!CseIsFilterFixedType(agg.return_type)) return false;
            oa.kind = (lname == "min") ? CSE_MIN : CSE_MAX;
            if (oa.kind == CSE_MIN) base_cols[bslot].need_min = true;
            else base_cols[bslot].need_max = true;
        } else {
            return false;
        }
        if (oa.check_arith_overflow) {
            base_cols[bslot].need_min = true;
            base_cols[bslot].need_max = true;
        }
        out_aggs.push_back(oa);
    }

    if (base_cols.empty() && !need_count_star) {
        return false;
    }
    // Only dispatch here when at least one base column or filter is resident/loadable; avoid
    // interfering with pure COUNT(*) (handled by TryTzdbMetadataCountStar or standard scan).
    if (req_cols.empty()) {
        return false;
    }

    if (tz_direct) {
        for (size_t i = 0u; i < req_cols.size(); ++i) {
            if (!EnsureGpuTzdbFixedCompColumn(
                    *tz_direct, th, static_cast<uint32_t>(req_cols[i].col_idx.GetPrimaryIndex()),
                    store)) {
                return false;
            }
        }
    } else if (req_cols.size() == 1u) {
        if (!EnsureGpuFixedCompColumn(state.exec_ctx.client, *dt_ptr, th, total_rows,
                                      req_cols[0].col_idx, req_cols[0].col_type, store)) {
            return false;
        }
    } else {
        if (!EnsureGpuFixedCompColumns(state.exec_ctx.client, *dt_ptr, th, total_rows, req_cols,
                                       store)) {
            return false;
        }
    }

    // Build deduplicated GPU aggregate specs (at most 3 slots per distinct base column instead of N).
    struct GpuAggJob {
        tqex_gpu_store::TqexGpuMultiAggSpec spec;
        int kind_tag; // 0=count_star, 1=sum_cnt, 2=min, 3=max
        size_t base_slot;
    };
    std::vector<GpuAggJob> gpu_jobs;
    if (need_count_star) {
        GpuAggJob j;
        std::memset(&j.spec, 0, sizeof(j.spec));
        j.spec.kind = tqex_gpu_store::MA_AGG_COUNT_STAR;
        j.spec.col_id = tqex_gpu_store::kNoCol;
        j.kind_tag = 0;
        j.base_slot = 0u;
        gpu_jobs.push_back(j);
    }
    for (size_t b = 0u; b < base_cols.size(); ++b) {
        if (base_cols[b].need_sum_cnt) {
            GpuAggJob j;
            std::memset(&j.spec, 0, sizeof(j.spec));
            j.spec.kind = CseIsSignedFixedInt(base_cols[b].col.col_type)
                              ? tqex_gpu_store::MA_AGG_SUM_I64
                              : tqex_gpu_store::MA_AGG_COUNT_NONNULL;
            j.spec.col_id = base_cols[b].col.cidx;
            j.kind_tag = 1;
            j.base_slot = b;
            gpu_jobs.push_back(j);
        }
        if (base_cols[b].need_min) {
            GpuAggJob j;
            std::memset(&j.spec, 0, sizeof(j.spec));
            j.spec.kind = tqex_gpu_store::MA_AGG_MIN_I64;
            j.spec.col_id = base_cols[b].col.cidx;
            j.spec.aux_op = tqex_gpu_store::MA_KEY_IDENTITY;
            j.kind_tag = 2;
            j.base_slot = b;
            gpu_jobs.push_back(j);
        }
        if (base_cols[b].need_max) {
            GpuAggJob j;
            std::memset(&j.spec, 0, sizeof(j.spec));
            j.spec.kind = tqex_gpu_store::MA_AGG_MAX_I64;
            j.spec.col_id = base_cols[b].col.cidx;
            j.spec.aux_op = tqex_gpu_store::MA_KEY_IDENTITY;
            j.kind_tag = 3;
            j.base_slot = b;
            gpu_jobs.push_back(j);
        }
    }

    int64_t matched_rows = 0LL;
    static const size_t kMaxBatchAggs =
        static_cast<size_t>(tqex_gpu_store::TQEX_GPU_MULTI_AGG_MAX_AGGS);
    for (size_t off = 0u; off < gpu_jobs.size(); off += kMaxBatchAggs) {
        const size_t bn = std::min<size_t>(kMaxBatchAggs, gpu_jobs.size() - off);
        tqex_gpu_store::TqexGpuMultiAggSpec batch_specs[tqex_gpu_store::TQEX_GPU_MULTI_AGG_MAX_AGGS];
        uint64_t out_lo[tqex_gpu_store::TQEX_GPU_MULTI_AGG_MAX_AGGS] = {0};
        int64_t out_hi[tqex_gpu_store::TQEX_GPU_MULTI_AGG_MAX_AGGS] = {0};
        int64_t out_cnt[tqex_gpu_store::TQEX_GPU_MULTI_AGG_MAX_AGGS] = {0};
        for (size_t i = 0u; i < bn; ++i) {
            batch_specs[i] = gpu_jobs[off + i].spec;
        }
        int out_groups = 0;
        const int rc = store->res_grouped_fixed_multi_agg(
            th, total_rows, ma_filters.empty() ? nullptr : ma_filters.data(),
            static_cast<int>(ma_filters.size()), nullptr, 0, batch_specs, static_cast<int>(bn),
            nullptr, nullptr, out_lo, out_hi, out_cnt, 1, &out_groups);
        if (rc != 0 || out_groups != 1) {
            return false;
        }
        state.RecordKernelLaunch(1ULL);
        for (size_t i = 0u; i < bn; ++i) {
            const GpuAggJob &j = gpu_jobs[off + i];
            if (j.kind_tag == 0) {
                matched_rows = out_cnt[i];
            } else if (j.kind_tag == 1) {
                base_cols[j.base_slot].sum128.lower = out_lo[i];
                base_cols[j.base_slot].sum128.upper = out_hi[i];
                base_cols[j.base_slot].count = out_cnt[i];
            } else if (j.kind_tag == 2) {
                int64_t mv = 0LL;
                std::memcpy(&mv, &out_lo[i], sizeof(int64_t));
                base_cols[j.base_slot].min_val = mv;
                if (!base_cols[j.base_slot].need_sum_cnt) {
                    base_cols[j.base_slot].count = out_cnt[i];
                }
            } else if (j.kind_tag == 3) {
                int64_t xv = 0LL;
                std::memcpy(&xv, &out_lo[i], sizeof(int64_t));
                base_cols[j.base_slot].max_val = xv;
                if (!base_cols[j.base_slot].need_sum_cnt) {
                    base_cols[j.base_slot].count = out_cnt[i];
                }
            }
        }
    }

    // Derive all N SQL aggregate outputs in exact 128-bit arithmetic with strict overflow & NULL
    // verification.
    vector<Value> final_vals;
    final_vals.reserve(out_aggs.size());
    for (size_t a = 0u; a < out_aggs.size(); ++a) {
        const CseOutAgg &oa = out_aggs[a];
        if (oa.kind == CSE_COUNT_STAR) {
            final_vals.push_back(Value::BIGINT(matched_rows));
            continue;
        }
        const CseBaseColState &bs = base_cols[oa.base_col_slot];
        if (bs.count > 0LL && oa.check_arith_overflow) {
            hugeint_t lo_v, hi_v;
            if (!Hugeint::TryMultiply(Hugeint::Convert(oa.scale), Hugeint::Convert(bs.min_val),
                                      lo_v) ||
                !Hugeint::TryAddInPlace(lo_v, Hugeint::Convert(oa.offset)) ||
                !Hugeint::TryMultiply(Hugeint::Convert(oa.scale), Hugeint::Convert(bs.max_val),
                                      hi_v) ||
                !Hugeint::TryAddInPlace(hi_v, Hugeint::Convert(oa.offset)) ||
                !CseValueFitsSignedType(lo_v, oa.narrowest_arith_type) ||
                !CseValueFitsSignedType(hi_v, oa.narrowest_arith_type)) {
                return false;
            }
        }

        if (oa.kind == CSE_COUNT_VAL) {
            final_vals.push_back(Value::BIGINT(bs.count));
            continue;
        }
        if (bs.count == 0LL) {
            final_vals.push_back(Value(oa.return_type));
            continue;
        }
        if (oa.kind == CSE_SUM || oa.kind == CSE_AVG) {
            hugeint_t scaled_sum;
            hugeint_t off_term;
            if (!Hugeint::TryMultiply(Hugeint::Convert(oa.scale), bs.sum128, scaled_sum) ||
                !Hugeint::TryMultiply(Hugeint::Convert(oa.offset), Hugeint::Convert(bs.count),
                                      off_term) ||
                !Hugeint::TryAddInPlace(scaled_sum, off_term)) {
                return false;
            }
            if (oa.kind == CSE_SUM) {
                if (oa.return_type.id() == LogicalTypeId::BIGINT) {
                    int64_t v64 = 0LL;
                    if (!Hugeint::TryCast<int64_t>(scaled_sum, v64)) {
                        return false;
                    }
                    final_vals.push_back(Value::BIGINT(v64));
                } else {
                    final_vals.push_back(Value::HUGEINT(scaled_sum));
                }
            } else {
                const double avg_v =
                    Hugeint::Cast<double>(scaled_sum) / static_cast<double>(bs.count);
                final_vals.push_back(Value::DOUBLE(avg_v));
            }
        } else {
            const int64_t raw_ext = (oa.kind == CSE_MIN) ? bs.min_val : bs.max_val;
            int64_t shifted = raw_ext;
            if (oa.offset != 0LL && !TryAddOperator::Operation(raw_ext, oa.offset, shifted)) {
                return false;
            }
            switch (oa.return_type.id()) {
            case LogicalTypeId::TINYINT:
                final_vals.push_back(Value::TINYINT(NumericCast<int8_t>(shifted)));
                break;
            case LogicalTypeId::SMALLINT:
                final_vals.push_back(Value::SMALLINT(NumericCast<int16_t>(shifted)));
                break;
            case LogicalTypeId::INTEGER:
                final_vals.push_back(Value::INTEGER(NumericCast<int32_t>(shifted)));
                break;
            case LogicalTypeId::BIGINT:
                final_vals.push_back(Value::BIGINT(shifted));
                break;
            case LogicalTypeId::DATE:
                final_vals.push_back(Value::DATE(date_t(NumericCast<int32_t>(shifted))));
                break;
            case LogicalTypeId::TIMESTAMP:
                final_vals.push_back(Value::TIMESTAMP(timestamp_t(shifted)));
                break;
            case LogicalTypeId::TIMESTAMP_TZ:
                final_vals.push_back(Value::TIMESTAMPTZ(timestamp_tz_t(shifted)));
                break;
            default:
                return false;
            }
        }
    }

    if (tz_direct) {
        SetStorageBackend("tzdb");
        SetStorageIoTransport(IoTransportKindToName(tz_direct->transport_kind()));
    }
    state.RecordVariant("agg.a0_tree_rle", "ungrouped_fixed_aggregate");
    shared_ptr<ColumnDataCollection> one_row =
        make_shared_ptr<ColumnDataCollection>(state.exec_ctx.client, node.output_types);
    DataChunk ch;
    ch.Initialize(Allocator::Get(state.exec_ctx.client), node.output_types);
    ch.SetCardinality(1u);
    for (size_t a = 0u; a < final_vals.size(); ++a) {
        ch.SetValue(a, 0u, final_vals[a]);
    }
    one_row->Append(ch);
    out_table = MakeHostBackedTcrTable(state, one_row, node.output_bindings);
    return true;
}

bool RewriteColRefToRef0InPlace(unique_ptr<Expression> &expr_ptr,
                                const std::unordered_set<uint64_t> &allowed_bindings,
                                const LogicalType &col_type) {
    if (!expr_ptr) {
        return false;
    }
    const ExpressionClass cls = expr_ptr->GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COLUMN_REF) {
        const BoundColumnRefExpression &cr = expr_ptr->Cast<BoundColumnRefExpression>();
        if (cr.depth != 0 || allowed_bindings.find(PackBindingKey(cr.binding)) == allowed_bindings.end()) {
            return false;
        }
        expr_ptr = make_uniq<BoundReferenceExpression>(col_type, 0);
        return true;
    }
    if (cls == ExpressionClass::BOUND_REF) {
        return false;
    }
    if (cls == ExpressionClass::BOUND_SUBQUERY || cls == ExpressionClass::BOUND_LAMBDA ||
        cls == ExpressionClass::BOUND_LAMBDA_REF || cls == ExpressionClass::BOUND_PARAMETER) {
        return false;
    }
    bool ok = true;
    ExpressionIterator::EnumerateChildren(*expr_ptr, [&](unique_ptr<Expression> &child) {
        if (ok && child && !RewriteColRefToRef0InPlace(child, allowed_bindings, col_type)) {
            ok = false;
        }
    });
    return ok;
}

bool IsDirectRef0(const Expression &expr) {
    return expr.GetExpressionClass() == ExpressionClass::BOUND_REF &&
           expr.Cast<BoundReferenceExpression>().index == 0;
}

bool IsConstEmptyVarchar(const Expression &expr) {
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) {
        return false;
    }
    const BoundConstantExpression &ce = expr.Cast<BoundConstantExpression>();
    return !ce.value.IsNull() && ce.value.type().id() == LogicalTypeId::VARCHAR &&
           StringValue::Get(ce.value).empty();
}

struct SingleVarcharS1FilterInfo {
    bool has_col;
    StoreColSpec col_spec;
    bool has_neq_empty;
    bool has_s1_pred;
    LoweredStringOp s1_op;

    SingleVarcharS1FilterInfo() : has_col(false), has_neq_empty(false), has_s1_pred(false) {}
};

// Inspects all scan table_filters, scan residual expressions, and optional stacked FILTER
// expressions. Succeeds iff every predicate references ONLY one VARCHAR base column (matching
// `required_cidx_or_null` if provided) and decomposes into optional `col <> ''` and/or at most
// one S1 string predicate (LIKE/ILIKE/CONTAINS/PREFIX/SUFFIX/EQ/NEQ/LT/LE/GT/GE).
bool TryExtractSingleVarcharS1Filter(const StoreScanSource &src, const TcrExecNode &scan_node,
                                     const TcrExecNode *mid_filter_or_null,
                                     const std::vector<StoreColSpec> &scan_out_specs,
                                     const StoreColSpec *required_col_or_null,
                                     bool allow_order_ops,
                                     SingleVarcharS1FilterInfo &out) {
    out = SingleVarcharS1FilterInfo();
    if (required_col_or_null != nullptr) {
        if (!required_col_or_null->is_varchar || required_col_or_null->is_row_id) {
            return false;
        }
        out.has_col = true;
        out.col_spec = *required_col_or_null;
    }

    auto bind_col = [&](const StoreColSpec &sp) -> bool {
        if (!sp.is_varchar || sp.is_row_id) {
            return false;
        }
        if (!out.has_col) {
            out.has_col = true;
            out.col_spec = sp;
            return true;
        }
        return out.col_spec.cidx == sp.cidx;
    };

    const bool pushdown_proj = scan_node.table_function.projection_pushdown;
    vector<unique_ptr<Expression>> raw_preds;

    // 1. Pushed TableFilterSet
    if (scan_node.table_filters && !scan_node.table_filters->filters.empty()) {
        for (auto it = scan_node.table_filters->filters.begin();
             it != scan_node.table_filters->filters.end(); ++it) {
            if (!it->second || IsTableFilterNoOpOptional(*it->second, 0)) {
                continue;
            }
            if (!IsTableFilterGpuExprSafe(*it->second, 0)) {
                return false;
            }
            const idx_t rel_col = it->first;
            if (rel_col >= scan_node.column_ids.size()) {
                return false;
            }
            StoreColSpec sp;
            if (!TryResolveStoreColSpec(src, scan_node.column_ids[rel_col], sp) || !bind_col(sp)) {
                return false;
            }
            unique_ptr<Expression> ref0 = make_uniq<BoundReferenceExpression>(sp.logical_type, 0);
            bool tf_noop = false;
            unique_ptr<Expression> fexpr =
                TableFilterToGpuExpression(*it->second, *ref0, 0, tf_noop);
            if (tf_noop) {
                continue;
            }
            if (!fexpr) {
                return false;
            }
            raw_preds.push_back(std::move(fexpr));
        }
    }

    // 2. Scan residual expressions (BoundReferenceExpression -> scan output)
    if (!scan_node.expressions.empty()) {
        std::unordered_set<uint64_t> dummy_b;
        std::unordered_set<idx_t> ref_idxs;
        bool bad = false;
        for (size_t i = 0u; i < scan_node.expressions.size(); ++i) {
            if (!scan_node.expressions[i] ||
                !CollectExprRefsRecursive(*scan_node.expressions[i], dummy_b, ref_idxs, bad) ||
                bad || !dummy_b.empty()) {
                return false;
            }
        }
        std::unordered_map<idx_t, idx_t> remap_to_0;
        for (std::unordered_set<idx_t>::const_iterator it = ref_idxs.begin(); it != ref_idxs.end();
             ++it) {
            const idx_t scan_out_col = *it;
            StoreColSpec sp;
            if (!pushdown_proj) {
                if (!TryResolveStoreColByPrimaryIdx(src, scan_out_col, sp)) {
                    return false;
                }
            } else if (!scan_node.projection_ids.empty()) {
                if (scan_out_col >= scan_node.projection_ids.size()) {
                    return false;
                }
                const idx_t rel_col = scan_node.projection_ids[scan_out_col];
                if (rel_col >= scan_node.column_ids.size() ||
                    !TryResolveStoreColSpec(src, scan_node.column_ids[rel_col], sp)) {
                    return false;
                }
            } else {
                if (scan_out_col >= scan_node.column_ids.size() ||
                    !TryResolveStoreColSpec(src, scan_node.column_ids[scan_out_col], sp)) {
                    return false;
                }
            }
            if (!bind_col(sp)) {
                return false;
            }
            remap_to_0[scan_out_col] = 0;
        }
        for (size_t i = 0u; i < scan_node.expressions.size(); ++i) {
            unique_ptr<Expression> cp = scan_node.expressions[i]->Copy();
            if (!RemapBoundRefsInPlace(*cp, remap_to_0)) {
                return false;
            }
            raw_preds.push_back(std::move(cp));
        }
    }

    // 3. Optional stacked FILTER node expressions (BoundColumnRefExpression -> scan_node.output_bindings)
    if (mid_filter_or_null != nullptr && !mid_filter_or_null->expressions.empty()) {
        std::unordered_map<uint64_t, size_t> scan_bind_to_out;
        for (size_t i = 0u; i < scan_node.output_bindings.size() && i < scan_out_specs.size(); ++i) {
            scan_bind_to_out[PackBindingKey(scan_node.output_bindings[i])] = i;
        }
        std::unordered_set<uint64_t> extra_binds;
        std::unordered_set<idx_t> extra_refs;
        bool bad = false;
        for (size_t i = 0u; i < mid_filter_or_null->expressions.size(); ++i) {
            if (!mid_filter_or_null->expressions[i] ||
                !CollectExprRefsRecursive(*mid_filter_or_null->expressions[i], extra_binds,
                                          extra_refs, bad) ||
                bad || !extra_refs.empty()) {
                return false;
            }
        }
        for (std::unordered_set<uint64_t>::const_iterator it = extra_binds.begin();
             it != extra_binds.end(); ++it) {
            std::unordered_map<uint64_t, size_t>::const_iterator oit = scan_bind_to_out.find(*it);
            if (oit == scan_bind_to_out.end() || !bind_col(scan_out_specs[oit->second])) {
                return false;
            }
        }
        if (!out.has_col) {
            return false;
        }
        for (size_t i = 0u; i < mid_filter_or_null->expressions.size(); ++i) {
            unique_ptr<Expression> cp = mid_filter_or_null->expressions[i]->Copy();
            if (!RewriteColRefToRef0InPlace(cp, extra_binds, out.col_spec.logical_type)) {
                return false;
            }
            raw_preds.push_back(std::move(cp));
        }
    }

    if (raw_preds.empty()) {
        return true;
    }
    if (!out.has_col) {
        return false;
    }

    CheckNonBinaryCollationInTypeOrThrow(out.col_spec.logical_type);
    std::vector<const Expression *> flat;
    flat.reserve(raw_preds.size());
    for (size_t i = 0u; i < raw_preds.size(); ++i) {
        if (raw_preds[i]) {
            FlattenAndExprsForPrune(*raw_preds[i], flat);
        }
    }

    bool saw_is_not_null = false;
    for (size_t i = 0u; i < flat.size(); ++i) {
        const Expression *e = flat[i];
        if (!e || e->IsVolatile() || e->HasSubquery() || ExprContainsErrorFunction(*e)) {
            return false;
        }
        CheckNonBinaryCollationOrThrow(*e);

        if (e->GetExpressionClass() == ExpressionClass::BOUND_OPERATOR &&
            e->GetExpressionType() == ExpressionType::OPERATOR_IS_NOT_NULL) {
            const BoundOperatorExpression &op = e->Cast<BoundOperatorExpression>();
            if (op.children.size() == 1u && op.children[0] && IsDirectRef0(*op.children[0])) {
                saw_is_not_null = true;
                continue;
            }
            return false;
        }

        if (e->GetExpressionClass() == ExpressionClass::BOUND_COMPARISON &&
            e->GetExpressionType() == ExpressionType::COMPARE_NOTEQUAL) {
            const BoundComparisonExpression &cmp = e->Cast<BoundComparisonExpression>();
            if (cmp.left && cmp.right &&
                ((IsDirectRef0(*cmp.left) && IsConstEmptyVarchar(*cmp.right)) ||
                 (IsDirectRef0(*cmp.right) && IsConstEmptyVarchar(*cmp.left)))) {
                out.has_neq_empty = true;
                continue;
            }
        }

        if (out.has_s1_pred) {
            return false;
        }
        ExprLoweringOptions opts;
        opts.site = ExprLoweringSite::WHERE_FILTER;
        opts.is_compressed_storage = true;
        opts.external_input_types.push_back(out.col_spec.logical_type);
        LoweredExprProgram lowered = ExprProgramLowerer::LowerExpression(*e, opts);
        if (!lowered.ok) {
            if (lowered.fail_code == static_cast<int32_t>(TQEX_EXPR_ERR_NON_BINARY_COLLATION)) {
                MapExprEngineStatusToDuckDBException(lowered.fail_code, "s1_local_dict_filter");
            }
            return false;
        }
        if (lowered.inputs.size() != 1u || lowered.string_ops.size() != 1u ||
            lowered.program.num_instructions != 1u ||
            lowered.program.instructions[0].opcode != TQEX_EOP_STRING_PRED_REF) {
            return false;
        }
        const LoweredStringOp &sop = lowered.string_ops[0];
        const bool is_basic_pred =
            (sop.op_kind == TQEX_STR_OP_EQ || sop.op_kind == TQEX_STR_OP_NEQ ||
             sop.op_kind == TQEX_STR_OP_CONTAINS || sop.op_kind == TQEX_STR_OP_PREFIX ||
             sop.op_kind == TQEX_STR_OP_SUFFIX ||
             sop.op_kind == TQEX_STR_OP_LIKE_MULTI_PERCENT);
        const bool is_order_pred =
            (sop.op_kind == TQEX_STR_OP_LT || sop.op_kind == TQEX_STR_OP_LE ||
             sop.op_kind == TQEX_STR_OP_GT || sop.op_kind == TQEX_STR_OP_GE);
        if (!is_basic_pred && !(allow_order_ops && is_order_pred)) {
            return false;
        }
        out.has_s1_pred = true;
        out.s1_op = sop;
    }

    if (saw_is_not_null && !out.has_neq_empty && !out.has_s1_pred) {
        return false;
    }
    return true;
}

// Fast GPU ungrouped COUNT(*) directly over filtered GpuColumnStore scans: evaluates only the
// filter predicate(s) into a BOOL mask and reduces true bits via A0 without allocating a
// row-index buffer or gathering/copying any unused payload/VARCHAR column.
bool TryStoreFilteredCountStar(TcrExecRuntimeState &state, const TcrExecNode &node,
                               TcrDeviceTable &out_table) {
    if (!state.forced_variant.empty() && state.forced_variant != "agg.a0_tree_rle") {
        return false;
    }
    if (!node.groups.empty() || node.expressions.empty() ||
        node.output_types.size() != node.expressions.size() ||
        node.output_bindings.size() != node.expressions.size() ||
        node.children.size() != 1u || !node.children[0]) {
        return false;
    }
    for (size_t a = 0u; a < node.expressions.size(); ++a) {
        if (!node.expressions[a] ||
            node.expressions[a]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) {
            return false;
        }
        const BoundAggregateExpression &agg =
            node.expressions[a]->Cast<BoundAggregateExpression>();
        const std::string lname = StringUtil::Lower(agg.function.name);
        if (agg.IsDistinct() || agg.filter || (agg.order_bys && !agg.order_bys->orders.empty()) ||
            !(lname == "count_star" || (lname == "count" && agg.children.empty())) ||
            agg.return_type.id() != LogicalTypeId::BIGINT) {
            return false;
        }
    }

    // Peel only pure pass-through/constant PROJECTION layers (never throw-capable expressions).
    const TcrExecNode *cur = node.children[0].get();
    while (cur != nullptr && cur->kind == TcrExecNodeKind::PROJECTION) {
        if (cur->children.size() != 1u || !cur->children[0]) {
            return false;
        }
        for (size_t i = 0u; i < cur->expressions.size(); ++i) {
            if (!cur->expressions[i]) {
                return false;
            }
            const ExpressionClass cls = cur->expressions[i]->GetExpressionClass();
            if (cls != ExpressionClass::BOUND_COLUMN_REF && cls != ExpressionClass::BOUND_REF &&
                cls != ExpressionClass::BOUND_CONSTANT) {
                return false;
            }
        }
        cur = cur->children[0].get();
    }

    const TcrExecNode *mid_filter = nullptr;
    const TcrExecNode *scan_node = nullptr;
    if (cur && cur->kind == TcrExecNodeKind::SEQ_SCAN) {
        scan_node = cur;
    } else if (cur && cur->kind == TcrExecNodeKind::FILTER && cur->children.size() == 1u &&
               cur->children[0] && cur->children[0]->kind == TcrExecNodeKind::SEQ_SCAN) {
        mid_filter = cur;
        scan_node = cur->children[0].get();
    } else {
        return false;
    }

    StoreScanSource src;
    if (!TryResolveStoreScanSource(state, *scan_node, src)) {
        return false;
    }
    std::vector<StoreColSpec> scan_out_specs;
    if (!ResolveScanOutputSpecs(src, *scan_node, scan_out_specs)) {
        return false;
    }

    // Zero-copy S1 LocalDict predicate-count fast path (eliminates 100 MB BOOL broadcast & A0 pass).
    const S1LocalDictAggApi &s1_api = GetS1LocalDictAggApi();
    if (s1_api.HasCountPred()) {
        SingleVarcharS1FilterInfo finfo;
        if (TryExtractSingleVarcharS1Filter(src, *scan_node, mid_filter, scan_out_specs, nullptr,
                                            /*allow_order_ops=*/true, finfo) &&
            finfo.has_col && (finfo.has_s1_pred != finfo.has_neq_empty)) {
            std::unordered_map<uint32_t, TcrDeviceColumn> s1_refs;
            std::vector<StoreColSpec> one_spec(1u, finfo.col_spec);
            if (EnsureStoreBaseColumnRefs(state, src, one_spec, s1_refs)) {
                std::unordered_map<uint32_t, TcrDeviceColumn>::const_iterator rit =
                    s1_refs.find(finfo.col_spec.cidx);
                if (rit != s1_refs.end() &&
                    rit->second.storage_kind == TQEX_TCR_STORAGE_VARCHAR_NATIVE_REF) {
                    TqexTcrColumnView str_view = rit->second.MakeView();
                    LoweredStringOp eff_op;
                    if (finfo.has_s1_pred) {
                        eff_op = finfo.s1_op;
                    } else {
                        eff_op.op_kind = TQEX_STR_OP_NEQ;
                        eff_op.has_like_desc = true;
                        eff_op.like_desc.num_segments = 0u;
                        eff_op.like_desc.anchored_start = 1u;
                        eff_op.like_desc.anchored_end = 1u;
                        eff_op.like_desc.negated = 1u;
                        eff_op.like_desc.collation_is_non_binary = 0u;
                        eff_op.SyncPointers();
                    }
                    TqexLikePatternDesc pat_desc = eff_op.BuildLikeDesc();
                    pat_desc.collation_is_non_binary = 0u;
                    uint64_t fast_count = 0ULL;
                    const int32_t s1_rc = s1_api.count_pred(
                        &str_view, static_cast<int32_t>(eff_op.op_kind),
                        eff_op.has_like_desc ? &pat_desc : nullptr, &fast_count, state.device_id);
                    if (s1_rc == TQEX_STRING_OK) {
                        state.RecordKernelLaunch(1ULL);
                        state.RecordVariant("agg.a0_tree_rle", "ungrouped_fixed_aggregate");
                        shared_ptr<ColumnDataCollection> one_row =
                            make_shared_ptr<ColumnDataCollection>(state.exec_ctx.client,
                                                                  node.output_types);
                        DataChunk ch;
                        ch.Initialize(Allocator::Get(state.exec_ctx.client), node.output_types);
                        ch.SetCardinality(1u);
                        const Value matched_val = Value::BIGINT(static_cast<int64_t>(fast_count));
                        for (size_t a = 0u; a < node.expressions.size(); ++a) {
                            ch.SetValue(a, 0u, matched_val);
                        }
                        one_row->Append(ch);
                        out_table = MakeHostBackedTcrTable(state, one_row, node.output_bindings);
                        return true;
                    }
                    if (s1_rc == TQEX_STRING_ERR_NON_BINARY_COLLATION) {
                        MapStringEngineStatusToDuckDBException(s1_rc, "s1_local_dict_count_pred");
                    }
                }
            }
        }
    }

    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    if (!api.HasGroupedAggV2()) {
        return false;
    }

    std::unordered_map<uint32_t, TcrDeviceColumn> resident_refs;
    bool has_sel = false;
    TcrDeviceBuffer d_surv_ids;
    uint64_t surviving = src.total_rows;
    TcrDeviceColumn pred_col;
    if (!TryEvalStoreScanFiltersToSelection(state, src, *scan_node, mid_filter, scan_out_specs,
                                            resident_refs, has_sel, d_surv_ids, surviving,
                                            &pred_col, /*skip_select_nonzero=*/true)) {
        return false;
    }

    uint64_t matched = src.total_rows;
    if (has_sel) {
        if (pred_col.row_count == 0ULL) {
            // Exact surviving count already computed by ZoneMap pruning or direct row-ID cascade.
            matched = surviving;
        } else {
            if (pred_col.dtype != TQEX_TCR_BOOL || pred_col.row_count != src.total_rows) {
                return false;
            }
            if (pred_col.IsStoreRef()) {
                EnsureFlatOnGpu(pred_col, state.device_id);
            }

            TqexTcrColumnView in_view = pred_col.MakeView();
            TqexTcrTableDesc in_desc;
            std::memset(&in_desc, 0, sizeof(in_desc));
            in_desc.num_cols = 1u;
            in_desc.row_count = src.total_rows;
            in_desc.cols = &in_view;

            TqexGroupAggSpec agg_spec;
            std::memset(&agg_spec, 0, sizeof(agg_spec));
            agg_spec.agg_op = TQEX_GAGG_OP_SUM_I128;
            agg_spec.value_col_idx = 0u;
            agg_spec.distinct_tier_hint = TQEX_GAGG_DISTINCT_AUTO;

            TqexGroupAggPlanDesc plan;
            std::memset(&plan, 0, sizeof(plan));
            plan.variant_hint = TQEX_GAGG_VARIANT_A0_TREE_RLE;
            plan.num_keys = 0u;
            plan.num_aggs = 1u;
            plan.order_by_agg_idx = std::numeric_limits<uint32_t>::max();
            plan.aggs = &agg_spec;

            TcrDeviceColumn out_sum = AllocateDeviceColumn(
                LogicalType::HUGEINT, TQEX_TCR_I128, 1ULL, 0ULL, true, state.device_id);
            TqexTcrColumnView out_view = out_sum.MakeMutableView();
            TcrDeviceBuffer d_rep(sizeof(uint32_t), state.device_id);

            TqexGroupAggResultDesc res_desc;
            std::memset(&res_desc, 0, sizeof(res_desc));
            res_desc.capacity_groups = 1ULL;
            res_desc.d_rep_row_ids_out = d_rep.As<uint32_t>();
            res_desc.out_agg_cols = &out_view;

            const int32_t rc = api.grouped_agg_v2_eval(&in_desc, &plan, &res_desc, state.device_id);
            if (rc != TQEX_GAGG_OK || res_desc.out_num_groups != 1ULL) {
                return false;
            }
            state.RecordKernelLaunch(1ULL);

            uint64_t valid_word = 0ULL;
            out_sum.valid_bits.CopyToHost(&valid_word, sizeof(uint64_t));
            if ((valid_word & 1ULL) != 0ULL) {
                TqexTcrI128 sum_val;
                std::memset(&sum_val, 0, sizeof(sum_val));
                out_sum.data.CopyToHost(&sum_val, sizeof(sum_val));
                matched = sum_val.lo;
            } else {
                matched = 0ULL;
            }
        }
    }

    state.RecordVariant("agg.a0_tree_rle", "ungrouped_fixed_aggregate");
    shared_ptr<ColumnDataCollection> one_row =
        make_shared_ptr<ColumnDataCollection>(state.exec_ctx.client, node.output_types);
    DataChunk ch;
    ch.Initialize(Allocator::Get(state.exec_ctx.client), node.output_types);
    ch.SetCardinality(1u);
    const Value matched_val = Value::BIGINT(static_cast<int64_t>(matched));
    for (size_t a = 0u; a < node.expressions.size(); ++a) {
        ch.SetValue(a, 0u, matched_val);
    }
    one_row->Append(ch);
    out_table = MakeHostBackedTcrTable(state, one_row, node.output_bindings);
    return true;
}
#endif

namespace {

// Estimates grouped-aggregation distinct group count from DuckDB optimizer cardinality and
// `.tzdb` per-RG ZoneMap `distinct_count` / integer range bounds to size attempt-0 hash tables
// accurately without multi-pass 100M-row retries.
uint64_t EstimateGroupedAggNdv(TcrExecRuntimeState &state, const TcrExecNode &agg_node,
                               uint64_t input_row_count) {
    if (agg_node.groups.empty() || input_row_count == 0ULL) {
        return 1ULL;
    }
    uint64_t est = 0ULL;
    if (agg_node.has_estimated_cardinality && agg_node.estimated_cardinality > 0ULL) {
        est = std::min<uint64_t>(input_row_count, agg_node.estimated_cardinality);
    }

    // Refine single-key estimates using `.tzdb` ZoneMap distinct_count and integer range span.
    if (agg_node.groups.size() == 1u && agg_node.groups[0] && !agg_node.children.empty() &&
        agg_node.children[0]) {
        const TcrExecNode *cur = agg_node.children[0].get();
        bool has_intervening_filter = false;
        std::vector<const TcrExecNode *> proj_chain;
        while (cur != nullptr) {
            if (cur->kind == TcrExecNodeKind::PROJECTION) {
                if (cur->children.size() != 1u || !cur->children[0]) {
                    cur = nullptr;
                    break;
                }
                proj_chain.push_back(cur);
                cur = cur->children[0].get();
            } else if (cur->kind == TcrExecNodeKind::FILTER) {
                if (cur->children.size() != 1u || !cur->children[0]) {
                    cur = nullptr;
                    break;
                }
                has_intervening_filter = true;
                cur = cur->children[0].get();
            } else {
                break;
            }
        }
        if (cur && cur->kind == TcrExecNodeKind::SEQ_SCAN && cur->bind_data) {
            if ((cur->table_filters && !cur->table_filters->filters.empty()) ||
                !cur->expressions.empty()) {
                has_intervening_filter = true;
            }
            std::shared_ptr<TzdbTableHandle> tz = GetTzdbHandleFromBindData(cur->bind_data.get());
            if (!tz && cur->table_function.name == "seq_scan") {
                TableScanBindData &bind = cur->bind_data->Cast<TableScanBindData>();
                if (bind.table.IsDuckTable()) {
                    tz = TzdbRegistry::Instance().FindForDuckTable(
                        state.exec_ctx.client, bind.table.Cast<DuckTableEntry>());
                }
            }
            if (tz && tz->rg_count() > 0u) {
                // Chase simple BoundColumnRef through PROJECTION layers down to SEQ_SCAN column.
                const Expression *key_expr = agg_node.groups[0].get();
                for (size_t p = 0; p < proj_chain.size() && key_expr != nullptr; ++p) {
                    if (key_expr->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) {
                        key_expr = nullptr;
                        break;
                    }
                    const BoundColumnRefExpression &cr =
                        key_expr->Cast<BoundColumnRefExpression>();
                    const TcrExecNode *pn = proj_chain[p];
                    const Expression *next_e = nullptr;
                    for (size_t i = 0; i < pn->output_bindings.size() && i < pn->expressions.size();
                         ++i) {
                        if (pn->output_bindings[i] == cr.binding) {
                            next_e = pn->expressions[i].get();
                            break;
                        }
                    }
                    key_expr = next_e;
                }
                if (key_expr && key_expr->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
                    const BoundColumnRefExpression &cr =
                        key_expr->Cast<BoundColumnRefExpression>();
                    const bool pushdown_proj = cur->table_function.projection_pushdown;
                    const bool use_proj = (pushdown_proj && !cur->projection_ids.empty());
                    uint32_t cidx = std::numeric_limits<uint32_t>::max();
                    for (size_t i = 0; i < cur->output_bindings.size(); ++i) {
                        if (cur->output_bindings[i] == cr.binding) {
                            const idx_t rel = use_proj ? cur->projection_ids[i] : i;
                            if (rel < cur->column_ids.size() &&
                                !cur->column_ids[rel].IsVirtualColumn()) {
                                cidx = static_cast<uint32_t>(cur->column_ids[rel].GetPrimaryIndex());
                            }
                            break;
                        }
                    }
                    if (cidx < tz->num_cols()) {
                        uint64_t max_rg_ndv = 0ULL;
                        uint64_t sum_rg_ndv = 0ULL;
                        bool all_have_mm = true;
                        int64_t gmin = std::numeric_limits<int64_t>::max();
                        int64_t gmax = std::numeric_limits<int64_t>::min();
                        const uint32_t nrgs = tz->rg_count();
                        for (uint32_t rg = 0u; rg < nrgs; ++rg) {
                            const TzdbRgZoneMap &zm = tz->chunk(cidx, rg).zone_map;
                            if (zm.distinct_count > max_rg_ndv) {
                                max_rg_ndv = zm.distinct_count;
                            }
                            if (sum_rg_ndv <= input_row_count - zm.distinct_count) {
                                sum_rg_ndv += zm.distinct_count;
                            } else {
                                sum_rg_ndv = input_row_count;
                            }
                            if (zm.has_min_max != 0u && zm.is_floating == 0u &&
                                zm.is_unsigned == 0u) {
                                if (zm.min_i64 < gmin) gmin = zm.min_i64;
                                if (zm.max_i64 > gmax) gmax = zm.max_i64;
                            } else {
                                all_have_mm = false;
                            }
                        }
                        if (max_rg_ndv > 0ULL) {
                            uint64_t zm_est = sum_rg_ndv;
                            if (has_intervening_filter && tz->total_rows() > 0ULL) {
                                const double sel = static_cast<double>(input_row_count) /
                                                   static_cast<double>(tz->total_rows());
                                const uint64_t scaled = static_cast<uint64_t>(
                                    static_cast<double>(sum_rg_ndv) * std::min(1.0, sel));
                                zm_est = std::max<uint64_t>(64ULL, scaled);
                            } else if (sum_rg_ndv > max_rg_ndv * 8ULL && est > max_rg_ndv) {
                                // Moderate-overlap column: keep max(optimizer_est, 2 * max_rg_ndv).
                                zm_est = std::max<uint64_t>(est, max_rg_ndv * 2ULL);
                            }
                            est = std::max<uint64_t>(est, std::min<uint64_t>(input_row_count, zm_est));
                        }
                        if (all_have_mm && gmin <= gmax) {
                            const uint64_t span =
                                static_cast<uint64_t>(gmax) - static_cast<uint64_t>(gmin);
                            if (span < std::numeric_limits<uint64_t>::max() - 2ULL) {
                                const uint64_t upper = span + 2ULL; // +1 for inclusive, +1 for NULL
                                if (est == 0ULL || upper < est) {
                                    est = std::min<uint64_t>(input_row_count, upper);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    return est;
}

// ============================================================================
// TCR A3: Ephemeral LocalDict Compressed-Domain Weighted Pre-Aggregation
// ============================================================================

typedef int32_t (*TqexLocalDictWeightsPrepareFn)(
    uint64_t, uint64_t, uint32_t, const uint64_t *, uint64_t, uint64_t,
    tqex_gpu_store::TqexLocalDictWeightsPlan *, void **, int32_t);
typedef int32_t (*TqexLocalDictWeightsMaterializeFn)(
    void *, void *, uint32_t *, uint32_t *, uint64_t *, int64_t *, int32_t);
typedef void (*TqexLocalDictWeightsDestroyFn)(void *);

struct LocalDictWeightsApi {
    bool resolved;
    TqexLocalDictWeightsPrepareFn prepare;
    TqexLocalDictWeightsMaterializeFn materialize;
    TqexLocalDictWeightsDestroyFn destroy;

    LocalDictWeightsApi()
        : resolved(false), prepare(nullptr), materialize(nullptr), destroy(nullptr) {}

    bool Available() const {
        return prepare != nullptr && materialize != nullptr && destroy != nullptr;
    }
};

const LocalDictWeightsApi &GetLocalDictWeightsApi() {
    static std::mutex mu;
    static LocalDictWeightsApi api;
    std::lock_guard<std::mutex> lk(mu);
    if (api.resolved) {
        return api;
    }
#if !defined(_WIN32)
    void *h = nullptr;
#ifdef TQEX_PACKED_VARCHAR_130
    const tqex_gpu_store::GpuColumnStoreAPI *store_api =
        NativeAggregateBackend::FastGpuColumnStoreAPI();
    if (store_api && store_api->has_col) {
        Dl_info info;
        std::memset(&info, 0, sizeof(info));
        void *fn_addr = nullptr;
        std::memcpy(&fn_addr, &store_api->has_col, sizeof(fn_addr));
        if (dladdr(fn_addr, &info) && info.dli_fname != nullptr) {
            h = dlopen(info.dli_fname, RTLD_LAZY | RTLD_LOCAL | RTLD_NOLOAD);
            if (!h) {
                h = dlopen(info.dli_fname, RTLD_LAZY | RTLD_LOCAL);
            }
        }
    }
#endif
    if (!h) {
        const TcrPrimitivesApiTable &papi = GetTcrPrimitivesApi();
        if (papi.library_loaded && !papi.library_path.empty()) {
            h = dlopen(papi.library_path.c_str(), RTLD_LAZY | RTLD_LOCAL | RTLD_NOLOAD);
            if (!h) {
                h = dlopen(papi.library_path.c_str(), RTLD_LAZY | RTLD_LOCAL);
            }
        }
    }
    if (h) {
        void *p0 = dlsym(h, "tqex_gpu_store_local_dict_weights_prepare_v1");
        void *p1 = dlsym(h, "tqex_gpu_store_local_dict_weights_materialize_v1");
        void *p2 = dlsym(h, "tqex_gpu_store_local_dict_weights_destroy_v1");
        if (p0 && p1 && p2) {
            std::memcpy(&api.prepare, &p0, sizeof(api.prepare));
            std::memcpy(&api.materialize, &p1, sizeof(api.materialize));
            std::memcpy(&api.destroy, &p2, sizeof(api.destroy));
        }
        api.resolved = true;
    }
#else
    api.resolved = true;
#endif
    return api;
}

struct LocalDictWeightsHandleGuard {
    void *handle;
    TqexLocalDictWeightsDestroyFn destroy_fn;

    LocalDictWeightsHandleGuard(void *h, TqexLocalDictWeightsDestroyFn fn)
        : handle(h), destroy_fn(fn) {}
    ~LocalDictWeightsHandleGuard() { Reset(); }

    void Reset() {
        if (handle != nullptr && destroy_fn != nullptr) {
            destroy_fn(handle);
        }
        handle = nullptr;
    }

    LocalDictWeightsHandleGuard(const LocalDictWeightsHandleGuard &) = delete;
    LocalDictWeightsHandleGuard &operator=(const LocalDictWeightsHandleGuard &) = delete;
};

bool IsPureDeterministicLocalDictExpr(const Expression &expr) {
    return !expr.IsVolatile() && !ExprContainsErrorFunction(expr);
}

bool IsLocalDictIntDType(TqexTcrDType dt) {
    return dt == TQEX_TCR_I8 || dt == TQEX_TCR_I16 || dt == TQEX_TCR_I32 || dt == TQEX_TCR_I64 ||
           dt == TQEX_TCR_U8 || dt == TQEX_TCR_U16 || dt == TQEX_TCR_U32 || dt == TQEX_TCR_U64 ||
           dt == TQEX_TCR_I128;
}

bool IsLocalDictFloatDType(TqexTcrDType dt) {
    return dt == TQEX_TCR_F32 || dt == TQEX_TCR_F64;
}

// Evaluates `CASE WHEN val_col IS NOT NULL THEN weights_col ELSE 0 END` as non-null BIGINT (I64).
TcrDeviceColumn BuildLocalDictMaskedWeightI64OnGpu(TcrExecRuntimeState &state,
                                                   const TcrDeviceColumn &val_col,
                                                   const TcrDeviceColumn &weights_col) {
    if (val_col.logical_type.id() == LogicalTypeId::SQLNULL) {
        return MakeConstantColumnOnGpu(Value::BIGINT(0), LogicalType::BIGINT,
                                       weights_col.row_count, state.device_id);
    }
    TqexExprProgramDesc prog;
    std::memset(&prog, 0, sizeof(prog));
    prog.num_instructions = 5u;
    prog.output_reg = 4u;
    prog.output_dtype = TQEX_TCR_I64;
    prog.num_inputs = 2u;
    prog.max_live_regs = 5u;
    if (val_col.dtype == TQEX_TCR_I128) {
        prog.flags |= TQEX_EXPR_PROG_FLAG_USES_INT128;
    }

    prog.instructions[0].opcode = TQEX_EOP_COLUMN;
    prog.instructions[0].dst_reg = 0u;
    prog.instructions[0].src0_reg = 0u;
    prog.instructions[0].result_type = static_cast<uint8_t>(val_col.dtype);

    prog.instructions[1].opcode = TQEX_EOP_IS_NOT_NULL;
    prog.instructions[1].dst_reg = 1u;
    prog.instructions[1].src0_reg = 0u;
    prog.instructions[1].result_type = TQEX_TCR_BOOL;

    prog.instructions[2].opcode = TQEX_EOP_COLUMN;
    prog.instructions[2].dst_reg = 2u;
    prog.instructions[2].src0_reg = 1u;
    prog.instructions[2].result_type = TQEX_TCR_I64;

    prog.instructions[3].opcode = TQEX_EOP_CONSTANT;
    prog.instructions[3].dst_reg = 3u;
    prog.instructions[3].result_type = TQEX_TCR_I64;
    prog.instructions[3].imm_i64 = 0LL;

    prog.instructions[4].opcode = TQEX_EOP_CASE_WHEN;
    prog.instructions[4].dst_reg = 4u;
    prog.instructions[4].src0_reg = 1u;
    prog.instructions[4].src1_reg = 2u;
    prog.instructions[4].src2_reg = 3u;
    prog.instructions[4].result_type = TQEX_TCR_I64;

    std::vector<const TcrDeviceColumn *> ins;
    ins.push_back(&val_col);
    ins.push_back(&weights_col);
    return RunCompiledProgramOnGpu(state, prog, ins, LogicalType::BIGINT);
}

// Evaluates exact signed 128-bit product `CAST(val_col AS HUGEINT) * CAST(weights_col AS HUGEINT)`.
TcrDeviceColumn BuildLocalDictWeightedProductI128OnGpu(TcrExecRuntimeState &state,
                                                       const TcrDeviceColumn &val_col,
                                                       const TcrDeviceColumn &weights_col) {
    TqexExprProgramDesc prog;
    std::memset(&prog, 0, sizeof(prog));
    prog.output_dtype = TQEX_TCR_I128;
    prog.num_inputs = 2u;
    prog.flags = TQEX_EXPR_PROG_FLAG_USES_INT128;

    uint16_t pc = 0u;
    prog.instructions[pc].opcode = TQEX_EOP_COLUMN;
    prog.instructions[pc].dst_reg = 0u;
    prog.instructions[pc].src0_reg = 0u;
    prog.instructions[pc].result_type = static_cast<uint8_t>(val_col.dtype);
    ++pc;

    uint8_t lhs_reg = 0u;
    if (val_col.dtype != TQEX_TCR_I128) {
        prog.instructions[pc].opcode = TQEX_EOP_CAST;
        prog.instructions[pc].dst_reg = 1u;
        prog.instructions[pc].src0_reg = 0u;
        prog.instructions[pc].result_type = TQEX_TCR_I128;
        ++pc;
        lhs_reg = 1u;
    }

    const uint8_t w_i64_reg = static_cast<uint8_t>(lhs_reg + 1u);
    const uint8_t w_i128_reg = static_cast<uint8_t>(w_i64_reg + 1u);
    const uint8_t out_reg = static_cast<uint8_t>(w_i128_reg + 1u);

    prog.instructions[pc].opcode = TQEX_EOP_COLUMN;
    prog.instructions[pc].dst_reg = w_i64_reg;
    prog.instructions[pc].src0_reg = 1u;
    prog.instructions[pc].result_type = TQEX_TCR_I64;
    ++pc;

    prog.instructions[pc].opcode = TQEX_EOP_CAST;
    prog.instructions[pc].dst_reg = w_i128_reg;
    prog.instructions[pc].src0_reg = w_i64_reg;
    prog.instructions[pc].result_type = TQEX_TCR_I128;
    ++pc;

    prog.instructions[pc].opcode = TQEX_EOP_MULTIPLY;
    prog.instructions[pc].dst_reg = out_reg;
    prog.instructions[pc].src0_reg = lhs_reg;
    prog.instructions[pc].src1_reg = w_i128_reg;
    prog.instructions[pc].result_type = TQEX_TCR_I128;
    ++pc;

    prog.num_instructions = pc;
    prog.output_reg = out_reg;
    prog.max_live_regs = static_cast<uint8_t>(out_reg + 1u);

    std::vector<const TcrDeviceColumn *> ins;
    ins.push_back(&val_col);
    ins.push_back(&weights_col);
    return RunCompiledProgramOnGpu(state, prog, ins, LogicalType::HUGEINT);
}

// Evaluates `val_f64 * CAST(weights_col AS DOUBLE)` preserving NULL on NULL `val_f64`.
TcrDeviceColumn BuildLocalDictWeightedProductF64OnGpu(TcrExecRuntimeState &state,
                                                      const TcrDeviceColumn &val_f64,
                                                      const TcrDeviceColumn &weights_col) {
    TqexExprProgramDesc prog;
    std::memset(&prog, 0, sizeof(prog));
    prog.num_instructions = 4u;
    prog.output_reg = 3u;
    prog.output_dtype = TQEX_TCR_F64;
    prog.num_inputs = 2u;
    prog.max_live_regs = 4u;

    prog.instructions[0].opcode = TQEX_EOP_COLUMN;
    prog.instructions[0].dst_reg = 0u;
    prog.instructions[0].src0_reg = 0u;
    prog.instructions[0].result_type = TQEX_TCR_F64;

    prog.instructions[1].opcode = TQEX_EOP_COLUMN;
    prog.instructions[1].dst_reg = 1u;
    prog.instructions[1].src0_reg = 1u;
    prog.instructions[1].result_type = TQEX_TCR_I64;

    prog.instructions[2].opcode = TQEX_EOP_CAST;
    prog.instructions[2].dst_reg = 2u;
    prog.instructions[2].src0_reg = 1u;
    prog.instructions[2].result_type = TQEX_TCR_F64;

    prog.instructions[3].opcode = TQEX_EOP_MULTIPLY;
    prog.instructions[3].dst_reg = 3u;
    prog.instructions[3].src0_reg = 0u;
    prog.instructions[3].src1_reg = 2u;
    prog.instructions[3].result_type = TQEX_TCR_F64;

    std::vector<const TcrDeviceColumn *> ins;
    ins.push_back(&val_f64);
    ins.push_back(&weights_col);
    return RunCompiledProgramOnGpu(state, prog, ins, LogicalType::DOUBLE);
}

// Computes exact `CAST(sum_col AS DOUBLE) / CAST(cnt_col AS DOUBLE)` on G output groups.
TcrDeviceColumn BuildLocalDictWeightedAvgDivF64OnGpu(TcrExecRuntimeState &state,
                                                     const TcrDeviceColumn &sum_col,
                                                     const TcrDeviceColumn &cnt_col) {
    TcrDeviceColumn sum_f64 = (sum_col.dtype == TQEX_TCR_F64)
                                  ? ShareTcrColumn(sum_col)
                                  : CastColumnOnGpu(state, sum_col, LogicalType::DOUBLE);
    TcrDeviceColumn cnt_f64 = (cnt_col.dtype == TQEX_TCR_F64)
                                  ? ShareTcrColumn(cnt_col)
                                  : CastColumnOnGpu(state, cnt_col, LogicalType::DOUBLE);
    TqexExprProgramDesc prog;
    std::memset(&prog, 0, sizeof(prog));
    prog.num_instructions = 3u;
    prog.output_reg = 2u;
    prog.output_dtype = TQEX_TCR_F64;
    prog.num_inputs = 2u;
    prog.max_live_regs = 3u;

    prog.instructions[0].opcode = TQEX_EOP_COLUMN;
    prog.instructions[0].dst_reg = 0u;
    prog.instructions[0].src0_reg = 0u;
    prog.instructions[0].result_type = TQEX_TCR_F64;

    prog.instructions[1].opcode = TQEX_EOP_COLUMN;
    prog.instructions[1].dst_reg = 1u;
    prog.instructions[1].src0_reg = 1u;
    prog.instructions[1].result_type = TQEX_TCR_F64;

    prog.instructions[2].opcode = TQEX_EOP_DIVIDE;
    prog.instructions[2].dst_reg = 2u;
    prog.instructions[2].src0_reg = 0u;
    prog.instructions[2].src1_reg = 1u;
    prog.instructions[2].result_type = TQEX_TCR_F64;

    std::vector<const TcrDeviceColumn *> ins;
    ins.push_back(&sum_f64);
    ins.push_back(&cnt_f64);
    return RunCompiledProgramOnGpu(state, prog, ins, LogicalType::DOUBLE);
}

enum LocalDictAggKind {
    LD_AGG_COUNT_STAR = 0,
    LD_AGG_COUNT = 1,
    LD_AGG_COUNT_DISTINCT = 2,
    LD_AGG_SUM_I128 = 3,
    LD_AGG_SUM_F64 = 4,
    LD_AGG_AVG = 5,
    LD_AGG_MIN = 6,
    LD_AGG_MAX = 7,
};

struct LocalDictPreAggPlan {
    const TcrExecNode *base_child;
    std::vector<const TcrExecNode *> below_projs; // [0] = closest to AGGREGATE
    std::vector<std::vector<size_t>> needed_proj_slots;
    size_t target_base_col_idx;
    bool synthetic_count;
    bool has_computed_expr;
    size_t total_rewritten_aggs;
    std::vector<LocalDictAggKind> agg_kinds;
    std::vector<LogicalType> agg_return_types;
    std::vector<TqexTcrDType> agg_minmax_dtypes;

    LocalDictPreAggPlan()
        : base_child(nullptr),
          target_base_col_idx(0u),
          synthetic_count(false),
          has_computed_expr(false),
          total_rewritten_aggs(0u) {}
};

inline bool IsBareColumnOrBoundRef(const Expression &expr) {
    const ExpressionClass cls = expr.GetExpressionClass();
    return cls == ExpressionClass::BOUND_COLUMN_REF || cls == ExpressionClass::BOUND_REF;
}

bool IsTrivialPassThroughOrCompressExpr(const Expression &expr, int depth = 0) {
    if (depth > 8) {
        return false;
    }
    if (IsBareColumnOrBoundRef(expr)) {
        return true;
    }
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_FUNCTION) {
        const BoundFunctionExpression &fn = expr.Cast<BoundFunctionExpression>();
        if (fn.children.size() == 1u && fn.children[0]) {
            const std::string lname = StringUtil::Lower(fn.function.name);
            if (lname.rfind("__internal_compress_", 0u) == 0u ||
                lname.rfind("__internal_decompress_", 0u) == 0u) {
                return IsTrivialPassThroughOrCompressExpr(*fn.children[0], depth + 1);
            }
        }
    }
    return false;
}

// Static host-only dependency and aggregate eligibility analysis for TCR A3 LocalDict pre-agg.
// Peels 0..N PROJECTION layers directly below `agg_node` when every group key and aggregate input
// transitively depends exclusively on ONE single base VARCHAR column.
bool AnalyzeLocalDictPreAggPlan(TcrExecRuntimeState &state, const TcrExecNode &agg_node,
                                LocalDictPreAggPlan &plan_out) {
    plan_out = LocalDictPreAggPlan();
    if (state.device_id != 0 || agg_node.groups.empty() ||
        agg_node.groups.size() > TQEX_GROUPED_AGG_MAX_KEYS || agg_node.children.size() != 1u ||
        !agg_node.children[0]) {
        return false;
    }
    if (!state.forced_variant.empty() && state.forced_variant != "agg.a3_compressed_preagg") {
        return false;
    }
    if (!GetLocalDictWeightsApi().Available()) {
        return false;
    }

    const size_t num_keys = agg_node.groups.size();
    const size_t num_aggs = agg_node.expressions.size();
    plan_out.synthetic_count = (num_aggs == 0u);

    std::unordered_set<uint64_t> cur_binds;
    std::unordered_set<idx_t> cur_refs;
    bool bad_ref = false;

    for (size_t k = 0u; k < num_keys; ++k) {
        if (!agg_node.groups[k] || !IsPureDeterministicLocalDictExpr(*agg_node.groups[k]) ||
            !CollectExprRefsRecursive(*agg_node.groups[k], cur_binds, cur_refs, bad_ref) ||
            bad_ref) {
            return false;
        }
        if (!IsTrivialPassThroughOrCompressExpr(*agg_node.groups[k])) {
            plan_out.has_computed_expr = true;
        }
    }

    if (plan_out.synthetic_count) {
        plan_out.total_rewritten_aggs = 1u;
    } else {
        plan_out.agg_kinds.reserve(num_aggs);
        plan_out.agg_return_types.reserve(num_aggs);
        plan_out.agg_minmax_dtypes.reserve(num_aggs);

        for (size_t a = 0u; a < num_aggs; ++a) {
            if (!agg_node.expressions[a] ||
                agg_node.expressions[a]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) {
                return false;
            }
            const BoundAggregateExpression &agg =
                agg_node.expressions[a]->Cast<BoundAggregateExpression>();
            if ((agg.order_bys && !agg.order_bys->orders.empty()) || agg.filter) {
                return false;
            }

            const std::string lname = StringUtil::Lower(agg.function.name);
            const bool is_distinct = agg.IsDistinct();
            LocalDictAggKind kind = LD_AGG_COUNT_STAR;
            TqexTcrDType mm_dt = TQEX_TCR_I64;
            bool need_child = false;
            size_t slots_needed = 1u;

            if (lname == "count_star" || (lname == "count" && agg.children.empty())) {
                if (is_distinct) {
                    return false;
                }
                kind = LD_AGG_COUNT_STAR;
            } else if (lname == "count") {
                kind = is_distinct ? LD_AGG_COUNT_DISTINCT : LD_AGG_COUNT;
                need_child = true;
            } else if (lname == "sum" || lname == "sum_no_overflow" || lname == "fsum") {
                if (is_distinct) {
                    return false;
                }
                need_child = true;
                if (agg.return_type.id() == LogicalTypeId::DOUBLE ||
                    agg.return_type.id() == LogicalTypeId::FLOAT) {
                    kind = LD_AGG_SUM_F64;
                } else {
                    kind = LD_AGG_SUM_I128;
                }
            } else if (lname == "avg") {
                if (is_distinct || agg.return_type.id() != LogicalTypeId::DOUBLE) {
                    return false;
                }
                kind = LD_AGG_AVG;
                need_child = true;
                slots_needed = 2u;
            } else if (lname == "min" || lname == "first" || lname == "any_value" ||
                       lname == "arbitrary") {
                if (is_distinct) {
                    return false;
                }
                if (!TryMapLogicalTypeToBridgeDType(agg.return_type, mm_dt)) {
                    return false;
                }
                kind = LD_AGG_MIN;
                need_child = true;
            } else if (lname == "max") {
                if (is_distinct) {
                    return false;
                }
                if (!TryMapLogicalTypeToBridgeDType(agg.return_type, mm_dt)) {
                    return false;
                }
                kind = LD_AGG_MAX;
                need_child = true;
            } else {
                return false;
            }

            if (need_child) {
                if (agg.children.size() != 1u || !agg.children[0] ||
                    !IsPureDeterministicLocalDictExpr(*agg.children[0])) {
                    return false;
                }
                if (kind == LD_AGG_SUM_I128 || kind == LD_AGG_SUM_F64 || kind == LD_AGG_AVG) {
                    const LogicalType &ct = agg.children[0]->return_type;
                    TqexTcrDType cdt = TQEX_TCR_I64;
                    if (!TryMapLogicalTypeToBridgeDType(ct, cdt)) {
                        return false;
                    }
                    if (kind == LD_AGG_SUM_I128 && !IsLocalDictIntDType(cdt)) {
                        return false;
                    }
                    if ((kind == LD_AGG_SUM_F64 || kind == LD_AGG_AVG) &&
                        !IsLocalDictIntDType(cdt) && !IsLocalDictFloatDType(cdt)) {
                        return false;
                    }
                }
                if (!CollectExprRefsRecursive(*agg.children[0], cur_binds, cur_refs, bad_ref) ||
                    bad_ref) {
                    return false;
                }
                if (!IsTrivialPassThroughOrCompressExpr(*agg.children[0])) {
                    plan_out.has_computed_expr = true;
                }
            }

            plan_out.total_rewritten_aggs += slots_needed;
            if (plan_out.total_rewritten_aggs > TQEX_GROUPED_AGG_MAX_AGGS) {
                return false;
            }
            plan_out.agg_kinds.push_back(kind);
            plan_out.agg_return_types.push_back(agg.return_type);
            plan_out.agg_minmax_dtypes.push_back(mm_dt);
        }
    }

    // Peel 0..N PROJECTION nodes below `agg_node` and trace column references backwards.
    const TcrExecNode *cur = agg_node.children[0].get();
    while (cur != nullptr && cur->kind == TcrExecNodeKind::PROJECTION) {
        if (cur->children.size() != 1u || !cur->children[0] ||
            cur->expressions.size() != cur->output_bindings.size()) {
            return false;
        }
        std::vector<size_t> slots;
        if (!cur_refs.empty()) {
            // Positional BOUND_REF present: keep all slots so positional indices remain exact.
            slots.reserve(cur->expressions.size());
            for (size_t i = 0u; i < cur->expressions.size(); ++i) {
                slots.push_back(i);
            }
            for (std::unordered_set<idx_t>::const_iterator it = cur_refs.begin();
                 it != cur_refs.end(); ++it) {
                if (*it >= cur->expressions.size()) {
                    return false;
                }
            }
        } else {
            std::unordered_map<uint64_t, size_t> bind_to_idx;
            bind_to_idx.reserve(cur->output_bindings.size());
            for (size_t i = 0u; i < cur->output_bindings.size(); ++i) {
                bind_to_idx[PackBindingKey(cur->output_bindings[i])] = i;
            }
            std::vector<uint8_t> mark(cur->expressions.size(), 0u);
            for (std::unordered_set<uint64_t>::const_iterator it = cur_binds.begin();
                 it != cur_binds.end(); ++it) {
                std::unordered_map<uint64_t, size_t>::const_iterator bit = bind_to_idx.find(*it);
                if (bit == bind_to_idx.end()) {
                    return false;
                }
                mark[bit->second] = 1u;
            }
            for (size_t i = 0u; i < cur->expressions.size(); ++i) {
                if (mark[i] != 0u) {
                    slots.push_back(i);
                }
            }
        }

        std::unordered_set<uint64_t> next_binds;
        std::unordered_set<idx_t> next_refs;
        for (size_t si = 0u; si < slots.size(); ++si) {
            const size_t idx = slots[si];
            if (!cur->expressions[idx] || !IsPureDeterministicLocalDictExpr(*cur->expressions[idx]) ||
                !CollectExprRefsRecursive(*cur->expressions[idx], next_binds, next_refs, bad_ref) ||
                bad_ref) {
                return false;
            }
            if (!IsTrivialPassThroughOrCompressExpr(*cur->expressions[idx])) {
                plan_out.has_computed_expr = true;
            }
        }
        plan_out.below_projs.push_back(cur);
        plan_out.needed_proj_slots.push_back(std::move(slots));
        cur_binds = std::move(next_binds);
        cur_refs = std::move(next_refs);
        cur = cur->children[0].get();
    }

    if (!cur) {
        return false;
    }

    // Verify all transitive column references map to the EXACT SAME single base VARCHAR column.
    std::unordered_map<uint64_t, size_t> base_bind_to_idx;
    base_bind_to_idx.reserve(cur->output_bindings.size());
    for (size_t i = 0u; i < cur->output_bindings.size(); ++i) {
        base_bind_to_idx[PackBindingKey(cur->output_bindings[i])] = i;
    }

    std::unordered_set<size_t> base_col_idxs;
    for (std::unordered_set<uint64_t>::const_iterator it = cur_binds.begin();
         it != cur_binds.end(); ++it) {
        std::unordered_map<uint64_t, size_t>::const_iterator bit = base_bind_to_idx.find(*it);
        if (bit == base_bind_to_idx.end()) {
            return false;
        }
        base_col_idxs.insert(bit->second);
    }
    for (std::unordered_set<idx_t>::const_iterator it = cur_refs.begin(); it != cur_refs.end();
         ++it) {
        if (*it >= cur->output_bindings.size()) {
            return false;
        }
        base_col_idxs.insert(static_cast<size_t>(*it));
    }

    if (base_col_idxs.size() != 1u) {
        return false;
    }
    const size_t target_idx = *base_col_idxs.begin();
    if (!cur_refs.empty() && target_idx != 0u) {
        return false;
    }
    if (target_idx >= cur->output_types.size() ||
        cur->output_types[target_idx].id() != LogicalTypeId::VARCHAR) {
        return false;
    }

    const bool forced_a3 = (state.forced_variant == "agg.a3_compressed_preagg");
    if (!forced_a3 && !plan_out.has_computed_expr) {
        return false;
    }

    plan_out.base_child = cur;
    plan_out.target_base_col_idx = target_idx;
    return true;
}

// Executes TCR A3 LocalDict compressed-domain weighted pre-aggregation over `base_input`.
// Evaluates peeled PROJECTION expressions, group keys, and aggregate inputs ONLY on the `M`
// surviving unique LocalDict entries (with exact per-entry multiplicities), then performs exact
// weighted grouped aggregation via `grouped_agg_v2` on ONLY `M` rows.
bool TryExecuteLocalDictCompressedPreAgg(TcrExecRuntimeState &state, const TcrExecNode &agg_node,
                                         const LocalDictPreAggPlan &plan,
                                         const TcrDeviceTable &base_input,
                                         const GroupedAggExecOptions *override_opts,
                                         TcrDeviceTable &out_table) {
    const bool forced_a3 = (state.forced_variant == "agg.a3_compressed_preagg");
    const bool is_a8_unordered_limit =
        (override_opts != nullptr && override_opts->has_limit &&
         override_opts->order_by_agg_idx == std::numeric_limits<uint32_t>::max());
    if (!forced_a3 && is_a8_unordered_limit) {
        return false;
    }
    if (!forced_a3 && (!plan.has_computed_expr || base_input.row_count < 100000ULL)) {
        return false;
    }
    if (plan.target_base_col_idx >= base_input.columns.size() ||
        plan.target_base_col_idx >= base_input.bindings.size()) {
        return false;
    }
    const TcrDeviceColumn &base_col = base_input.columns[plan.target_base_col_idx];
    if (base_col.storage_kind != TQEX_TCR_STORAGE_VARCHAR_NATIVE_REF ||
        base_col.dtype != TQEX_TCR_VARCHAR || base_col.row_count != base_input.row_count ||
        base_input.row_count > base_col.ref_table_rows) {
        return false;
    }

    // Mandatory fail-closed non-binary VARCHAR collation checks before GPU work.
    CheckNonBinaryCollationInTypeOrThrow(base_col.logical_type);
    for (size_t p = 0u; p < plan.below_projs.size(); ++p) {
        const TcrExecNode *pn = plan.below_projs[p];
        const std::vector<size_t> &slots = plan.needed_proj_slots[p];
        for (size_t si = 0u; si < slots.size(); ++si) {
            CheckNonBinaryCollationOrThrow(*pn->expressions[slots[si]]);
        }
    }
    for (size_t k = 0u; k < agg_node.groups.size(); ++k) {
        CheckNonBinaryCollationOrThrow(*agg_node.groups[k]);
    }
    for (size_t a = 0u; a < agg_node.expressions.size(); ++a) {
        CheckNonBinaryCollationOrThrow(*agg_node.expressions[a]);
    }

    const LocalDictWeightsApi &ld_api = GetLocalDictWeightsApi();
    if (!ld_api.Available()) {
        return false;
    }

    const uint64_t max_entries_cap =
        forced_a3 ? std::min<uint64_t>(std::max<uint64_t>(base_input.row_count, 1024ULL),
                                       48000000ULL)
                  : std::min<uint64_t>(base_input.row_count / 2ULL, 48000000ULL);
    if (max_entries_cap == 0ULL) {
        return false;
    }

    tqex_gpu_store::TqexLocalDictWeightsPlan ld_plan;
    std::memset(&ld_plan, 0, sizeof(ld_plan));
    void *raw_handle = nullptr;
    const uint64_t *filter_ptr =
        base_input.has_filter_bitmask ? base_input.filter_bitmask.As<uint64_t>() : nullptr;
    const int32_t prep_rc = ld_api.prepare(base_col.ref_table_hash, base_col.ref_table_rows,
                                           base_col.ref_col_idx, filter_ptr, base_input.row_count,
                                           max_entries_cap, &ld_plan, &raw_handle, state.device_id);
    LocalDictWeightsHandleGuard handle_guard(raw_handle, ld_api.destroy);
    if (prep_rc != 0) {
        return false;
    }

    if (ld_plan.out_rows == 0ULL) {
        state.RecordVariant("agg.a3_compressed_preagg", "grouped_agg_compressed_preagg");
        state.RecordKernelLaunch(1ULL);
        out_table = MakeEmptyTableFromSchema(agg_node.output_types, agg_node.output_bindings,
                                             state.device_id);
        return true;
    }

    const uint64_t m_rows = ld_plan.out_rows;
    const bool has_nulls = (ld_plan.out_has_nulls != 0u);
    TcrDeviceColumn dict_str = AllocateDeviceColumn(base_col.logical_type, TQEX_TCR_VARCHAR, m_rows,
                                                    ld_plan.out_bytes, has_nulls, state.device_id);
    dict_str.has_nulls = has_nulls;
    TcrDeviceColumn weights_col = AllocateDeviceColumn(LogicalType::BIGINT, TQEX_TCR_I64, m_rows,
                                                       0ULL, false, state.device_id);
    weights_col.has_nulls = false;

    const int32_t mat_rc = ld_api.materialize(
        handle_guard.handle, dict_str.data.Data(), dict_str.offsets.As<uint32_t>(),
        dict_str.lengths.As<uint32_t>(), has_nulls ? dict_str.valid_bits.As<uint64_t>() : nullptr,
        weights_col.data.As<int64_t>(), state.device_id);
    // Free ephemeral extraction scratch immediately before running downstream expression/agg work.
    handle_guard.Reset();
    if (mat_rc != 0) {
        return false;
    }
    state.RecordKernelLaunch(2ULL);

    // Step 2: Build 1-column M-row table and replay any peeled PROJECTION chain on ONLY M rows.
    TcrDeviceTable cur_dict;
    cur_dict.row_count = m_rows;
    cur_dict.device_id = state.device_id;
    cur_dict.has_filter_bitmask = false;
    cur_dict.bindings.push_back(base_input.bindings[plan.target_base_col_idx]);
    cur_dict.columns.push_back(std::move(dict_str));

    for (size_t p = plan.below_projs.size(); p > 0u; --p) {
        const TcrExecNode *pn = plan.below_projs[p - 1u];
        const std::vector<size_t> &slots = plan.needed_proj_slots[p - 1u];
        TcrDeviceTable next_dict;
        next_dict.row_count = m_rows;
        next_dict.device_id = state.device_id;
        next_dict.has_filter_bitmask = false;
        next_dict.bindings.reserve(slots.size());
        next_dict.columns.reserve(slots.size());
        for (size_t si = 0u; si < slots.size(); ++si) {
            const size_t idx = slots[si];
            next_dict.bindings.push_back(pn->output_bindings[idx]);
            next_dict.columns.push_back(EvaluateExprOnGpu(state, cur_dict, *pn->expressions[idx],
                                                          ExprLoweringSite::PROJECTION));
        }
        cur_dict = std::move(next_dict);
    }

    // Step 3: Evaluate group keys & rewritten weighted aggregate inputs on ONLY M rows.
    const size_t num_keys = agg_node.groups.size();
    const size_t num_aggs = agg_node.expressions.size();

    TcrDeviceTable work_table;
    work_table.row_count = m_rows;
    work_table.device_id = state.device_id;
    work_table.has_filter_bitmask = false;

    std::vector<TqexGroupKeySpec> key_specs;
    key_specs.reserve(num_keys);
    for (size_t k = 0u; k < num_keys; ++k) {
        TcrDeviceColumn key_col = EvaluateExprOnGpu(state, cur_dict, *agg_node.groups[k],
                                                    ExprLoweringSite::GROUP_BY_KEY);
        TqexGroupKeySpec ks;
        std::memset(&ks, 0, sizeof(ks));
        ks.col_idx = static_cast<uint32_t>(work_table.columns.size());
        work_table.columns.push_back(std::move(key_col));
        key_specs.push_back(ks);
    }

    const uint32_t weights_work_col_idx = static_cast<uint32_t>(work_table.columns.size());
    work_table.columns.push_back(std::move(weights_col));

    struct RewrittenAggMap {
        bool is_avg;
        uint32_t slot_primary;
        uint32_t slot_secondary;
        uint8_t decimal_post_scale;
        LogicalType return_type;

        RewrittenAggMap()
            : is_avg(false),
              slot_primary(0u),
              slot_secondary(0u),
              decimal_post_scale(0u),
              return_type(LogicalType::BIGINT) {}
    };

    std::vector<TqexGroupAggSpec> agg_specs;
    std::vector<LogicalType> out_agg_types;
    std::vector<TqexTcrDType> out_agg_dtypes;
    std::vector<uint64_t> out_agg_vcaps;
    std::vector<TcrDeviceBuffer> kept_filter_masks;
    std::vector<RewrittenAggMap> agg_maps;
    agg_specs.reserve(plan.total_rewritten_aggs);
    out_agg_types.reserve(plan.total_rewritten_aggs);
    out_agg_dtypes.reserve(plan.total_rewritten_aggs);
    out_agg_vcaps.reserve(plan.total_rewritten_aggs);
    agg_maps.reserve(num_aggs);

    auto push_agg_spec = [&](TqexGroupAggOpKind op, uint32_t val_col_idx, const LogicalType &ltype,
                             TqexTcrDType dtype, uint64_t vcap,
                             const uint64_t *filter_mask_ptr) -> uint32_t {
        TqexGroupAggSpec as;
        std::memset(&as, 0, sizeof(as));
        as.agg_op = static_cast<int32_t>(op);
        as.value_col_idx = val_col_idx;
        as.distinct_tier_hint = TQEX_GAGG_DISTINCT_AUTO;
        as.has_filter_mask = (filter_mask_ptr != nullptr) ? 1u : 0u;
        as.d_filter_bitmask_or_null = filter_mask_ptr;
        const uint32_t slot = static_cast<uint32_t>(agg_specs.size());
        agg_specs.push_back(as);
        out_agg_types.push_back(ltype);
        out_agg_dtypes.push_back(dtype);
        out_agg_vcaps.push_back(vcap);
        return slot;
    };

    if (plan.synthetic_count) {
        (void)push_agg_spec(TQEX_GAGG_OP_COUNT_STAR, 0u, LogicalType::BIGINT, TQEX_TCR_I64, 0ULL,
                            nullptr);
    } else {
        for (size_t a = 0u; a < num_aggs; ++a) {
            const BoundAggregateExpression &agg =
                agg_node.expressions[a]->Cast<BoundAggregateExpression>();
            const LocalDictAggKind kind = plan.agg_kinds[a];
            RewrittenAggMap rmap;
            rmap.return_type = plan.agg_return_types[a];

            if (kind == LD_AGG_COUNT_STAR) {
                rmap.slot_primary = push_agg_spec(TQEX_GAGG_OP_SUM_I128, weights_work_col_idx,
                                                  LogicalType::HUGEINT, TQEX_TCR_I128, 0ULL,
                                                  nullptr);
            } else if (kind == LD_AGG_COUNT) {
                TcrDeviceColumn val_col = EvaluateExprOnGpu(state, cur_dict, *agg.children[0],
                                                            ExprLoweringSite::AGG_INPUT);
                if (!val_col.has_nulls && val_col.logical_type.id() != LogicalTypeId::SQLNULL) {
                    rmap.slot_primary = push_agg_spec(TQEX_GAGG_OP_SUM_I128, weights_work_col_idx,
                                                      LogicalType::HUGEINT, TQEX_TCR_I128, 0ULL,
                                                      nullptr);
                } else {
                    TcrDeviceColumn masked_w = BuildLocalDictMaskedWeightI64OnGpu(
                        state, val_col, work_table.columns[weights_work_col_idx]);
                    const uint32_t mw_idx = static_cast<uint32_t>(work_table.columns.size());
                    work_table.columns.push_back(std::move(masked_w));
                    rmap.slot_primary = push_agg_spec(TQEX_GAGG_OP_SUM_I128, mw_idx,
                                                      LogicalType::HUGEINT, TQEX_TCR_I128, 0ULL,
                                                      nullptr);
                }
            } else if (kind == LD_AGG_COUNT_DISTINCT) {
                TcrDeviceColumn val_col = EvaluateExprOnGpu(state, cur_dict, *agg.children[0],
                                                            ExprLoweringSite::AGG_INPUT);
                const uint32_t v_idx = static_cast<uint32_t>(work_table.columns.size());
                work_table.columns.push_back(std::move(val_col));
                rmap.slot_primary = push_agg_spec(TQEX_GAGG_OP_COUNT_DISTINCT, v_idx,
                                                  LogicalType::BIGINT, TQEX_TCR_I64, 0ULL, nullptr);
            } else if (kind == LD_AGG_SUM_I128) {
                TcrDeviceColumn val_col = EvaluateExprOnGpu(state, cur_dict, *agg.children[0],
                                                            ExprLoweringSite::AGG_INPUT);
                TcrDeviceColumn prod = BuildLocalDictWeightedProductI128OnGpu(
                    state, val_col, work_table.columns[weights_work_col_idx]);
                const uint32_t p_idx = static_cast<uint32_t>(work_table.columns.size());
                work_table.columns.push_back(std::move(prod));
                rmap.slot_primary = push_agg_spec(TQEX_GAGG_OP_SUM_I128, p_idx,
                                                  plan.agg_return_types[a], TQEX_TCR_I128, 0ULL,
                                                  nullptr);
            } else if (kind == LD_AGG_SUM_F64) {
                TcrDeviceColumn val_col = EvaluateExprOnGpu(state, cur_dict, *agg.children[0],
                                                            ExprLoweringSite::AGG_INPUT);
                TcrDeviceColumn val_f64 = (val_col.dtype == TQEX_TCR_F64)
                                              ? std::move(val_col)
                                              : CastColumnOnGpu(state, val_col, LogicalType::DOUBLE);
                TcrDeviceColumn prod = BuildLocalDictWeightedProductF64OnGpu(
                    state, val_f64, work_table.columns[weights_work_col_idx]);
                const uint32_t p_idx = static_cast<uint32_t>(work_table.columns.size());
                work_table.columns.push_back(std::move(prod));
                rmap.slot_primary = push_agg_spec(TQEX_GAGG_OP_SUM_F64, p_idx, LogicalType::DOUBLE,
                                                  TQEX_TCR_F64, 0ULL, nullptr);
            } else if (kind == LD_AGG_AVG) {
                rmap.is_avg = true;
                TcrDeviceColumn val_col = EvaluateExprOnGpu(state, cur_dict, *agg.children[0],
                                                            ExprLoweringSite::AGG_INPUT);
                const LogicalType &val_ltype = agg.children[0]->return_type;
                if (val_ltype.id() == LogicalTypeId::DECIMAL) {
                    rmap.decimal_post_scale = DecimalType::GetScale(val_ltype);
                }

                // Per-agg validity filter for weighted non-null count (zero extra kernel!).
                const uint64_t *cnt_filter_ptr = nullptr;
                if (val_col.has_nulls && !val_col.valid_bits.Empty()) {
                    kept_filter_masks.push_back(val_col.valid_bits.Share());
                    cnt_filter_ptr = kept_filter_masks.back().As<uint64_t>();
                }

                if (IsLocalDictIntDType(val_col.dtype)) {
                    TcrDeviceColumn prod = BuildLocalDictWeightedProductI128OnGpu(
                        state, val_col, work_table.columns[weights_work_col_idx]);
                    const uint32_t p_idx = static_cast<uint32_t>(work_table.columns.size());
                    work_table.columns.push_back(std::move(prod));
                    rmap.slot_primary = push_agg_spec(TQEX_GAGG_OP_SUM_I128, p_idx,
                                                      LogicalType::HUGEINT, TQEX_TCR_I128, 0ULL,
                                                      nullptr);
                } else {
                    TcrDeviceColumn val_f64 =
                        (val_col.dtype == TQEX_TCR_F64)
                            ? std::move(val_col)
                            : CastColumnOnGpu(state, val_col, LogicalType::DOUBLE);
                    TcrDeviceColumn prod = BuildLocalDictWeightedProductF64OnGpu(
                        state, val_f64, work_table.columns[weights_work_col_idx]);
                    const uint32_t p_idx = static_cast<uint32_t>(work_table.columns.size());
                    work_table.columns.push_back(std::move(prod));
                    rmap.slot_primary = push_agg_spec(TQEX_GAGG_OP_SUM_F64, p_idx,
                                                      LogicalType::DOUBLE, TQEX_TCR_F64, 0ULL,
                                                      nullptr);
                }
                rmap.slot_secondary = push_agg_spec(TQEX_GAGG_OP_SUM_I128, weights_work_col_idx,
                                                    LogicalType::HUGEINT, TQEX_TCR_I128, 0ULL,
                                                    cnt_filter_ptr);
            } else {
                // LD_AGG_MIN or LD_AGG_MAX: idempotent, weights do not affect extremum!
                TcrDeviceColumn val_col = EvaluateExprOnGpu(state, cur_dict, *agg.children[0],
                                                            ExprLoweringSite::AGG_INPUT);
                uint64_t vcap = 0ULL;
                if (val_col.dtype == TQEX_TCR_VARCHAR) {
                    vcap = val_col.IsStoreRef() ? 0ULL
                                                : std::max<uint64_t>(16ULL, val_col.byte_count);
                }
                const uint32_t v_idx = static_cast<uint32_t>(work_table.columns.size());
                work_table.columns.push_back(std::move(val_col));
                const TqexGroupAggOpKind gop =
                    (kind == LD_AGG_MIN) ? TQEX_GAGG_OP_MIN : TQEX_GAGG_OP_MAX;
                rmap.slot_primary = push_agg_spec(gop, v_idx, plan.agg_return_types[a],
                                                  plan.agg_minmax_dtypes[a], vcap, nullptr);
            }
            agg_maps.push_back(std::move(rmap));
        }
    }

    // Release M-row intermediate projection columns before launching grouped_agg_v2.
    cur_dict = TcrDeviceTable();

    GroupedAggExecOptions eff_opts;
    bool post_sort_topn = false;
    uint32_t orig_order_agg_idx = std::numeric_limits<uint32_t>::max();
    if (override_opts != nullptr) {
        eff_opts = *override_opts;
        if (eff_opts.has_limit &&
            eff_opts.order_by_agg_idx != std::numeric_limits<uint32_t>::max()) {
            orig_order_agg_idx = eff_opts.order_by_agg_idx;
            if (orig_order_agg_idx < agg_maps.size() && !agg_maps[orig_order_agg_idx].is_avg) {
                eff_opts.order_by_agg_idx = agg_maps[orig_order_agg_idx].slot_primary;
            } else {
                // Ordering by rewritten AVG (sum_w / cnt_w): compute full G groups on M rows,
                // finalize exact AVG division, then apply bounded SortV2 Top-K on G rows.
                eff_opts.has_limit = false;
                eff_opts.limit_k = 0ULL;
                eff_opts.offset_m = 0ULL;
                eff_opts.order_by_agg_idx = std::numeric_limits<uint32_t>::max();
                eff_opts.order_desc = false;
                post_sort_topn = true;
            }
        }
    }
    if (eff_opts.estimated_ndv == 0ULL) {
        eff_opts.estimated_ndv = std::min<uint64_t>(m_rows, EstimateGroupedAggNdv(state, agg_node, m_rows));
    } else if (eff_opts.estimated_ndv > m_rows) {
        eff_opts.estimated_ndv = m_rows;
    }
    if (!eff_opts.has_limit && m_rows >= 2000000ULL && plan.has_computed_expr) {
        eff_opts.estimated_ndv =
            std::max<uint64_t>(eff_opts.estimated_ndv, std::min<uint64_t>(m_rows, 4194304ULL));
    }

    // Record TCR A3 compressed pre-aggregation before downstream grouped_agg_v2 runs on M rows.
    state.RecordVariant("agg.a3_compressed_preagg", "grouped_agg_compressed_preagg");

    TcrDeviceBuffer d_rep_row_ids;
    std::vector<TcrDeviceColumn> out_key_cols;
    std::vector<TcrDeviceColumn> out_agg_cols;
    TqexGroupAggResultDesc res_desc;
    std::memset(&res_desc, 0, sizeof(res_desc));
    RunGroupedAggWithRetry(state, work_table, key_specs, agg_specs, out_agg_types, out_agg_dtypes,
                           out_agg_vcaps, TQEX_GAGG_VARIANT_AUTO, true, &eff_opts, d_rep_row_ids,
                           out_key_cols, out_agg_cols, res_desc);

    TcrDeviceTable out;
    out.row_count = res_desc.out_num_groups;
    out.device_id = state.device_id;
    out.bindings = agg_node.output_bindings;
    out.columns.reserve(num_keys + num_aggs);

    for (size_t k = 0u; k < out_key_cols.size(); ++k) {
        out.columns.push_back(std::move(out_key_cols[k]));
    }
    if (!plan.synthetic_count) {
        for (size_t a = 0u; a < agg_maps.size(); ++a) {
            const RewrittenAggMap &rmap = agg_maps[a];
            TcrDeviceColumn col;
            if (rmap.is_avg) {
                col = BuildLocalDictWeightedAvgDivF64OnGpu(state, out_agg_cols[rmap.slot_primary],
                                                           out_agg_cols[rmap.slot_secondary]);
                if (rmap.decimal_post_scale > 0u) {
                    col = ScaleDecimalF64OnGpu(state, col, rmap.decimal_post_scale);
                }
                col.logical_type = rmap.return_type;
            } else {
                col = std::move(out_agg_cols[rmap.slot_primary]);
                TqexTcrDType target_dt = col.dtype;
                TryMapLogicalTypeToBridgeDType(rmap.return_type, target_dt);
                if (col.dtype != target_dt) {
                    col = CastColumnOnGpu(state, col, rmap.return_type);
                } else {
                    col.logical_type = rmap.return_type;
                }
            }
            out.columns.push_back(std::move(col));
        }
    }

    if (post_sort_topn && override_opts != nullptr && override_opts->has_limit &&
        orig_order_agg_idx < num_aggs) {
        if (out.row_count == 0ULL || override_opts->offset_m >= out.row_count ||
            override_opts->limit_k == 0ULL) {
            out_table = MakeEmptyTableFromSchema(agg_node.output_types, agg_node.output_bindings,
                                                 state.device_id);
            return true;
        }
        const uint64_t clamped_limit =
            std::min<uint64_t>(override_opts->limit_k, out.row_count - override_opts->offset_m);
        TqexSortKeySpec sk;
        std::memset(&sk, 0, sizeof(sk));
        sk.col_idx = static_cast<uint32_t>(num_keys + orig_order_agg_idx);
        sk.order_flags =
            (override_opts->order_desc ? TQEX_TCR_ORDER_DESC : TQEX_TCR_ORDER_ASC) |
            TQEX_TCR_ORDER_NULLS_LAST;

        TqexSortPlanDesc splan;
        std::memset(&splan, 0, sizeof(splan));
        splan.num_keys = 1u;
        splan.stable_tiebreak = 1u;
        splan.has_limit = 1u;
        splan.limit_k = clamped_limit;
        splan.offset_m = override_opts->offset_m;
        splan.keys = &sk;

        std::vector<TqexTcrColumnView> out_views;
        const TqexTcrTableDesc out_desc = out.BuildTableDesc(out_views);
        TcrDeviceBuffer d_topn_ids(clamped_limit * sizeof(uint32_t), state.device_id);
        uint64_t out_cnt = 0ULL;
        DispatchSortV2MultiKey(out_desc, splan, d_topn_ids.As<uint32_t>(), &out_cnt,
                               state.device_id);
        state.RecordKernelLaunch(1ULL);
        out = GatherTcrTable(out, d_topn_ids.As<int32_t>(), out_cnt, false, state.device_id);
        out.bindings = agg_node.output_bindings;
    }

    out_table = std::move(out);
    return true;
}

#ifdef TQEX_PACKED_VARCHAR_130

// RAII guard releasing all raw GPU device pointers returned by
// `tqex_string_s1_local_dict_slice_group_agg_v1` via `tqex_tcr_device_free_v1`.
struct S1SliceAggRawOutputsGuard {
    int32_t device_id;
    TqexTcrColumnView *key_view;
    uint64_t **counts_ptr;
    uint64_t **sum_len_ptr;
    TqexTcrColumnView *min_view;
    TqexTcrColumnView *max_view;

    S1SliceAggRawOutputsGuard(int32_t dev_id, TqexTcrColumnView *kv, uint64_t **cp, uint64_t **slp,
                              TqexTcrColumnView *mnv, TqexTcrColumnView *mxv)
        : device_id(dev_id),
          key_view(kv),
          counts_ptr(cp),
          sum_len_ptr(slp),
          min_view(mnv),
          max_view(mxv) {}

    ~S1SliceAggRawOutputsGuard() { Reset(); }

    void Reset() {
        const TcrPrimitivesApiTable &papi = GetTcrPrimitivesApi();
        std::vector<void *> ptrs;
        ptrs.reserve(16u);
        auto push_unique = [&](void *p) {
            if (p == nullptr) {
                return;
            }
            for (size_t i = 0u; i < ptrs.size(); ++i) {
                if (ptrs[i] == p) {
                    return;
                }
            }
            ptrs.push_back(p);
        };
        auto collect_view = [&](TqexTcrColumnView *v) {
            if (!v) {
                return;
            }
            push_unique(v->data);
            push_unique(v->offsets);
            push_unique(v->lengths);
            push_unique(v->valid_bits);
            v->data = nullptr;
            v->offsets = nullptr;
            v->lengths = nullptr;
            v->valid_bits = nullptr;
        };
        collect_view(key_view);
        if (counts_ptr && *counts_ptr) {
            push_unique(*counts_ptr);
            *counts_ptr = nullptr;
        }
        if (sum_len_ptr && *sum_len_ptr) {
            push_unique(*sum_len_ptr);
            *sum_len_ptr = nullptr;
        }
        collect_view(min_view);
        collect_view(max_view);

        if (papi.device_free != nullptr) {
            for (size_t i = 0u; i < ptrs.size(); ++i) {
                (void)papi.device_free(ptrs[i], device_id);
            }
        }
    }

    S1SliceAggRawOutputsGuard(const S1SliceAggRawOutputsGuard &) = delete;
    S1SliceAggRawOutputsGuard &operator=(const S1SliceAggRawOutputsGuard &) = delete;
};

bool TryExtractConstStringLiteralLocal(const Expression &expr, std::string &out_str) {
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) {
        return false;
    }
    const BoundConstantExpression &ce = expr.Cast<BoundConstantExpression>();
    if (ce.value.IsNull() || ce.value.type().id() != LogicalTypeId::VARCHAR) {
        return false;
    }
    out_str = StringValue::Get(ce.value);
    return true;
}

bool TryExtractConstExactInt64Local(const Expression &expr, int64_t &out_val) {
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) {
        return false;
    }
    const BoundConstantExpression &ce = expr.Cast<BoundConstantExpression>();
    if (ce.value.IsNull()) {
        return false;
    }
    switch (ce.value.type().id()) {
    case LogicalTypeId::TINYINT:
        out_val = static_cast<int64_t>(TinyIntValue::Get(ce.value));
        return true;
    case LogicalTypeId::SMALLINT:
        out_val = static_cast<int64_t>(SmallIntValue::Get(ce.value));
        return true;
    case LogicalTypeId::INTEGER:
        out_val = static_cast<int64_t>(IntegerValue::Get(ce.value));
        return true;
    case LogicalTypeId::BIGINT:
        out_val = BigIntValue::Get(ce.value);
        return true;
    case LogicalTypeId::UTINYINT:
        out_val = static_cast<int64_t>(UTinyIntValue::Get(ce.value));
        return true;
    case LogicalTypeId::USMALLINT:
        out_val = static_cast<int64_t>(USmallIntValue::Get(ce.value));
        return true;
    case LogicalTypeId::UINTEGER:
        out_val = static_cast<int64_t>(UIntegerValue::Get(ce.value));
        return true;
    case LogicalTypeId::UBIGINT: {
        const uint64_t u = UBigIntValue::Get(ce.value);
        if (u > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
            return false;
        }
        out_val = static_cast<int64_t>(u);
        return true;
    }
    case LogicalTypeId::HUGEINT:
        return Hugeint::TryCast<int64_t>(HugeIntValue::Get(ce.value), out_val);
    default:
        return false;
    }
}

bool TryExtractConstNumericOffsetLocal(const Expression &expr, int64_t &int_val_out,
                                       double &f64_val_out, bool &is_exact_int_out) {
    int64_t iv = 0LL;
    if (TryExtractConstExactInt64Local(expr, iv)) {
        if (iv < -(1LL << 40) || iv > (1LL << 40)) {
            return false;
        }
        int_val_out = iv;
        f64_val_out = static_cast<double>(iv);
        is_exact_int_out = true;
        return true;
    }
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) {
        return false;
    }
    const BoundConstantExpression &ce = expr.Cast<BoundConstantExpression>();
    if (ce.value.IsNull()) {
        return false;
    }
    const LogicalTypeId id = ce.value.type().id();
    if (id == LogicalTypeId::DOUBLE || id == LogicalTypeId::FLOAT) {
        const double dv = ce.value.GetValue<double>();
        if (!std::isfinite(dv)) {
            return false;
        }
        int_val_out = 0LL;
        f64_val_out = dv;
        is_exact_int_out = false;
        return true;
    }
    return false;
}

bool DownloadRawVarcharViewToHostLocal(const TcrPrimitivesApiTable &papi,
                                       const TqexTcrColumnView &view, uint64_t row_count,
                                       int32_t device_id, std::vector<uint8_t> &bytes_out,
                                       std::vector<uint32_t> &offs_out,
                                       std::vector<uint32_t> &lens_out,
                                       std::vector<uint64_t> &valid_out, bool &has_valid_out) {
    bytes_out.clear();
    offs_out.clear();
    lens_out.clear();
    valid_out.clear();
    has_valid_out = false;
    if (row_count == 0ULL) {
        return true;
    }
    if (view.offsets == nullptr) {
        return false;
    }
    if (view.byte_count > 0ULL) {
        if (view.data == nullptr) {
            return false;
        }
        bytes_out.resize(static_cast<size_t>(view.byte_count));
        CheckTcrStatus(papi.memcpy_d2h(&bytes_out[0], view.data, view.byte_count, device_id),
                       "S1LocalDictSliceGroupAgg:varchar_bytes_d2h");
    }
    if (view.lengths != nullptr) {
        offs_out.resize(static_cast<size_t>(row_count), 0u);
        lens_out.resize(static_cast<size_t>(row_count), 0u);
        CheckTcrStatus(papi.memcpy_d2h(&offs_out[0], view.offsets, row_count * sizeof(uint32_t),
                                       device_id),
                       "S1LocalDictSliceGroupAgg:varchar_offs_d2h");
        CheckTcrStatus(papi.memcpy_d2h(&lens_out[0], view.lengths, row_count * sizeof(uint32_t),
                                       device_id),
                       "S1LocalDictSliceGroupAgg:varchar_lens_d2h");
    } else {
        offs_out.resize(static_cast<size_t>(row_count) + 1u, 0u);
        CheckTcrStatus(papi.memcpy_d2h(&offs_out[0], view.offsets,
                                       (row_count + 1ULL) * sizeof(uint32_t), device_id),
                       "S1LocalDictSliceGroupAgg:varchar_offs_plus1_d2h");
        lens_out.resize(static_cast<size_t>(row_count), 0u);
        for (uint64_t i = 0ULL; i < row_count; ++i) {
            if (offs_out[static_cast<size_t>(i + 1ULL)] < offs_out[static_cast<size_t>(i)]) {
                return false;
            }
            lens_out[static_cast<size_t>(i)] =
                offs_out[static_cast<size_t>(i + 1ULL)] - offs_out[static_cast<size_t>(i)];
        }
    }
    if (view.has_nulls != 0u && view.valid_bits != nullptr) {
        const uint64_t words = BitmaskWordCount(row_count);
        valid_out.resize(static_cast<size_t>(words), 0ULL);
        CheckTcrStatus(papi.memcpy_d2h(&valid_out[0], view.valid_bits, words * sizeof(uint64_t),
                                       device_id),
                       "S1LocalDictSliceGroupAgg:varchar_valid_d2h");
        has_valid_out = true;
    }
    for (uint64_t i = 0ULL; i < row_count; ++i) {
        const uint64_t o = static_cast<uint64_t>(offs_out[static_cast<size_t>(i)]);
        const uint64_t l = static_cast<uint64_t>(lens_out[static_cast<size_t>(i)]);
        if (o + l > bytes_out.size()) {
            return false;
        }
    }
    return true;
}

TcrDeviceColumn CopyRawViewToOwnedDeviceColumn(const TcrPrimitivesApiTable &papi,
                                               const TqexTcrColumnView &raw_view,
                                               const TcrDeviceBuffer &d_arange, uint64_t row_count,
                                               const LogicalType &ltype, TqexTcrDType dtype,
                                               int32_t device_id) {
    const uint64_t vcap =
        (dtype == TQEX_TCR_VARCHAR) ? std::max<uint64_t>(1ULL, raw_view.byte_count) : 0ULL;
    const bool has_valid = (raw_view.has_nulls != 0u && raw_view.valid_bits != nullptr);
    TcrDeviceColumn dst =
        AllocateDeviceColumn(ltype, dtype, row_count, vcap, has_valid, device_id);
    TqexTcrColumnView src_v = raw_view;
    src_v.row_count = row_count;
    src_v.dtype = static_cast<int32_t>(dtype);
    src_v.storage_kind = TQEX_TCR_STORAGE_FLAT;
    TqexTcrColumnView dst_v = dst.MakeMutableView();
    CheckTcrStatus(papi.gather(&src_v, d_arange.As<int32_t>(), row_count, 0u, &dst_v, device_id),
                   "S1LocalDictSliceGroupAgg:copy_raw_view_gather");
    dst.row_count = row_count;
    dst.byte_count = (dtype == TQEX_TCR_VARCHAR) ? dst_v.byte_count : dst.byte_count;
    dst.has_nulls = (dst_v.has_nulls != 0u);
    if (dtype == TQEX_TCR_VARCHAR) {
        EnsureVarcharLengthsOnGpu(dst, device_id);
    }
    return dst;
}

TcrDeviceColumn MaskColByKeyValidityOnGpu(TcrExecRuntimeState &state,
                                          const TcrDeviceColumn &key_col,
                                          const TcrDeviceColumn &val_col, bool else_zero_i64) {
    if (!key_col.has_nulls) {
        return ShareTcrColumn(val_col);
    }
    TqexExprProgramDesc prog;
    std::memset(&prog, 0, sizeof(prog));
    prog.num_instructions = 5u;
    prog.output_reg = 4u;
    prog.output_dtype = static_cast<uint8_t>(val_col.dtype);
    prog.num_inputs = 2u;
    prog.max_live_regs = 5u;
    if (val_col.dtype == TQEX_TCR_I128) {
        prog.flags |= TQEX_EXPR_PROG_FLAG_USES_INT128;
    }

    prog.instructions[0].opcode = TQEX_EOP_COLUMN;
    prog.instructions[0].dst_reg = 0u;
    prog.instructions[0].src0_reg = 0u;
    prog.instructions[0].result_type = static_cast<uint8_t>(key_col.dtype);

    prog.instructions[1].opcode = TQEX_EOP_IS_NOT_NULL;
    prog.instructions[1].dst_reg = 1u;
    prog.instructions[1].src0_reg = 0u;
    prog.instructions[1].result_type = TQEX_TCR_BOOL;

    prog.instructions[2].opcode = TQEX_EOP_COLUMN;
    prog.instructions[2].dst_reg = 2u;
    prog.instructions[2].src0_reg = 1u;
    prog.instructions[2].result_type = static_cast<uint8_t>(val_col.dtype);

    prog.instructions[3].opcode = TQEX_EOP_CONSTANT;
    prog.instructions[3].dst_reg = 3u;
    prog.instructions[3].result_type = static_cast<uint8_t>(val_col.dtype);
    if (else_zero_i64) {
        prog.instructions[3].imm_i64 = 0LL;
    } else {
        prog.instructions[3].flags = TQEX_EXPR_INSTR_FLAG_CONST_NULL;
    }

    prog.instructions[4].opcode = TQEX_EOP_CASE_WHEN;
    prog.instructions[4].dst_reg = 4u;
    prog.instructions[4].src0_reg = 1u;
    prog.instructions[4].src1_reg = 2u;
    prog.instructions[4].src2_reg = 3u;
    prog.instructions[4].result_type = static_cast<uint8_t>(val_col.dtype);

    std::vector<const TcrDeviceColumn *> ins;
    ins.push_back(&key_col);
    ins.push_back(&val_col);
    return RunCompiledProgramOnGpu(state, prog, ins, val_col.logical_type);
}

TcrDeviceColumn ComputeAffineSumI128OnGpu(TcrExecRuntimeState &state,
                                          const TcrDeviceColumn &sum_i128,
                                          const TcrDeviceColumn &cnt_i64, int64_t offset) {
    if (offset == 0LL) {
        return ShareTcrColumn(sum_i128);
    }
    TcrDeviceColumn off_col =
        MakeConstantColumnOnGpu(Value::BIGINT(offset), LogicalType::BIGINT, cnt_i64.row_count,
                                state.device_id);
    TcrDeviceColumn prod = BuildLocalDictWeightedProductI128OnGpu(state, off_col, cnt_i64);
    TqexExprProgramDesc prog;
    std::memset(&prog, 0, sizeof(prog));
    prog.num_instructions = 3u;
    prog.output_reg = 2u;
    prog.output_dtype = TQEX_TCR_I128;
    prog.num_inputs = 2u;
    prog.max_live_regs = 3u;
    prog.flags = TQEX_EXPR_PROG_FLAG_USES_INT128;

    prog.instructions[0].opcode = TQEX_EOP_COLUMN;
    prog.instructions[0].dst_reg = 0u;
    prog.instructions[0].src0_reg = 0u;
    prog.instructions[0].result_type = TQEX_TCR_I128;

    prog.instructions[1].opcode = TQEX_EOP_COLUMN;
    prog.instructions[1].dst_reg = 1u;
    prog.instructions[1].src0_reg = 1u;
    prog.instructions[1].result_type = TQEX_TCR_I128;

    prog.instructions[2].opcode = TQEX_EOP_ADD;
    prog.instructions[2].dst_reg = 2u;
    prog.instructions[2].src0_reg = 0u;
    prog.instructions[2].src1_reg = 1u;
    prog.instructions[2].result_type = TQEX_TCR_I128;

    std::vector<const TcrDeviceColumn *> ins;
    ins.push_back(&sum_i128);
    ins.push_back(&prod);
    return RunCompiledProgramOnGpu(state, prog, ins, LogicalType::HUGEINT);
}

TcrDeviceColumn AddConstF64OnGpu(TcrExecRuntimeState &state, const TcrDeviceColumn &src_f64,
                                 double offset) {
    if (offset == 0.0) {
        return ShareTcrColumn(src_f64);
    }
    TcrDeviceColumn off_col = MakeConstantColumnOnGpu(
        Value::DOUBLE(offset), LogicalType::DOUBLE, src_f64.row_count, state.device_id);
    TqexExprProgramDesc prog;
    std::memset(&prog, 0, sizeof(prog));
    prog.num_instructions = 3u;
    prog.output_reg = 2u;
    prog.output_dtype = TQEX_TCR_F64;
    prog.num_inputs = 2u;
    prog.max_live_regs = 3u;

    prog.instructions[0].opcode = TQEX_EOP_COLUMN;
    prog.instructions[0].dst_reg = 0u;
    prog.instructions[0].src0_reg = 0u;
    prog.instructions[0].result_type = TQEX_TCR_F64;

    prog.instructions[1].opcode = TQEX_EOP_COLUMN;
    prog.instructions[1].dst_reg = 1u;
    prog.instructions[1].src0_reg = 1u;
    prog.instructions[1].result_type = TQEX_TCR_F64;

    prog.instructions[2].opcode = TQEX_EOP_ADD;
    prog.instructions[2].dst_reg = 2u;
    prog.instructions[2].src0_reg = 0u;
    prog.instructions[2].src1_reg = 1u;
    prog.instructions[2].result_type = TQEX_TCR_F64;

    std::vector<const TcrDeviceColumn *> ins;
    ins.push_back(&src_f64);
    ins.push_back(&off_col);
    return RunCompiledProgramOnGpu(state, prog, ins, LogicalType::DOUBLE);
}

// Zero-copy S1 LocalDict fused slice/capture + grouped aggregation directly over compressed
// `VARCHAR_NATIVE_REF` columns (eliminates M-row flat string materialization and supports general
// HAVING COUNT(*) >= min_group_count pushdown, arbitrary subsets/orders of COUNT/SUM/AVG(length+c)
// and MIN/MAX(col), and single-column S1 filters).
bool TryExecuteZeroCopyLocalDictSliceGroupAgg(TcrExecRuntimeState &state,
                                              const TcrExecNode &agg_node,
                                              const GroupedAggExecOptions *override_opts,
                                              TcrDeviceTable &out_table) {
    const bool forced_a3 = (state.forced_variant == "agg.a3_compressed_preagg");
    if (!state.forced_variant.empty() && !forced_a3) {
        return false;
    }
    const S1LocalDictAggApi &s1_api = GetS1LocalDictAggApi();
    if (!s1_api.HasSliceGroupAgg()) {
        return false;
    }
    if (state.device_id != 0 || agg_node.groups.size() != 1u || !agg_node.groups[0] ||
        agg_node.children.size() != 1u || !agg_node.children[0] ||
        agg_node.output_types.size() != 1u + agg_node.expressions.size() ||
        agg_node.output_bindings.size() != agg_node.output_types.size()) {
        return false;
    }
    const bool is_a8_unordered_limit =
        (override_opts != nullptr && override_opts->has_limit &&
         override_opts->order_by_agg_idx == std::numeric_limits<uint32_t>::max());
    if (!forced_a3 && is_a8_unordered_limit) {
        return false;
    }

    // Peel 0..2 PROJECTION nodes + optional FILTER node down to a single SEQ_SCAN.
    std::vector<const TcrExecNode *> proj_chain;
    const TcrExecNode *cur = agg_node.children[0].get();
    while (cur != nullptr && cur->kind == TcrExecNodeKind::PROJECTION && proj_chain.size() < 2u) {
        if (cur->children.size() != 1u || !cur->children[0] ||
            cur->expressions.size() != cur->output_bindings.size()) {
            return false;
        }
        proj_chain.push_back(cur);
        cur = cur->children[0].get();
    }

    const TcrExecNode *mid_filter = nullptr;
    const TcrExecNode *scan_node = nullptr;
    if (cur && cur->kind == TcrExecNodeKind::SEQ_SCAN) {
        scan_node = cur;
    } else if (cur && cur->kind == TcrExecNodeKind::FILTER && cur->children.size() == 1u &&
               cur->children[0] && cur->children[0]->kind == TcrExecNodeKind::SEQ_SCAN) {
        mid_filter = cur;
        scan_node = cur->children[0].get();
    } else {
        return false;
    }

    StoreScanSource src;
    if (!TryResolveStoreScanSource(state, *scan_node, src)) {
        return false;
    }
    if (!forced_a3 && src.total_rows < 100000ULL) {
        return false;
    }
    std::vector<StoreColSpec> scan_out_specs;
    if (!ResolveScanOutputSpecs(src, *scan_node, scan_out_specs)) {
        return false;
    }

    // Ensure no throw-capable or volatile expressions lurk in peeled projections.
    for (size_t p = 0u; p < proj_chain.size(); ++p) {
        for (size_t i = 0u; i < proj_chain[p]->expressions.size(); ++i) {
            if (proj_chain[p]->expressions[i] &&
                !IsPureDeterministicLocalDictExpr(*proj_chain[p]->expressions[i])) {
                return false;
            }
        }
    }

    auto unwrap_proj_ref = [&](const Expression *expr, size_t start_p,
                               size_t &next_p_out) -> const Expression * {
        size_t p = start_p;
        while (expr != nullptr && p < proj_chain.size()) {
            const ExpressionClass cls = expr->GetExpressionClass();
            if (cls == ExpressionClass::BOUND_COLUMN_REF) {
                const BoundColumnRefExpression &cr = expr->Cast<BoundColumnRefExpression>();
                if (cr.depth != 0) {
                    return nullptr;
                }
                const TcrExecNode *pn = proj_chain[p];
                const Expression *mapped = nullptr;
                for (size_t i = 0u; i < pn->output_bindings.size() && i < pn->expressions.size();
                     ++i) {
                    if (pn->output_bindings[i] == cr.binding) {
                        mapped = pn->expressions[i].get();
                        break;
                    }
                }
                expr = mapped;
                ++p;
            } else if (cls == ExpressionClass::BOUND_REF) {
                const BoundReferenceExpression &br = expr->Cast<BoundReferenceExpression>();
                const TcrExecNode *pn = proj_chain[p];
                expr = (br.index < pn->expressions.size()) ? pn->expressions[br.index].get()
                                                           : nullptr;
                ++p;
            } else {
                break;
            }
        }
        next_p_out = p;
        return expr;
    };

    auto resolve_base_col = [&](const Expression *expr, size_t start_p,
                                StoreColSpec &sp_out) -> bool {
        size_t p = start_p;
        expr = unwrap_proj_ref(expr, start_p, p);
        if (!expr || p != proj_chain.size()) {
            return false;
        }
        const TcrExecNode *base_node = mid_filter ? mid_filter : scan_node;
        size_t base_slot = base_node->output_bindings.size();
        const ExpressionClass cls = expr->GetExpressionClass();
        if (cls == ExpressionClass::BOUND_COLUMN_REF) {
            const BoundColumnRefExpression &cr = expr->Cast<BoundColumnRefExpression>();
            if (cr.depth != 0) {
                return false;
            }
            for (size_t i = 0u; i < base_node->output_bindings.size(); ++i) {
                if (base_node->output_bindings[i] == cr.binding) {
                    base_slot = i;
                    break;
                }
            }
        } else if (cls == ExpressionClass::BOUND_REF) {
            const BoundReferenceExpression &br = expr->Cast<BoundReferenceExpression>();
            if (br.index < base_node->output_bindings.size()) {
                base_slot = static_cast<size_t>(br.index);
            }
        } else {
            return false;
        }
        if (base_slot >= base_node->output_bindings.size()) {
            return false;
        }
        size_t scan_slot = base_slot;
        if (mid_filter != nullptr && !mid_filter->projection_map.empty()) {
            if (base_slot >= mid_filter->projection_map.size()) {
                return false;
            }
            scan_slot = static_cast<size_t>(mid_filter->projection_map[base_slot]);
        }
        if (scan_slot >= scan_out_specs.size()) {
            return false;
        }
        sp_out = scan_out_specs[scan_slot];
        return !sp_out.is_row_id;
    };

    // 1. Parse group key expression (must be S1 delimited REGEXP_REPLACE or SUBSTRING on 1 VARCHAR).
    size_t key_p = 0u;
    const Expression *key_expr = unwrap_proj_ref(agg_node.groups[0].get(), 0u, key_p);
    if (!key_expr || key_expr->GetExpressionClass() != ExpressionClass::BOUND_FUNCTION ||
        key_expr->return_type.id() != LogicalTypeId::VARCHAR ||
        agg_node.output_types[0].id() != LogicalTypeId::VARCHAR ||
        !IsPureDeterministicLocalDictExpr(*key_expr)) {
        return false;
    }
    CheckNonBinaryCollationOrThrow(*key_expr);
    CheckNonBinaryCollationInTypeOrThrow(agg_node.output_types[0]);

    const BoundFunctionExpression &key_fn = key_expr->Cast<BoundFunctionExpression>();
    const std::string key_lname = StringUtil::Lower(key_fn.function.name);

    StoreColSpec base_sp;
    int32_t xform_op_kind = -1;
    TqexDelimitedCaptureSpec cap_spec;
    std::memset(&cap_spec, 0, sizeof(cap_spec));
    TqexStringSliceDesc slice_desc;
    std::memset(&slice_desc, 0, sizeof(slice_desc));

    if (key_lname == "regexp_replace" && key_fn.children.size() == 3u && key_fn.children[0] &&
        key_fn.children[1] && key_fn.children[2] &&
        key_fn.children[0]->return_type.id() == LogicalTypeId::VARCHAR) {
        if (!resolve_base_col(key_fn.children[0].get(), key_p, base_sp) || !base_sp.is_varchar) {
            return false;
        }
        std::string pat;
        std::string rep;
        if (!TryExtractConstStringLiteralLocal(*key_fn.children[1], pat) ||
            !TryExtractConstStringLiteralLocal(*key_fn.children[2], rep) ||
            !ParseAnchoredDelimitedCapture(pat, rep, cap_spec)) {
            return false;
        }
        xform_op_kind = static_cast<int32_t>(TQEX_STR_OP_HOST_EXTRACT);
    } else if ((key_lname == "substring" || key_lname == "substr") &&
               (key_fn.children.size() == 2u || key_fn.children.size() == 3u) &&
               key_fn.children[0] && key_fn.children[1] &&
               key_fn.children[0]->return_type.id() == LogicalTypeId::VARCHAR) {
        if (!resolve_base_col(key_fn.children[0].get(), key_p, base_sp) || !base_sp.is_varchar) {
            return false;
        }
        int64_t start_pos = 1LL;
        int64_t slice_len = -1LL;
        if (!TryExtractConstExactInt64Local(*key_fn.children[1], start_pos)) {
            return false;
        }
        if (key_fn.children.size() == 3u) {
            if (!key_fn.children[2] ||
                !TryExtractConstExactInt64Local(*key_fn.children[2], slice_len)) {
                return false;
            }
        }
        slice_desc.start_pos = start_pos;
        slice_desc.slice_len = slice_len;
        slice_desc.is_utf8 = 1u;
        slice_desc.collation_is_non_binary = 0u;
        xform_op_kind = static_cast<int32_t>(TQEX_STR_OP_SUBSTRING_UTF8);
    } else {
        return false;
    }
    CheckNonBinaryCollationInTypeOrThrow(base_sp.logical_type);

    // 2. Parse optional single-column filter predicate on the exact same base VARCHAR column.
    SingleVarcharS1FilterInfo finfo;
    if (!TryExtractSingleVarcharS1Filter(src, *scan_node, mid_filter, scan_out_specs, &base_sp,
                                         /*allow_order_ops=*/false, finfo)) {
        return false;
    }

    // 3. Parse every aggregate expression (arbitrary subset & order).
    enum S1OutAggKind {
        S1_OUT_COUNT_STAR = 0,
        S1_OUT_COUNT_COL = 1,
        S1_OUT_SUM_LEN = 2,
        S1_OUT_AVG_LEN = 3,
        S1_OUT_MIN_SRC = 4,
        S1_OUT_MAX_SRC = 5
    };
    struct S1OutAggItem {
        S1OutAggKind kind;
        bool is_utf8;
        bool exact_int_offset;
        int64_t int_offset;
        double f64_offset;
        LogicalType return_type;

        S1OutAggItem()
            : kind(S1_OUT_COUNT_STAR),
              is_utf8(true),
              exact_int_offset(true),
              int_offset(0LL),
              f64_offset(0.0),
              return_type(LogicalType::BIGINT) {}
    };

    std::function<bool(const Expression *, size_t, bool &, int64_t &, double &, bool &, int)>
        parse_affine_len = [&](const Expression *e, size_t cur_p, bool &is_utf8_out,
                               int64_t &int_off_out, double &f64_off_out, bool &exact_int_out,
                               int depth) -> bool {
        if (!e || depth > 8) {
            return false;
        }
        size_t p = cur_p;
        e = unwrap_proj_ref(e, cur_p, p);
        if (!e) {
            return false;
        }
        if (e->GetExpressionClass() == ExpressionClass::BOUND_CAST) {
            const BoundCastExpression &ce = e->Cast<BoundCastExpression>();
            if (ce.try_cast || !ce.child) {
                return false;
            }
            const LogicalTypeId sid = ce.child->return_type.id();
            const LogicalTypeId did = ce.return_type.id();
            const bool safe_widen =
                (sid == LogicalTypeId::INTEGER || sid == LogicalTypeId::BIGINT ||
                 sid == LogicalTypeId::HUGEINT) &&
                (did == LogicalTypeId::BIGINT || did == LogicalTypeId::HUGEINT ||
                 did == LogicalTypeId::DOUBLE);
            if (!safe_widen) {
                return false;
            }
            return parse_affine_len(ce.child.get(), p, is_utf8_out, int_off_out, f64_off_out,
                                    exact_int_out, depth + 1);
        }
        if (e->GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) {
            return false;
        }
        const BoundFunctionExpression &fn = e->Cast<BoundFunctionExpression>();
        const std::string lname = StringUtil::Lower(fn.function.name);
        if ((lname == "length" || lname == "char_length" || lname == "character_length" ||
             lname == "strlen" || lname == "octet_length") &&
            fn.children.size() == 1u && fn.children[0] &&
            fn.children[0]->return_type.id() == LogicalTypeId::VARCHAR) {
            StoreColSpec sp;
            if (!resolve_base_col(fn.children[0].get(), p, sp) || sp.cidx != base_sp.cidx) {
                return false;
            }
            is_utf8_out =
                (lname == "length" || lname == "char_length" || lname == "character_length");
            int_off_out = 0LL;
            f64_off_out = 0.0;
            exact_int_out = true;
            return true;
        }
        if ((lname == "+" || lname == "add" || lname == "-" || lname == "subtract") &&
            fn.children.size() == 2u && fn.children[0] && fn.children[1]) {
            const LogicalTypeId rid = fn.return_type.id();
            if (rid != LogicalTypeId::BIGINT && rid != LogicalTypeId::HUGEINT &&
                rid != LogicalTypeId::DOUBLE) {
                return false;
            }
            const bool is_sub = (lname == "-" || lname == "subtract");
            int64_t ci = 0LL;
            double cf = 0.0;
            bool c_exact = false;
            const Expression *other = nullptr;
            if (TryExtractConstNumericOffsetLocal(*fn.children[1], ci, cf, c_exact)) {
                other = fn.children[0].get();
                if (is_sub) {
                    ci = -ci;
                    cf = -cf;
                }
            } else if (!is_sub &&
                       TryExtractConstNumericOffsetLocal(*fn.children[0], ci, cf, c_exact)) {
                other = fn.children[1].get();
            } else {
                return false;
            }
            bool inner_utf8 = true;
            int64_t inner_i = 0LL;
            double inner_f = 0.0;
            bool inner_exact = true;
            if (!parse_affine_len(other, p, inner_utf8, inner_i, inner_f, inner_exact,
                                  depth + 1)) {
                return false;
            }
            is_utf8_out = inner_utf8;
            if (inner_exact && c_exact) {
                const int64_t combined = inner_i + ci;
                if (combined < -(1LL << 40) || combined > (1LL << 40)) {
                    return false;
                }
                int_off_out = combined;
                f64_off_out = static_cast<double>(combined);
                exact_int_out = true;
            } else {
                const double combined_f = inner_f + cf;
                if (!std::isfinite(combined_f)) {
                    return false;
                }
                int_off_out = 0LL;
                f64_off_out = combined_f;
                exact_int_out = false;
            }
            return true;
        }
        return false;
    };

    bool need_len_utf8 = false;
    bool need_len_bytes = false;
    bool need_min_src = false;
    bool need_max_src = false;
    std::vector<S1OutAggItem> out_items;
    out_items.reserve(agg_node.expressions.size());

    for (size_t a = 0u; a < agg_node.expressions.size(); ++a) {
        if (!agg_node.expressions[a] ||
            agg_node.expressions[a]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) {
            return false;
        }
        const BoundAggregateExpression &agg =
            agg_node.expressions[a]->Cast<BoundAggregateExpression>();
        if (agg.IsDistinct() || agg.filter || (agg.order_bys && !agg.order_bys->orders.empty())) {
            return false;
        }
        CheckNonBinaryCollationOrThrow(agg);
        const std::string lname = StringUtil::Lower(agg.function.name);
        S1OutAggItem item;
        item.return_type = agg.return_type;

        if (lname == "count_star" || (lname == "count" && agg.children.empty())) {
            if (agg.return_type.id() != LogicalTypeId::BIGINT) {
                return false;
            }
            item.kind = S1_OUT_COUNT_STAR;
        } else if (lname == "count" && agg.children.size() == 1u && agg.children[0]) {
            if (agg.return_type.id() != LogicalTypeId::BIGINT) {
                return false;
            }
            StoreColSpec sp;
            bool dummy_u = true;
            int64_t dummy_i = 0LL;
            double dummy_f = 0.0;
            bool dummy_ex = true;
            if ((resolve_base_col(agg.children[0].get(), 0u, sp) && sp.cidx == base_sp.cidx) ||
                parse_affine_len(agg.children[0].get(), 0u, dummy_u, dummy_i, dummy_f, dummy_ex,
                                 0)) {
                item.kind = S1_OUT_COUNT_COL;
            } else {
                return false;
            }
        } else if ((lname == "sum" || lname == "sum_no_overflow") && agg.children.size() == 1u &&
                   agg.children[0]) {
            const LogicalTypeId rid = agg.return_type.id();
            if (rid != LogicalTypeId::HUGEINT && rid != LogicalTypeId::BIGINT &&
                rid != LogicalTypeId::DOUBLE) {
                return false;
            }
            if (!parse_affine_len(agg.children[0].get(), 0u, item.is_utf8, item.int_offset,
                                  item.f64_offset, item.exact_int_offset, 0)) {
                return false;
            }
            if (!item.exact_int_offset && rid != LogicalTypeId::DOUBLE) {
                return false;
            }
            item.kind = S1_OUT_SUM_LEN;
            if (item.is_utf8) {
                need_len_utf8 = true;
            } else {
                need_len_bytes = true;
            }
        } else if (lname == "avg" && agg.children.size() == 1u && agg.children[0]) {
            if (agg.return_type.id() != LogicalTypeId::DOUBLE) {
                return false;
            }
            if (!parse_affine_len(agg.children[0].get(), 0u, item.is_utf8, item.int_offset,
                                  item.f64_offset, item.exact_int_offset, 0)) {
                return false;
            }
            item.kind = S1_OUT_AVG_LEN;
            if (item.is_utf8) {
                need_len_utf8 = true;
            } else {
                need_len_bytes = true;
            }
        } else if (lname == "min" && agg.children.size() == 1u && agg.children[0]) {
            StoreColSpec sp;
            if (agg.return_type.id() != LogicalTypeId::VARCHAR ||
                !resolve_base_col(agg.children[0].get(), 0u, sp) || sp.cidx != base_sp.cidx) {
                return false;
            }
            item.kind = S1_OUT_MIN_SRC;
            need_min_src = true;
        } else if (lname == "max" && agg.children.size() == 1u && agg.children[0]) {
            StoreColSpec sp;
            if (agg.return_type.id() != LogicalTypeId::VARCHAR ||
                !resolve_base_col(agg.children[0].get(), 0u, sp) || sp.cidx != base_sp.cidx) {
                return false;
            }
            item.kind = S1_OUT_MAX_SRC;
            need_max_src = true;
        } else {
            return false;
        }
        out_items.push_back(item);
    }

    if (need_len_utf8 && need_len_bytes) {
        return false;
    }

    // 4. Ensure base VARCHAR column is resident in GpuColumnStore as VARCHAR_NATIVE_REF.
    std::unordered_map<uint32_t, TcrDeviceColumn> refs;
    std::vector<StoreColSpec> one_spec(1u, base_sp);
    if (!EnsureStoreBaseColumnRefs(state, src, one_spec, refs)) {
        return false;
    }
    std::unordered_map<uint32_t, TcrDeviceColumn>::const_iterator rit = refs.find(base_sp.cidx);
    if (rit == refs.end() || rit->second.storage_kind != TQEX_TCR_STORAGE_VARCHAR_NATIVE_REF) {
        return false;
    }

    // 5. Invoke zero-copy S1 LocalDict slice-group-agg entrypoint with RAII device output guard.
    S1LocalDictSliceAggSpecAbi spec;
    std::memset(&spec, 0, sizeof(spec));
    spec.xform_op_kind = xform_op_kind;
    spec.agg_flags = 0u;
    if (need_len_utf8) {
        spec.agg_flags |= kS1LdAggFlagSumLenUtf8;
    } else if (need_len_bytes) {
        spec.agg_flags |= kS1LdAggFlagSumLenBytes;
    }
    if (need_min_src) {
        spec.agg_flags |= kS1LdAggFlagMinSrc;
    }
    if (need_max_src) {
        spec.agg_flags |= kS1LdAggFlagMaxSrc;
    }
    if (finfo.has_neq_empty) {
        spec.agg_flags |= kS1LdAggFlagFilterNeqEmpty;
    }
    spec.min_group_count = (override_opts != nullptr) ? override_opts->min_group_count : 0ULL;
    spec.capture_or_null =
        (xform_op_kind == static_cast<int32_t>(TQEX_STR_OP_HOST_EXTRACT)) ? &cap_spec : nullptr;
    spec.slice_or_null =
        (xform_op_kind == static_cast<int32_t>(TQEX_STR_OP_SUBSTRING_UTF8)) ? &slice_desc : nullptr;

    TqexLikePatternDesc pred_pat_desc;
    std::memset(&pred_pat_desc, 0, sizeof(pred_pat_desc));
    if (finfo.has_s1_pred) {
        pred_pat_desc = finfo.s1_op.BuildLikeDesc();
        pred_pat_desc.collation_is_non_binary = 0u;
        spec.pred_op_kind = static_cast<int32_t>(finfo.s1_op.op_kind);
        spec.pred_pattern_or_null = finfo.s1_op.has_like_desc ? &pred_pat_desc : nullptr;
    } else {
        spec.pred_op_kind = -1;
        spec.pred_pattern_or_null = nullptr;
    }
    spec.collation_is_non_binary = 0u;

    const bool need_sum_len = (need_len_utf8 || need_len_bytes);
    uint64_t out_num_groups = 0ULL;
    TqexTcrColumnView out_key_view;
    TqexTcrColumnView out_min_view;
    TqexTcrColumnView out_max_view;
    std::memset(&out_key_view, 0, sizeof(out_key_view));
    std::memset(&out_min_view, 0, sizeof(out_min_view));
    std::memset(&out_max_view, 0, sizeof(out_max_view));
    uint64_t *d_out_counts = nullptr;
    uint64_t *d_out_sum_len = nullptr;

    S1SliceAggRawOutputsGuard raw_guard(state.device_id, &out_key_view, &d_out_counts,
                                        &d_out_sum_len, &out_min_view, &out_max_view);

    TqexTcrColumnView str_view = rit->second.MakeView();
    const int32_t rc = s1_api.slice_group_agg(
        &str_view, &spec, &out_num_groups, &out_key_view, &d_out_counts,
        need_sum_len ? &d_out_sum_len : nullptr, need_min_src ? &out_min_view : nullptr,
        need_max_src ? &out_max_view : nullptr, state.device_id);

    if (rc == TQEX_STRING_ERR_NON_BINARY_COLLATION) {
        MapStringEngineStatusToDuckDBException(rc, "s1_local_dict_slice_group_agg");
    }
    if (rc != TQEX_STRING_OK) {
        return false;
    }

    state.RecordKernelLaunch(1ULL);
    state.RecordVariant("agg.a3_compressed_preagg", "grouped_agg_compressed_preagg");

    if (out_num_groups == 0ULL) {
        out_table =
            MakeEmptyTableFromSchema(agg_node.output_types, agg_node.output_bindings,
                                     state.device_id);
        return true;
    }
    if (d_out_counts == nullptr || (need_sum_len && d_out_sum_len == nullptr)) {
        return false;
    }

    const TcrPrimitivesApiTable &papi = GetTcrPrimitivesApi();
    const uint64_t G = out_num_groups;
    TcrDeviceTable out;

    if (G <= 16384ULL) {
        // Fast host-backed assembly for small G (typical HAVING / filtered slice-agg): zero extra
        // GPU kernels and exact 128-bit affine arithmetic in <0.1 ms.
        std::vector<uint64_t> h_counts(static_cast<size_t>(G), 0ULL);
        CheckTcrStatus(papi.memcpy_d2h(&h_counts[0], d_out_counts, G * sizeof(uint64_t),
                                       state.device_id),
                       "S1LocalDictSliceGroupAgg:counts_d2h");
        std::vector<uint64_t> h_sum_len;
        if (need_sum_len) {
            h_sum_len.resize(static_cast<size_t>(G), 0ULL);
            CheckTcrStatus(papi.memcpy_d2h(&h_sum_len[0], d_out_sum_len, G * sizeof(uint64_t),
                                           state.device_id),
                           "S1LocalDictSliceGroupAgg:sum_len_d2h");
        }
        std::vector<uint8_t> key_bytes, min_bytes, max_bytes;
        std::vector<uint32_t> key_offs, key_lens, min_offs, min_lens, max_offs, max_lens;
        std::vector<uint64_t> key_valid, min_valid, max_valid;
        bool key_has_valid = false, min_has_valid = false, max_has_valid = false;
        if (!DownloadRawVarcharViewToHostLocal(papi, out_key_view, G, state.device_id, key_bytes,
                                               key_offs, key_lens, key_valid, key_has_valid)) {
            return false;
        }
        if (need_min_src &&
            !DownloadRawVarcharViewToHostLocal(papi, out_min_view, G, state.device_id, min_bytes,
                                               min_offs, min_lens, min_valid, min_has_valid)) {
            return false;
        }
        if (need_max_src &&
            !DownloadRawVarcharViewToHostLocal(papi, out_max_view, G, state.device_id, max_bytes,
                                               max_offs, max_lens, max_valid, max_has_valid)) {
            return false;
        }
        // Release raw GPU outputs immediately after D2H copy.
        raw_guard.Reset();

        auto bit_is_valid = [](const std::vector<uint64_t> &bits, bool has_bits,
                               uint64_t idx) -> bool {
            if (!has_bits) {
                return true;
            }
            const size_t w = static_cast<size_t>(idx >> 6u);
            return w < bits.size() && ((bits[w] >> (idx & 63ULL)) & 1ULL) != 0ULL;
        };

        shared_ptr<ColumnDataCollection> host_coll =
            make_shared_ptr<ColumnDataCollection>(state.exec_ctx.client, agg_node.output_types);
        ColumnDataAppendState append_state;
        host_coll->InitializeAppend(append_state);
        DataChunk chunk;
        chunk.Initialize(Allocator::Get(state.exec_ctx.client), agg_node.output_types);

        for (uint64_t base = 0ULL; base < G; base += static_cast<uint64_t>(STANDARD_VECTOR_SIZE)) {
            const uint64_t batch =
                std::min<uint64_t>(static_cast<uint64_t>(STANDARD_VECTOR_SIZE), G - base);
            chunk.Reset();
            chunk.SetCardinality(static_cast<idx_t>(batch));

            // Key column (col 0)
            {
                Vector &kv = chunk.data[0];
                string_t *kdst = FlatVector::GetData<string_t>(kv);
                ValidityMask &kval = FlatVector::Validity(kv);
                for (uint64_t j = 0ULL; j < batch; ++j) {
                    const uint64_t g = base + j;
                    if (!bit_is_valid(key_valid, key_has_valid, g)) {
                        kval.SetInvalid(static_cast<idx_t>(j));
                    } else {
                        const uint32_t off = key_offs[static_cast<size_t>(g)];
                        const uint32_t len = key_lens[static_cast<size_t>(g)];
                        const char *ptr =
                            (len > 0u) ? reinterpret_cast<const char *>(&key_bytes[off]) : "";
                        kdst[j] = StringVector::AddString(kv, ptr, len);
                    }
                }
            }

            // Aggregate columns (cols 1..num_aggs)
            for (size_t a = 0u; a < out_items.size(); ++a) {
                const S1OutAggItem &item = out_items[a];
                Vector &av = chunk.data[1u + a];
                ValidityMask &aval = FlatVector::Validity(av);

                if (item.kind == S1_OUT_COUNT_STAR || item.kind == S1_OUT_COUNT_COL) {
                    int64_t *dst = FlatVector::GetData<int64_t>(av);
                    for (uint64_t j = 0ULL; j < batch; ++j) {
                        const uint64_t g = base + j;
                        if (item.kind == S1_OUT_COUNT_COL &&
                            !bit_is_valid(key_valid, key_has_valid, g)) {
                            dst[j] = 0LL;
                        } else {
                            dst[j] = static_cast<int64_t>(h_counts[static_cast<size_t>(g)]);
                        }
                    }
                } else if (item.kind == S1_OUT_SUM_LEN) {
                    if (item.return_type.id() == LogicalTypeId::HUGEINT) {
                        hugeint_t *dst = FlatVector::GetData<hugeint_t>(av);
                        for (uint64_t j = 0ULL; j < batch; ++j) {
                            const uint64_t g = base + j;
                            if (!bit_is_valid(key_valid, key_has_valid, g) ||
                                h_counts[static_cast<size_t>(g)] == 0ULL) {
                                aval.SetInvalid(static_cast<idx_t>(j));
                            } else {
                                const __int128 tot =
                                    static_cast<__int128>(h_sum_len[static_cast<size_t>(g)]) +
                                    static_cast<__int128>(item.int_offset) *
                                        static_cast<__int128>(h_counts[static_cast<size_t>(g)]);
                                hugeint_t hv;
                                hv.lower = static_cast<uint64_t>(tot);
                                hv.upper = static_cast<int64_t>(tot >> 64);
                                dst[j] = hv;
                            }
                        }
                    } else if (item.return_type.id() == LogicalTypeId::BIGINT) {
                        int64_t *dst = FlatVector::GetData<int64_t>(av);
                        for (uint64_t j = 0ULL; j < batch; ++j) {
                            const uint64_t g = base + j;
                            if (!bit_is_valid(key_valid, key_has_valid, g) ||
                                h_counts[static_cast<size_t>(g)] == 0ULL) {
                                aval.SetInvalid(static_cast<idx_t>(j));
                            } else {
                                const __int128 tot =
                                    static_cast<__int128>(h_sum_len[static_cast<size_t>(g)]) +
                                    static_cast<__int128>(item.int_offset) *
                                        static_cast<__int128>(h_counts[static_cast<size_t>(g)]);
                                dst[j] = static_cast<int64_t>(tot);
                            }
                        }
                    } else {
                        double *dst = FlatVector::GetData<double>(av);
                        for (uint64_t j = 0ULL; j < batch; ++j) {
                            const uint64_t g = base + j;
                            if (!bit_is_valid(key_valid, key_has_valid, g) ||
                                h_counts[static_cast<size_t>(g)] == 0ULL) {
                                aval.SetInvalid(static_cast<idx_t>(j));
                            } else if (item.exact_int_offset) {
                                const __int128 tot =
                                    static_cast<__int128>(h_sum_len[static_cast<size_t>(g)]) +
                                    static_cast<__int128>(item.int_offset) *
                                        static_cast<__int128>(h_counts[static_cast<size_t>(g)]);
                                dst[j] = static_cast<double>(tot);
                            } else {
                                dst[j] = static_cast<double>(h_sum_len[static_cast<size_t>(g)]) +
                                         item.f64_offset *
                                             static_cast<double>(h_counts[static_cast<size_t>(g)]);
                            }
                        }
                    }
                } else if (item.kind == S1_OUT_AVG_LEN) {
                    double *dst = FlatVector::GetData<double>(av);
                    for (uint64_t j = 0ULL; j < batch; ++j) {
                        const uint64_t g = base + j;
                        const uint64_t cnt = h_counts[static_cast<size_t>(g)];
                        if (!bit_is_valid(key_valid, key_has_valid, g) || cnt == 0ULL) {
                            aval.SetInvalid(static_cast<idx_t>(j));
                        } else if (item.exact_int_offset) {
                            const __int128 tot =
                                static_cast<__int128>(h_sum_len[static_cast<size_t>(g)]) +
                                static_cast<__int128>(item.int_offset) * static_cast<__int128>(cnt);
                            dst[j] = static_cast<double>(tot) / static_cast<double>(cnt);
                        } else {
                            dst[j] = static_cast<double>(h_sum_len[static_cast<size_t>(g)]) /
                                         static_cast<double>(cnt) +
                                     item.f64_offset;
                        }
                    }
                } else {
                    const bool is_min = (item.kind == S1_OUT_MIN_SRC);
                    const std::vector<uint8_t> &sb = is_min ? min_bytes : max_bytes;
                    const std::vector<uint32_t> &so = is_min ? min_offs : max_offs;
                    const std::vector<uint32_t> &sl = is_min ? min_lens : max_lens;
                    const std::vector<uint64_t> &sv = is_min ? min_valid : max_valid;
                    const bool shv = is_min ? min_has_valid : max_has_valid;
                    string_t *sdst = FlatVector::GetData<string_t>(av);
                    for (uint64_t j = 0ULL; j < batch; ++j) {
                        const uint64_t g = base + j;
                        if (!bit_is_valid(key_valid, key_has_valid, g) ||
                            !bit_is_valid(sv, shv, g)) {
                            aval.SetInvalid(static_cast<idx_t>(j));
                        } else {
                            const uint32_t off = so[static_cast<size_t>(g)];
                            const uint32_t len = sl[static_cast<size_t>(g)];
                            const char *ptr =
                                (len > 0u) ? reinterpret_cast<const char *>(&sb[off]) : "";
                            sdst[j] = StringVector::AddString(av, ptr, len);
                        }
                    }
                }
            }
            host_coll->Append(append_state, chunk);
        }
        out = MakeHostBackedTcrTable(state, host_coll, agg_node.output_bindings);
    } else {
        // Large G > 16384: adopt into TcrDeviceBuffer-owned device columns purely on GPU.
        TcrDeviceBuffer d_arange = MakeArangeI32OnGpu(0LL, G, state.device_id);
        TcrDeviceColumn key_col = CopyRawViewToOwnedDeviceColumn(
            papi, out_key_view, d_arange, G, agg_node.output_types[0], TQEX_TCR_VARCHAR,
            state.device_id);

        TqexTcrColumnView cnt_raw_v;
        std::memset(&cnt_raw_v, 0, sizeof(cnt_raw_v));
        cnt_raw_v.data = d_out_counts;
        cnt_raw_v.row_count = G;
        cnt_raw_v.dtype = TQEX_TCR_I64;
        cnt_raw_v.storage_kind = TQEX_TCR_STORAGE_FLAT;
        TcrDeviceColumn cnt_i64 = CopyRawViewToOwnedDeviceColumn(
            papi, cnt_raw_v, d_arange, G, LogicalType::BIGINT, TQEX_TCR_I64, state.device_id);

        TcrDeviceColumn sum_i128;
        if (need_sum_len) {
            TqexTcrColumnView sum_raw_v;
            std::memset(&sum_raw_v, 0, sizeof(sum_raw_v));
            sum_raw_v.data = d_out_sum_len;
            sum_raw_v.row_count = G;
            sum_raw_v.dtype = TQEX_TCR_U64;
            sum_raw_v.storage_kind = TQEX_TCR_STORAGE_FLAT;
            TcrDeviceColumn sum_u64 = CopyRawViewToOwnedDeviceColumn(
                papi, sum_raw_v, d_arange, G, LogicalType::UBIGINT, TQEX_TCR_U64, state.device_id);
            sum_i128 = CastColumnOnGpu(state, sum_u64, LogicalType::HUGEINT);
        }

        TcrDeviceColumn min_col;
        if (need_min_src) {
            min_col = CopyRawViewToOwnedDeviceColumn(papi, out_min_view, d_arange, G,
                                                     LogicalType::VARCHAR, TQEX_TCR_VARCHAR,
                                                     state.device_id);
        }
        TcrDeviceColumn max_col;
        if (need_max_src) {
            max_col = CopyRawViewToOwnedDeviceColumn(papi, out_max_view, d_arange, G,
                                                     LogicalType::VARCHAR, TQEX_TCR_VARCHAR,
                                                     state.device_id);
        }
        // Release raw GPU outputs immediately after copying into TcrDeviceBuffer-owned columns.
        raw_guard.Reset();

        out.row_count = G;
        out.device_id = state.device_id;
        out.bindings = agg_node.output_bindings;
        out.columns.reserve(1u + out_items.size());
        out.columns.push_back(ShareTcrColumn(key_col));

        for (size_t a = 0u; a < out_items.size(); ++a) {
            const S1OutAggItem &item = out_items[a];
            TcrDeviceColumn col;
            if (item.kind == S1_OUT_COUNT_STAR) {
                col = ShareTcrColumn(cnt_i64);
            } else if (item.kind == S1_OUT_COUNT_COL) {
                col = MaskColByKeyValidityOnGpu(state, key_col, cnt_i64, /*else_zero_i64=*/true);
            } else if (item.kind == S1_OUT_SUM_LEN) {
                if (item.exact_int_offset) {
                    TcrDeviceColumn tot128 =
                        ComputeAffineSumI128OnGpu(state, sum_i128, cnt_i64, item.int_offset);
                    tot128 =
                        MaskColByKeyValidityOnGpu(state, key_col, tot128, /*else_zero_i64=*/false);
                    col = (item.return_type.id() == LogicalTypeId::HUGEINT)
                              ? std::move(tot128)
                              : CastColumnOnGpu(state, tot128, item.return_type);
                } else {
                    TcrDeviceColumn sum_f64 = CastColumnOnGpu(state, sum_i128, LogicalType::DOUBLE);
                    TcrDeviceColumn off_col = MakeConstantColumnOnGpu(
                        Value::DOUBLE(item.f64_offset), LogicalType::DOUBLE, G, state.device_id);
                    TcrDeviceColumn prod_f64 =
                        BuildLocalDictWeightedProductF64OnGpu(state, off_col, cnt_i64);
                    TqexExprProgramDesc prog;
                    std::memset(&prog, 0, sizeof(prog));
                    prog.num_instructions = 3u;
                    prog.output_reg = 2u;
                    prog.output_dtype = TQEX_TCR_F64;
                    prog.num_inputs = 2u;
                    prog.max_live_regs = 3u;
                    prog.instructions[0].opcode = TQEX_EOP_COLUMN;
                    prog.instructions[0].dst_reg = 0u;
                    prog.instructions[0].src0_reg = 0u;
                    prog.instructions[0].result_type = TQEX_TCR_F64;
                    prog.instructions[1].opcode = TQEX_EOP_COLUMN;
                    prog.instructions[1].dst_reg = 1u;
                    prog.instructions[1].src0_reg = 1u;
                    prog.instructions[1].result_type = TQEX_TCR_F64;
                    prog.instructions[2].opcode = TQEX_EOP_ADD;
                    prog.instructions[2].dst_reg = 2u;
                    prog.instructions[2].src0_reg = 0u;
                    prog.instructions[2].src1_reg = 1u;
                    prog.instructions[2].result_type = TQEX_TCR_F64;
                    std::vector<const TcrDeviceColumn *> ins;
                    ins.push_back(&sum_f64);
                    ins.push_back(&prod_f64);
                    TcrDeviceColumn tot_f64 =
                        RunCompiledProgramOnGpu(state, prog, ins, LogicalType::DOUBLE);
                    col = MaskColByKeyValidityOnGpu(state, key_col, tot_f64,
                                                    /*else_zero_i64=*/false);
                }
            } else if (item.kind == S1_OUT_AVG_LEN) {
                if (item.exact_int_offset) {
                    TcrDeviceColumn tot128 =
                        ComputeAffineSumI128OnGpu(state, sum_i128, cnt_i64, item.int_offset);
                    TcrDeviceColumn avg_f64 =
                        BuildLocalDictWeightedAvgDivF64OnGpu(state, tot128, cnt_i64);
                    col = MaskColByKeyValidityOnGpu(state, key_col, avg_f64,
                                                    /*else_zero_i64=*/false);
                } else {
                    TcrDeviceColumn avg_f64 =
                        BuildLocalDictWeightedAvgDivF64OnGpu(state, sum_i128, cnt_i64);
                    avg_f64 = AddConstF64OnGpu(state, avg_f64, item.f64_offset);
                    col = MaskColByKeyValidityOnGpu(state, key_col, avg_f64,
                                                    /*else_zero_i64=*/false);
                }
            } else if (item.kind == S1_OUT_MIN_SRC) {
                col = ShareTcrColumn(min_col);
            } else {
                col = ShareTcrColumn(max_col);
            }
            col.logical_type = item.return_type;
            out.columns.push_back(std::move(col));
        }
    }

    // Honor pushed TOP_N / LIMIT options if ExecuteAggregateNodeImpl was invoked from TOP_N.
    if (override_opts != nullptr && override_opts->has_limit) {
        if (out.row_count == 0ULL || override_opts->offset_m >= out.row_count ||
            override_opts->limit_k == 0ULL) {
            out_table = MakeEmptyTableFromSchema(agg_node.output_types, agg_node.output_bindings,
                                                 state.device_id);
            return true;
        }
        EnsureHostTableUploadedToGpu(state, out);
        const uint64_t clamped_limit =
            std::min<uint64_t>(override_opts->limit_k, out.row_count - override_opts->offset_m);
        if (override_opts->order_by_agg_idx != std::numeric_limits<uint32_t>::max() &&
            override_opts->order_by_agg_idx < out_items.size()) {
            TqexSortKeySpec sk;
            std::memset(&sk, 0, sizeof(sk));
            sk.col_idx = static_cast<uint32_t>(1u + override_opts->order_by_agg_idx);
            sk.order_flags =
                (override_opts->order_desc ? TQEX_TCR_ORDER_DESC : TQEX_TCR_ORDER_ASC) |
                TQEX_TCR_ORDER_NULLS_LAST;

            TqexSortPlanDesc splan;
            std::memset(&splan, 0, sizeof(splan));
            splan.num_keys = 1u;
            splan.stable_tiebreak = 1u;
            splan.has_limit = 1u;
            splan.limit_k = clamped_limit;
            splan.offset_m = override_opts->offset_m;
            splan.keys = &sk;

            std::vector<TqexTcrColumnView> out_views;
            const TqexTcrTableDesc out_desc = out.BuildTableDesc(out_views);
            TcrDeviceBuffer d_topn_ids(clamped_limit * sizeof(uint32_t), state.device_id);
            uint64_t out_cnt = 0ULL;
            DispatchSortV2MultiKey(out_desc, splan, d_topn_ids.As<uint32_t>(), &out_cnt,
                                   state.device_id);
            state.RecordKernelLaunch(1ULL);
            out = GatherTcrTable(out, d_topn_ids.As<int32_t>(), out_cnt, false, state.device_id);
            out.bindings = agg_node.output_bindings;
        } else {
            out = SliceTcrTable(out, override_opts->offset_m, clamped_limit, state.device_id);
            out.bindings = agg_node.output_bindings;
        }
    }

    out_table = std::move(out);
    return true;
}

#endif // TQEX_PACKED_VARCHAR_130

void RecordEmptyGroupedAggVariant(TcrExecRuntimeState &state,
                                  const GroupedAggExecOptions *override_opts) {
    if (!state.forced_variant.empty()) {
        int32_t parsed_hint = TQEX_GAGG_VARIANT_AUTO;
        if (TryParseForcedAggVariant(state.forced_variant, parsed_hint) &&
            parsed_hint != TQEX_GAGG_VARIANT_A0_TREE_RLE) {
            state.RecordVariant(state.forced_variant, AggVariantEnumToFamily(parsed_hint));
        }
        return;
    }
    if (override_opts != nullptr && override_opts->has_limit &&
        override_opts->order_by_agg_idx != std::numeric_limits<uint32_t>::max()) {
        state.RecordVariant("agg.a7_bloom_topk", "grouped_agg_bloom_topk");
    } else if (override_opts != nullptr && override_opts->has_limit) {
        state.RecordVariant("agg.a8_unordered_limit", "grouped_agg_unordered_limit");
    } else {
        state.RecordVariant("agg.a4_global_hash", "tcr_grouped_aggregate_scan");
    }
}

struct IntIntervalBound {
    bool all_null;
    bool has_minmax;
    int64_t lo;
    int64_t hi;

    IntIntervalBound() : all_null(false), has_minmax(false), lo(0LL), hi(0LL) {}
};

bool TryGetExactIntTypeRangeI64(const LogicalType &t, int64_t &lo_out, int64_t &hi_out) {
    switch (t.id()) {
    case LogicalTypeId::TINYINT:
        lo_out = static_cast<int64_t>(std::numeric_limits<int8_t>::min());
        hi_out = static_cast<int64_t>(std::numeric_limits<int8_t>::max());
        return true;
    case LogicalTypeId::SMALLINT:
        lo_out = static_cast<int64_t>(std::numeric_limits<int16_t>::min());
        hi_out = static_cast<int64_t>(std::numeric_limits<int16_t>::max());
        return true;
    case LogicalTypeId::INTEGER:
        lo_out = static_cast<int64_t>(std::numeric_limits<int32_t>::min());
        hi_out = static_cast<int64_t>(std::numeric_limits<int32_t>::max());
        return true;
    case LogicalTypeId::BIGINT:
        lo_out = std::numeric_limits<int64_t>::min();
        hi_out = std::numeric_limits<int64_t>::max();
        return true;
    case LogicalTypeId::UTINYINT:
        lo_out = 0LL;
        hi_out = static_cast<int64_t>(std::numeric_limits<uint8_t>::max());
        return true;
    case LogicalTypeId::USMALLINT:
        lo_out = 0LL;
        hi_out = static_cast<int64_t>(std::numeric_limits<uint16_t>::max());
        return true;
    case LogicalTypeId::UINTEGER:
        lo_out = 0LL;
        hi_out = static_cast<int64_t>(std::numeric_limits<uint32_t>::max());
        return true;
    default:
        return false;
    }
}

bool TryExtractValueAsExactI64(const Value &val, int64_t &out) {
    if (val.IsNull()) {
        return false;
    }
    switch (val.type().id()) {
    case LogicalTypeId::TINYINT:
        out = static_cast<int64_t>(TinyIntValue::Get(val));
        return true;
    case LogicalTypeId::SMALLINT:
        out = static_cast<int64_t>(SmallIntValue::Get(val));
        return true;
    case LogicalTypeId::INTEGER:
        out = static_cast<int64_t>(IntegerValue::Get(val));
        return true;
    case LogicalTypeId::BIGINT:
        out = BigIntValue::Get(val);
        return true;
    case LogicalTypeId::UTINYINT:
        out = static_cast<int64_t>(UTinyIntValue::Get(val));
        return true;
    case LogicalTypeId::USMALLINT:
        out = static_cast<int64_t>(USmallIntValue::Get(val));
        return true;
    case LogicalTypeId::UINTEGER:
        out = static_cast<int64_t>(UIntegerValue::Get(val));
        return true;
    default:
        return false;
    }
}

bool TryCheckedAddI64(int64_t a, int64_t b, int64_t &out) {
    if ((b > 0LL && a > std::numeric_limits<int64_t>::max() - b) ||
        (b < 0LL && a < std::numeric_limits<int64_t>::min() - b)) {
        return false;
    }
    out = a + b;
    return true;
}

bool TryCheckedSubI64(int64_t a, int64_t b, int64_t &out) {
    if ((b < 0LL && a > std::numeric_limits<int64_t>::max() + b) ||
        (b > 0LL && a < std::numeric_limits<int64_t>::min() + b)) {
        return false;
    }
    out = a - b;
    return true;
}

bool TryCheckedMulI64(int64_t a, int64_t b, int64_t &out) {
    hugeint_t prod;
    if (!Hugeint::TryMultiply(hugeint_t(a), hugeint_t(b), prod)) {
        return false;
    }
    return Hugeint::TryCast<int64_t>(prod, out);
}

bool IsValidFdBaseType(const LogicalType &t) {
    switch (t.id()) {
    case LogicalTypeId::BOOLEAN:
    case LogicalTypeId::TINYINT:
    case LogicalTypeId::SMALLINT:
    case LogicalTypeId::INTEGER:
    case LogicalTypeId::BIGINT:
    case LogicalTypeId::HUGEINT:
    case LogicalTypeId::UTINYINT:
    case LogicalTypeId::USMALLINT:
    case LogicalTypeId::UINTEGER:
    case LogicalTypeId::UBIGINT:
    case LogicalTypeId::DATE:
    case LogicalTypeId::TIMESTAMP:
    case LogicalTypeId::TIMESTAMP_TZ:
    case LogicalTypeId::DECIMAL:
        return true;
    case LogicalTypeId::VARCHAR: {
        std::string found_coll;
        return !HasNonBinaryVarcharCollationInType(t, found_coll);
    }
    default:
        // Exclude FLOAT/DOUBLE (where -0.0 and +0.0 group together yet can diverge under f(x)).
        return false;
    }
}

bool IsLosslessWideningOrSafeCast(const LogicalType &src, const LogicalType &dst) {
    if (src == dst || dst.id() == LogicalTypeId::VARCHAR) {
        return true;
    }
    if (src.id() == LogicalTypeId::DATE && dst.id() == LogicalTypeId::TIMESTAMP) {
        return true;
    }
    if (src.id() == LogicalTypeId::TIMESTAMP && dst.id() == LogicalTypeId::DATE) {
        return true;
    }
    if (src.id() == LogicalTypeId::FLOAT && dst.id() == LogicalTypeId::DOUBLE) {
        return true;
    }
    switch (src.id()) {
    case LogicalTypeId::TINYINT:
        return dst.id() == LogicalTypeId::SMALLINT || dst.id() == LogicalTypeId::INTEGER ||
               dst.id() == LogicalTypeId::BIGINT || dst.id() == LogicalTypeId::HUGEINT ||
               dst.id() == LogicalTypeId::FLOAT || dst.id() == LogicalTypeId::DOUBLE;
    case LogicalTypeId::SMALLINT:
        return dst.id() == LogicalTypeId::INTEGER || dst.id() == LogicalTypeId::BIGINT ||
               dst.id() == LogicalTypeId::HUGEINT || dst.id() == LogicalTypeId::FLOAT ||
               dst.id() == LogicalTypeId::DOUBLE;
    case LogicalTypeId::INTEGER:
        return dst.id() == LogicalTypeId::BIGINT || dst.id() == LogicalTypeId::HUGEINT ||
               dst.id() == LogicalTypeId::FLOAT || dst.id() == LogicalTypeId::DOUBLE;
    case LogicalTypeId::BIGINT:
        return dst.id() == LogicalTypeId::HUGEINT || dst.id() == LogicalTypeId::FLOAT ||
               dst.id() == LogicalTypeId::DOUBLE;
    case LogicalTypeId::UTINYINT:
        return dst.id() == LogicalTypeId::USMALLINT || dst.id() == LogicalTypeId::UINTEGER ||
               dst.id() == LogicalTypeId::UBIGINT || dst.id() == LogicalTypeId::SMALLINT ||
               dst.id() == LogicalTypeId::INTEGER || dst.id() == LogicalTypeId::BIGINT ||
               dst.id() == LogicalTypeId::HUGEINT || dst.id() == LogicalTypeId::FLOAT ||
               dst.id() == LogicalTypeId::DOUBLE;
    case LogicalTypeId::USMALLINT:
        return dst.id() == LogicalTypeId::UINTEGER || dst.id() == LogicalTypeId::UBIGINT ||
               dst.id() == LogicalTypeId::INTEGER || dst.id() == LogicalTypeId::BIGINT ||
               dst.id() == LogicalTypeId::HUGEINT || dst.id() == LogicalTypeId::FLOAT ||
               dst.id() == LogicalTypeId::DOUBLE;
    case LogicalTypeId::UINTEGER:
        return dst.id() == LogicalTypeId::UBIGINT || dst.id() == LogicalTypeId::BIGINT ||
               dst.id() == LogicalTypeId::HUGEINT || dst.id() == LogicalTypeId::FLOAT ||
               dst.id() == LogicalTypeId::DOUBLE;
    case LogicalTypeId::UBIGINT:
        return dst.id() == LogicalTypeId::HUGEINT || dst.id() == LogicalTypeId::FLOAT ||
               dst.id() == LogicalTypeId::DOUBLE;
    default:
        return false;
    }
}

void CollectBaseIntBoundsFromScanTree(
    TcrExecRuntimeState &state, const TcrExecNode &base_node,
    std::unordered_map<uint64_t, IntIntervalBound> &bounds_by_bind,
    std::unordered_map<idx_t, IntIntervalBound> &bounds_by_ref) {
    bounds_by_bind.clear();
    bounds_by_ref.clear();
#ifdef TQEX_PACKED_VARCHAR_130
    // Walk down 0..N FILTER nodes (which only narrow rows, preserving global ZoneMap bounds)
    // until reaching a SEQ_SCAN backed by `.tzdb` or a read-only checkpointed DuckDB table.
    const TcrExecNode *cur = &base_node;
    std::vector<const TcrExecNode *> filter_chain;
    while (cur != nullptr && cur->kind == TcrExecNodeKind::FILTER) {
        if (cur->children.size() != 1u || !cur->children[0]) {
            return;
        }
        filter_chain.push_back(cur);
        cur = cur->children[0].get();
    }
    if (!cur || cur->kind != TcrExecNodeKind::SEQ_SCAN) {
        return;
    }
    StoreScanSource src;
    if (!TryResolveStoreScanSource(state, *cur, src)) {
        return;
    }
    std::vector<StoreColSpec> scan_specs;
    if (!ResolveScanOutputSpecs(src, *cur, scan_specs) ||
        scan_specs.size() != cur->output_bindings.size()) {
        return;
    }

    std::vector<StoreColSpec> cur_specs = scan_specs;
    for (size_t f = filter_chain.size(); f > 0u; --f) {
        const TcrExecNode *fn = filter_chain[f - 1u];
        if (!fn->projection_map.empty()) {
            std::vector<StoreColSpec> next_specs;
            next_specs.reserve(fn->projection_map.size());
            for (size_t i = 0u; i < fn->projection_map.size(); ++i) {
                if (fn->projection_map[i] >= cur_specs.size()) {
                    return;
                }
                next_specs.push_back(cur_specs[fn->projection_map[i]]);
            }
            cur_specs = std::move(next_specs);
        }
    }
    if (cur_specs.size() != base_node.output_bindings.size()) {
        return;
    }

    for (size_t i = 0u; i < cur_specs.size(); ++i) {
        const StoreColSpec &sp = cur_specs[i];
        int64_t tlo = 0LL, thi = 0LL;
        if (sp.is_row_id || !TryGetExactIntTypeRangeI64(sp.logical_type, tlo, thi)) {
            continue;
        }
        IntIntervalBound bnd;
        if (src.tz) {
            TableZoneMapSummary summary;
            if (RowGroupPruner::ComputeTableZoneMapSummaryTzdb(*src.tz, sp.cidx, sp.logical_type,
                                                               summary) &&
                summary.valid) {
                if (!summary.can_have_no_null) {
                    bnd.all_null = true;
                } else if (summary.has_minmax && summary.min_val <= summary.max_val &&
                           summary.min_val >= tlo && summary.max_val <= thi) {
                    bnd.has_minmax = true;
                    bnd.lo = summary.min_val;
                    bnd.hi = summary.max_val;
                }
            }
        } else if (src.dt) {
            auto stats = src.dt->GetStatistics(state.exec_ctx.client,
                                               NumericCast<column_t>(sp.cidx));
            if (stats) {
                if (!stats->CanHaveNoNull()) {
                    bnd.all_null = true;
                } else if (NumericStats::HasMinMax(*stats)) {
                    int64_t mn = 0LL, mx = 0LL;
                    if (TryExtractValueAsExactI64(NumericStats::Min(*stats), mn) &&
                        TryExtractValueAsExactI64(NumericStats::Max(*stats), mx) && mn <= mx &&
                        mn >= tlo && mx <= thi) {
                        bnd.has_minmax = true;
                        bnd.lo = mn;
                        bnd.hi = mx;
                    }
                }
            }
        }
        if (bnd.all_null || bnd.has_minmax) {
            bounds_by_bind[PackBindingKey(base_node.output_bindings[i])] = bnd;
            bounds_by_ref[static_cast<idx_t>(i)] = bnd;
        }
    }
#else
    (void)state;
    (void)base_node;
#endif
}

bool TryProveExprIntInterval(
    const Expression &expr,
    const std::unordered_map<uint64_t, IntIntervalBound> &bounds_by_bind,
    const std::unordered_map<idx_t, IntIntervalBound> &bounds_by_ref,
    IntIntervalBound &out_bnd, int depth = 0) {
    out_bnd = IntIntervalBound();
    if (depth > 16) {
        return false;
    }
    int64_t tlo = 0LL, thi = 0LL;
    if (!TryGetExactIntTypeRangeI64(expr.return_type, tlo, thi)) {
        return false;
    }
    const ExpressionClass cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_CONSTANT) {
        const BoundConstantExpression &c = expr.Cast<BoundConstantExpression>();
        if (c.value.IsNull()) {
            out_bnd.all_null = true;
            return true;
        }
        int64_t cv = 0LL;
        if (!TryExtractValueAsExactI64(c.value, cv) || cv < tlo || cv > thi) {
            return false;
        }
        out_bnd.has_minmax = true;
        out_bnd.lo = cv;
        out_bnd.hi = cv;
        return true;
    }
    if (cls == ExpressionClass::BOUND_COLUMN_REF) {
        const BoundColumnRefExpression &cr = expr.Cast<BoundColumnRefExpression>();
        if (cr.depth != 0) {
            return false;
        }
        std::unordered_map<uint64_t, IntIntervalBound>::const_iterator it =
            bounds_by_bind.find(PackBindingKey(cr.binding));
        if (it == bounds_by_bind.end()) {
            return false;
        }
        out_bnd = it->second;
        return out_bnd.all_null || out_bnd.has_minmax;
    }
    if (cls == ExpressionClass::BOUND_REF) {
        const BoundReferenceExpression &br = expr.Cast<BoundReferenceExpression>();
        std::unordered_map<idx_t, IntIntervalBound>::const_iterator it =
            bounds_by_ref.find(br.index);
        if (it == bounds_by_ref.end()) {
            return false;
        }
        out_bnd = it->second;
        return out_bnd.all_null || out_bnd.has_minmax;
    }
    if (cls == ExpressionClass::BOUND_CAST) {
        const BoundCastExpression &ce = expr.Cast<BoundCastExpression>();
        if (!ce.child || ce.try_cast ||
            !IsLosslessWideningOrSafeCast(ce.child->return_type, ce.return_type)) {
            return false;
        }
        return TryProveExprIntInterval(*ce.child, bounds_by_bind, bounds_by_ref, out_bnd,
                                       depth + 1);
    }
    if (cls == ExpressionClass::BOUND_FUNCTION) {
        const BoundFunctionExpression &fn = expr.Cast<BoundFunctionExpression>();
        const std::string lname = StringUtil::Lower(fn.function.name);
        if (fn.children.size() == 1u && fn.children[0] && (lname == "-" || lname == "abs")) {
            IntIntervalBound cb;
            if (!TryProveExprIntInterval(*fn.children[0], bounds_by_bind, bounds_by_ref, cb,
                                         depth + 1)) {
                return false;
            }
            if (cb.all_null) {
                out_bnd.all_null = true;
                return true;
            }
            if (cb.lo == std::numeric_limits<int64_t>::min()) {
                return false;
            }
            int64_t rlo = 0LL, rhi = 0LL;
            if (lname == "-") {
                rlo = -cb.hi;
                rhi = -cb.lo;
            } else {
                const int64_t a0 = (cb.lo < 0LL) ? -cb.lo : cb.lo;
                const int64_t a1 = (cb.hi < 0LL) ? -cb.hi : cb.hi;
                rhi = std::max(a0, a1);
                rlo = (cb.lo <= 0LL && cb.hi >= 0LL) ? 0LL : std::min(a0, a1);
            }
            if (rlo < tlo || rhi > thi) {
                return false;
            }
            out_bnd.has_minmax = true;
            out_bnd.lo = rlo;
            out_bnd.hi = rhi;
            return true;
        }
        if (fn.children.size() == 2u && fn.children[0] && fn.children[1] &&
            (lname == "+" || lname == "-" || lname == "*")) {
            IntIntervalBound lb, rb;
            if (!TryProveExprIntInterval(*fn.children[0], bounds_by_bind, bounds_by_ref, lb,
                                         depth + 1) ||
                !TryProveExprIntInterval(*fn.children[1], bounds_by_bind, bounds_by_ref, rb,
                                         depth + 1)) {
                return false;
            }
            if (lb.all_null || rb.all_null) {
                out_bnd.all_null = true;
                return true;
            }
            int64_t rlo = 0LL, rhi = 0LL;
            if (lname == "+") {
                if (!TryCheckedAddI64(lb.lo, rb.lo, rlo) ||
                    !TryCheckedAddI64(lb.hi, rb.hi, rhi)) {
                    return false;
                }
            } else if (lname == "-") {
                if (!TryCheckedSubI64(lb.lo, rb.hi, rlo) ||
                    !TryCheckedSubI64(lb.hi, rb.lo, rhi)) {
                    return false;
                }
            } else {
                int64_t p0 = 0LL, p1 = 0LL, p2 = 0LL, p3 = 0LL;
                if (!TryCheckedMulI64(lb.lo, rb.lo, p0) || !TryCheckedMulI64(lb.lo, rb.hi, p1) ||
                    !TryCheckedMulI64(lb.hi, rb.lo, p2) || !TryCheckedMulI64(lb.hi, rb.hi, p3)) {
                    return false;
                }
                rlo = std::min(std::min(p0, p1), std::min(p2, p3));
                rhi = std::max(std::max(p0, p1), std::max(p2, p3));
            }
            if (rlo < tlo || rhi > thi) {
                return false;
            }
            out_bnd.has_minmax = true;
            out_bnd.lo = rlo;
            out_bnd.hi = rhi;
            return true;
        }
    }
    return false;
}

bool IsExprGuaranteedNonThrowing(
    const Expression &expr,
    const std::unordered_map<uint64_t, IntIntervalBound> &bounds_by_bind,
    const std::unordered_map<idx_t, IntIntervalBound> &bounds_by_ref, int depth = 0) {
    if (depth > 24 || expr.IsVolatile() || expr.HasSubquery() ||
        ExprContainsErrorFunction(expr)) {
        return false;
    }
    switch (expr.GetExpressionClass()) {
    case ExpressionClass::BOUND_CONSTANT:
    case ExpressionClass::BOUND_COLUMN_REF:
    case ExpressionClass::BOUND_REF:
        return true;
    case ExpressionClass::BOUND_COMPARISON:
    case ExpressionClass::BOUND_CONJUNCTION:
    case ExpressionClass::BOUND_BETWEEN:
    case ExpressionClass::BOUND_CASE: {
        bool ok = true;
        ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) {
            if (ok && !IsExprGuaranteedNonThrowing(child, bounds_by_bind, bounds_by_ref,
                                                   depth + 1)) {
                ok = false;
            }
        });
        return ok;
    }
    case ExpressionClass::BOUND_OPERATOR: {
        const BoundOperatorExpression &op = expr.Cast<BoundOperatorExpression>();
        const ExpressionType et = op.GetExpressionType();
        if (et != ExpressionType::OPERATOR_IS_NULL &&
            et != ExpressionType::OPERATOR_IS_NOT_NULL && et != ExpressionType::OPERATOR_NOT &&
            et != ExpressionType::OPERATOR_COALESCE && et != ExpressionType::COMPARE_IN &&
            et != ExpressionType::COMPARE_NOT_IN) {
            return false;
        }
        for (size_t i = 0u; i < op.children.size(); ++i) {
            if (!op.children[i] || !IsExprGuaranteedNonThrowing(*op.children[i], bounds_by_bind,
                                                                bounds_by_ref, depth + 1)) {
                return false;
            }
        }
        return true;
    }
    case ExpressionClass::BOUND_CAST: {
        const BoundCastExpression &ce = expr.Cast<BoundCastExpression>();
        if (!ce.child) {
            return false;
        }
        if (!ce.try_cast &&
            !IsLosslessWideningOrSafeCast(ce.child->return_type, ce.return_type)) {
            return false;
        }
        return IsExprGuaranteedNonThrowing(*ce.child, bounds_by_bind, bounds_by_ref, depth + 1);
    }
    case ExpressionClass::BOUND_FUNCTION: {
        const BoundFunctionExpression &fn = expr.Cast<BoundFunctionExpression>();
        const std::string lname = StringUtil::Lower(fn.function.name);

        // DuckDB's CompressedMaterialization wraps constants in __internal_compress_* helpers.
        if (lname.rfind("__internal_compress_", 0u) == 0u ||
            lname.rfind("__internal_decompress_", 0u) == 0u) {
            for (size_t i = 0u; i < fn.children.size(); ++i) {
                if (!fn.children[i] ||
                    !IsExprGuaranteedNonThrowing(*fn.children[i], bounds_by_bind, bounds_by_ref,
                                                 depth + 1)) {
                    return false;
                }
            }
            return true;
        }

        // Pure non-throwing temporal & string scalar functions.
        const bool is_safe_fn =
            (lname == "date_trunc" || lname == "datetrunc" || lname == "date_part" ||
             lname == "extract" || lname == "year" || lname == "quarter" || lname == "month" ||
             lname == "day" || lname == "dayofmonth" || lname == "hour" || lname == "minute" ||
             lname == "second" || lname == "dow" || lname == "dayofweek" || lname == "doy" ||
             lname == "dayofyear" || lname == "week" || lname == "epoch" || lname == "length" ||
             lname == "strlen" || lname == "octet_length" || lname == "char_length" ||
             lname == "character_length" || lname == "substring" || lname == "substr" ||
             lname == "left" || lname == "right" || lname == "lower" || lname == "lcase" ||
             lname == "upper" || lname == "ucase" || lname == "trim" || lname == "ltrim" ||
             lname == "rtrim" || lname == "strpos" || lname == "instr" || lname == "position" ||
             lname == "prefix" || lname == "suffix" || lname == "contains" || lname == "~~" ||
             lname == "!~~" || lname == "~~*" || lname == "!~~*" || lname == "like_escape" ||
             lname == "not_like_escape" || lname == "ilike_escape" ||
             lname == "not_ilike_escape");
        if (is_safe_fn) {
            for (size_t i = 0u; i < fn.children.size(); ++i) {
                if (!fn.children[i] ||
                    !IsExprGuaranteedNonThrowing(*fn.children[i], bounds_by_bind, bounds_by_ref,
                                                 depth + 1)) {
                    return false;
                }
            }
            return true;
        }

        // IEEE 754 floating-point arithmetic never throws on finite/Inf/NaN operands in DuckDB.
        const bool is_float_ret = (fn.return_type.id() == LogicalTypeId::FLOAT ||
                                   fn.return_type.id() == LogicalTypeId::DOUBLE);
        if (is_float_ret && (lname == "+" || lname == "-" || lname == "*" || lname == "/" ||
                             lname == "abs")) {
            for (size_t i = 0u; i < fn.children.size(); ++i) {
                if (!fn.children[i] ||
                    !IsExprGuaranteedNonThrowing(*fn.children[i], bounds_by_bind, bounds_by_ref,
                                                 depth + 1)) {
                    return false;
                }
            }
            return true;
        }

        // Checked integer arithmetic: proven overflow-free via store ZoneMap interval bounds.
        if (lname == "+" || lname == "-" || lname == "*" || lname == "abs") {
            IntIntervalBound proved;
            return TryProveExprIntInterval(expr, bounds_by_bind, bounds_by_ref, proved, 0);
        }
        return false;
    }
    default:
        return false;
    }
}

bool RemapBoundRefsAllowColRefInPlace(Expression &expr,
                                      const std::unordered_map<idx_t, idx_t> &ref_remap) {
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_REF) {
        BoundReferenceExpression &br = expr.Cast<BoundReferenceExpression>();
        std::unordered_map<idx_t, idx_t>::const_iterator it = ref_remap.find(br.index);
        if (it == ref_remap.end()) {
            return false;
        }
        br.index = it->second;
        return true;
    }
    bool ok = true;
    ExpressionIterator::EnumerateChildren(expr, [&](unique_ptr<Expression> &child) {
        if (ok && child && !RemapBoundRefsAllowColRefInPlace(*child, ref_remap)) {
            ok = false;
        }
    });
    return ok;
}

size_t CountExprAstNodes(const Expression &expr, size_t limit) {
    size_t count = 1u;
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) {
        if (count <= limit) {
            count += CountExprAstNodes(child, limit - count);
        }
    });
    return count;
}

bool InlineProjectionRefsInExpr(
    unique_ptr<Expression> &expr, const TcrExecNode &proj,
    const std::unordered_map<uint64_t, size_t> &proj_bind_to_slot,
    std::unordered_set<size_t> &touched_proj_slots, size_t &node_budget) {
    if (!expr || node_budget == 0u) {
        return false;
    }
    const ExpressionClass cls = expr->GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COLUMN_REF) {
        const BoundColumnRefExpression &cr = expr->Cast<BoundColumnRefExpression>();
        if (cr.depth != 0) {
            return false;
        }
        std::unordered_map<uint64_t, size_t>::const_iterator it =
            proj_bind_to_slot.find(PackBindingKey(cr.binding));
        if (it == proj_bind_to_slot.end() || it->second >= proj.expressions.size() ||
            !proj.expressions[it->second]) {
            return false;
        }
        const size_t sub_nodes = CountExprAstNodes(*proj.expressions[it->second], node_budget);
        if (sub_nodes > node_budget) {
            return false;
        }
        node_budget -= sub_nodes;
        touched_proj_slots.insert(it->second);
        expr = proj.expressions[it->second]->Copy();
        return true;
    }
    if (cls == ExpressionClass::BOUND_REF) {
        const BoundReferenceExpression &br = expr->Cast<BoundReferenceExpression>();
        if (br.index >= proj.expressions.size() || !proj.expressions[br.index]) {
            return false;
        }
        const size_t sub_nodes = CountExprAstNodes(*proj.expressions[br.index], node_budget);
        if (sub_nodes > node_budget) {
            return false;
        }
        node_budget -= sub_nodes;
        touched_proj_slots.insert(static_cast<size_t>(br.index));
        expr = proj.expressions[br.index]->Copy();
        return true;
    }
    if (cls == ExpressionClass::BOUND_SUBQUERY || cls == ExpressionClass::BOUND_LAMBDA ||
        cls == ExpressionClass::BOUND_LAMBDA_REF || cls == ExpressionClass::BOUND_PARAMETER) {
        return false;
    }
    bool ok = true;
    ExpressionIterator::EnumerateChildren(*expr, [&](unique_ptr<Expression> &child) {
        if (ok && child &&
            !InlineProjectionRefsInExpr(child, proj, proj_bind_to_slot, touched_proj_slots,
                                        node_budget)) {
            ok = false;
        }
    });
    return ok;
}

// General textbook SQL Functional-Dependency & Constant Group-Key Stripping:
//   - Case A (Constant key): `deps(ki)` is empty (e.g., `GROUP BY 1, col` or `GROUP BY 'c', col`).
//   - Case B (Functionally dependent key): every base column in `deps(ki)` is already an
//     independent bare discrete-type group key `k_base` in the GROUP BY list (e.g.,
//     `GROUP BY x, x - 1, x - 2, x - 3`, `GROUP BY ts, DATE_TRUNC('day', ts)`, `GROUP BY s, LENGTH(s)`).
// Strips redundant keys before hashing (and skips materializing their columns in an optional
// direct PROJECTION child on 100M rows!), then re-evaluates them ONLY on the `G` output groups.
bool TryExecuteAggregateWithStrippedGroupKeys(TcrExecRuntimeState &state, const TcrExecNode &node,
                                              const GroupedAggExecOptions *override_opts,
                                              CapturedAggWorkTable *captured_work_out,
                                              TcrDeviceTable &out_table) {
    const size_t num_keys = node.groups.size();
    const size_t num_aggs = node.expressions.size();
    if (num_keys < 2u || num_keys > TQEX_GROUPED_AGG_MAX_KEYS || node.children.size() != 1u ||
        !node.children[0]) {
        return false;
    }
    if (node.output_bindings.size() != num_keys + num_aggs ||
        node.output_types.size() != num_keys + num_aggs) {
        return false;
    }

    // Fail-closed collation checks up front so even 0-row outputs never skip collation validation.
    for (size_t k = 0u; k < num_keys; ++k) {
        if (!node.groups[k]) {
            return false;
        }
        CheckNonBinaryCollationOrThrow(*node.groups[k]);
    }

    const TcrExecNode *child_proj = nullptr;
    if (node.children[0]->kind == TcrExecNodeKind::PROJECTION &&
        node.children[0]->children.size() == 1u && node.children[0]->children[0] &&
        node.children[0]->expressions.size() == node.children[0]->output_bindings.size()) {
        child_proj = node.children[0].get();
    }

    // Attempt to resolve all group key expressions through an optional single PROJECTION layer;
    // if inlining exceeds budget or encounters unresolvable refs, analyze directly over child[0].
    bool peeled_proj = false;
    std::vector<unique_ptr<Expression>> resolved_keys(num_keys);
    std::vector<std::unordered_set<size_t>> key_proj_slots(num_keys);
    std::unordered_map<uint64_t, size_t> proj_bind_to_slot;
    if (child_proj != nullptr) {
        proj_bind_to_slot.reserve(child_proj->output_bindings.size());
        for (size_t pi = 0u; pi < child_proj->output_bindings.size(); ++pi) {
            proj_bind_to_slot[PackBindingKey(child_proj->output_bindings[pi])] = pi;
        }
        peeled_proj = true;
        for (size_t k = 0u; k < num_keys; ++k) {
            unique_ptr<Expression> cp = node.groups[k]->Copy();
            size_t budget = 64u;
            if (!InlineProjectionRefsInExpr(cp, *child_proj, proj_bind_to_slot, key_proj_slots[k],
                                            budget)) {
                peeled_proj = false;
                break;
            }
            resolved_keys[k] = std::move(cp);
        }
    }
    if (!peeled_proj) {
        for (size_t k = 0u; k < num_keys; ++k) {
            resolved_keys[k] = node.groups[k]->Copy();
            key_proj_slots[k].clear();
        }
    }
    const TcrExecNode &base_node =
        peeled_proj ? *child_proj->children[0] : *node.children[0];

    // Collect dependency sets and identify canonical bare discrete-type group keys (Pass 1).
    std::vector<std::unordered_set<uint64_t>> key_binds(num_keys);
    std::vector<std::unordered_set<idx_t>> key_refs(num_keys);
    std::vector<uint8_t> key_analyzable(num_keys, 0u);
    std::unordered_map<uint64_t, size_t> canonical_bare_bind_to_orig_k;
    std::unordered_map<idx_t, size_t> canonical_bare_ref_to_orig_k;
    std::vector<uint8_t> is_canonical_bare(num_keys, 0u);

    for (size_t k = 0u; k < num_keys; ++k) {
        const Expression &ek = *resolved_keys[k];
        CheckNonBinaryCollationOrThrow(ek);
        bool bad = false;
        if (!ek.IsVolatile() && !ek.HasSubquery() && !ExprContainsErrorFunction(ek) &&
            CollectExprRefsRecursive(ek, key_binds[k], key_refs[k], bad) && !bad) {
            key_analyzable[k] = 1u;
            const ExpressionClass cls = ek.GetExpressionClass();
            if (cls == ExpressionClass::BOUND_COLUMN_REF && IsValidFdBaseType(ek.return_type)) {
                const BoundColumnRefExpression &cr = ek.Cast<BoundColumnRefExpression>();
                if (cr.depth == 0) {
                    const uint64_t bkey = PackBindingKey(cr.binding);
                    if (canonical_bare_bind_to_orig_k.find(bkey) ==
                        canonical_bare_bind_to_orig_k.end()) {
                        canonical_bare_bind_to_orig_k[bkey] = k;
                        is_canonical_bare[k] = 1u;
                    }
                }
            } else if (cls == ExpressionClass::BOUND_REF && IsValidFdBaseType(ek.return_type)) {
                const BoundReferenceExpression &br = ek.Cast<BoundReferenceExpression>();
                if (canonical_bare_ref_to_orig_k.find(br.index) ==
                    canonical_bare_ref_to_orig_k.end()) {
                    canonical_bare_ref_to_orig_k[br.index] = k;
                    is_canonical_bare[k] = 1u;
                }
            }
        }
    }

    // When groups may be pruned before output (LIMIT / TOP_N / HAVING pushdown), stripped keys
    // must be proven non-throwing (pure non-throwing functions or ZoneMap-bounded arithmetic).
    const bool groups_can_be_pruned =
        (override_opts != nullptr &&
         (override_opts->has_limit || override_opts->min_group_count > 1ULL));
    std::unordered_map<uint64_t, IntIntervalBound> base_bounds_by_bind;
    std::unordered_map<idx_t, IntIntervalBound> base_bounds_by_ref;
    bool loaded_base_bounds = false;
    auto ensure_base_bounds = [&]() {
        if (!loaded_base_bounds) {
            CollectBaseIntBoundsFromScanTree(state, base_node, base_bounds_by_bind,
                                             base_bounds_by_ref);
            loaded_base_bounds = true;
        }
    };

    // Pass 2: Classify every non-canonical key as Case A (Constant), Case B (FD), or Kept.
    enum StripKind : uint8_t { KEEP_KEY = 0u, STRIP_CONST = 1u, STRIP_FD = 2u };
    std::vector<StripKind> strip_kinds(num_keys, KEEP_KEY);
    size_t kept_count = 0u;

    for (size_t k = 0u; k < num_keys; ++k) {
        if (is_canonical_bare[k] != 0u || key_analyzable[k] == 0u) {
            strip_kinds[k] = KEEP_KEY;
            ++kept_count;
            continue;
        }
        const bool is_const_key = key_binds[k].empty() && key_refs[k].empty();
        if (is_const_key) {
            bool safe_const = true;
            if (groups_can_be_pruned) {
                ensure_base_bounds();
                safe_const = IsExprGuaranteedNonThrowing(*resolved_keys[k], base_bounds_by_bind,
                                                         base_bounds_by_ref);
            }
            if (safe_const) {
                strip_kinds[k] = STRIP_CONST;
                continue;
            }
        } else {
            bool all_deps_covered = true;
            for (std::unordered_set<uint64_t>::const_iterator it = key_binds[k].begin();
                 it != key_binds[k].end(); ++it) {
                if (canonical_bare_bind_to_orig_k.find(*it) ==
                    canonical_bare_bind_to_orig_k.end()) {
                    all_deps_covered = false;
                    break;
                }
            }
            for (std::unordered_set<idx_t>::const_iterator it = key_refs[k].begin();
                 all_deps_covered && it != key_refs[k].end(); ++it) {
                if (canonical_bare_ref_to_orig_k.find(*it) ==
                    canonical_bare_ref_to_orig_k.end()) {
                    all_deps_covered = false;
                    break;
                }
            }
            if (all_deps_covered) {
                bool safe_fd = true;
                if (groups_can_be_pruned) {
                    ensure_base_bounds();
                    safe_fd = IsExprGuaranteedNonThrowing(*resolved_keys[k], base_bounds_by_bind,
                                                          base_bounds_by_ref);
                }
                if (safe_fd) {
                    strip_kinds[k] = STRIP_FD;
                    continue;
                }
            }
        }
        strip_kinds[k] = KEEP_KEY;
        ++kept_count;
    }

    // Never strip ALL keys (grouped agg over empty filtered input must return 0 rows, not 1 row).
    if (kept_count == 0u) {
        strip_kinds[0] = KEEP_KEY;
        kept_count = 1u;
    }
    if (kept_count == num_keys) {
        return false;
    }

    std::vector<size_t> kept_orig_indices;
    kept_orig_indices.reserve(kept_count);
    std::vector<size_t> orig_k_to_kept_pos(num_keys, static_cast<size_t>(-1));
    for (size_t k = 0u; k < num_keys; ++k) {
        if (strip_kinds[k] == KEEP_KEY) {
            orig_k_to_kept_pos[k] = kept_orig_indices.size();
            kept_orig_indices.push_back(k);
        }
    }

    // If a direct PROJECTION child was peeled, drop any projection slots used ONLY by stripped
    // group keys so redundant expressions are never materialized on full input tables.
    shared_ptr<TcrExecNode> reduced_child = node.children[0];
    std::unordered_map<idx_t, idx_t> proj_ref_remap;
    bool need_proj_ref_remap = false;
    if (peeled_proj && child_proj != nullptr) {
        std::vector<uint8_t> slot_referenced_by_stripped(child_proj->expressions.size(), 0u);
        std::vector<uint8_t> slot_needed(child_proj->expressions.size(), 0u);
        for (size_t k = 0u; k < num_keys; ++k) {
            for (std::unordered_set<size_t>::const_iterator it = key_proj_slots[k].begin();
                 it != key_proj_slots[k].end(); ++it) {
                if (*it < child_proj->expressions.size()) {
                    if (strip_kinds[k] == KEEP_KEY) {
                        slot_needed[*it] = 1u;
                    } else {
                        slot_referenced_by_stripped[*it] = 1u;
                    }
                }
            }
        }
        bool agg_refs_ok = true;
        for (size_t a = 0u; a < num_aggs && agg_refs_ok; ++a) {
            if (!node.expressions[a]) {
                continue;
            }
            std::unordered_set<uint64_t> abinds;
            std::unordered_set<idx_t> arefs;
            bool bad = false;
            if (!CollectExprRefsRecursive(*node.expressions[a], abinds, arefs, bad) || bad) {
                agg_refs_ok = false;
                break;
            }
            for (std::unordered_set<uint64_t>::const_iterator it = abinds.begin();
                 it != abinds.end(); ++it) {
                std::unordered_map<uint64_t, size_t>::const_iterator sit =
                    proj_bind_to_slot.find(*it);
                if (sit != proj_bind_to_slot.end()) {
                    slot_needed[sit->second] = 1u;
                }
            }
            for (std::unordered_set<idx_t>::const_iterator it = arefs.begin(); it != arefs.end();
                 ++it) {
                if (*it >= child_proj->expressions.size()) {
                    agg_refs_ok = false;
                    break;
                }
                slot_needed[*it] = 1u;
                need_proj_ref_remap = true;
            }
        }
        for (size_t ki = 0u; ki < kept_orig_indices.size(); ++ki) {
            std::unordered_set<uint64_t> kb;
            std::unordered_set<idx_t> kr;
            bool bad = false;
            if (CollectExprRefsRecursive(*node.groups[kept_orig_indices[ki]], kb, kr, bad) &&
                !kr.empty()) {
                need_proj_ref_remap = true;
            }
        }

        if (agg_refs_ok) {
            std::vector<size_t> kept_proj_slots;
            kept_proj_slots.reserve(child_proj->expressions.size());
            for (size_t pi = 0u; pi < child_proj->expressions.size(); ++pi) {
                // Only drop slots proven to belong exclusively to stripped keys; keep any
                // unrelated slots untouched to preserve side-effect/error semantics.
                if (slot_needed[pi] != 0u || slot_referenced_by_stripped[pi] == 0u) {
                    proj_ref_remap[static_cast<idx_t>(pi)] =
                        static_cast<idx_t>(kept_proj_slots.size());
                    kept_proj_slots.push_back(pi);
                }
            }
            if (!kept_proj_slots.empty() && kept_proj_slots.size() < child_proj->expressions.size()) {
                shared_ptr<TcrExecNode> pruned_proj = make_shared_ptr<TcrExecNode>();
                pruned_proj->kind = TcrExecNodeKind::PROJECTION;
                pruned_proj->original_type = child_proj->original_type;
                pruned_proj->table_index = child_proj->table_index;
                pruned_proj->children = child_proj->children;
                pruned_proj->expressions.reserve(kept_proj_slots.size());
                pruned_proj->output_bindings.reserve(kept_proj_slots.size());
                pruned_proj->output_types.reserve(kept_proj_slots.size());
                for (size_t j = 0u; j < kept_proj_slots.size(); ++j) {
                    const size_t pi = kept_proj_slots[j];
                    pruned_proj->expressions.push_back(child_proj->expressions[pi]->Copy());
                    pruned_proj->output_bindings.push_back(child_proj->output_bindings[pi]);
                    if (pi < child_proj->output_types.size()) {
                        pruned_proj->output_types.push_back(child_proj->output_types[pi]);
                    }
                }
                reduced_child = std::move(pruned_proj);
            } else {
                need_proj_ref_remap = false;
            }
        } else {
            need_proj_ref_remap = false;
        }
    }

    // Build reduced AGGREGATE node carrying ONLY the minimal independent key set.
    TcrExecNode reduced_agg;
    reduced_agg.kind = node.kind;
    reduced_agg.original_type = node.original_type;
    reduced_agg.table_index = node.table_index;
    reduced_agg.group_index = node.group_index;
    reduced_agg.aggregate_index = node.aggregate_index;
    reduced_agg.groupings_index = node.groupings_index;
    reduced_agg.estimated_cardinality = node.estimated_cardinality;
    reduced_agg.has_estimated_cardinality = node.has_estimated_cardinality;
    reduced_agg.children.push_back(reduced_child);
    reduced_agg.groups.reserve(kept_orig_indices.size());
    reduced_agg.output_bindings.reserve(kept_orig_indices.size() + num_aggs);
    reduced_agg.output_types.reserve(kept_orig_indices.size() + num_aggs);

    for (size_t i = 0u; i < kept_orig_indices.size(); ++i) {
        const size_t orig_k = kept_orig_indices[i];
        unique_ptr<Expression> gcopy = node.groups[orig_k]->Copy();
        if (need_proj_ref_remap && !RemapBoundRefsAllowColRefInPlace(*gcopy, proj_ref_remap)) {
            return false;
        }
        reduced_agg.groups.push_back(std::move(gcopy));
        reduced_agg.output_bindings.push_back(node.output_bindings[orig_k]);
        reduced_agg.output_types.push_back(node.output_types[orig_k]);
    }
    reduced_agg.expressions.reserve(num_aggs);
    for (size_t a = 0u; a < num_aggs; ++a) {
        unique_ptr<Expression> acopy = node.expressions[a]->Copy();
        if (need_proj_ref_remap && !RemapBoundRefsAllowColRefInPlace(*acopy, proj_ref_remap)) {
            return false;
        }
        reduced_agg.expressions.push_back(std::move(acopy));
        reduced_agg.output_bindings.push_back(node.output_bindings[num_keys + a]);
        reduced_agg.output_types.push_back(node.output_types[num_keys + a]);
    }

    TcrDeviceTable reduced_out =
        ExecuteAggregateNodeImpl(state, reduced_agg, override_opts, nullptr);
    if (captured_work_out != nullptr) {
        captured_work_out->valid = false;
    }

    const uint64_t g_rows = reduced_out.row_count;
    if (g_rows == 0ULL) {
        out_table =
            MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id);
        return true;
    }

    // Build tiny `G`-row evaluation table exposing canonical bare group keys under `base_node`'s
    // original bindings so every stripped constant & FD key evaluates on ONLY `G` rows.
    const idx_t kDummyTableIdx = std::numeric_limits<idx_t>::max();
    TcrDeviceTable key_eval_table;
    key_eval_table.row_count = g_rows;
    key_eval_table.device_id = state.device_id;
    std::unordered_map<idx_t, idx_t> base_ref_to_eval_slot;
    for (size_t i = 0u; i < kept_orig_indices.size(); ++i) {
        const size_t orig_k = kept_orig_indices[i];
        if (is_canonical_bare[orig_k] == 0u) {
            continue;
        }
        const Expression &ek = *resolved_keys[orig_k];
        if (ek.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
            key_eval_table.bindings.push_back(ek.Cast<BoundColumnRefExpression>().binding);
            key_eval_table.columns.push_back(ShareTcrColumn(reduced_out.columns[i]));
        } else if (ek.GetExpressionClass() == ExpressionClass::BOUND_REF) {
            const idx_t eval_slot = static_cast<idx_t>(key_eval_table.columns.size());
            base_ref_to_eval_slot[ek.Cast<BoundReferenceExpression>().index] = eval_slot;
            key_eval_table.bindings.push_back(ColumnBinding(kDummyTableIdx, eval_slot));
            key_eval_table.columns.push_back(ShareTcrColumn(reduced_out.columns[i]));
        }
    }
    // Ensure non-empty input columns when evaluating 0-dep constant expressions on `G` rows.
    if (key_eval_table.columns.empty() && !reduced_out.columns.empty()) {
        key_eval_table.bindings.push_back(ColumnBinding(kDummyTableIdx, 0u));
        key_eval_table.columns.push_back(ShareTcrColumn(reduced_out.columns[0]));
    }

    TcrDeviceTable final_out;
    final_out.row_count = g_rows;
    final_out.device_id = state.device_id;
    final_out.bindings = node.output_bindings;
    final_out.columns.reserve(num_keys + num_aggs);

    for (size_t k = 0u; k < num_keys; ++k) {
        if (strip_kinds[k] == KEEP_KEY) {
            final_out.columns.push_back(std::move(reduced_out.columns[orig_k_to_kept_pos[k]]));
            continue;
        }
        const Expression &ek = *resolved_keys[k];
        TcrDeviceColumn scol;
        if (ek.GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
            const BoundConstantExpression &c = ek.Cast<BoundConstantExpression>();
            scol = MakeConstantColumnOnGpu(c.value, node.output_types[k], g_rows, state.device_id);
        } else if (ek.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF &&
                   canonical_bare_bind_to_orig_k.find(
                       PackBindingKey(ek.Cast<BoundColumnRefExpression>().binding)) !=
                       canonical_bare_bind_to_orig_k.end()) {
            const size_t base_orig_k =
                canonical_bare_bind_to_orig_k[PackBindingKey(
                    ek.Cast<BoundColumnRefExpression>().binding)];
            scol = ShareTcrColumn(base_orig_k < final_out.columns.size()
                                      ? final_out.columns[base_orig_k]
                                      : reduced_out.columns[orig_k_to_kept_pos[base_orig_k]]);
        } else {
            unique_ptr<Expression> eval_expr = ek.Copy();
            if (!base_ref_to_eval_slot.empty()) {
                (void)RemapBoundRefsAllowColRefInPlace(*eval_expr, base_ref_to_eval_slot);
            }
            scol = EvaluateExprOnGpu(state, key_eval_table, *eval_expr,
                                     ExprLoweringSite::GROUP_BY_KEY);
        }
        if (scol.logical_type != node.output_types[k]) {
            TqexTcrDType dst_dt = scol.dtype;
            TryMapLogicalTypeToBridgeDType(node.output_types[k], dst_dt);
            if (scol.dtype != dst_dt) {
                scol = CastColumnOnGpu(state, scol, node.output_types[k]);
            } else {
                scol.logical_type = node.output_types[k];
            }
        }
        final_out.columns.push_back(std::move(scol));
    }

    const size_t agg_base = kept_orig_indices.size();
    for (size_t a = 0u; a < num_aggs; ++a) {
        final_out.columns.push_back(std::move(reduced_out.columns[agg_base + a]));
    }
    out_table = std::move(final_out);
    return true;
}

TcrDeviceTable ExecuteAggregateNodeImpl(TcrExecRuntimeState &state, const TcrExecNode &node,
                                        const GroupedAggExecOptions *override_opts,
                                        CapturedAggWorkTable *captured_work_out) {
    if (override_opts == nullptr) {
        TcrDeviceTable meta_out;
        if (TryTzdbMetadataCountStar(state, node, meta_out)) {
            return meta_out;
        }
#ifdef TQEX_PACKED_VARCHAR_130
        if (TryResidentAlgebraicCseUngroupedAgg(state, node, meta_out)) {
            return meta_out;
        }
        if (TryStoreFilteredCountStar(state, node, meta_out)) {
            return meta_out;
        }
#endif
    }

    if (node.groups.size() >= 2u) {
        TcrDeviceTable stripped_out;
        if (TryExecuteAggregateWithStrippedGroupKeys(state, node, override_opts, captured_work_out,
                                                     stripped_out)) {
            return stripped_out;
        }
    }

    TcrDeviceTable input;
    LocalDictPreAggPlan ld_plan;
    const bool block_a3_for_a8 =
        (state.forced_variant != "agg.a3_compressed_preagg" && override_opts != nullptr &&
         override_opts->has_limit &&
         override_opts->order_by_agg_idx == std::numeric_limits<uint32_t>::max());
#ifdef TQEX_PACKED_VARCHAR_130
    if (!block_a3_for_a8 && node.groups.size() == 1u) {
        TcrDeviceTable s1_slice_out;
        if (TryExecuteZeroCopyLocalDictSliceGroupAgg(state, node, override_opts, s1_slice_out)) {
            if (captured_work_out != nullptr) {
                captured_work_out->valid = false;
            }
            return s1_slice_out;
        }
    }
#endif
    if (!block_a3_for_a8 && AnalyzeLocalDictPreAggPlan(state, node, ld_plan)) {
        TcrDeviceTable base_input = ExecuteTcrExecNode(state, *ld_plan.base_child);
        EnsureHostTableUploadedToGpu(state, base_input);
        if (base_input.row_count == 0ULL) {
            if (!node.groups.empty()) {
                RecordEmptyGroupedAggVariant(state, override_opts);
            }
            return MakeEmptyTableFromSchema(node.output_types, node.output_bindings,
                                            state.device_id);
        }
        TcrDeviceTable preagg_out;
        if (TryExecuteLocalDictCompressedPreAgg(state, node, ld_plan, base_input, override_opts,
                                                preagg_out)) {
            if (captured_work_out != nullptr) {
                captured_work_out->valid = false;
            }
            return preagg_out;
        }
        // Ineligible at runtime (e.g. non-LocalDict segments or cardinality ratio above cap):
        // finish replaying peeled PROJECTION layers on `base_input` with zero duplicate scan work.
        input = std::move(base_input);
        for (size_t p = ld_plan.below_projs.size(); p > 0u; --p) {
            input = ExecuteProjectionNodeWithInput(state, *ld_plan.below_projs[p - 1u],
                                                   std::move(input));
        }
        EnsureHostTableUploadedToGpu(state, input);
    } else {
        input = ExecuteTcrExecNode(state, *node.children[0]);
        EnsureHostTableUploadedToGpu(state, input);
    }

    const size_t num_keys = node.groups.size();
    const size_t num_aggs = node.expressions.size();
    if (num_keys > TQEX_GROUPED_AGG_MAX_KEYS) {
        throw NotImplementedException("Aggregate exceeds GPU key slot limit (16)");
    }

    // Grouped aggregation over 0 input rows always produces 0 output rows.
    if (num_keys > 0 && input.row_count == 0ULL) {
        RecordEmptyGroupedAggVariant(state, override_opts);
        return MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id);
    }

    if (input.has_filter_bitmask) {
        bool need_compact_for_err = false;
        for (size_t k = 0; !need_compact_for_err && k < num_keys; ++k) {
            if (node.groups[k] && ExprContainsErrorFunction(*node.groups[k])) {
                need_compact_for_err = true;
            }
        }
        for (size_t a = 0; !need_compact_for_err && a < num_aggs; ++a) {
            if (node.expressions[a] &&
                node.expressions[a]->GetExpressionClass() == ExpressionClass::BOUND_AGGREGATE) {
                const BoundAggregateExpression &agg =
                    node.expressions[a]->Cast<BoundAggregateExpression>();
                for (size_t c = 0; !need_compact_for_err && c < agg.children.size(); ++c) {
                    if (agg.children[c] && ExprContainsErrorFunction(*agg.children[c])) {
                        need_compact_for_err = true;
                    }
                }
                if (!need_compact_for_err && agg.filter &&
                    ExprContainsErrorFunction(*agg.filter)) {
                    need_compact_for_err = true;
                }
            }
        }
        if (need_compact_for_err) {
            EnsureCompactedOnGpu(input, state.device_id);
            if (num_keys > 0 && input.row_count == 0ULL) {
                RecordEmptyGroupedAggVariant(state, override_opts);
                return MakeEmptyTableFromSchema(node.output_types, node.output_bindings,
                                                state.device_id);
            }
        }
    }

    // Build working GPU table holding pre-evaluated group keys and aggregate inputs.
    // When `input` carries a lazy filter bitmask, retry once after compacting if a masked-out
    // row triggers an arithmetic overflow or conversion error during expression evaluation.
    TcrDeviceTable work_table;
    std::vector<TqexGroupKeySpec> key_specs;
    std::vector<PreparedAggItem> items;
    const bool synthetic_count = (num_aggs == 0);

    for (int eval_pass = 0; eval_pass < 2; ++eval_pass) {
        try {
            work_table = TcrDeviceTable();
            work_table.row_count = input.row_count;
            work_table.device_id = state.device_id;
            work_table.has_filter_bitmask = input.has_filter_bitmask;
            if (input.has_filter_bitmask) {
                work_table.filter_bitmask = input.filter_bitmask.Share();
            }

            key_specs.clear();
            key_specs.reserve(num_keys);
            for (size_t k = 0; k < num_keys; ++k) {
                CheckNonBinaryCollationOrThrow(*node.groups[k]);
                TcrDeviceColumn key_col = EvaluateExprOnGpu(state, input, *node.groups[k],
                                                            ExprLoweringSite::GROUP_BY_KEY);
                TqexGroupKeySpec ks;
                std::memset(&ks, 0, sizeof(ks));
                ks.col_idx = static_cast<uint32_t>(work_table.columns.size());
                work_table.columns.push_back(std::move(key_col));
                key_specs.push_back(ks);
            }

            items.clear();
            items.reserve(synthetic_count ? 1u : num_aggs);

            if (synthetic_count) {
                PreparedAggItem dummy;
                dummy.agg_op = TQEX_GAGG_OP_COUNT_STAR;
                dummy.return_type = LogicalType::BIGINT;
                dummy.kernel_out_dtype = TQEX_TCR_I64;
                items.push_back(std::move(dummy));
            } else {
                for (size_t a = 0; a < num_aggs; ++a) {
                    if (node.expressions[a]->GetExpressionClass() !=
                        ExpressionClass::BOUND_AGGREGATE) {
                        throw InternalException("Non-aggregate expression inside AGGREGATE node");
                    }
                    const BoundAggregateExpression &agg =
                        node.expressions[a]->Cast<BoundAggregateExpression>();
                    CheckNonBinaryCollationOrThrow(agg);
                    if (agg.order_bys && !agg.order_bys->orders.empty()) {
                        throw NotImplementedException("Ordered aggregate expressions are unsupported");
                    }

                    const std::string lname = StringUtil::Lower(agg.function.name);
                    const bool is_distinct = agg.IsDistinct();
                    PreparedAggItem item;
                    item.return_type = agg.return_type;

                    if (lname == "count_star" || (lname == "count" && agg.children.empty())) {
                        item.agg_op = TQEX_GAGG_OP_COUNT_STAR;
                        item.kernel_out_dtype = TQEX_TCR_I64;
                    } else if (lname == "count") {
                        item.agg_op = is_distinct ? TQEX_GAGG_OP_COUNT_DISTINCT : TQEX_GAGG_OP_COUNT;
                        item.has_value_col = true;
                        item.kernel_out_dtype = TQEX_TCR_I64;
                    } else if (lname == "sum" || lname == "sum_no_overflow" || lname == "fsum") {
                        if (is_distinct) {
                            throw NotImplementedException("SUM(DISTINCT) is unsupported on GPU");
                        }
                        item.has_value_col = true;
                        if (agg.return_type.id() == LogicalTypeId::DOUBLE ||
                            agg.return_type.id() == LogicalTypeId::FLOAT) {
                            item.agg_op = TQEX_GAGG_OP_SUM_F64;
                            item.kernel_out_dtype = TQEX_TCR_F64;
                        } else {
                            item.agg_op = TQEX_GAGG_OP_SUM_I128;
                            item.kernel_out_dtype = TQEX_TCR_I128;
                        }
                    } else if (lname == "avg") {
                        if (is_distinct) {
                            throw NotImplementedException("AVG(DISTINCT) is unsupported on GPU");
                        }
                        item.agg_op = TQEX_GAGG_OP_AVG;
                        item.has_value_col = true;
                        item.kernel_out_dtype = TQEX_TCR_F64;
                    } else if (lname == "min" || lname == "first" || lname == "any_value" ||
                               lname == "arbitrary") {
                        item.agg_op = TQEX_GAGG_OP_MIN;
                        item.has_value_col = true;
                        if (!TryMapLogicalTypeToBridgeDType(agg.return_type,
                                                            item.kernel_out_dtype)) {
                            throw NotImplementedException("Unsupported MIN/FIRST return type: " +
                                                          agg.return_type.ToString());
                        }
                    } else if (lname == "max") {
                        item.agg_op = TQEX_GAGG_OP_MAX;
                        item.has_value_col = true;
                        if (!TryMapLogicalTypeToBridgeDType(agg.return_type,
                                                            item.kernel_out_dtype)) {
                            throw NotImplementedException("Unsupported MAX return type: " +
                                                          agg.return_type.ToString());
                        }
                    } else if (lname == "var_samp" || lname == "variance") {
                        item.agg_op = TQEX_GAGG_OP_VAR_SAMP;
                        item.has_value_col = true;
                        item.kernel_out_dtype = TQEX_TCR_F64;
                    } else if (lname == "var_pop") {
                        item.agg_op = TQEX_GAGG_OP_VAR_POP;
                        item.has_value_col = true;
                        item.kernel_out_dtype = TQEX_TCR_F64;
                    } else if (lname == "stddev_samp" || lname == "stddev") {
                        item.agg_op = TQEX_GAGG_OP_STDDEV_SAMP;
                        item.has_value_col = true;
                        item.kernel_out_dtype = TQEX_TCR_F64;
                    } else if (lname == "stddev_pop") {
                        item.agg_op = TQEX_GAGG_OP_STDDEV_POP;
                        item.has_value_col = true;
                        item.kernel_out_dtype = TQEX_TCR_F64;
                    } else {
                        throw NotImplementedException("Unsupported GPU aggregate function: " +
                                                      agg.function.name);
                    }

                    if (item.has_value_col) {
                        if (agg.children.empty()) {
                            throw InternalException(
                                "Aggregate missing required input child expression");
                        }
                        TcrDeviceColumn val_col = EvaluateExprOnGpu(
                            state, input, *agg.children[0], ExprLoweringSite::AGG_INPUT);
                        const LogicalType &val_ltype = agg.children[0]->return_type;
                        if (val_ltype.id() == LogicalTypeId::DECIMAL) {
                            const uint8_t dec_s = DecimalType::GetScale(val_ltype);
                            if (item.agg_op == TQEX_GAGG_OP_AVG && dec_s > 0u) {
                                item.decimal_post_scale = dec_s;
                            } else if ((item.agg_op == TQEX_GAGG_OP_SUM_F64 ||
                                        item.agg_op == TQEX_GAGG_OP_VAR_SAMP ||
                                        item.agg_op == TQEX_GAGG_OP_VAR_POP ||
                                        item.agg_op == TQEX_GAGG_OP_STDDEV_SAMP ||
                                        item.agg_op == TQEX_GAGG_OP_STDDEV_POP) &&
                                       dec_s > 0u) {
                                val_col = CastColumnOnGpu(state, val_col, LogicalType::DOUBLE);
                            }
                        }
                        if ((item.agg_op == TQEX_GAGG_OP_MIN || item.agg_op == TQEX_GAGG_OP_MAX) &&
                            val_col.dtype == TQEX_TCR_VARCHAR) {
                            item.varchar_out_cap =
                                val_col.IsStoreRef() ? 0ULL
                                                     : std::max<uint64_t>(16ULL, val_col.byte_count);
                        }
                        item.value_col_idx = static_cast<uint32_t>(work_table.columns.size());
                        work_table.columns.push_back(std::move(val_col));
                    }

                    if (agg.filter) {
                        TcrDeviceColumn fcol = EvaluateExprOnGpu(state, input, *agg.filter,
                                                                 ExprLoweringSite::AGG_FILTER);
                        if (fcol.dtype != TQEX_TCR_BOOL) {
                            fcol = CastColumnOnGpu(state, fcol, LogicalType::BOOLEAN);
                        }
                        item.filter_bitmask = PackBoolColumnToBitmaskOnGpu(fcol, state.device_id);
                        item.has_filter_mask = true;
                    }

                    items.push_back(std::move(item));
                }
            }
            break;
        } catch (const OutOfRangeException &) {
            if (eval_pass == 0 && input.has_filter_bitmask) {
                EnsureCompactedOnGpu(input, state.device_id);
                if (num_keys > 0 && input.row_count == 0ULL) {
                    RecordEmptyGroupedAggVariant(state, override_opts);
                    return MakeEmptyTableFromSchema(node.output_types, node.output_bindings,
                                                    state.device_id);
                }
                continue;
            }
            throw;
        } catch (const ConversionException &) {
            if (eval_pass == 0 && input.has_filter_bitmask) {
                EnsureCompactedOnGpu(input, state.device_id);
                if (num_keys > 0 && input.row_count == 0ULL) {
                    RecordEmptyGroupedAggVariant(state, override_opts);
                    return MakeEmptyTableFromSchema(node.output_types, node.output_bindings,
                                                    state.device_id);
                }
                continue;
            }
            throw;
        }
    }

    // Native grouped_agg requires non-empty input_table->cols even for ungrouped COUNT(*).
    if (work_table.columns.empty()) {
        work_table.columns.push_back(MakeConstantColumnOnGpu(
            Value::TINYINT(0), LogicalType::TINYINT, input.row_count, state.device_id));
    }

    std::vector<TqexGroupAggSpec> agg_specs;
    std::vector<LogicalType> out_agg_types;
    std::vector<TqexTcrDType> out_agg_dtypes;
    std::vector<uint64_t> out_agg_vcaps;
    agg_specs.reserve(items.size());
    out_agg_types.reserve(items.size());
    out_agg_dtypes.reserve(items.size());
    out_agg_vcaps.reserve(items.size());
    for (size_t i = 0; i < items.size(); ++i) {
        TqexGroupAggSpec as;
        std::memset(&as, 0, sizeof(as));
        as.agg_op = static_cast<int32_t>(items[i].agg_op);
        as.value_col_idx = items[i].value_col_idx;
        as.distinct_tier_hint = TQEX_GAGG_DISTINCT_AUTO;
        as.has_filter_mask = items[i].has_filter_mask ? 1u : 0u;
        as.d_filter_bitmask_or_null =
            items[i].has_filter_mask ? items[i].filter_bitmask.As<uint64_t>() : nullptr;
        agg_specs.push_back(as);
        out_agg_types.push_back(items[i].return_type);
        out_agg_dtypes.push_back(items[i].kernel_out_dtype);
        out_agg_vcaps.push_back(items[i].varchar_out_cap);
    }

    int32_t variant_hint = TQEX_GAGG_VARIANT_AUTO;
    int32_t parsed_hint = TQEX_GAGG_VARIANT_AUTO;
    if (TryParseForcedAggVariant(state.forced_variant, parsed_hint)) {
        if ((parsed_hint == TQEX_GAGG_VARIANT_A0_TREE_RLE && num_keys > 0) ||
            (parsed_hint != TQEX_GAGG_VARIANT_A0_TREE_RLE && num_keys == 0)) {
            throw NotImplementedException("INELIGIBLE_FORCED_VARIANT: " + state.forced_variant);
        }
        variant_hint = parsed_hint;
    }

    GroupedAggExecOptions eff_opts;
    if (override_opts != nullptr) {
        eff_opts = *override_opts;
    }
    if (eff_opts.estimated_ndv == 0ULL && num_keys > 0) {
        eff_opts.estimated_ndv = EstimateGroupedAggNdv(state, node, input.row_count);
    }
    if (!eff_opts.has_limit && num_keys > 0 && input.row_count >= 2000000ULL) {
        bool has_computed_key = false;
        const TcrExecNode *child_proj =
            (!node.children.empty() && node.children[0] &&
             node.children[0]->kind == TcrExecNodeKind::PROJECTION)
                ? node.children[0].get()
                : nullptr;
        for (size_t k = 0u; k < num_keys && !has_computed_key; ++k) {
            if (!node.groups[k]) {
                continue;
            }
            if (!IsBareColumnOrBoundRef(*node.groups[k])) {
                has_computed_key = true;
            } else if (child_proj != nullptr) {
                if (node.groups[k]->GetExpressionClass() == ExpressionClass::BOUND_REF) {
                    const BoundReferenceExpression &br =
                        node.groups[k]->Cast<BoundReferenceExpression>();
                    if (br.index < child_proj->expressions.size() &&
                        child_proj->expressions[br.index] &&
                        !IsBareColumnOrBoundRef(*child_proj->expressions[br.index])) {
                        has_computed_key = true;
                    }
                } else if (node.groups[k]->GetExpressionClass() ==
                           ExpressionClass::BOUND_COLUMN_REF) {
                    const BoundColumnRefExpression &cr =
                        node.groups[k]->Cast<BoundColumnRefExpression>();
                    for (size_t pi = 0u; pi < child_proj->output_bindings.size() &&
                                         pi < child_proj->expressions.size();
                         ++pi) {
                        if (child_proj->output_bindings[pi] == cr.binding) {
                            if (child_proj->expressions[pi] &&
                                !IsBareColumnOrBoundRef(*child_proj->expressions[pi])) {
                                has_computed_key = true;
                            }
                            break;
                        }
                    }
                }
            }
        }
        if (has_computed_key) {
            eff_opts.estimated_ndv = std::max<uint64_t>(
                eff_opts.estimated_ndv, std::min<uint64_t>(input.row_count, 4194304ULL));
        }
    }

    TcrDeviceBuffer d_rep_row_ids;
    std::vector<TcrDeviceColumn> out_key_cols;
    std::vector<TcrDeviceColumn> out_agg_cols;
    TqexGroupAggResultDesc res_desc;
    std::memset(&res_desc, 0, sizeof(res_desc));
    if (num_keys == 0u && agg_specs.size() > TQEX_GROUPED_AGG_MAX_AGGS) {
        out_agg_cols.reserve(agg_specs.size());
        for (size_t off = 0u; off < agg_specs.size(); off += TQEX_GROUPED_AGG_MAX_AGGS) {
            const size_t end = std::min(off + static_cast<size_t>(TQEX_GROUPED_AGG_MAX_AGGS),
                                        agg_specs.size());
            std::vector<TqexGroupAggSpec> sub_specs(agg_specs.begin() + off,
                                                    agg_specs.begin() + end);
            std::vector<LogicalType> sub_types(out_agg_types.begin() + off,
                                               out_agg_types.begin() + end);
            std::vector<TqexTcrDType> sub_dtypes(out_agg_dtypes.begin() + off,
                                                 out_agg_dtypes.begin() + end);
            std::vector<uint64_t> sub_vcaps(out_agg_vcaps.begin() + off,
                                            out_agg_vcaps.begin() + end);
            TcrDeviceBuffer sub_rep;
            std::vector<TcrDeviceColumn> sub_key_cols;
            std::vector<TcrDeviceColumn> sub_agg_cols;
            TqexGroupAggResultDesc sub_desc;
            RunGroupedAggWithRetry(state, work_table, key_specs, sub_specs, sub_types, sub_dtypes,
                                   sub_vcaps, variant_hint, true, &eff_opts, sub_rep, sub_key_cols,
                                   sub_agg_cols, sub_desc);
            res_desc = sub_desc;
            for (size_t i = 0u; i < sub_agg_cols.size(); ++i) {
                out_agg_cols.push_back(std::move(sub_agg_cols[i]));
            }
        }
    } else if (num_keys > 0u && agg_specs.size() > TQEX_GROUPED_AGG_MAX_AGGS) {
        // Multi-batch grouped aggregation for >16 aggregate expressions:
        // execute in batches of 16 over the same keys, deterministically align each batch on GPU
        // via SortV2 over all group keys (O(G log G)), and concatenate aggregate columns 1-to-1.
        GroupedAggExecOptions batch_opts = eff_opts;
        batch_opts.has_limit = false;
        batch_opts.limit_k = 0ULL;
        batch_opts.offset_m = 0ULL;
        batch_opts.order_by_agg_idx = std::numeric_limits<uint32_t>::max();
        batch_opts.order_desc = false;

        std::vector<TqexSortKeySpec> align_key_specs(num_keys);
        for (size_t k = 0; k < num_keys; ++k) {
            std::memset(&align_key_specs[k], 0, sizeof(TqexSortKeySpec));
            align_key_specs[k].col_idx = static_cast<uint32_t>(k);
            align_key_specs[k].order_flags = TQEX_TCR_ORDER_ASC | TQEX_TCR_ORDER_NULLS_FIRST;
        }
        TqexSortPlanDesc align_plan;
        std::memset(&align_plan, 0, sizeof(align_plan));
        align_plan.num_keys = static_cast<uint32_t>(num_keys);
        align_plan.stable_tiebreak = 1u;
        align_plan.has_limit = 0u;
        align_plan.keys = &align_key_specs[0];

        out_agg_cols.reserve(agg_specs.size());
        uint64_t expected_groups = 0ULL;
        for (size_t off = 0u; off < agg_specs.size(); off += TQEX_GROUPED_AGG_MAX_AGGS) {
            const size_t end = std::min(off + static_cast<size_t>(TQEX_GROUPED_AGG_MAX_AGGS),
                                        agg_specs.size());
            std::vector<TqexGroupAggSpec> sub_specs(agg_specs.begin() + off,
                                                    agg_specs.begin() + end);
            std::vector<LogicalType> sub_types(out_agg_types.begin() + off,
                                               out_agg_types.begin() + end);
            std::vector<TqexTcrDType> sub_dtypes(out_agg_dtypes.begin() + off,
                                                 out_agg_dtypes.begin() + end);
            std::vector<uint64_t> sub_vcaps(out_agg_vcaps.begin() + off,
                                            out_agg_vcaps.begin() + end);
            TcrDeviceBuffer sub_rep;
            std::vector<TcrDeviceColumn> sub_key_cols;
            std::vector<TcrDeviceColumn> sub_agg_cols;
            TqexGroupAggResultDesc sub_desc;
            RunGroupedAggWithRetry(state, work_table, key_specs, sub_specs, sub_types, sub_dtypes,
                                   sub_vcaps, variant_hint, true, &batch_opts, sub_rep,
                                   sub_key_cols, sub_agg_cols, sub_desc);
            if (off == 0u) {
                expected_groups = sub_desc.out_num_groups;
                res_desc = sub_desc;
                batch_opts.estimated_ndv = std::max<uint64_t>(1ULL, expected_groups);
            } else if (sub_desc.out_num_groups != expected_groups) {
                throw InternalException(
                    "Multi-batch grouped aggregate group count mismatch across batches");
            }
            if (expected_groups <= 1ULL) {
                if (off == 0u) {
                    out_key_cols = std::move(sub_key_cols);
                }
                for (size_t i = 0u; i < sub_agg_cols.size(); ++i) {
                    out_agg_cols.push_back(std::move(sub_agg_cols[i]));
                }
                continue;
            }

            TcrDeviceTable sort_key_tbl;
            sort_key_tbl.row_count = expected_groups;
            sort_key_tbl.device_id = state.device_id;
            sort_key_tbl.columns.reserve(num_keys);
            for (size_t k = 0; k < num_keys; ++k) {
                sort_key_tbl.columns.push_back(ShareTcrColumn(sub_key_cols[k]));
            }
            std::vector<TqexTcrColumnView> sort_key_views;
            const TqexTcrTableDesc sort_key_desc = sort_key_tbl.BuildTableDesc(sort_key_views);
            TcrDeviceBuffer d_order_ids(expected_groups * sizeof(uint32_t), state.device_id);
            uint64_t sorted_cnt = 0ULL;
            DispatchSortV2MultiKey(sort_key_desc, align_plan, d_order_ids.As<uint32_t>(),
                                   &sorted_cnt, state.device_id);
            state.RecordKernelLaunch(1ULL);
            if (sorted_cnt != expected_groups) {
                throw InternalException("Multi-batch grouped aggregate key alignment failed");
            }
            if (off == 0u) {
                out_key_cols.reserve(num_keys);
                for (size_t k = 0; k < num_keys; ++k) {
                    out_key_cols.push_back(GatherTcrColumn(sub_key_cols[k],
                                                           d_order_ids.As<int32_t>(),
                                                           expected_groups, false,
                                                           state.device_id));
                }
            }
            for (size_t i = 0u; i < sub_agg_cols.size(); ++i) {
                out_agg_cols.push_back(GatherTcrColumn(sub_agg_cols[i], d_order_ids.As<int32_t>(),
                                                       expected_groups, false, state.device_id));
            }
        }
    } else {
        RunGroupedAggWithRetry(state, work_table, key_specs, agg_specs, out_agg_types,
                               out_agg_dtypes, out_agg_vcaps, variant_hint, true, &eff_opts,
                               d_rep_row_ids, out_key_cols, out_agg_cols, res_desc);
    }

    TcrDeviceTable out;
    out.row_count = res_desc.out_num_groups;
    out.device_id = state.device_id;
    out.bindings = node.output_bindings;
    out.columns.reserve(num_keys + num_aggs);

    for (size_t k = 0; k < out_key_cols.size(); ++k) {
        out.columns.push_back(std::move(out_key_cols[k]));
    }
    if (!synthetic_count) {
        for (size_t a = 0; a < out_agg_cols.size(); ++a) {
            TcrDeviceColumn col = std::move(out_agg_cols[a]);
            if (items[a].decimal_post_scale > 0u) {
                col = ScaleDecimalF64OnGpu(state, col, items[a].decimal_post_scale);
            }
            TqexTcrDType target_dt = col.dtype;
            TryMapLogicalTypeToBridgeDType(items[a].return_type, target_dt);
            if (col.dtype != target_dt) {
                col = CastColumnOnGpu(state, col, items[a].return_type);
            } else {
                col.logical_type = items[a].return_type;
            }
            out.columns.push_back(std::move(col));
        }
    }
    if (captured_work_out != nullptr) {
        captured_work_out->work_table = std::move(work_table);
        captured_work_out->items = std::move(items);
        captured_work_out->valid = true;
    }
    return out;
}

} // namespace

TcrDeviceTable ExecuteAggregateNode(TcrExecRuntimeState &state, const TcrExecNode &node) {
    return ExecuteAggregateNodeImpl(state, node, nullptr);
}

TcrDeviceTable DeduplicateTableOnGpu(TcrExecRuntimeState &state, const TcrDeviceTable &input,
                                     const std::vector<idx_t> &key_col_indices) {
    if (input.row_count == 0ULL) {
        TcrDeviceTable empty;
        empty.row_count = 0ULL;
        empty.device_id = state.device_id;
        empty.bindings = input.bindings;
        empty.columns.reserve(input.columns.size());
        for (size_t c = 0; c < input.columns.size(); ++c) {
            empty.columns.push_back(AllocateDeviceColumn(
                input.columns[c].logical_type, input.columns[c].dtype, 0ULL, 0ULL, true,
                state.device_id));
        }
        return empty;
    }
    if (key_col_indices.empty()) {
        if (input.has_filter_bitmask) {
            TcrDeviceBuffer d_ids(input.row_count * sizeof(uint32_t), state.device_id);
            uint64_t surv = 0ULL;
            const TcrPrimitivesApiTable &papi = GetTcrPrimitivesApi();
            CheckTcrStatus(papi.select_nonzero(nullptr, input.filter_bitmask.As<uint64_t>(),
                                               input.row_count, d_ids.As<uint32_t>(), &surv,
                                               state.device_id),
                           "DeduplicateTableOnGpu:empty_keys_select_nonzero");
            state.RecordKernelLaunch(1ULL);
            if (surv == 0ULL) {
                TcrDeviceTable empty;
                empty.row_count = 0ULL;
                empty.device_id = state.device_id;
                empty.bindings = input.bindings;
                empty.columns.reserve(input.columns.size());
                for (size_t c = 0; c < input.columns.size(); ++c) {
                    empty.columns.push_back(AllocateDeviceColumn(
                        input.columns[c].logical_type, input.columns[c].dtype, 0ULL, 0ULL, true,
                        state.device_id));
                }
                return empty;
            }
            return GatherTcrTable(input, d_ids.As<int32_t>(), 1ULL, false, state.device_id);
        }
        return SliceTcrTable(input, 0ULL, 1ULL, state.device_id);
    }
    if (key_col_indices.size() > TQEX_GROUPED_AGG_MAX_KEYS) {
        throw NotImplementedException("GPU deduplication exceeds 16 key columns");
    }

    std::vector<TqexGroupKeySpec> key_specs;
    key_specs.reserve(key_col_indices.size());
    for (size_t k = 0; k < key_col_indices.size(); ++k) {
        CheckNonBinaryCollationInTypeOrThrow(input.columns[key_col_indices[k]].logical_type);
        TqexGroupKeySpec ks;
        std::memset(&ks, 0, sizeof(ks));
        ks.col_idx = static_cast<uint32_t>(key_col_indices[k]);
        key_specs.push_back(ks);
    }

    std::vector<TqexGroupAggSpec> agg_specs(1);
    std::memset(&agg_specs[0], 0, sizeof(TqexGroupAggSpec));
    agg_specs[0].agg_op = TQEX_GAGG_OP_COUNT_STAR;

    std::vector<LogicalType> agg_types;
    agg_types.push_back(LogicalType::BIGINT);
    std::vector<TqexTcrDType> agg_dtypes;
    agg_dtypes.push_back(TQEX_TCR_I64);
    std::vector<uint64_t> agg_vcaps;
    agg_vcaps.push_back(0ULL);

    TcrDeviceBuffer d_rep_row_ids;
    std::vector<TcrDeviceColumn> out_key_cols;
    std::vector<TcrDeviceColumn> out_agg_cols;
    TqexGroupAggResultDesc res_desc;
    RunGroupedAggWithRetry(state, input, key_specs, agg_specs, agg_types, agg_dtypes, agg_vcaps,
                           TQEX_GAGG_VARIANT_AUTO, false, nullptr, d_rep_row_ids, out_key_cols,
                           out_agg_cols, res_desc);

    return GatherTcrTable(input, d_rep_row_ids.As<int32_t>(), res_desc.out_num_groups, false,
                          state.device_id);
}

// ============================================================================
// Multi-Key Sort / Bounded TopN (SortV2), Fused AGGREGATE+TOP_N, Late-Mat TopN,
// Limit (with A8 Fusion) & Distinct
// ============================================================================

namespace {

TcrDeviceTable ApplyProjectionOnTable(TcrExecRuntimeState &state, const TcrExecNode &proj_node,
                                      const TcrDeviceTable &input) {
    if (IsHostBackedTcrTable(input)) {
        shared_ptr<ColumnDataCollection> in_coll = GetHostBackedCollection(state, input);
        if (in_coll) {
            vector<LogicalType> proj_types;
            proj_types.reserve(proj_node.expressions.size());
            bool types_ok = !proj_node.expressions.empty();
            for (size_t i = 0u; i < proj_node.expressions.size(); ++i) {
                if (!proj_node.expressions[i]) {
                    types_ok = false;
                    break;
                }
                proj_types.push_back(proj_node.expressions[i]->return_type);
            }
            if (types_ok) {
                shared_ptr<ColumnDataCollection> proj_coll =
                    make_shared_ptr<ColumnDataCollection>(state.exec_ctx.client, proj_types);
                if (TryExecuteHostProjectionOnCollection(state, proj_node, *in_coll, input.bindings,
                                                         *proj_coll)) {
                    return MakeHostBackedTcrTable(state, proj_coll, proj_node.output_bindings);
                }
            }
        }
    }
    TcrDeviceTable out;
    out.row_count = input.row_count;
    out.device_id = state.device_id;
    out.bindings = proj_node.output_bindings;
    out.has_filter_bitmask = input.has_filter_bitmask;
    if (input.has_filter_bitmask) {
        out.filter_bitmask = input.filter_bitmask.Share();
    }
    out.columns.reserve(proj_node.expressions.size());
    for (size_t i = 0; i < proj_node.expressions.size(); ++i) {
        out.columns.push_back(EvaluateExprOnGpu(state, input, *proj_node.expressions[i],
                                                ExprLoweringSite::PROJECTION));
    }
    return out;
}

// Returns true iff `fn` is DuckDB's strictly monotonic, bijective integral decompression wrapper
// `__internal_decompress_integral_*(x, min_val) = x + min_val` over an unsigned integral child
// and a non-null constant offset. Preserves exact ASC/DESC ordering and NULL positions.
bool IsStrictMonotonicDecompressIntegral(const BoundFunctionExpression &fn) {
    if (fn.children.size() != 2u || !fn.children[0] || !fn.children[1]) {
        return false;
    }
    if (fn.children[1]->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) {
        return false;
    }
    const BoundConstantExpression &min_const = fn.children[1]->Cast<BoundConstantExpression>();
    if (min_const.value.IsNull()) {
        return false;
    }
    const std::string lname = StringUtil::Lower(fn.function.name);
    if (lname != "__internal_decompress_integral_smallint" &&
        lname != "__internal_decompress_integral_integer" &&
        lname != "__internal_decompress_integral_bigint" &&
        lname != "__internal_decompress_integral_hugeint" &&
        lname != "__internal_decompress_integral_usmallint" &&
        lname != "__internal_decompress_integral_uinteger" &&
        lname != "__internal_decompress_integral_ubigint" &&
        lname != "__internal_decompress_integral_uhugeint") {
        return false;
    }
    const LogicalTypeId in_id = fn.children[0]->return_type.id();
    return in_id == LogicalTypeId::UTINYINT || in_id == LogicalTypeId::USMALLINT ||
           in_id == LogicalTypeId::UINTEGER || in_id == LogicalTypeId::UBIGINT;
}

const Expression *PeelMonotonicOrderCast(const Expression *expr) {
    while (expr != nullptr) {
        if (expr->GetExpressionClass() == ExpressionClass::BOUND_FUNCTION) {
            const BoundFunctionExpression &fn = expr->Cast<BoundFunctionExpression>();
            if (IsStrictMonotonicDecompressIntegral(fn)) {
                expr = fn.children[0].get();
                continue;
            }
            break;
        }
        if (expr->GetExpressionClass() != ExpressionClass::BOUND_CAST) {
            break;
        }
        const BoundCastExpression &ce = expr->Cast<BoundCastExpression>();
        if (ce.try_cast || !ce.child) {
            break;
        }
        const LogicalTypeId sid = ce.child->return_type.id();
        const LogicalTypeId did = ce.return_type.id();
        const int srank = (sid == LogicalTypeId::TINYINT) ? 1
                        : (sid == LogicalTypeId::SMALLINT) ? 2
                        : (sid == LogicalTypeId::INTEGER) ? 4
                        : (sid == LogicalTypeId::BIGINT) ? 8
                        : (sid == LogicalTypeId::HUGEINT) ? 16
                                                          : 0;
        const int drank = (did == LogicalTypeId::TINYINT) ? 1
                        : (did == LogicalTypeId::SMALLINT) ? 2
                        : (did == LogicalTypeId::INTEGER) ? 4
                        : (did == LogicalTypeId::BIGINT) ? 8
                        : (did == LogicalTypeId::HUGEINT) ? 16
                                                          : 0;
        const int usrank = (sid == LogicalTypeId::UTINYINT) ? 1
                         : (sid == LogicalTypeId::USMALLINT) ? 2
                         : (sid == LogicalTypeId::UINTEGER) ? 4
                         : (sid == LogicalTypeId::UBIGINT) ? 8
                                                           : 0;
        const int udrank = (did == LogicalTypeId::UTINYINT) ? 1
                         : (did == LogicalTypeId::USMALLINT) ? 2
                         : (did == LogicalTypeId::UINTEGER) ? 4
                         : (did == LogicalTypeId::UBIGINT) ? 8
                                                           : 0;
        if ((srank > 0 && drank >= srank) || (usrank > 0 && udrank >= usrank) ||
            (usrank > 0 && drank > usrank) || (sid == did)) {
            expr = ce.child.get();
            continue;
        }
        break;
    }
    return expr;
}

bool ValuesOrderEqual(const Value &a, const Value &b) {
    if (a.IsNull() != b.IsNull()) {
        return false;
    }
    if (a.IsNull()) {
        return true;
    }
    if (a.type().id() == LogicalTypeId::DOUBLE) {
        const double da = DoubleValue::Get(a);
        const double db = DoubleValue::Get(b);
        if (std::isnan(da) && std::isnan(db)) {
            return true;
        }
        if (std::isnan(da) || std::isnan(db)) {
            return false;
        }
        return da == db;
    }
    if (a.type().id() == LogicalTypeId::FLOAT) {
        const float fa = FloatValue::Get(a);
        const float fb = FloatValue::Get(b);
        if (std::isnan(fa) && std::isnan(fb)) {
            return true;
        }
        if (std::isnan(fa) || std::isnan(fb)) {
            return false;
        }
        return fa == fb;
    }
    return a == b;
}

// Peels ONLY strictly injective, total-order-preserving casts (widening integers or exact
// identical LogicalType including DECIMAL width/scale and VARCHAR collation) and strictly
// monotonic integral decompression wrappers (`__internal_decompress_integral_*`).
const Expression *PeelStrictOrderPreservingCast(const Expression *expr) {
    while (expr != nullptr) {
        if (expr->GetExpressionClass() == ExpressionClass::BOUND_FUNCTION) {
            const BoundFunctionExpression &fn = expr->Cast<BoundFunctionExpression>();
            if (IsStrictMonotonicDecompressIntegral(fn)) {
                expr = fn.children[0].get();
                continue;
            }
            break;
        }
        if (expr->GetExpressionClass() != ExpressionClass::BOUND_CAST) {
            break;
        }
        const BoundCastExpression &ce = expr->Cast<BoundCastExpression>();
        if (ce.try_cast || !ce.child) {
            break;
        }
        const LogicalType &st = ce.child->return_type;
        const LogicalType &dt = ce.return_type;
        if (st == dt) {
            expr = ce.child.get();
            continue;
        }
        const LogicalTypeId sid = st.id();
        const LogicalTypeId did = dt.id();
        const int srank = (sid == LogicalTypeId::TINYINT) ? 1
                        : (sid == LogicalTypeId::SMALLINT) ? 2
                        : (sid == LogicalTypeId::INTEGER) ? 4
                        : (sid == LogicalTypeId::BIGINT) ? 8
                        : (sid == LogicalTypeId::HUGEINT) ? 16
                                                          : 0;
        const int drank = (did == LogicalTypeId::TINYINT) ? 1
                        : (did == LogicalTypeId::SMALLINT) ? 2
                        : (did == LogicalTypeId::INTEGER) ? 4
                        : (did == LogicalTypeId::BIGINT) ? 8
                        : (did == LogicalTypeId::HUGEINT) ? 16
                                                          : 0;
        const int usrank = (sid == LogicalTypeId::UTINYINT) ? 1
                         : (sid == LogicalTypeId::USMALLINT) ? 2
                         : (sid == LogicalTypeId::UINTEGER) ? 4
                         : (sid == LogicalTypeId::UBIGINT) ? 8
                                                           : 0;
        const int udrank = (did == LogicalTypeId::UTINYINT) ? 1
                         : (did == LogicalTypeId::USMALLINT) ? 2
                         : (did == LogicalTypeId::UINTEGER) ? 4
                         : (did == LogicalTypeId::UBIGINT) ? 8
                                                           : 0;
        if ((srank > 0 && drank >= srank) || (usrank > 0 && udrank >= usrank) ||
            (usrank > 0 && drank > usrank)) {
            expr = ce.child.get();
            continue;
        }
        break;
    }
    return expr;
}

uint64_t HashGroupKeyValue(const Value &v) {
    if (v.IsNull()) {
        return 0x9E3779B97F4A7C15ULL;
    }
    const LogicalTypeId tid = v.type().id();
    if (tid == LogicalTypeId::DOUBLE) {
        const double d = DoubleValue::Get(v);
        if (std::isnan(d)) {
            return 0x7FF8000000000000ULL;
        }
        if (d == 0.0) {
            return 0ULL;
        }
        uint64_t bits = 0ULL;
        std::memcpy(&bits, &d, sizeof(bits));
        return bits;
    }
    if (tid == LogicalTypeId::FLOAT) {
        const float f = FloatValue::Get(v);
        if (std::isnan(f)) {
            return 0x7FC00000ULL;
        }
        if (f == 0.0f) {
            return 0ULL;
        }
        uint32_t bits = 0u;
        std::memcpy(&bits, &f, sizeof(bits));
        return static_cast<uint64_t>(bits);
    }
    if (tid == LogicalTypeId::VARCHAR) {
        return static_cast<uint64_t>(std::hash<std::string>()(StringValue::Get(v)));
    }
    return static_cast<uint64_t>(v.Hash());
}

struct GroupKeyTupleHash {
    size_t operator()(const std::vector<Value> &tuple) const {
        uint64_t h = 0x517CC1B727220A95ULL;
        for (size_t i = 0; i < tuple.size(); ++i) {
            const uint64_t eh = HashGroupKeyValue(tuple[i]);
            h ^= eh + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2);
        }
        return static_cast<size_t>(h);
    }
};

struct GroupKeyTupleEqual {
    bool operator()(const std::vector<Value> &a, const std::vector<Value> &b) const {
        if (a.size() != b.size()) {
            return false;
        }
        for (size_t i = 0; i < a.size(); ++i) {
            if (!ValuesOrderEqual(a[i], b[i])) {
                return false;
            }
        }
        return true;
    }
};

struct SingletonSecOrderTarget {
    bool is_group_key;
    bool is_constant_one;
    size_t index;
    OrderType order_type;
    OrderByNullType null_order;

    SingletonSecOrderTarget()
        : is_group_key(false),
          is_constant_one(false),
          index(0u),
          order_type(OrderType::ASCENDING),
          null_order(OrderByNullType::NULLS_LAST) {}
};

bool IsSingleRowEvaluableAggFunction(const BoundAggregateExpression &agg,
                                     bool &is_count_star_out,
                                     bool &can_order_on_singleton_out) {
    is_count_star_out = false;
    can_order_on_singleton_out = false;
    if (agg.filter || (agg.order_bys && !agg.order_bys->orders.empty())) {
        return false;
    }
    const std::string lname = StringUtil::Lower(agg.function.name);
    if (lname == "count_star" || (lname == "count" && agg.children.empty())) {
        if (agg.IsDistinct()) {
            return false;
        }
        is_count_star_out = true;
        can_order_on_singleton_out = true;
        return true;
    }
    if (lname == "count") {
        // Both COUNT(x) and COUNT(DISTINCT x) equal (x IS NOT NULL ? 1 : 0) on a 1-row group.
        return !agg.children.empty();
    }
    if (lname == "sum" || lname == "sum_no_overflow" || lname == "fsum") {
        if (agg.IsDistinct() || agg.children.empty()) {
            return false;
        }
        can_order_on_singleton_out = true;
        return true;
    }
    if (lname == "avg") {
        if (agg.IsDistinct() || agg.children.empty()) {
            return false;
        }
        can_order_on_singleton_out = true;
        return true;
    }
    if (lname == "min" || lname == "max" || lname == "first" || lname == "any_value" ||
        lname == "arbitrary") {
        if (agg.children.empty()) {
            return false;
        }
        can_order_on_singleton_out = true;
        return true;
    }
    return false;
}

bool TryPrepareSingletonTieBreakPlan(const TcrExecNode &topn_node,
                                     const std::vector<const TcrExecNode *> &proj_chain,
                                     const TcrExecNode &agg_node, uint32_t order_agg_idx,
                                     std::vector<SingletonSecOrderTarget> &sec_targets_out) {
    sec_targets_out.clear();
    if (topn_node.orders.size() <= 1u || topn_node.orders.size() > TQEX_SORT_V2_MAX_KEYS) {
        return false;
    }
    if (topn_node.orders[0].type != OrderType::DESCENDING) {
        return false;
    }
    const size_t num_keys = agg_node.groups.size();
    const size_t num_aggs = agg_node.expressions.size();
    if (num_keys == 0u || order_agg_idx >= num_aggs) {
        return false;
    }

    // Primary ordered aggregate must be unfiltered COUNT(*) (guaranteed >= 1 per group, == 1 iff
    // the group consists of exactly one surviving input row).
    if (!agg_node.expressions[order_agg_idx] ||
        agg_node.expressions[order_agg_idx]->GetExpressionClass() !=
            ExpressionClass::BOUND_AGGREGATE) {
        return false;
    }
    const BoundAggregateExpression &pri_agg =
        agg_node.expressions[order_agg_idx]->Cast<BoundAggregateExpression>();
    bool pri_is_count_star = false;
    bool pri_orderable = false;
    if (!IsSingleRowEvaluableAggFunction(pri_agg, pri_is_count_star, pri_orderable) ||
        !pri_is_count_star || pri_agg.return_type.id() != LogicalTypeId::BIGINT) {
        return false;
    }

    // Verify all aggregates on agg_node are unfiltered and exact on a 1-row singleton.
    std::vector<bool> agg_is_count_star(num_aggs, false);
    std::vector<bool> agg_orderable(num_aggs, false);
    for (size_t a = 0; a < num_aggs; ++a) {
        if (!agg_node.expressions[a] ||
            agg_node.expressions[a]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) {
            return false;
        }
        const BoundAggregateExpression &agg =
            agg_node.expressions[a]->Cast<BoundAggregateExpression>();
        bool is_cs = false;
        bool can_ord = false;
        if (!IsSingleRowEvaluableAggFunction(agg, is_cs, can_ord)) {
            return false;
        }
        agg_is_count_star[a] = is_cs;
        agg_orderable[a] = can_ord;
    }

    // Map every secondary ORDER BY key through proj_chain to an output slot of agg_node.
    sec_targets_out.reserve(topn_node.orders.size() - 1u);
    for (size_t oi = 1u; oi < topn_node.orders.size(); ++oi) {
        const TcrExecOrderSpec &ord = topn_node.orders[oi];
        if (!ord.expression) {
            return false;
        }
        CheckNonBinaryCollationOrThrow(*ord.expression);
        const Expression *cur = PeelStrictOrderPreservingCast(ord.expression.get());
        for (size_t p = 0; p < proj_chain.size(); ++p) {
            const TcrExecNode *pn = proj_chain[p];
            const Expression *mapped = nullptr;
            if (cur && cur->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
                const BoundColumnRefExpression &cr = cur->Cast<BoundColumnRefExpression>();
                for (size_t i = 0; i < pn->output_bindings.size() && i < pn->expressions.size();
                     ++i) {
                    if (pn->output_bindings[i] == cr.binding) {
                        mapped = pn->expressions[i].get();
                        break;
                    }
                }
            } else if (cur && cur->GetExpressionClass() == ExpressionClass::BOUND_REF) {
                const BoundReferenceExpression &br = cur->Cast<BoundReferenceExpression>();
                if (br.index < pn->expressions.size()) {
                    mapped = pn->expressions[br.index].get();
                }
            }
            if (!mapped) {
                return false;
            }
            cur = PeelStrictOrderPreservingCast(mapped);
        }

        size_t agg_slot = std::numeric_limits<size_t>::max();
        if (cur && cur->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
            const BoundColumnRefExpression &ref = cur->Cast<BoundColumnRefExpression>();
            for (size_t s = 0; s < agg_node.output_bindings.size() && s < num_keys + num_aggs;
                 ++s) {
                if (agg_node.output_bindings[s] == ref.binding) {
                    agg_slot = s;
                    break;
                }
            }
        } else if (cur && cur->GetExpressionClass() == ExpressionClass::BOUND_REF) {
            const BoundReferenceExpression &br = cur->Cast<BoundReferenceExpression>();
            if (br.index < num_keys + num_aggs) {
                agg_slot = static_cast<size_t>(br.index);
            }
        }
        if (agg_slot == std::numeric_limits<size_t>::max()) {
            return false;
        }

        SingletonSecOrderTarget tgt;
        tgt.order_type = ord.type;
        tgt.null_order = ord.null_order;
        if (agg_slot < num_keys) {
            tgt.is_group_key = true;
            tgt.index = agg_slot;
        } else {
            const size_t aidx = agg_slot - num_keys;
            if (aidx >= num_aggs || !agg_orderable[aidx]) {
                return false;
            }
            tgt.is_group_key = false;
            tgt.is_constant_one = agg_is_count_star[aidx];
            tgt.index = aidx;
        }
        sec_targets_out.push_back(tgt);
    }
    return true;
}

bool TryBindSingletonSecSortColumn(const TcrDeviceTable &work_table,
                                   const std::vector<PreparedAggItem> &items,
                                   const SingletonSecOrderTarget &tgt,
                                   TcrDeviceColumn &col_out, bool &needs_f64_cast_out) {
    needs_f64_cast_out = false;
    if (tgt.is_group_key) {
        if (tgt.index >= work_table.columns.size()) {
            return false;
        }
        col_out = ShareTcrColumn(work_table.columns[tgt.index]);
        return true;
    }
    if (tgt.index >= items.size()) {
        return false;
    }
    const PreparedAggItem &it = items[tgt.index];
    if (!it.has_value_col || it.value_col_idx >= work_table.columns.size()) {
        return false;
    }
    const TcrDeviceColumn &val_col = work_table.columns[it.value_col_idx];
    if (it.agg_op == TQEX_GAGG_OP_MIN || it.agg_op == TQEX_GAGG_OP_MAX) {
        if (val_col.logical_type != it.return_type) {
            return false;
        }
        col_out = ShareTcrColumn(val_col);
        return true;
    }
    if (it.agg_op == TQEX_GAGG_OP_SUM_I128) {
        const LogicalType &vt = val_col.logical_type;
        const LogicalType &rt = it.return_type;
        const bool int_widen = vt.IsIntegral() && rt.IsIntegral();
        const bool dec_same_scale =
            (vt.id() == LogicalTypeId::DECIMAL && rt.id() == LogicalTypeId::DECIMAL &&
             DecimalType::GetScale(vt) == DecimalType::GetScale(rt));
        if (!int_widen && !dec_same_scale) {
            return false;
        }
        col_out = ShareTcrColumn(val_col);
        return true;
    }
    if (it.agg_op == TQEX_GAGG_OP_SUM_F64) {
        if (val_col.dtype == TQEX_TCR_F64 ||
            (val_col.dtype == TQEX_TCR_F32 && it.return_type.id() == LogicalTypeId::DOUBLE)) {
            col_out = ShareTcrColumn(val_col);
            return true;
        }
        return false;
    }
    if (it.agg_op == TQEX_GAGG_OP_AVG) {
        if (it.return_type.id() != LogicalTypeId::DOUBLE) {
            return false;
        }
        const LogicalTypeId vid = val_col.logical_type.id();
        const bool lossless_to_f64 =
            (vid == LogicalTypeId::TINYINT || vid == LogicalTypeId::SMALLINT ||
             vid == LogicalTypeId::INTEGER || vid == LogicalTypeId::UTINYINT ||
             vid == LogicalTypeId::USMALLINT || vid == LogicalTypeId::UINTEGER ||
             vid == LogicalTypeId::FLOAT || vid == LogicalTypeId::DOUBLE);
        col_out = ShareTcrColumn(val_col);
        needs_f64_cast_out = !lossless_to_f64;
        return true;
    }
    return false;
}

Value EvalSingleRowAggValue(const PreparedAggItem &item, const Value &input_val,
                            const LogicalType &target_type) {
    if (item.agg_op == TQEX_GAGG_OP_COUNT_STAR) {
        Value one = Value::BIGINT(1LL);
        return (target_type == LogicalType::BIGINT) ? one : one.DefaultCastAs(target_type);
    }
    if (item.agg_op == TQEX_GAGG_OP_COUNT || item.agg_op == TQEX_GAGG_OP_COUNT_DISTINCT) {
        Value cnt = Value::BIGINT(input_val.IsNull() ? 0LL : 1LL);
        return (target_type == LogicalType::BIGINT) ? cnt : cnt.DefaultCastAs(target_type);
    }
    if (input_val.IsNull()) {
        return Value(target_type);
    }
    if (input_val.type() == target_type) {
        return input_val;
    }
    return input_val.DefaultCastAs(target_type);
}

// Exact Multi-Key Tie-Break Singleton Plateau Fast Path:
// When A7's COUNT(*) DESC candidate window hits a tie plateau at COUNT(*) == 1 (meaning strictly
// fewer than `need_top` multi-row groups exist in the entire table, and all remaining groups are
// 1-row singletons):
//   1. Extract all `ge2` groups with COUNT(*) >= 2 from `agg_out` and sum their total base rows
//      `sum_ge2_rows`. Verify `top_m = (need_top - ge2) + sum_ge2_rows <= 4096`.
//   2. Select exact Top-`top_m` surviving base rows ordered by secondary keys `orders[1..end]`
//      via GPU SortV2 Top-K (using its fast radix-histogram pre-filter).
//   3. Gather ONLY those `top_m <= 4096` base rows, skip rows matching any `ge2` key tuple,
//      take the first `need_top - ge2` true singleton rows, and emit exact 1-row aggregate values.
//   4. Combine the `ge2` groups + `need_singletons` rows (<= need_top rows), upload to GPU,
//      apply `proj_chain`, and finish with exact `ExecuteSortOrTopNOnTable`.
bool TryResolveSingletonTiePlateau(TcrExecRuntimeState &state, const TcrExecNode &topn_node,
                                   const std::vector<const TcrExecNode *> &proj_chain,
                                   const TcrExecNode &agg_node, uint32_t order_agg_idx,
                                   uint64_t need_top,
                                   const std::vector<SingletonSecOrderTarget> &sec_targets,
                                   const TcrDeviceTable &agg_out,
                                   CapturedAggWorkTable &captured_work,
                                   TcrDeviceTable &out_table) {
    const uint64_t kMaxSingletonTopM = 4096ULL;
    const size_t num_keys = agg_node.groups.size();
    const size_t num_aggs = agg_node.expressions.size();
    if (!captured_work.valid || need_top == 0ULL || need_top > kMaxSingletonTopM ||
        agg_out.row_count == 0ULL || agg_out.columns.size() != num_keys + num_aggs ||
        captured_work.items.size() != num_aggs ||
        captured_work.work_table.columns.size() < num_keys ||
        captured_work.work_table.row_count == 0ULL) {
        return false;
    }

    const TcrDeviceTable &work_table = captured_work.work_table;
    for (size_t k = 0; k < num_keys; ++k) {
        if (work_table.columns[k].logical_type != agg_out.columns[k].logical_type) {
            return false;
        }
    }

    // Step A: Scan agg_out's primary COUNT(*) column to count exact `ge2` multi-row groups and
    // verify `top_m = (need_top - ge2) + sum_ge2_rows <= 4096`.
    const TcrDeviceColumn &pri_col = agg_out.columns[num_keys + order_agg_idx];
    const uint64_t batch_cap = static_cast<uint64_t>(STANDARD_VECTOR_SIZE);
    uint64_t ge2 = 0ULL;
    uint64_t sum_ge2_rows = 0ULL;
    int64_t prev_cnt = std::numeric_limits<int64_t>::max();
    Vector cnt_vec(pri_col.logical_type);
    for (uint64_t off = 0ULL; off < agg_out.row_count; off += batch_cap) {
        const uint64_t batch = std::min<uint64_t>(batch_cap, agg_out.row_count - off);
        DownloadTcrColumnToVector(pri_col, off, batch, state.device_id, cnt_vec);
        for (uint64_t i = 0ULL; i < batch; ++i) {
            const Value v = cnt_vec.GetValue(static_cast<idx_t>(i));
            if (v.IsNull()) {
                return false;
            }
            const int64_t c = v.GetValue<int64_t>();
            if (c < 1LL || c > prev_cnt) {
                return false;
            }
            prev_cnt = c;
            if (c >= 2LL) {
                ++ge2;
                const uint64_t cu = static_cast<uint64_t>(c);
                if (cu > kMaxSingletonTopM || sum_ge2_rows > kMaxSingletonTopM - cu) {
                    return false;
                }
                sum_ge2_rows += cu;
            }
        }
    }
    if (ge2 >= need_top) {
        return false;
    }
    const uint64_t need_singletons = need_top - ge2;
    if (need_singletons > kMaxSingletonTopM ||
        sum_ge2_rows > kMaxSingletonTopM - need_singletons) {
        return false;
    }
    const uint64_t top_m = need_singletons + sum_ge2_rows;

    // Bind secondary sort key columns on `work_table` BEFORE downloading `ge2` rows so any
    // unsupported secondary key bails out cleanly with zero wasted transfers.
    std::vector<TcrDeviceColumn> raw_sec_cols;
    std::vector<uint8_t> sec_needs_f64_cast;
    std::vector<uint32_t> sec_order_flags;
    raw_sec_cols.reserve(sec_targets.size());
    sec_needs_f64_cast.reserve(sec_targets.size());
    sec_order_flags.reserve(sec_targets.size());
    for (size_t i = 0; i < sec_targets.size(); ++i) {
        const SingletonSecOrderTarget &tgt = sec_targets[i];
        if (tgt.is_constant_one) {
            continue;
        }
        TcrDeviceColumn scol;
        bool need_f64 = false;
        if (!TryBindSingletonSecSortColumn(work_table, captured_work.items, tgt, scol, need_f64)) {
            return false;
        }
        uint32_t fl =
            (tgt.order_type == OrderType::DESCENDING) ? TQEX_TCR_ORDER_DESC : TQEX_TCR_ORDER_ASC;
        if (tgt.null_order == OrderByNullType::NULLS_LAST ||
            tgt.null_order == OrderByNullType::ORDER_DEFAULT) {
            fl |= TQEX_TCR_ORDER_NULLS_LAST;
        } else {
            fl |= TQEX_TCR_ORDER_NULLS_FIRST;
        }
        raw_sec_cols.push_back(std::move(scol));
        sec_needs_f64_cast.push_back(need_f64 ? 1u : 0u);
        sec_order_flags.push_back(fl);
    }

    // Download the `ge2` multi-row groups (if any) directly into `combined_coll` and populate
    // the exact host lookup set of `ge2` group key tuples.
    vector<LogicalType> agg_out_types;
    agg_out_types.reserve(agg_out.columns.size());
    for (size_t c = 0; c < agg_out.columns.size(); ++c) {
        agg_out_types.push_back(agg_out.columns[c].logical_type);
    }
    ColumnDataCollection combined_coll(state.exec_ctx.client, agg_out_types);
    ColumnDataAppendState combined_append;
    combined_coll.InitializeAppend(combined_append);

    std::unordered_set<std::vector<Value>, GroupKeyTupleHash, GroupKeyTupleEqual> ge2_keys;
    if (ge2 > 0ULL) {
        ge2_keys.reserve(static_cast<size_t>(ge2) * 2u + 8u);
        DataChunk ge2_chunk;
        ge2_chunk.Initialize(Allocator::Get(state.exec_ctx.client), agg_out_types);
        for (uint64_t off = 0ULL; off < ge2; off += batch_cap) {
            const uint64_t batch = std::min<uint64_t>(batch_cap, ge2 - off);
            ge2_chunk.Reset();
            for (size_t c = 0; c < agg_out.columns.size(); ++c) {
                DownloadTcrColumnToVector(agg_out.columns[c], off, batch, state.device_id,
                                          ge2_chunk.data[c]);
            }
            ge2_chunk.SetCardinality(static_cast<idx_t>(batch));
            for (idx_t r = 0; r < static_cast<idx_t>(batch); ++r) {
                std::vector<Value> gk;
                gk.reserve(num_keys);
                for (size_t k = 0; k < num_keys; ++k) {
                    gk.push_back(ge2_chunk.GetValue(static_cast<idx_t>(k), r));
                }
                ge2_keys.insert(std::move(gk));
            }
            combined_coll.Append(combined_append, ge2_chunk);
        }
        if (ge2_keys.size() != static_cast<size_t>(ge2)) {
            return false;
        }
    }

    // Step B: Select exact Top-`top_m` surviving base rows ordered by secondary keys on GPU.
    TcrDeviceBuffer d_win_base_rids;
    uint64_t win_count = 0ULL;
    uint64_t total_surviving = work_table.row_count;
    TcrDeviceBuffer d_surv_ids;
    bool filtered_subset = false;

    if (work_table.has_filter_bitmask) {
        const TcrPrimitivesApiTable &papi = GetTcrPrimitivesApi();
        d_surv_ids.Allocate(work_table.row_count * sizeof(uint32_t), state.device_id);
        CheckTcrStatus(papi.select_nonzero(nullptr, work_table.filter_bitmask.As<uint64_t>(),
                                           work_table.row_count, d_surv_ids.As<uint32_t>(),
                                           &total_surviving, state.device_id),
                       "TryResolveSingletonTiePlateau:select_nonzero");
        state.RecordKernelLaunch(1ULL);
        if (total_surviving == 0ULL) {
            return false;
        }
        filtered_subset = (total_surviving < work_table.row_count);
    }

    if (raw_sec_cols.empty()) {
        // Every secondary key is constant COUNT(*) == 1 on singletons; take first `top_m` rows.
        win_count = std::min<uint64_t>(top_m, total_surviving);
        if (filtered_subset) {
            d_win_base_rids = std::move(d_surv_ids);
        } else {
            d_win_base_rids = MakeArangeI32OnGpu(0LL, win_count, state.device_id);
        }
    } else {
        bool any_sec_varchar_ref = false;
        for (size_t i = 0; i < raw_sec_cols.size(); ++i) {
            if (raw_sec_cols[i].dtype == TQEX_TCR_VARCHAR && raw_sec_cols[i].IsStoreRef()) {
                any_sec_varchar_ref = true;
                break;
            }
        }
        const bool use_zero_copy_masked_sort =
            filtered_subset && any_sec_varchar_ref && total_surviving > 10000000ULL &&
            raw_sec_cols.size() < TQEX_SORT_V2_MAX_KEYS;

        TcrDeviceTable key_table;
        key_table.device_id = state.device_id;
        std::vector<TqexSortKeySpec> key_specs;
        key_specs.reserve(raw_sec_cols.size() + (use_zero_copy_masked_sort ? 1u : 0u));

        if (use_zero_copy_masked_sort) {
            key_table.row_count = work_table.row_count;
            // Convert packed filter_bitmask to a non-null U8 flag (1 = surviving, 0 = filtered)
            // DESC so all `total_surviving` rows strictly precede masked-out rows without
            // eagerly unpacking >4 GiB of compressed VARCHAR store-refs.
            TcrDeviceColumn mask_holder = AllocateDeviceColumn(
                LogicalType::UTINYINT, TQEX_TCR_U8, work_table.row_count, 0ULL, false,
                state.device_id);
            mask_holder.valid_bits = work_table.filter_bitmask.Share();
            mask_holder.has_nulls = true;

            TqexExprProgramDesc flag_prog;
            std::memset(&flag_prog, 0, sizeof(flag_prog));
            flag_prog.num_instructions = 5u;
            flag_prog.output_reg = 4u;
            flag_prog.output_dtype = TQEX_TCR_U8;
            flag_prog.num_inputs = 1u;
            flag_prog.max_live_regs = 5u;
            flag_prog.instructions[0].opcode = TQEX_EOP_COLUMN;
            flag_prog.instructions[0].dst_reg = 0u;
            flag_prog.instructions[0].src0_reg = 0u;
            flag_prog.instructions[0].result_type = TQEX_TCR_U8;
            flag_prog.instructions[1].opcode = TQEX_EOP_IS_NOT_NULL;
            flag_prog.instructions[1].dst_reg = 1u;
            flag_prog.instructions[1].src0_reg = 0u;
            flag_prog.instructions[1].result_type = TQEX_TCR_BOOL;
            flag_prog.instructions[2].opcode = TQEX_EOP_CONSTANT;
            flag_prog.instructions[2].dst_reg = 2u;
            flag_prog.instructions[2].result_type = TQEX_TCR_U8;
            flag_prog.instructions[2].imm_i64 = 1LL;
            flag_prog.instructions[3].opcode = TQEX_EOP_CONSTANT;
            flag_prog.instructions[3].dst_reg = 3u;
            flag_prog.instructions[3].result_type = TQEX_TCR_U8;
            flag_prog.instructions[3].imm_i64 = 0LL;
            flag_prog.instructions[4].opcode = TQEX_EOP_CASE_WHEN;
            flag_prog.instructions[4].dst_reg = 4u;
            flag_prog.instructions[4].src0_reg = 1u;
            flag_prog.instructions[4].src1_reg = 2u;
            flag_prog.instructions[4].src2_reg = 3u;
            flag_prog.instructions[4].result_type = TQEX_TCR_U8;
            std::vector<const TcrDeviceColumn *> flag_in(1u, &mask_holder);
            TcrDeviceColumn surv_flag =
                RunCompiledProgramOnGpu(state, flag_prog, flag_in, LogicalType::UTINYINT);

            TqexSortKeySpec ks0;
            std::memset(&ks0, 0, sizeof(ks0));
            ks0.col_idx = 0u;
            ks0.order_flags = TQEX_TCR_ORDER_DESC | TQEX_TCR_ORDER_NULLS_LAST;
            key_table.columns.push_back(std::move(surv_flag));
            key_specs.push_back(ks0);

            for (size_t i = 0; i < raw_sec_cols.size(); ++i) {
                TcrDeviceColumn kcol = (sec_needs_f64_cast[i] != 0u)
                                           ? CastColumnOnGpu(state, raw_sec_cols[i],
                                                             LogicalType::DOUBLE)
                                           : std::move(raw_sec_cols[i]);
                TqexSortKeySpec ks;
                std::memset(&ks, 0, sizeof(ks));
                ks.col_idx = static_cast<uint32_t>(key_table.columns.size());
                ks.order_flags = sec_order_flags[i];
                key_table.columns.push_back(std::move(kcol));
                key_specs.push_back(ks);
            }
        } else if (filtered_subset) {
            // Compact ONLY the secondary sort key columns to surviving rows so SortV2's fast
            // GPU Top-K radix-histogram pre-filter fires directly on secondary key 0.
            key_table.row_count = total_surviving;
            for (size_t i = 0; i < raw_sec_cols.size(); ++i) {
                TcrDeviceColumn compacted = GatherTcrColumn(
                    raw_sec_cols[i], d_surv_ids.As<int32_t>(), total_surviving, false,
                    state.device_id);
                if (sec_needs_f64_cast[i] != 0u) {
                    compacted = CastColumnOnGpu(state, compacted, LogicalType::DOUBLE);
                }
                TqexSortKeySpec ks;
                std::memset(&ks, 0, sizeof(ks));
                ks.col_idx = static_cast<uint32_t>(key_table.columns.size());
                ks.order_flags = sec_order_flags[i];
                key_table.columns.push_back(std::move(compacted));
                key_specs.push_back(ks);
            }
        } else {
            key_table.row_count = work_table.row_count;
            for (size_t i = 0; i < raw_sec_cols.size(); ++i) {
                TcrDeviceColumn kcol = (sec_needs_f64_cast[i] != 0u)
                                           ? CastColumnOnGpu(state, raw_sec_cols[i],
                                                             LogicalType::DOUBLE)
                                           : std::move(raw_sec_cols[i]);
                TqexSortKeySpec ks;
                std::memset(&ks, 0, sizeof(ks));
                ks.col_idx = static_cast<uint32_t>(key_table.columns.size());
                ks.order_flags = sec_order_flags[i];
                key_table.columns.push_back(std::move(kcol));
                key_specs.push_back(ks);
            }
        }

        const uint64_t sort_limit = std::min<uint64_t>(top_m, total_surviving);
        std::vector<TqexTcrColumnView> key_views;
        const TqexTcrTableDesc key_desc = key_table.BuildTableDesc(key_views);

        TqexSortPlanDesc plan;
        std::memset(&plan, 0, sizeof(plan));
        plan.num_keys = static_cast<uint32_t>(key_specs.size());
        plan.stable_tiebreak = 1u;
        plan.has_limit = 1u;
        plan.limit_k = sort_limit;
        plan.offset_m = 0ULL;
        plan.keys = &key_specs[0];

        TcrDeviceBuffer d_topn_pos(sort_limit * sizeof(uint32_t), state.device_id);
        DispatchSortV2MultiKey(key_desc, plan, d_topn_pos.As<uint32_t>(), &win_count,
                               state.device_id);
        state.RecordVariant("sort.v2_topn_gpu", "sort_v2_topn");
        state.RecordKernelLaunch(1ULL);

        if (win_count == 0ULL) {
            return false;
        }
        if (filtered_subset && !use_zero_copy_masked_sort) {
            d_win_base_rids.Allocate(win_count * sizeof(uint32_t), state.device_id);
            TqexTcrColumnView surv_view;
            std::memset(&surv_view, 0, sizeof(surv_view));
            surv_view.data = d_surv_ids.Data();
            surv_view.row_count = total_surviving;
            surv_view.dtype = TQEX_TCR_U32;
            surv_view.storage_kind = TQEX_TCR_STORAGE_FLAT;

            TqexTcrColumnView mapped_view;
            std::memset(&mapped_view, 0, sizeof(mapped_view));
            mapped_view.data = d_win_base_rids.Data();
            mapped_view.row_count = win_count;
            mapped_view.dtype = TQEX_TCR_U32;
            mapped_view.storage_kind = TQEX_TCR_STORAGE_FLAT;

            const TcrPrimitivesApiTable &papi = GetTcrPrimitivesApi();
            CheckTcrStatus(papi.gather(&surv_view, d_topn_pos.As<int32_t>(), win_count, 0u,
                                       &mapped_view, state.device_id),
                           "TryResolveSingletonTiePlateau:map_rids");
            state.RecordKernelLaunch(1ULL);
        } else {
            d_win_base_rids = std::move(d_topn_pos);
        }
    }

    if (win_count == 0ULL) {
        return false;
    }

    // Step C: Gather ONLY those `win_count` (<= top_m <= 4096) rows of `work_table` on GPU and
    // download to host; skip rows matching any `ge2` key tuple and collect exact `need_singletons`.
    TcrDeviceTable win_tbl;
    win_tbl.row_count = win_count;
    win_tbl.device_id = state.device_id;
    win_tbl.columns.reserve(work_table.columns.size());
    vector<LogicalType> work_types;
    work_types.reserve(work_table.columns.size());
    for (size_t c = 0; c < work_table.columns.size(); ++c) {
        win_tbl.columns.push_back(GatherTcrColumn(work_table.columns[c],
                                                  d_win_base_rids.As<int32_t>(), win_count, false,
                                                  state.device_id));
        work_types.push_back(work_table.columns[c].logical_type);
    }

    ColumnDataCollection win_coll(state.exec_ctx.client, work_types);
    DownloadTcrTableToCollection(state.exec_ctx.client, win_tbl, state.device_id, win_coll);

    std::unordered_set<std::vector<Value>, GroupKeyTupleHash, GroupKeyTupleEqual> seen_singletons;
    seen_singletons.reserve(static_cast<size_t>(need_singletons) * 2u + 8u);

    DataChunk out_chunk;
    out_chunk.Initialize(Allocator::Get(state.exec_ctx.client), agg_out_types);
    idx_t out_row = 0;
    uint64_t picked_singletons = 0ULL;

    ColumnDataScanState scan_state;
    win_coll.InitializeScan(scan_state);
    DataChunk scan_chunk;
    win_coll.InitializeScanChunk(scan_chunk);
    while (picked_singletons < need_singletons && win_coll.Scan(scan_state, scan_chunk)) {
        const idx_t cnt = scan_chunk.size();
        for (idx_t r = 0; r < cnt && picked_singletons < need_singletons; ++r) {
            std::vector<Value> row_key;
            row_key.reserve(num_keys);
            for (size_t k = 0; k < num_keys; ++k) {
                row_key.push_back(scan_chunk.GetValue(static_cast<idx_t>(k), r));
            }
            if (!ge2_keys.empty() && ge2_keys.find(row_key) != ge2_keys.end()) {
                continue;
            }
            if (seen_singletons.find(row_key) != seen_singletons.end()) {
                // Defensive self-check: a duplicate singleton key indicates a contract mismatch.
                return false;
            }
            for (size_t k = 0; k < num_keys; ++k) {
                out_chunk.SetValue(static_cast<idx_t>(k), out_row, row_key[k]);
            }
            seen_singletons.insert(std::move(row_key));

            for (size_t a = 0; a < num_aggs; ++a) {
                const PreparedAggItem &it = captured_work.items[a];
                Value raw_in;
                if (it.has_value_col) {
                    raw_in = scan_chunk.GetValue(static_cast<idx_t>(it.value_col_idx), r);
                }
                const Value agg_val = EvalSingleRowAggValue(it, raw_in, agg_out_types[num_keys + a]);
                out_chunk.SetValue(static_cast<idx_t>(num_keys + a), out_row, agg_val);
            }
            ++out_row;
            ++picked_singletons;
            if (out_row == STANDARD_VECTOR_SIZE) {
                out_chunk.SetCardinality(out_row);
                combined_coll.Append(combined_append, out_chunk);
                out_chunk.Reset();
                out_row = 0;
            }
        }
    }
    if (out_row > 0) {
        out_chunk.SetCardinality(out_row);
        combined_coll.Append(combined_append, out_chunk);
    }

    if (win_count == top_m && picked_singletons < need_singletons) {
        return false;
    }
    if (combined_coll.Count() == 0) {
        return false;
    }

    // Step D: Release large input column refs, upload tiny combined `<= need_top` table to GPU,
    // apply `proj_chain`, and finish with exact `ExecuteSortOrTopNOnTable` (sorting `ge2` rows
    // among themselves and enforcing exact LIMIT/OFFSET and projection_map).
    const vector<ColumnBinding> agg_bindings = agg_out.bindings;
    captured_work = CapturedAggWorkTable();

    TcrDeviceTable stage = UploadCollectionToTcrTable(combined_coll, agg_bindings, state.device_id);
    for (size_t p = proj_chain.size(); p > 0u; --p) {
        stage = ApplyProjectionOnTable(state, *proj_chain[p - 1u], stage);
    }
    out_table = ExecuteSortOrTopNOnTable(state, topn_node, std::move(stage));
    return true;
}

// Detects TOP_N -> [PROJECTION...] -> AGGREGATE where the primary sort key is an aggregate output
// with NULLS_LAST (or ORDER_DEFAULT, or any null_order for non-nullable COUNT(*)/COUNT) and wires
// A7 (`plan.has_limit = 1`, `order_by_agg_idx`, `order_desc`, `limit_k`, `offset_m`) directly into
// `grouped_agg_v2_eval`. Handles 0, 1, or 2+ pass-through PROJECTION layers (including DuckDB's
// CompressedMaterialization `__internal_decompress_*` wrappers) and both BOUND_COLUMN_REF / BOUND_REF.
// For multi-key tie-breaker `ORDER BY` (`orders.size() > 1`), requests an oversampled Top-K
// candidate window, verifies exact tie-boundary separation, and runs `SortV2` on the candidates.
bool TryExecuteTopNOverAggregate(TcrExecRuntimeState &state, const TcrExecNode &topn_node,
                                 TcrDeviceTable &out_table) {
    if (topn_node.kind != TcrExecNodeKind::TOP_N || !topn_node.has_limit ||
        topn_node.limit_val < 0LL || topn_node.orders.empty() || topn_node.children.size() != 1u ||
        !topn_node.children[0]) {
        return false;
    }
    // Preserve honest forced-variant execution for explicit SortV2 or non-A7 agg variants.
    if (state.forced_variant == "sort.v2_multi_key_gpu" ||
        state.forced_variant == "sort.v2_topn_gpu") {
        return false;
    }
    int32_t forced_agg = TQEX_GAGG_VARIANT_AUTO;
    if (TryParseForcedAggVariant(state.forced_variant, forced_agg) &&
        forced_agg != TQEX_GAGG_VARIANT_A7_BLOOM_TOPK) {
        return false;
    }

    std::vector<const TcrExecNode *> proj_chain;
    const TcrExecNode *agg_node = topn_node.children[0].get();
    while (agg_node != nullptr && agg_node->kind == TcrExecNodeKind::PROJECTION) {
        if (agg_node->children.size() != 1u || !agg_node->children[0]) {
            return false;
        }
        proj_chain.push_back(agg_node);
        agg_node = agg_node->children[0].get();
    }
    if (!agg_node || agg_node->kind != TcrExecNodeKind::AGGREGATE || agg_node->groups.empty() ||
        agg_node->expressions.empty() ||
        agg_node->expressions.size() > TQEX_GROUPED_AGG_MAX_AGGS) {
        return false;
    }

    const TcrExecOrderSpec &ord0 = topn_node.orders[0];
    if (!ord0.expression) {
        return false;
    }

    // Resolve ord0.expression through 0..N PROJECTION layers to an aggregate output of agg_node.
    const Expression *ord0_expr = PeelMonotonicOrderCast(ord0.expression.get());
    for (size_t p = 0; p < proj_chain.size(); ++p) {
        const TcrExecNode *pn = proj_chain[p];
        const Expression *mapped = nullptr;
        if (ord0_expr && ord0_expr->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
            const BoundColumnRefExpression &cr = ord0_expr->Cast<BoundColumnRefExpression>();
            for (size_t i = 0; i < pn->output_bindings.size() && i < pn->expressions.size(); ++i) {
                if (pn->output_bindings[i] == cr.binding) {
                    mapped = pn->expressions[i].get();
                    break;
                }
            }
        } else if (ord0_expr && ord0_expr->GetExpressionClass() == ExpressionClass::BOUND_REF) {
            const BoundReferenceExpression &br = ord0_expr->Cast<BoundReferenceExpression>();
            if (br.index < pn->expressions.size()) {
                mapped = pn->expressions[br.index].get();
            }
        }
        if (!mapped) {
            return false;
        }
        ord0_expr = PeelMonotonicOrderCast(mapped);
    }

    const size_t num_keys = agg_node->groups.size();
    uint32_t order_agg_idx = std::numeric_limits<uint32_t>::max();
    if (ord0_expr && ord0_expr->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
        const BoundColumnRefExpression &agg_ref = ord0_expr->Cast<BoundColumnRefExpression>();
        for (size_t a = 0; a < agg_node->expressions.size(); ++a) {
            const size_t bind_slot = num_keys + a;
            if (bind_slot < agg_node->output_bindings.size() &&
                agg_node->output_bindings[bind_slot] == agg_ref.binding) {
                order_agg_idx = static_cast<uint32_t>(a);
                break;
            }
        }
    } else if (ord0_expr && ord0_expr->GetExpressionClass() == ExpressionClass::BOUND_REF) {
        const BoundReferenceExpression &agg_br = ord0_expr->Cast<BoundReferenceExpression>();
        if (agg_br.index >= num_keys && agg_br.index < num_keys + agg_node->expressions.size()) {
            order_agg_idx = static_cast<uint32_t>(agg_br.index - num_keys);
        }
    }
    if (order_agg_idx == std::numeric_limits<uint32_t>::max()) {
        return false;
    }

    // COUNT(*) and COUNT(col) are strictly non-nullable, so NULLS_FIRST == NULLS_LAST.
    bool order_agg_never_null = false;
    if (agg_node->expressions[order_agg_idx] &&
        agg_node->expressions[order_agg_idx]->GetExpressionClass() ==
            ExpressionClass::BOUND_AGGREGATE) {
        const BoundAggregateExpression &oa =
            agg_node->expressions[order_agg_idx]->Cast<BoundAggregateExpression>();
        const std::string olname = StringUtil::Lower(oa.function.name);
        if (olname == "count_star" || olname == "count") {
            order_agg_never_null = true;
        }
    }
    // A7 always orders NULLS LAST; allow any null_order when the ordered aggregate is never NULL.
    if (!order_agg_never_null && ord0.null_order != OrderByNullType::NULLS_LAST &&
        ord0.null_order != OrderByNullType::ORDER_DEFAULT) {
        return false;
    }
    // Guard against FLOAT SUM_F64 1-ULP tie differences between internal double and cast float.
    if (agg_node->expressions[order_agg_idx]->return_type.id() == LogicalTypeId::FLOAT) {
        return false;
    }

    const uint64_t limit_k = static_cast<uint64_t>(topn_node.limit_val);
    const uint64_t offset_m =
        (topn_node.has_offset && topn_node.offset_val > 0LL)
            ? static_cast<uint64_t>(topn_node.offset_val)
            : 0ULL;
    if (limit_k == 0ULL) {
        out_table =
            MakeEmptyTableFromSchema(topn_node.output_types, topn_node.output_bindings,
                                     state.device_id);
        return true;
    }

    const bool multi_key = (topn_node.orders.size() > 1u);
    if (multi_key && (offset_m > 16384ULL || limit_k > 16384ULL)) {
        return false;
    }

    GroupedAggExecOptions a7_opts;
    a7_opts.has_limit = true;
    a7_opts.order_by_agg_idx = order_agg_idx;
    a7_opts.order_desc = (ord0.type == OrderType::DESCENDING);
    const uint64_t need_top = limit_k + offset_m;
    const uint64_t cand_k =
        multi_key ? std::max<uint64_t>(need_top + 256ULL, need_top * 4ULL) : limit_k;
    a7_opts.limit_k = cand_k;
    a7_opts.offset_m = multi_key ? 0ULL : offset_m;

    // Snapshot variant telemetry so if multi-key tie-boundary check falls back to full A4+SortV2,
    // we do not leave a stale agg.a7_bloom_topk entry in executed_variants.
    const std::vector<std::string> prev_variants = state.stats.executed_variants;
    const std::string prev_primary = state.stats.primary_variant;
    const std::string prev_family = state.stats.primary_operator_family;

    std::vector<SingletonSecOrderTarget> singleton_sec_targets;
    const bool singleton_eligible =
        multi_key && a7_opts.order_desc && need_top > 0ULL && need_top <= 4096ULL &&
        TryPrepareSingletonTieBreakPlan(topn_node, proj_chain, *agg_node, order_agg_idx,
                                        singleton_sec_targets);
    CapturedAggWorkTable captured_work;
    TcrDeviceTable agg_out = ExecuteAggregateNodeImpl(
        state, *agg_node, &a7_opts, singleton_eligible ? &captured_work : nullptr);
    if (agg_out.row_count == 0ULL) {
        out_table =
            MakeEmptyTableFromSchema(topn_node.output_types, topn_node.output_bindings,
                                     state.device_id);
        return true;
    }

    auto apply_proj_chain = [&](TcrDeviceTable stage) -> TcrDeviceTable {
        for (size_t p = proj_chain.size(); p > 0u; --p) {
            stage = ApplyProjectionOnTable(state, *proj_chain[p - 1u], stage);
        }
        return stage;
    };

    if (!multi_key) {
        TcrDeviceTable stage = apply_proj_chain(std::move(agg_out));
        if (topn_node.projection_map.empty()) {
            stage.bindings = topn_node.output_bindings;
            out_table = std::move(stage);
        } else {
            out_table = TcrDeviceTable();
            out_table.row_count = stage.row_count;
            out_table.device_id = state.device_id;
            out_table.bindings = topn_node.output_bindings;
            out_table.columns.reserve(topn_node.projection_map.size());
            for (size_t i = 0; i < topn_node.projection_map.size(); ++i) {
                out_table.columns.push_back(
                    ShareTcrColumn(stage.columns[topn_node.projection_map[i]]));
            }
        }
        return true;
    }

    // Multi-key tie-breaker exactness check: if the candidate window filled up (`M == cand_k`)
    // AND the primary sort key at `cut_idx = need_top - 1` ties with `last_idx = M - 1`, a tie
    // plateau may extend past `cand_k`. When the tie plateau is at `COUNT(*) == 1`, resolve the
    // exact Top-(need_top - ge2) singletons via GPU SortV2 Top-K on secondary keys; otherwise
    // fall back to unfused full aggregate + SortV2.
    if (agg_out.row_count >= cand_k && need_top > 0ULL && need_top < agg_out.row_count) {
        const TcrDeviceColumn &pri_col = agg_out.columns[num_keys + order_agg_idx];
        Vector v_cut(pri_col.logical_type);
        Vector v_last(pri_col.logical_type);
        DownloadTcrColumnToVector(pri_col, need_top - 1ULL, 1ULL, state.device_id, v_cut);
        DownloadTcrColumnToVector(pri_col, agg_out.row_count - 1ULL, 1ULL, state.device_id,
                                  v_last);
        if (ValuesOrderEqual(v_cut.GetValue(0), v_last.GetValue(0))) {
            if (singleton_eligible && captured_work.valid) {
                const Value cut_val = v_cut.GetValue(0);
                if (!cut_val.IsNull() && cut_val.GetValue<int64_t>() == 1LL) {
                    if (TryResolveSingletonTiePlateau(state, topn_node, proj_chain, *agg_node,
                                                      order_agg_idx, need_top,
                                                      singleton_sec_targets, agg_out,
                                                      captured_work, out_table)) {
                        return true;
                    }
                }
            }
            captured_work = CapturedAggWorkTable();
            state.stats.executed_variants = prev_variants;
            state.stats.primary_variant = prev_primary;
            state.stats.primary_operator_family = prev_family;
            return false;
        }
    }
    captured_work = CapturedAggWorkTable();

    TcrDeviceTable stage = apply_proj_chain(std::move(agg_out));
    out_table = ExecuteSortOrTopNOnTable(state, topn_node, std::move(stage));
    return true;
}

#ifdef TQEX_PACKED_VARCHAR_130
// Fused Late-Materialization Top-N over `[PROJECTION] -> [FILTER] -> SEQ_SCAN`:
//   1. Evaluates filter columns directly on compressed store-refs.
//   2. When `tqex_sort_v2_multi_key_filtered_v1` is available, passes the 1-bit/row filter bitmask
//      straight into SortV2 over zero-copy store-ref sort keys (no intermediate compaction!).
//   3. Decodes/fetches wide payload columns ONLY for the `<= limit_k` winning rows!
bool TryExecuteTopNOverStoreScan(TcrExecRuntimeState &state, const TcrExecNode &topn_node,
                                 TcrDeviceTable &out_table) {
    if (topn_node.kind != TcrExecNodeKind::TOP_N || !topn_node.has_limit ||
        topn_node.limit_val < 0LL || topn_node.orders.empty() ||
        topn_node.orders.size() > TQEX_SORT_V2_MAX_KEYS || topn_node.children.size() != 1u ||
        !topn_node.children[0]) {
        return false;
    }
    if (state.forced_variant == "sort.v2_multi_key_gpu") {
        return false;
    }

    const TcrExecNode *mid_proj = nullptr;
    const TcrExecNode *mid_filter = nullptr;
    const TcrExecNode *cur_child = topn_node.children[0].get();
    if (cur_child && cur_child->kind == TcrExecNodeKind::PROJECTION) {
        if (cur_child->children.size() != 1u || !cur_child->children[0] ||
            cur_child->expressions.size() != cur_child->output_bindings.size()) {
            return false;
        }
        mid_proj = cur_child;
        cur_child = cur_child->children[0].get();
    }
    if (cur_child && cur_child->kind == TcrExecNodeKind::FILTER) {
        if (cur_child->children.size() != 1u || !cur_child->children[0]) {
            return false;
        }
        mid_filter = cur_child;
        cur_child = cur_child->children[0].get();
    }
    const TcrExecNode *scan_node = cur_child;
    if (!scan_node || scan_node->kind != TcrExecNodeKind::SEQ_SCAN) {
        return false;
    }

    StoreScanSource src;
    if (!TryResolveStoreScanSource(state, *scan_node, src)) {
        return false;
    }

    std::vector<StoreColSpec> scan_out_specs;
    if (!ResolveScanOutputSpecs(src, *scan_node, scan_out_specs)) {
        return false;
    }

    // Build base schema below optional pure column-passthrough PROJECTION.
    std::vector<StoreColSpec> base_specs;
    const vector<ColumnBinding> &base_bindings =
        mid_filter ? mid_filter->output_bindings : scan_node->output_bindings;
    if (mid_filter && !mid_filter->projection_map.empty()) {
        base_specs.reserve(mid_filter->projection_map.size());
        for (size_t i = 0; i < mid_filter->projection_map.size(); ++i) {
            const idx_t idx = mid_filter->projection_map[i];
            if (idx >= scan_out_specs.size()) {
                return false;
            }
            base_specs.push_back(scan_out_specs[idx]);
        }
    } else {
        base_specs = scan_out_specs;
    }
    if (base_specs.size() != base_bindings.size()) {
        return false;
    }

    std::vector<StoreColSpec> pre_specs;
    const vector<ColumnBinding> &pre_bindings =
        mid_proj ? mid_proj->output_bindings : base_bindings;
    if (mid_proj != nullptr) {
        std::unordered_map<uint64_t, size_t> base_bind_to_slot;
        base_bind_to_slot.reserve(base_bindings.size());
        for (size_t i = 0; i < base_bindings.size(); ++i) {
            base_bind_to_slot[PackBindingKey(base_bindings[i])] = i;
        }
        pre_specs.reserve(mid_proj->expressions.size());
        for (size_t i = 0; i < mid_proj->expressions.size(); ++i) {
            if (!mid_proj->expressions[i]) {
                return false;
            }
            const Expression &pe = *mid_proj->expressions[i];
            CheckNonBinaryCollationOrThrow(pe);
            size_t slot = 0u;
            if (pe.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
                const BoundColumnRefExpression &cr = pe.Cast<BoundColumnRefExpression>();
                if (cr.depth != 0) {
                    return false;
                }
                std::unordered_map<uint64_t, size_t>::const_iterator bit =
                    base_bind_to_slot.find(PackBindingKey(cr.binding));
                if (bit == base_bind_to_slot.end()) {
                    return false;
                }
                slot = bit->second;
            } else if (pe.GetExpressionClass() == ExpressionClass::BOUND_REF) {
                const idx_t idx = pe.Cast<BoundReferenceExpression>().index;
                if (idx >= base_specs.size()) {
                    return false;
                }
                slot = static_cast<size_t>(idx);
            } else {
                return false;
            }
            if (base_specs[slot].logical_type != pe.return_type) {
                return false;
            }
            pre_specs.push_back(base_specs[slot]);
        }
    } else {
        pre_specs = base_specs;
    }
    if (pre_specs.size() != pre_bindings.size()) {
        return false;
    }

    // Identify ONLY the pre-TopN columns referenced by ORDER BY expressions.
    std::unordered_map<uint64_t, size_t> pre_bind_to_slot;
    for (size_t i = 0; i < pre_bindings.size(); ++i) {
        pre_bind_to_slot[PackBindingKey(pre_bindings[i])] = i;
    }
    std::unordered_set<uint64_t> ord_binds;
    std::unordered_set<idx_t> ord_refs;
    bool bad_ref = false;
    bool orders_have_error_fn = false;
    for (size_t i = 0; i < topn_node.orders.size(); ++i) {
        if (!topn_node.orders[i].expression ||
            !CollectExprRefsRecursive(*topn_node.orders[i].expression, ord_binds, ord_refs,
                                      bad_ref) ||
            bad_ref || !ord_refs.empty()) {
            return false;
        }
        if (ExprContainsErrorFunction(*topn_node.orders[i].expression)) {
            orders_have_error_fn = true;
        }
    }
    std::vector<StoreColSpec> ord_col_specs;
    vector<ColumnBinding> ord_col_bindings;
    ord_col_specs.reserve(ord_binds.size());
    ord_col_bindings.reserve(ord_binds.size());
    bool any_ord_rowid = false;
    for (std::unordered_set<uint64_t>::const_iterator it = ord_binds.begin(); it != ord_binds.end();
         ++it) {
        std::unordered_map<uint64_t, size_t>::const_iterator pit = pre_bind_to_slot.find(*it);
        if (pit == pre_bind_to_slot.end()) {
            return false;
        }
        if (pre_specs[pit->second].is_row_id) {
            any_ord_rowid = true;
        }
        ord_col_specs.push_back(pre_specs[pit->second]);
        ord_col_bindings.push_back(pre_bindings[pit->second]);
    }

    // Determine final output specs of TOP_N (applying topn_node.projection_map if present).
    std::vector<StoreColSpec> final_specs;
    if (topn_node.projection_map.empty()) {
        final_specs = pre_specs;
    } else {
        final_specs.reserve(topn_node.projection_map.size());
        for (size_t i = 0; i < topn_node.projection_map.size(); ++i) {
            const idx_t src_c = topn_node.projection_map[i];
            if (src_c >= pre_specs.size()) {
                return false;
            }
            final_specs.push_back(pre_specs[src_c]);
        }
    }

    const uint64_t offset_m =
        (topn_node.has_offset && topn_node.offset_val > 0LL)
            ? static_cast<uint64_t>(topn_node.offset_val)
            : 0ULL;
    const uint64_t limit_k = static_cast<uint64_t>(topn_node.limit_val);
    if (offset_m >= src.total_rows || limit_k == 0ULL) {
        if (state.forced_variant.empty() || state.forced_variant == "sort.v2_topn_gpu") {
            state.RecordVariant("sort.v2_topn_gpu", "sort_v2_topn");
        }
        out_table =
            MakeEmptyTableFromSchema(topn_node.output_types, topn_node.output_bindings,
                                     state.device_id);
        return true;
    }

    const SortV2FilteredApi &filtered_sort_api = GetSortV2FilteredApi();
    const bool has_any_filter =
        (scan_node->table_filters && !scan_node->table_filters->filters.empty()) ||
        !scan_node->expressions.empty() ||
        (mid_filter != nullptr && !mid_filter->expressions.empty());
    const bool try_filtered_sort_direct =
        has_any_filter && filtered_sort_api.Available() && !orders_have_error_fn && !any_ord_rowid;

    bool ord_has_varchar = false;
    for (size_t i = 0u; i < ord_col_specs.size(); ++i) {
        if (ord_col_specs[i].is_varchar) {
            ord_has_varchar = true;
            break;
        }
    }

    // Step 1: Evaluate filter predicates on ONLY filter columns.
    std::unordered_map<uint32_t, TcrDeviceColumn> resident_refs;
    bool has_sel = false;
    TcrDeviceBuffer d_surv_ids;
    uint64_t surviving = src.total_rows;
    TcrDeviceColumn pred_col;
    if (!TryEvalStoreScanFiltersToSelection(
            state, src, *scan_node, mid_filter, scan_out_specs, resident_refs, has_sel, d_surv_ids,
            surviving, &pred_col, try_filtered_sort_direct, ord_has_varchar)) {
        return false;
    }

    // Zero-copy bitmask-filtered TopN fast path (avoids select_nonzero + 6M-row string copy!).
    if (try_filtered_sort_direct && has_sel && pred_col.row_count == src.total_rows &&
        pred_col.dtype == TQEX_TCR_BOOL) {
        TcrDeviceBuffer d_filter_bits = PackBoolColumnToBitmaskOnGpu(pred_col, state.device_id);
        state.RecordKernelLaunch(1ULL);

        std::vector<TcrDeviceColumn> ord_in_cols;
        if (MaterializeSelectedStoreColsOnGpu(state, src, ord_col_specs, nullptr, src.total_rows,
                                              resident_refs, ord_in_cols)) {
            TcrDeviceTable ord_in_table;
            ord_in_table.row_count = src.total_rows;
            ord_in_table.device_id = state.device_id;
            ord_in_table.bindings = ord_col_bindings;
            ord_in_table.columns = std::move(ord_in_cols);

            TcrDeviceTable key_table;
            key_table.row_count = src.total_rows;
            key_table.device_id = state.device_id;
            std::vector<TqexSortKeySpec> key_specs;
            key_specs.reserve(topn_node.orders.size());

            bool keys_ok = true;
            try {
                for (size_t i = 0; i < topn_node.orders.size(); ++i) {
                    const TcrExecOrderSpec &ord = topn_node.orders[i];
                    CheckNonBinaryCollationOrThrow(*ord.expression);
                    TcrDeviceColumn kcol = EvaluateExprOnGpu(state, ord_in_table, *ord.expression,
                                                             ExprLoweringSite::PROJECTION);
                    TqexSortKeySpec ks;
                    std::memset(&ks, 0, sizeof(ks));
                    ks.col_idx = static_cast<uint32_t>(key_table.columns.size());
                    uint32_t fl = (ord.type == OrderType::DESCENDING) ? TQEX_TCR_ORDER_DESC
                                                                      : TQEX_TCR_ORDER_ASC;
                    if (ord.null_order == OrderByNullType::NULLS_LAST ||
                        ord.null_order == OrderByNullType::ORDER_DEFAULT) {
                        fl |= TQEX_TCR_ORDER_NULLS_LAST;
                    } else {
                        fl |= TQEX_TCR_ORDER_NULLS_FIRST;
                    }
                    ks.order_flags = fl;
                    key_table.columns.push_back(std::move(kcol));
                    key_specs.push_back(ks);
                }
            } catch (const OutOfRangeException &) {
                keys_ok = false;
            } catch (const ConversionException &) {
                keys_ok = false;
            }

            if (keys_ok) {
                std::vector<TqexTcrColumnView> key_views;
                const TqexTcrTableDesc key_desc = key_table.BuildTableDesc(key_views);
                const uint64_t out_cap = std::min<uint64_t>(limit_k, src.total_rows - offset_m);

                TqexSortPlanDesc plan;
                std::memset(&plan, 0, sizeof(plan));
                plan.num_keys = static_cast<uint32_t>(key_specs.size());
                plan.stable_tiebreak = 1u;
                plan.has_limit = 1u;
                plan.limit_k = out_cap;
                plan.offset_m = offset_m;
                plan.keys = &key_specs[0];

                TcrDeviceBuffer d_topn_rids(out_cap * sizeof(uint32_t), state.device_id);
                uint64_t out_count = 0ULL;
                const int32_t rc = filtered_sort_api.multi_key_filtered(
                    &key_desc, &plan, d_filter_bits.As<uint64_t>(), d_topn_rids.As<uint32_t>(),
                    &out_count, state.device_id);
                if (rc == TQEX_SORT_OK) {
                    state.RecordVariant("sort.v2_topn_gpu", "sort_v2_topn");
                    state.RecordKernelLaunch(1ULL);
                    if (out_count == 0ULL) {
                        out_table = MakeEmptyTableFromSchema(
                            topn_node.output_types, topn_node.output_bindings, state.device_id);
                        return true;
                    }
                    // Host-direct wide point fetch for tiny Top-N over `.tzdb`: avoids hundreds of
                    // per-column GPU H2D uploads followed immediately by D2H downloads at root.
                    if (TryMaterializeTinyTzdbRowsToHostTable(
                            state, src, final_specs, topn_node.output_types,
                            topn_node.output_bindings, d_topn_rids.Data(), out_count,
                            "TryExecuteTopNOverStoreScan:host_direct_rids_d2h", out_table)) {
                        return true;
                    }
                    std::vector<TcrDeviceColumn> final_cols;
                    if (!MaterializeSelectedStoreColsOnGpu(
                            state, src, final_specs, d_topn_rids.As<int32_t>(), out_count,
                            resident_refs, final_cols, &d_topn_rids)) {
                        return false;
                    }
                    out_table = TcrDeviceTable();
                    out_table.row_count = out_count;
                    out_table.device_id = state.device_id;
                    out_table.bindings = topn_node.output_bindings;
                    out_table.columns = std::move(final_cols);
                    return true;
                }
            }
        }

        // Filtered TopN symbol declined or order key threw on masked row: reuse `pred_col`
        // to compact surviving IDs cleanly with zero duplicate filter evaluation.
        d_surv_ids.Allocate(src.total_rows * sizeof(uint32_t), state.device_id);
        const TcrPrimitivesApiTable &papi = GetTcrPrimitivesApi();
        CheckTcrStatus(papi.select_nonzero(pred_col.data.As<uint8_t>(),
                                           pred_col.valid_bits.As<uint64_t>(), src.total_rows,
                                           d_surv_ids.As<uint32_t>(), &surviving, state.device_id),
                       "TryExecuteTopNOverStoreScan:fallback_select_nonzero");
        state.RecordKernelLaunch(1ULL);
        has_sel = (surviving < src.total_rows);
    }

    if (surviving == 0ULL || offset_m >= surviving || limit_k == 0ULL) {
        if (state.forced_variant.empty() || state.forced_variant == "sort.v2_topn_gpu") {
            state.RecordVariant("sort.v2_topn_gpu", "sort_v2_topn");
        }
        out_table =
            MakeEmptyTableFromSchema(topn_node.output_types, topn_node.output_bindings,
                                     state.device_id);
        return true;
    }

    // When a high-selectivity filter feeds a VARCHAR sort key (>10M surviving rows), avoid >4 GiB
    // flat VARCHAR gather by sorting directly over zero-copy store-refs with a prepended U8
    // `is_surviving` DESC primary key (valid when all ORDER BY expressions are direct col refs).
    bool any_ord_varchar = false;
    for (size_t i = 0; i < ord_col_specs.size(); ++i) {
        if (ord_col_specs[i].is_varchar) {
            any_ord_varchar = true;
            break;
        }
    }
    bool all_orders_direct_col = true;
    for (size_t i = 0; i < topn_node.orders.size(); ++i) {
        const ExpressionClass oc = topn_node.orders[i].expression->GetExpressionClass();
        if (oc != ExpressionClass::BOUND_COLUMN_REF && oc != ExpressionClass::BOUND_REF) {
            all_orders_direct_col = false;
            break;
        }
    }
    const bool use_zero_copy_masked_sort =
        has_sel && any_ord_varchar && surviving > 10000000ULL && all_orders_direct_col &&
        pred_col.row_count == src.total_rows && pred_col.dtype == TQEX_TCR_BOOL &&
        topn_node.orders.size() < TQEX_SORT_V2_MAX_KEYS;

    // Step 2: Load ONLY sort-key columns (zero-copy store-refs directly into SortV2!).
    std::vector<TcrDeviceColumn> ord_in_cols;
    if (!MaterializeSelectedStoreColsOnGpu(
            state, src, ord_col_specs,
            (has_sel && !use_zero_copy_masked_sort) ? d_surv_ids.As<int32_t>() : nullptr,
            (has_sel && !use_zero_copy_masked_sort) ? surviving : src.total_rows, resident_refs,
            ord_in_cols, (has_sel && !use_zero_copy_masked_sort) ? &d_surv_ids : nullptr)) {
        return false;
    }

    TcrDeviceTable ord_in_table;
    ord_in_table.row_count = (has_sel && !use_zero_copy_masked_sort) ? surviving : src.total_rows;
    ord_in_table.device_id = state.device_id;
    ord_in_table.bindings = ord_col_bindings;
    ord_in_table.columns = std::move(ord_in_cols);

    TcrDeviceTable key_table;
    key_table.row_count = ord_in_table.row_count;
    key_table.device_id = state.device_id;
    std::vector<TqexSortKeySpec> key_specs;
    key_specs.reserve(topn_node.orders.size() + (use_zero_copy_masked_sort ? 1u : 0u));

    if (use_zero_copy_masked_sort) {
        // Key 0: non-null U8 (1 for surviving rows, 0 for filtered-out/NULL rows), DESC so all
        // `surviving` rows strictly precede filtered-out rows; [offset_m, offset_m + clamped_limit)
        // is guaranteed to return only surviving base row IDs directly.
        TqexExprProgramDesc flag_prog;
        std::memset(&flag_prog, 0, sizeof(flag_prog));
        flag_prog.num_instructions = 4u;
        flag_prog.output_reg = 3u;
        flag_prog.output_dtype = TQEX_TCR_U8;
        flag_prog.num_inputs = 1u;
        flag_prog.max_live_regs = 4u;
        flag_prog.instructions[0].opcode = TQEX_EOP_COLUMN;
        flag_prog.instructions[0].dst_reg = 0u;
        flag_prog.instructions[0].src0_reg = 0u;
        flag_prog.instructions[0].result_type = TQEX_TCR_BOOL;
        flag_prog.instructions[1].opcode = TQEX_EOP_CONSTANT;
        flag_prog.instructions[1].dst_reg = 1u;
        flag_prog.instructions[1].result_type = TQEX_TCR_U8;
        flag_prog.instructions[1].imm_i64 = 1LL;
        flag_prog.instructions[2].opcode = TQEX_EOP_CONSTANT;
        flag_prog.instructions[2].dst_reg = 2u;
        flag_prog.instructions[2].result_type = TQEX_TCR_U8;
        flag_prog.instructions[2].imm_i64 = 0LL;
        flag_prog.instructions[3].opcode = TQEX_EOP_CASE_WHEN;
        flag_prog.instructions[3].dst_reg = 3u;
        flag_prog.instructions[3].src0_reg = 0u;
        flag_prog.instructions[3].src1_reg = 1u;
        flag_prog.instructions[3].src2_reg = 2u;
        flag_prog.instructions[3].result_type = TQEX_TCR_U8;
        std::vector<const TcrDeviceColumn *> flag_in(1u, &pred_col);
        TcrDeviceColumn surv_flag =
            RunCompiledProgramOnGpu(state, flag_prog, flag_in, LogicalType::UTINYINT);
        TqexSortKeySpec ks0;
        std::memset(&ks0, 0, sizeof(ks0));
        ks0.col_idx = 0u;
        ks0.order_flags = TQEX_TCR_ORDER_DESC | TQEX_TCR_ORDER_NULLS_LAST;
        key_table.columns.push_back(std::move(surv_flag));
        key_specs.push_back(ks0);
    }

    for (size_t i = 0; i < topn_node.orders.size(); ++i) {
        const TcrExecOrderSpec &ord = topn_node.orders[i];
        CheckNonBinaryCollationOrThrow(*ord.expression);
        TcrDeviceColumn kcol =
            EvaluateExprOnGpu(state, ord_in_table, *ord.expression, ExprLoweringSite::PROJECTION);
        TqexSortKeySpec ks;
        std::memset(&ks, 0, sizeof(ks));
        ks.col_idx = static_cast<uint32_t>(key_table.columns.size());
        uint32_t fl = (ord.type == OrderType::DESCENDING) ? TQEX_TCR_ORDER_DESC : TQEX_TCR_ORDER_ASC;
        if (ord.null_order == OrderByNullType::NULLS_LAST ||
            ord.null_order == OrderByNullType::ORDER_DEFAULT) {
            fl |= TQEX_TCR_ORDER_NULLS_LAST;
        } else {
            fl |= TQEX_TCR_ORDER_NULLS_FIRST;
        }
        ks.order_flags = fl;
        key_table.columns.push_back(std::move(kcol));
        key_specs.push_back(ks);
    }

    std::vector<TqexTcrColumnView> key_views;
    const TqexTcrTableDesc key_desc = key_table.BuildTableDesc(key_views);

    const uint64_t clamped_limit = std::min<uint64_t>(limit_k, surviving - offset_m);
    TqexSortPlanDesc plan;
    std::memset(&plan, 0, sizeof(plan));
    plan.num_keys = static_cast<uint32_t>(key_specs.size());
    plan.stable_tiebreak = 1u;
    plan.has_limit = 1u;
    plan.limit_k = clamped_limit;
    plan.offset_m = offset_m;
    plan.keys = &key_specs[0];

    const uint64_t out_cap = clamped_limit;
    TcrDeviceBuffer d_topn_pos(out_cap * sizeof(uint32_t), state.device_id);
    uint64_t out_count = 0ULL;
    DispatchSortV2MultiKey(key_desc, plan, d_topn_pos.As<uint32_t>(), &out_count, state.device_id);
    state.RecordVariant("sort.v2_topn_gpu", "sort_v2_topn");
    state.RecordKernelLaunch(1ULL);

    // Step 3: Map winning positions back to base table row IDs purely on GPU.
    TcrDeviceBuffer d_final_rids;
    const int32_t *final_rid_ptr = d_topn_pos.As<int32_t>();
    if (has_sel && !use_zero_copy_masked_sort && out_count > 0ULL) {
        d_final_rids.Allocate(out_count * sizeof(uint32_t), state.device_id);
        TqexTcrColumnView surv_view;
        std::memset(&surv_view, 0, sizeof(surv_view));
        surv_view.data = d_surv_ids.Data();
        surv_view.row_count = surviving;
        surv_view.dtype = TQEX_TCR_U32;
        surv_view.storage_kind = TQEX_TCR_STORAGE_FLAT;

        TqexTcrColumnView mapped_view;
        std::memset(&mapped_view, 0, sizeof(mapped_view));
        mapped_view.data = d_final_rids.Data();
        mapped_view.row_count = out_count;
        mapped_view.dtype = TQEX_TCR_U32;
        mapped_view.storage_kind = TQEX_TCR_STORAGE_FLAT;

        const TcrPrimitivesApiTable &papi = GetTcrPrimitivesApi();
        CheckTcrStatus(papi.gather(&surv_view, d_topn_pos.As<int32_t>(), out_count, 0u,
                                   &mapped_view, state.device_id),
                       "TryExecuteTopNOverStoreScan:map_rids");
        state.RecordKernelLaunch(1ULL);
        final_rid_ptr = d_final_rids.As<int32_t>();
    }

    // Step 4: Decode/fetch ALL output payload columns ONLY for the `out_count` winning rows!
    const TcrDeviceBuffer *final_rid_buf =
        (has_sel && !use_zero_copy_masked_sort && out_count > 0ULL) ? &d_final_rids : &d_topn_pos;
    if (TryMaterializeTinyTzdbRowsToHostTable(
            state, src, final_specs, topn_node.output_types, topn_node.output_bindings,
            final_rid_ptr, out_count, "TryExecuteTopNOverStoreScan:host_direct_rids2_d2h",
            out_table)) {
        return true;
    }
    std::vector<TcrDeviceColumn> final_cols;
    if (!MaterializeSelectedStoreColsOnGpu(state, src, final_specs, final_rid_ptr, out_count,
                                           resident_refs, final_cols, final_rid_buf)) {
        return false;
    }

    out_table = TcrDeviceTable();
    out_table.row_count = out_count;
    out_table.device_id = state.device_id;
    out_table.bindings = topn_node.output_bindings;
    out_table.columns = std::move(final_cols);
    return true;
}
#endif // TQEX_PACKED_VARCHAR_130

// Detects unordered LIMIT -> [PROJECTION] -> AGGREGATE and wires A8 (`has_limit = 1`,
// `order_by_agg_idx = UINT32_MAX`) for early-stop group discovery.
bool TryExecuteLimitOverAggregate(TcrExecRuntimeState &state, const TcrExecNode &limit_node,
                                  TcrDeviceTable &out_table) {
    if (limit_node.kind != TcrExecNodeKind::LIMIT || !limit_node.has_limit ||
        limit_node.limit_val < 0LL || limit_node.children.size() != 1u || !limit_node.children[0]) {
        return false;
    }
    if (!state.forced_variant.empty() && state.forced_variant != "agg.a8_unordered_limit") {
        return false;
    }
    std::vector<const TcrExecNode *> proj_chain;
    const TcrExecNode *agg_node = limit_node.children[0].get();
    while (agg_node != nullptr && agg_node->kind == TcrExecNodeKind::PROJECTION) {
        if (agg_node->children.size() != 1u || !agg_node->children[0]) {
            return false;
        }
        proj_chain.push_back(agg_node);
        agg_node = agg_node->children[0].get();
    }
    if (!agg_node || agg_node->kind != TcrExecNodeKind::AGGREGATE || agg_node->groups.empty() ||
        agg_node->expressions.empty() ||
        agg_node->expressions.size() > TQEX_GROUPED_AGG_MAX_AGGS) {
        return false;
    }

    const uint64_t lim = static_cast<uint64_t>(limit_node.limit_val);
    const uint64_t off =
        (limit_node.has_offset && limit_node.offset_val > 0LL)
            ? static_cast<uint64_t>(limit_node.offset_val)
            : 0ULL;
    if (lim == 0ULL) {
        GroupedAggExecOptions a8_zero;
        a8_zero.has_limit = true;
        a8_zero.limit_k = 0ULL;
        a8_zero.offset_m = off;
        a8_zero.order_by_agg_idx = std::numeric_limits<uint32_t>::max();
        RecordEmptyGroupedAggVariant(state, &a8_zero);
        out_table = MakeEmptyTableFromSchema(limit_node.output_types, limit_node.output_bindings,
                                             state.device_id);
        return true;
    }

    GroupedAggExecOptions a8_opts;
    a8_opts.has_limit = true;
    a8_opts.limit_k = lim;
    a8_opts.offset_m = off;
    a8_opts.order_by_agg_idx = std::numeric_limits<uint32_t>::max();
    a8_opts.order_desc = false;

    TcrDeviceTable stage = ExecuteAggregateNodeImpl(state, *agg_node, &a8_opts);
    for (size_t p = proj_chain.size(); p > 0u; --p) {
        stage = ApplyProjectionOnTable(state, *proj_chain[p - 1u], stage);
    }
    out_table = std::move(stage);
    out_table.bindings = limit_node.output_bindings;
    return true;
}

template <typename F>
inline int CompareFloatDuckDbHost(F a, F b) {
    const bool a_nan = std::isnan(a);
    const bool b_nan = std::isnan(b);
    if (a_nan || b_nan) {
        if (a_nan && b_nan) {
            return 0;
        }
        return a_nan ? 1 : -1;
    }
    if (a < b) {
        return -1;
    }
    if (a > b) {
        return 1;
    }
    return 0;
}

inline int CompareHostFlatVectorElem(const Vector &vec, idx_t ra, idx_t rb, bool &supported) {
    switch (vec.GetType().InternalType()) {
    case PhysicalType::BOOL: {
        const bool *d = FlatVector::GetData<bool>(vec);
        return (d[ra] == d[rb]) ? 0 : (d[ra] < d[rb] ? -1 : 1);
    }
    case PhysicalType::INT8: {
        const int8_t *d = FlatVector::GetData<int8_t>(vec);
        return (d[ra] == d[rb]) ? 0 : (d[ra] < d[rb] ? -1 : 1);
    }
    case PhysicalType::INT16: {
        const int16_t *d = FlatVector::GetData<int16_t>(vec);
        return (d[ra] == d[rb]) ? 0 : (d[ra] < d[rb] ? -1 : 1);
    }
    case PhysicalType::INT32: {
        const int32_t *d = FlatVector::GetData<int32_t>(vec);
        return (d[ra] == d[rb]) ? 0 : (d[ra] < d[rb] ? -1 : 1);
    }
    case PhysicalType::INT64: {
        const int64_t *d = FlatVector::GetData<int64_t>(vec);
        return (d[ra] == d[rb]) ? 0 : (d[ra] < d[rb] ? -1 : 1);
    }
    case PhysicalType::INT128: {
        const hugeint_t *d = FlatVector::GetData<hugeint_t>(vec);
        if (d[ra].upper != d[rb].upper) {
            return (d[ra].upper < d[rb].upper) ? -1 : 1;
        }
        if (d[ra].lower != d[rb].lower) {
            return (d[ra].lower < d[rb].lower) ? -1 : 1;
        }
        return 0;
    }
    case PhysicalType::UINT8: {
        const uint8_t *d = FlatVector::GetData<uint8_t>(vec);
        return (d[ra] == d[rb]) ? 0 : (d[ra] < d[rb] ? -1 : 1);
    }
    case PhysicalType::UINT16: {
        const uint16_t *d = FlatVector::GetData<uint16_t>(vec);
        return (d[ra] == d[rb]) ? 0 : (d[ra] < d[rb] ? -1 : 1);
    }
    case PhysicalType::UINT32: {
        const uint32_t *d = FlatVector::GetData<uint32_t>(vec);
        return (d[ra] == d[rb]) ? 0 : (d[ra] < d[rb] ? -1 : 1);
    }
    case PhysicalType::UINT64: {
        const uint64_t *d = FlatVector::GetData<uint64_t>(vec);
        return (d[ra] == d[rb]) ? 0 : (d[ra] < d[rb] ? -1 : 1);
    }
    case PhysicalType::UINT128: {
        const uhugeint_t *d = FlatVector::GetData<uhugeint_t>(vec);
        if (d[ra].upper != d[rb].upper) {
            return (d[ra].upper < d[rb].upper) ? -1 : 1;
        }
        if (d[ra].lower != d[rb].lower) {
            return (d[ra].lower < d[rb].lower) ? -1 : 1;
        }
        return 0;
    }
    case PhysicalType::FLOAT: {
        const float *d = FlatVector::GetData<float>(vec);
        return CompareFloatDuckDbHost(d[ra], d[rb]);
    }
    case PhysicalType::DOUBLE: {
        const double *d = FlatVector::GetData<double>(vec);
        return CompareFloatDuckDbHost(d[ra], d[rb]);
    }
    case PhysicalType::VARCHAR: {
        const string_t *d = FlatVector::GetData<string_t>(vec);
        const idx_t la = d[ra].GetSize();
        const idx_t lb = d[rb].GetSize();
        const idx_t lm = (la < lb) ? la : lb;
        const int cmp = (lm > 0)
                            ? std::memcmp(d[ra].GetData(), d[rb].GetData(), static_cast<size_t>(lm))
                            : 0;
        if (cmp != 0) {
            return (cmp < 0) ? -1 : 1;
        }
        if (la != lb) {
            return (la < lb) ? -1 : 1;
        }
        return 0;
    }
    default:
        supported = false;
        return 0;
    }
}

bool TryExecuteTinyHostSortOrTopN(TcrExecRuntimeState &state, const TcrExecNode &node,
                                  const TcrDeviceTable &input, TcrDeviceTable &out_table) {
    if (!IsHostBackedTcrTable(input)) {
        return false;
    }
    if (state.forced_variant == "sort.v2_multi_key_gpu" ||
        state.forced_variant == "sort.v2_topn_gpu") {
        return false;
    }
    shared_ptr<ColumnDataCollection> in_coll = GetHostBackedCollection(state, input);
    if (!in_coll || in_coll->ColumnCount() != input.bindings.size()) {
        return false;
    }

    const bool is_topn = (node.kind == TcrExecNodeKind::TOP_N);
    const uint64_t nrows = input.row_count;
    const uint64_t offset_m =
        (is_topn && node.has_offset && node.offset_val > 0LL)
            ? static_cast<uint64_t>(node.offset_val)
            : 0ULL;
    const uint64_t limit_k =
        (is_topn && node.has_limit && node.limit_val >= 0LL)
            ? static_cast<uint64_t>(node.limit_val)
            : nrows;

    if (nrows == 0ULL || (is_topn && (offset_m >= nrows || limit_k == 0ULL))) {
        if (state.forced_variant.empty()) {
            if (is_topn) {
                state.RecordVariant("sort.v2_topn_gpu", "sort_v2_topn");
            } else {
                state.RecordVariant("sort.v2_multi_key_gpu", "sort_v2_multi_key");
            }
        }
        shared_ptr<ColumnDataCollection> empty_coll =
            make_shared_ptr<ColumnDataCollection>(state.exec_ctx.client, node.output_types);
        out_table = MakeHostBackedTcrTable(state, empty_coll, node.output_bindings);
        return true;
    }

    if (nrows > static_cast<uint64_t>(STANDARD_VECTOR_SIZE) || in_coll->ChunkCount() != 1u) {
        return false;
    }

    const vector<LogicalType> &in_types = in_coll->Types();
    vector<LogicalType> projected_types;
    if (node.projection_map.empty()) {
        projected_types = in_types;
    } else {
        projected_types.reserve(node.projection_map.size());
        for (size_t i = 0; i < node.projection_map.size(); ++i) {
            if (node.projection_map[i] >= in_types.size()) {
                return false;
            }
            projected_types.push_back(in_types[node.projection_map[i]]);
        }
    }
    if (projected_types.size() != node.output_types.size()) {
        return false;
    }
    for (size_t i = 0; i < projected_types.size(); ++i) {
        if (projected_types[i] != node.output_types[i]) {
            return false;
        }
    }

    ColumnDataScanState scan_state;
    in_coll->InitializeScan(scan_state);
    DataChunk flat_in;
    in_coll->InitializeScanChunk(flat_in);
    if (!in_coll->Scan(scan_state, flat_in) || static_cast<uint64_t>(flat_in.size()) != nrows) {
        return false;
    }
    flat_in.Flatten();

    std::vector<uint32_t> order_idx(static_cast<size_t>(nrows));
    for (uint64_t i = 0; i < nrows; ++i) {
        order_idx[static_cast<size_t>(i)] = static_cast<uint32_t>(i);
    }

    if (!node.orders.empty()) {
        std::unordered_map<idx_t, idx_t> col_to_in_slot;
        std::vector<idx_t> used_input_cols;
        vector<unique_ptr<Expression>> rewritten;
        vector<LogicalType> key_types;
        rewritten.reserve(node.orders.size());
        key_types.reserve(node.orders.size());
        for (size_t i = 0; i < node.orders.size(); ++i) {
            if (!node.orders[i].expression) {
                return false;
            }
            CheckNonBinaryCollationOrThrow(*node.orders[i].expression);
            const PhysicalType pt = node.orders[i].expression->return_type.InternalType();
            switch (pt) {
            case PhysicalType::BOOL:
            case PhysicalType::INT8:
            case PhysicalType::INT16:
            case PhysicalType::INT32:
            case PhysicalType::INT64:
            case PhysicalType::INT128:
            case PhysicalType::UINT8:
            case PhysicalType::UINT16:
            case PhysicalType::UINT32:
            case PhysicalType::UINT64:
            case PhysicalType::UINT128:
            case PhysicalType::FLOAT:
            case PhysicalType::DOUBLE:
            case PhysicalType::VARCHAR:
                break;
            default:
                return false;
            }
            unique_ptr<Expression> cp = node.orders[i].expression->Copy();
            if (!RewriteExprForHostBatchSchema(cp, input.bindings, in_types, col_to_in_slot,
                                               used_input_cols)) {
                return false;
            }
            key_types.push_back(node.orders[i].expression->return_type);
            rewritten.push_back(std::move(cp));
        }

        vector<LogicalType> used_types;
        used_types.reserve(used_input_cols.size());
        for (size_t i = 0; i < used_input_cols.size(); ++i) {
            used_types.push_back(in_types[used_input_cols[i]]);
        }
        DataChunk key_in_chunk;
        if (!used_types.empty()) {
            key_in_chunk.InitializeEmpty(used_types);
            for (size_t i = 0; i < used_input_cols.size(); ++i) {
                key_in_chunk.data[i].Reference(flat_in.data[used_input_cols[i]]);
            }
        }
        key_in_chunk.SetCardinality(static_cast<idx_t>(nrows));

        ExpressionExecutor executor(state.exec_ctx.client);
        for (size_t i = 0; i < rewritten.size(); ++i) {
            executor.AddExpression(*rewritten[i]);
        }
        DataChunk key_chunk;
        key_chunk.Initialize(Allocator::Get(state.exec_ctx.client), key_types);
        executor.Execute(key_in_chunk, key_chunk);
        key_chunk.Flatten();

        bool cmp_supported = true;
        std::stable_sort(order_idx.begin(), order_idx.end(), [&](uint32_t a, uint32_t b) -> bool {
            for (size_t k = 0; k < node.orders.size(); ++k) {
                const Vector &kv = key_chunk.data[k];
                const ValidityMask &vm = FlatVector::Validity(kv);
                const bool a_null = !vm.RowIsValid(static_cast<idx_t>(a));
                const bool b_null = !vm.RowIsValid(static_cast<idx_t>(b));
                if (a_null || b_null) {
                    if (a_null && b_null) {
                        continue;
                    }
                    const bool nulls_first =
                        (node.orders[k].null_order == OrderByNullType::NULLS_FIRST);
                    return nulls_first ? a_null : b_null;
                }
                const int c = CompareHostFlatVectorElem(kv, static_cast<idx_t>(a),
                                                        static_cast<idx_t>(b), cmp_supported);
                if (c != 0) {
                    const bool desc = (node.orders[k].type == OrderType::DESCENDING);
                    return desc ? (c > 0) : (c < 0);
                }
            }
            return false;
        });
        if (!cmp_supported) {
            return false;
        }
    }

    const uint64_t out_n = is_topn ? std::min<uint64_t>(limit_k, nrows - offset_m) : nrows;
    SelectionVector sel(static_cast<idx_t>(out_n));
    for (uint64_t i = 0; i < out_n; ++i) {
        sel.set_index(static_cast<idx_t>(i),
                      static_cast<sel_t>(order_idx[static_cast<size_t>(offset_m + i)]));
    }

    DataChunk out_chunk;
    out_chunk.InitializeEmpty(projected_types);
    if (node.projection_map.empty()) {
        for (size_t c = 0; c < projected_types.size(); ++c) {
            out_chunk.data[c].Reference(flat_in.data[c]);
        }
    } else {
        for (size_t i = 0; i < node.projection_map.size(); ++i) {
            out_chunk.data[i].Reference(flat_in.data[node.projection_map[i]]);
        }
    }
    out_chunk.SetCardinality(static_cast<idx_t>(nrows));
    out_chunk.Slice(sel, static_cast<idx_t>(out_n));
    out_chunk.Flatten();

    shared_ptr<ColumnDataCollection> out_coll =
        make_shared_ptr<ColumnDataCollection>(state.exec_ctx.client, projected_types);
    out_coll->Append(out_chunk);
    if (state.forced_variant.empty()) {
        if (is_topn) {
            state.RecordVariant("sort.v2_topn_gpu", "sort_v2_topn");
        } else {
            state.RecordVariant("sort.v2_multi_key_gpu", "sort_v2_multi_key");
        }
    }
    out_table = MakeHostBackedTcrTable(state, out_coll, node.output_bindings);
    return true;
}

TcrDeviceTable ExecuteSortOrTopNOnTable(TcrExecRuntimeState &state, const TcrExecNode &node,
                                        TcrDeviceTable input) {
    if (IsHostBackedTcrTable(input)) {
        TcrDeviceTable host_sorted;
        if (TryExecuteTinyHostSortOrTopN(state, node, input, host_sorted)) {
            return host_sorted;
        }
        EnsureHostTableUploadedToGpu(state, input);
    }

    const bool is_topn = (node.kind == TcrExecNodeKind::TOP_N);
    const bool force_full_sort = (state.forced_variant == "sort.v2_multi_key_gpu");
    const bool use_topn_mode = is_topn && !force_full_sort;

    auto record_empty_sort_variant = [&]() {
        if (!state.forced_variant.empty()) {
            if (state.forced_variant == "sort.v2_topn_gpu" && is_topn) {
                state.RecordVariant("sort.v2_topn_gpu", "sort_v2_topn");
            } else if (state.forced_variant == "sort.v2_multi_key_gpu") {
                state.RecordVariant("sort.v2_multi_key_gpu", "sort_v2_multi_key");
            }
            return;
        }
        if (use_topn_mode) {
            state.RecordVariant("sort.v2_topn_gpu", "sort_v2_topn");
        } else {
            state.RecordVariant("sort.v2_multi_key_gpu", "sort_v2_multi_key");
        }
    };

    // Zero-copy filtered SortV2 / TopN fast path: pass lazy filter_bitmask directly into
    // `tqex_sort_v2_multi_key_filtered_v1` without compacting millions of filtered rows!
    if (input.has_filter_bitmask && input.row_count > 0ULL && !node.orders.empty() &&
        node.orders.size() <= TQEX_SORT_V2_MAX_KEYS) {
        const SortV2FilteredApi &filtered_api = GetSortV2FilteredApi();
        bool any_err_fn = false;
        for (size_t i = 0; i < node.orders.size(); ++i) {
            if (node.orders[i].expression && ExprContainsErrorFunction(*node.orders[i].expression)) {
                any_err_fn = true;
                break;
            }
        }
        if (filtered_api.Available() && !any_err_fn) {
            const uint64_t offset_m =
                (is_topn && node.has_offset && node.offset_val > 0LL)
                    ? static_cast<uint64_t>(node.offset_val)
                    : 0ULL;
            const uint64_t limit_k =
                (is_topn && node.has_limit && node.limit_val >= 0LL)
                    ? static_cast<uint64_t>(node.limit_val)
                    : input.row_count;
            if (is_topn && (offset_m >= input.row_count || limit_k == 0ULL)) {
                record_empty_sort_variant();
                return MakeEmptyTableFromSchema(node.output_types, node.output_bindings,
                                                state.device_id);
            }

            TcrDeviceTable key_table;
            key_table.row_count = input.row_count;
            key_table.device_id = state.device_id;
            std::vector<TqexSortKeySpec> key_specs;
            key_specs.reserve(node.orders.size());

            bool keys_ok = true;
            try {
                for (size_t i = 0; i < node.orders.size(); ++i) {
                    const TcrExecOrderSpec &ord = node.orders[i];
                    CheckNonBinaryCollationOrThrow(*ord.expression);
                    TcrDeviceColumn kcol = EvaluateExprOnGpu(state, input, *ord.expression,
                                                             ExprLoweringSite::PROJECTION);
                    TqexSortKeySpec ks;
                    std::memset(&ks, 0, sizeof(ks));
                    ks.col_idx = static_cast<uint32_t>(key_table.columns.size());
                    uint32_t fl = (ord.type == OrderType::DESCENDING) ? TQEX_TCR_ORDER_DESC
                                                                      : TQEX_TCR_ORDER_ASC;
                    if (ord.null_order == OrderByNullType::NULLS_LAST ||
                        ord.null_order == OrderByNullType::ORDER_DEFAULT) {
                        fl |= TQEX_TCR_ORDER_NULLS_LAST;
                    } else {
                        fl |= TQEX_TCR_ORDER_NULLS_FIRST;
                    }
                    ks.order_flags = fl;
                    key_table.columns.push_back(std::move(kcol));
                    key_specs.push_back(ks);
                }
            } catch (const OutOfRangeException &) {
                keys_ok = false;
            } catch (const ConversionException &) {
                keys_ok = false;
            }

            if (keys_ok) {
                std::vector<TqexTcrColumnView> key_views;
                const TqexTcrTableDesc key_desc = key_table.BuildTableDesc(key_views);

                const uint64_t out_cap =
                    use_topn_mode ? std::min<uint64_t>(limit_k, input.row_count - offset_m)
                                  : input.row_count;

                TqexSortPlanDesc plan;
                std::memset(&plan, 0, sizeof(plan));
                plan.num_keys = static_cast<uint32_t>(key_specs.size());
                plan.stable_tiebreak = 1u;
                plan.has_limit = use_topn_mode ? 1u : 0u;
                plan.limit_k = use_topn_mode ? out_cap : 0ULL;
                plan.offset_m = use_topn_mode ? offset_m : 0ULL;
                plan.keys = &key_specs[0];

                TcrDeviceBuffer d_out_ids(out_cap * sizeof(uint32_t), state.device_id);
                uint64_t out_count = 0ULL;
                const int32_t rc = filtered_api.multi_key_filtered(
                    &key_desc, &plan, input.filter_bitmask.As<uint64_t>(),
                    d_out_ids.As<uint32_t>(), &out_count, state.device_id);
                if (rc == TQEX_SORT_OK) {
                    if (use_topn_mode) {
                        state.RecordVariant("sort.v2_topn_gpu", "sort_v2_topn");
                    } else {
                        state.RecordVariant("sort.v2_multi_key_gpu", "sort_v2_multi_key");
                    }
                    state.RecordKernelLaunch(1ULL);
                    if (out_count == 0ULL) {
                        return MakeEmptyTableFromSchema(node.output_types, node.output_bindings,
                                                        state.device_id);
                    }
                    TcrDeviceTable sorted;
                    sorted.row_count = out_count;
                    sorted.device_id = state.device_id;
                    sorted.bindings = node.output_bindings;
                    if (node.projection_map.empty()) {
                        sorted.columns.reserve(input.columns.size());
                        for (size_t c = 0; c < input.columns.size(); ++c) {
                            sorted.columns.push_back(GatherTcrColumn(input.columns[c],
                                                                     d_out_ids.As<int32_t>(),
                                                                     out_count, false,
                                                                     state.device_id));
                        }
                    } else {
                        sorted.columns.reserve(node.projection_map.size());
                        for (size_t i = 0; i < node.projection_map.size(); ++i) {
                            const idx_t src_c = node.projection_map[i];
                            sorted.columns.push_back(GatherTcrColumn(input.columns[src_c],
                                                                     d_out_ids.As<int32_t>(),
                                                                     out_count, false,
                                                                     state.device_id));
                        }
                    }
                    if (is_topn && !use_topn_mode) {
                        return SliceTcrTable(sorted, offset_m, limit_k, state.device_id);
                    }
                    return sorted;
                }
            }
        }
    }

    EnsureCompactedOnGpu(input, state.device_id);
    if (input.row_count == 0ULL) {
        record_empty_sort_variant();
        return MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id);
    }

    const uint64_t offset_m =
        (is_topn && node.has_offset && node.offset_val > 0LL)
            ? static_cast<uint64_t>(node.offset_val)
            : 0ULL;
    const uint64_t limit_k =
        (is_topn && node.has_limit && node.limit_val >= 0LL)
            ? static_cast<uint64_t>(node.limit_val)
            : input.row_count;

    if (is_topn && (offset_m >= input.row_count || limit_k == 0ULL)) {
        record_empty_sort_variant();
        return MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id);
    }

    if (node.orders.empty()) {
        if (is_topn) {
            return SliceTcrTable(input, offset_m, limit_k, state.device_id);
        }
        return input;
    }
    if (node.orders.size() > TQEX_SORT_V2_MAX_KEYS) {
        throw NotImplementedException("GPU SortV2 exceeds 16 order-by keys");
    }

    TcrDeviceTable key_table;
    key_table.row_count = input.row_count;
    key_table.device_id = state.device_id;
    std::vector<TqexSortKeySpec> key_specs;
    key_specs.reserve(node.orders.size());

    for (size_t i = 0; i < node.orders.size(); ++i) {
        const TcrExecOrderSpec &ord = node.orders[i];
        CheckNonBinaryCollationOrThrow(*ord.expression);
        TcrDeviceColumn kcol =
            EvaluateExprOnGpu(state, input, *ord.expression, ExprLoweringSite::PROJECTION);
        TqexSortKeySpec ks;
        std::memset(&ks, 0, sizeof(ks));
        ks.col_idx = static_cast<uint32_t>(key_table.columns.size());
        uint32_t fl = (ord.type == OrderType::DESCENDING) ? TQEX_TCR_ORDER_DESC : TQEX_TCR_ORDER_ASC;
        if (ord.null_order == OrderByNullType::NULLS_LAST ||
            ord.null_order == OrderByNullType::ORDER_DEFAULT) {
            fl |= TQEX_TCR_ORDER_NULLS_LAST;
        } else {
            fl |= TQEX_TCR_ORDER_NULLS_FIRST;
        }
        ks.order_flags = fl;
        key_table.columns.push_back(std::move(kcol));
        key_specs.push_back(ks);
    }

    std::vector<TqexTcrColumnView> key_views;
    const TqexTcrTableDesc key_desc = key_table.BuildTableDesc(key_views);

    TqexSortPlanDesc plan;
    std::memset(&plan, 0, sizeof(plan));
    plan.num_keys = static_cast<uint32_t>(key_specs.size());
    plan.stable_tiebreak = 1u;
    plan.has_limit = use_topn_mode ? 1u : 0u;
    plan.limit_k = use_topn_mode ? limit_k : 0ULL;
    plan.offset_m = use_topn_mode ? offset_m : 0ULL;
    plan.keys = &key_specs[0];

    const uint64_t out_cap =
        use_topn_mode ? std::min<uint64_t>(limit_k, input.row_count - offset_m) : input.row_count;
    TcrDeviceBuffer d_out_ids(out_cap * sizeof(uint32_t), state.device_id);
    uint64_t out_count = 0ULL;

    DispatchSortV2MultiKey(key_desc, plan, d_out_ids.As<uint32_t>(), &out_count, state.device_id);
    if (use_topn_mode) {
        state.RecordVariant("sort.v2_topn_gpu", "sort_v2_topn");
    } else {
        state.RecordVariant("sort.v2_multi_key_gpu", "sort_v2_multi_key");
    }
    state.RecordKernelLaunch(1ULL);

    TcrDeviceTable sorted;
    sorted.row_count = out_count;
    sorted.device_id = state.device_id;
    sorted.bindings = node.output_bindings;

    // Input payload columns may remain zero-copy GpuColumnStore refs so GatherTcrColumn decodes
    // ONLY `out_count` output rows (massive win for TOP_N over wide tables!).
    if (node.projection_map.empty()) {
        sorted.columns.reserve(input.columns.size());
        for (size_t c = 0; c < input.columns.size(); ++c) {
            sorted.columns.push_back(GatherTcrColumn(input.columns[c], d_out_ids.As<int32_t>(),
                                                     out_count, false, state.device_id));
        }
    } else {
        sorted.columns.reserve(node.projection_map.size());
        for (size_t i = 0; i < node.projection_map.size(); ++i) {
            const idx_t src_c = node.projection_map[i];
            sorted.columns.push_back(GatherTcrColumn(input.columns[src_c], d_out_ids.As<int32_t>(),
                                                     out_count, false, state.device_id));
        }
    }

    if (is_topn && !use_topn_mode) {
        return SliceTcrTable(sorted, offset_m, limit_k, state.device_id);
    }
    return sorted;
}

} // namespace

TcrDeviceTable ExecuteSortOrTopNNode(TcrExecRuntimeState &state, const TcrExecNode &node) {
    if (node.kind == TcrExecNodeKind::TOP_N) {
        TcrDeviceTable fused_out;
        if (TryExecuteTopNOverAggregate(state, node, fused_out)) {
            return fused_out;
        }
#ifdef TQEX_PACKED_VARCHAR_130
        if (TryExecuteTopNOverStoreScan(state, node, fused_out)) {
            return fused_out;
        }
#endif
    }
    TcrDeviceTable input = ExecuteTcrExecNode(state, *node.children[0]);
    return ExecuteSortOrTopNOnTable(state, node, std::move(input));
}

TcrDeviceTable ExecuteLimitNode(TcrExecRuntimeState &state, const TcrExecNode &node) {
    {
        TcrDeviceTable fused_out;
        if (TryExecuteLimitOverAggregate(state, node, fused_out)) {
            return fused_out;
        }
    }
    TcrDeviceTable input = ExecuteTcrExecNode(state, *node.children[0]);
    const uint64_t off = (node.has_offset && node.offset_val > 0LL)
                             ? static_cast<uint64_t>(node.offset_val)
                             : 0ULL;
    const uint64_t lim = (node.has_limit && node.limit_val >= 0LL)
                             ? static_cast<uint64_t>(node.limit_val)
                             : input.row_count;
    if (IsHostBackedTcrTable(input)) {
        shared_ptr<ColumnDataCollection> in_coll = GetHostBackedCollection(state, input);
        if (in_coll) {
            shared_ptr<ColumnDataCollection> sliced =
                make_shared_ptr<ColumnDataCollection>(state.exec_ctx.client, in_coll->Types());
            if (off < input.row_count && lim > 0ULL) {
                const uint64_t want_end = std::min<uint64_t>(input.row_count, off + lim);
                ColumnDataScanState scan_state;
                in_coll->InitializeScan(scan_state);
                DataChunk chunk;
                in_coll->InitializeScanChunk(chunk);
                ColumnDataAppendState append_state;
                sliced->InitializeAppend(append_state);
                uint64_t row_cursor = 0ULL;
                while (in_coll->Scan(scan_state, chunk) && row_cursor < want_end) {
                    const uint64_t csz = static_cast<uint64_t>(chunk.size());
                    const uint64_t cend = row_cursor + csz;
                    if (cend > off) {
                        const uint64_t lo = (off > row_cursor) ? (off - row_cursor) : 0ULL;
                        const uint64_t hi = std::min<uint64_t>(csz, want_end - row_cursor);
                        if (lo == 0ULL && hi == csz) {
                            sliced->Append(append_state, chunk);
                        } else {
                            chunk.Slice(static_cast<idx_t>(lo), static_cast<idx_t>(hi - lo));
                            chunk.Flatten();
                            sliced->Append(append_state, chunk);
                        }
                    }
                    row_cursor = cend;
                }
            }
            return MakeHostBackedTcrTable(state, sliced, node.output_bindings);
        }
        EnsureHostTableUploadedToGpu(state, input);
    }
    return SliceTcrTable(input, off, lim, state.device_id);
}

TcrDeviceTable ExecuteDistinctNode(TcrExecRuntimeState &state, const TcrExecNode &node) {
    TcrDeviceTable input = ExecuteTcrExecNode(state, *node.children[0]);
    EnsureHostTableUploadedToGpu(state, input);
    if (input.row_count == 0ULL) {
        return MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id);
    }

    if (node.expressions.empty()) {
        std::vector<idx_t> all_cols;
        all_cols.reserve(input.columns.size());
        for (idx_t c = 0; c < input.columns.size(); ++c) {
            all_cols.push_back(c);
        }
        TcrDeviceTable dedup = DeduplicateTableOnGpu(state, input, all_cols);
        dedup.bindings = node.output_bindings;
        return dedup;
    }

    // Evaluate explicit distinct target expressions into a working key table while keeping
    // any lazy filter bitmask attached so `grouped_agg_v2` avoids eager full-table compaction.
    if (input.has_filter_bitmask) {
        for (size_t i = 0; i < node.expressions.size(); ++i) {
            if (node.expressions[i] && ExprContainsErrorFunction(*node.expressions[i])) {
                EnsureCompactedOnGpu(input, state.device_id);
                if (input.row_count == 0ULL) {
                    return MakeEmptyTableFromSchema(node.output_types, node.output_bindings,
                                                    state.device_id);
                }
                break;
            }
        }
    }

    TcrDeviceTable key_table;
    std::vector<TqexGroupKeySpec> key_specs;
    for (int eval_pass = 0; eval_pass < 2; ++eval_pass) {
        try {
            key_table = TcrDeviceTable();
            key_table.row_count = input.row_count;
            key_table.device_id = state.device_id;
            key_table.has_filter_bitmask = input.has_filter_bitmask;
            if (input.has_filter_bitmask) {
                key_table.filter_bitmask = input.filter_bitmask.Share();
            }
            key_specs.clear();
            key_specs.reserve(node.expressions.size());
            for (size_t i = 0; i < node.expressions.size(); ++i) {
                CheckNonBinaryCollationOrThrow(*node.expressions[i]);
                TcrDeviceColumn kcol = EvaluateExprOnGpu(state, input, *node.expressions[i],
                                                         ExprLoweringSite::GROUP_BY_KEY);
                TqexGroupKeySpec ks;
                std::memset(&ks, 0, sizeof(ks));
                ks.col_idx = static_cast<uint32_t>(key_table.columns.size());
                key_table.columns.push_back(std::move(kcol));
                key_specs.push_back(ks);
            }
            break;
        } catch (const OutOfRangeException &) {
            if (eval_pass == 0 && input.has_filter_bitmask) {
                EnsureCompactedOnGpu(input, state.device_id);
                if (input.row_count == 0ULL) {
                    return MakeEmptyTableFromSchema(node.output_types, node.output_bindings,
                                                    state.device_id);
                }
                continue;
            }
            throw;
        } catch (const ConversionException &) {
            if (eval_pass == 0 && input.has_filter_bitmask) {
                EnsureCompactedOnGpu(input, state.device_id);
                if (input.row_count == 0ULL) {
                    return MakeEmptyTableFromSchema(node.output_types, node.output_bindings,
                                                    state.device_id);
                }
                continue;
            }
            throw;
        }
    }

    std::vector<TqexGroupAggSpec> agg_specs(1);
    std::memset(&agg_specs[0], 0, sizeof(TqexGroupAggSpec));
    agg_specs[0].agg_op = TQEX_GAGG_OP_COUNT_STAR;

    std::vector<LogicalType> agg_types;
    agg_types.push_back(LogicalType::BIGINT);
    std::vector<TqexTcrDType> agg_dtypes;
    agg_dtypes.push_back(TQEX_TCR_I64);
    std::vector<uint64_t> agg_vcaps;
    agg_vcaps.push_back(0ULL);

    TcrDeviceBuffer d_rep_row_ids;
    std::vector<TcrDeviceColumn> out_key_cols;
    std::vector<TcrDeviceColumn> out_agg_cols;
    TqexGroupAggResultDesc res_desc;
    RunGroupedAggWithRetry(state, key_table, key_specs, agg_specs, agg_types, agg_dtypes,
                           agg_vcaps, TQEX_GAGG_VARIANT_AUTO, false, nullptr, d_rep_row_ids,
                           out_key_cols, out_agg_cols, res_desc);

    if (res_desc.out_num_groups == 0ULL) {
        return MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id);
    }

    TcrDeviceTable out = GatherTcrTable(input, d_rep_row_ids.As<int32_t>(),
                                        res_desc.out_num_groups, false, state.device_id);
    out.bindings = node.output_bindings;
    return out;
}

} // namespace tqex
} // namespace duckdb
