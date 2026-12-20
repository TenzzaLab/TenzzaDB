// SPDX-License-Identifier: Apache-2.0
// Zero-LibTorch GPU relational execution operators (Part A):
//   Scan, Filter, Projection, Grouped/Ungrouped Aggregate (A0..A8),
//   Multi-Key Sort & Bounded TopN (SortV2), Limit/Offset, and Distinct.
// Strict -std=c++11.

#include "planner/fragment_tpch_ops.hpp"
#include "planner/tcr_type.hpp"
#include "planner/expr_cast_policy.hpp"
#include "runtime/exec_agg_join_sort_tcr.hpp"
#include "runtime/legacy_scans/gpu_column_store_loader_internal.hpp"
#include "runtime/tcr_column_bridge.hpp"
#include "runtime/tcr_composite_keys.hpp"
#include "runtime/tcr_expr_eval.hpp"
#include "runtime/tcr_fragment_executor.hpp"
#include "runtime/tcr_chunked_varchar_ops.hpp"
#include "runtime/tcr_fragment_ops_agg_ext.hpp"
#include "runtime/tcr_fragment_ops_join_sip.hpp"
#include "runtime/tcr_fragment_ops_scan_limit.hpp"
#include "runtime/tcr_fragment_ops_window_ext.hpp"
#include "runtime/tcr_ops_pruner_helpers.hpp"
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
#include "duckdb/planner/expression/bound_case_expression.hpp"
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
#include <cstdlib>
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

// Implemented in tcr_column_bridge.cpp (single-pass Mode A direct bitmask for VNative empty preds).
bool TryEvalVNativeEmptyPredToBitmaskOnGpu(const TcrDeviceColumn &col, bool want_non_empty,
                                           int32_t device_id, TcrDeviceBuffer &bitmask_out);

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
    uint8_t val_transform;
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
          val_transform(static_cast<uint8_t>(TQEX_GAGG_VAL_IDENTITY)),
          return_type(LogicalType::BIGINT),
          kernel_out_dtype(TQEX_TCR_I64),
          varchar_out_cap(0ULL) {}
};

bool IsAggOpEligibleForVarcharLenTransform(TqexGroupAggOpKind op) {
    return op == TQEX_GAGG_OP_SUM_I128 || op == TQEX_GAGG_OP_SUM_F64 ||
           op == TQEX_GAGG_OP_AVG || op == TQEX_GAGG_OP_MIN ||
           op == TQEX_GAGG_OP_MAX || op == TQEX_GAGG_OP_VAR_SAMP ||
           op == TQEX_GAGG_OP_VAR_POP || op == TQEX_GAGG_OP_STDDEV_SAMP ||
           op == TQEX_GAGG_OP_STDDEV_POP || op == TQEX_GAGG_OP_COUNT;
}

// Recognizes inline VARCHAR length scalar functions (optionally wrapped in lossless widening
// numeric casts) over a direct input VARCHAR column reference so grouped/ungrouped aggregation
// can consume zero-copy compressed VARCHAR storage via `TqexGroupAggSpec::val_transform` without
// materializing an intermediate 8-byte/row length column.
bool TryExtractVarcharLenAggInput(const Expression &expr,
                                  const vector<ColumnBinding> &in_bindings,
                                  const std::vector<LogicalType> &in_types,
                                  uint32_t &src_col_idx_out, uint8_t &val_transform_out) {
    const Expression *cur = &expr;
    for (int depth = 0; depth < 4 && cur != nullptr; ++depth) {
        if (cur->GetExpressionClass() != ExpressionClass::BOUND_CAST) {
            break;
        }
        const BoundCastExpression &bc = cur->Cast<BoundCastExpression>();
        if (bc.try_cast || !bc.child) {
            return false;
        }
        const LogicalTypeId sid = bc.child->return_type.id();
        const LogicalTypeId did = bc.return_type.id();
        const bool safe_widen =
            (sid == LogicalTypeId::INTEGER &&
             (did == LogicalTypeId::INTEGER || did == LogicalTypeId::BIGINT ||
              did == LogicalTypeId::HUGEINT || did == LogicalTypeId::DOUBLE)) ||
            (sid == LogicalTypeId::BIGINT &&
             (did == LogicalTypeId::BIGINT || did == LogicalTypeId::HUGEINT ||
              did == LogicalTypeId::DOUBLE)) ||
            (sid == LogicalTypeId::HUGEINT &&
             (did == LogicalTypeId::HUGEINT || did == LogicalTypeId::DOUBLE));
        if (!safe_widen) {
            return false;
        }
        cur = bc.child.get();
    }
    if (!cur || cur->GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) {
        return false;
    }
    const BoundFunctionExpression &fn = cur->Cast<BoundFunctionExpression>();
    if (fn.children.size() != 1u || !fn.children[0] ||
        fn.children[0]->return_type.id() != LogicalTypeId::VARCHAR) {
        return false;
    }
    const LogicalTypeId fn_rid = fn.return_type.id();
    if (fn_rid != LogicalTypeId::BIGINT && fn_rid != LogicalTypeId::INTEGER) {
        return false;
    }
    const std::string lname = StringUtil::Lower(fn.function.name);
    uint8_t vt = static_cast<uint8_t>(TQEX_GAGG_VAL_IDENTITY);
    if (lname == "strlen" || lname == "octet_length") {
        // DuckDB `strlen` and `octet_length` return UTF-8 byte length (octet count).
        vt = static_cast<uint8_t>(TQEX_GAGG_VAL_VARCHAR_OCTET_LEN);
    } else if (lname == "length" || lname == "len" || lname == "char_length" ||
               lname == "character_length") {
        // DuckDB `length` / `char_length` / `character_length` return UTF-8 codepoint count.
        vt = static_cast<uint8_t>(TQEX_GAGG_VAL_VARCHAR_CHAR_LEN);
    } else {
        return false;
    }

    const Expression &arg = *fn.children[0];
    const ExpressionClass acls = arg.GetExpressionClass();
    if (acls == ExpressionClass::BOUND_COLUMN_REF) {
        const BoundColumnRefExpression &cr = arg.Cast<BoundColumnRefExpression>();
        if (cr.depth != 0) {
            return false;
        }
        for (size_t i = 0u; i < in_bindings.size() && i < in_types.size(); ++i) {
            if (in_bindings[i] == cr.binding) {
                if (in_types[i].id() != LogicalTypeId::VARCHAR) {
                    return false;
                }
                src_col_idx_out = static_cast<uint32_t>(i);
                val_transform_out = vt;
                return true;
            }
        }
        return false;
    }
    if (acls == ExpressionClass::BOUND_REF) {
        const BoundReferenceExpression &br = arg.Cast<BoundReferenceExpression>();
        if (br.index < in_types.size() && in_types[br.index].id() == LogicalTypeId::VARCHAR) {
            src_col_idx_out = static_cast<uint32_t>(br.index);
            val_transform_out = vt;
            return true;
        }
    }
    return false;
}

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

inline bool IsExprEligibleForCse(const Expression &expr) {
    return !expr.IsVolatile() && !expr.HasSubquery();
}

const uint64_t kLazyVarcharBitmaskMinRows = 524288ULL;
const uint64_t kMaxDirectRowIdsCompactVarcharRows = 4000000ULL;
const uint64_t kDirectVarcharPredMinFixedRows = 131072ULL;
const uint64_t kMaxCachedFilterRowIdsBytes = 32ULL << 20;

inline TqexTcrTableDesc BuildSortOrKeyTableDescFlexSafe(
    TcrDeviceTable &tbl, int32_t device_id, std::vector<TqexTcrColumnView> &views_out) {
    views_out.clear();
    views_out.reserve(tbl.columns.size());
    for (size_t c = 0u; c < tbl.columns.size(); ++c) {
        if (tbl.columns[c].IsIndexedStoreRef() && !tbl.columns[c].CanUseIndexedFlexStr()) {
            EnsureFlatOnGpu(tbl.columns[c], device_id);
        }
        views_out.push_back(tbl.columns[c].MakeViewAllowIndexed());
    }
    TqexTcrTableDesc desc;
    std::memset(&desc, 0, sizeof(desc));
    desc.num_cols = static_cast<uint32_t>(views_out.size());
    desc.row_count = tbl.row_count;
    desc.cols = views_out.empty() ? nullptr : &views_out[0];
    return desc;
}

inline void ShareFilterBitmaskMeta(const TcrDeviceTable &src, TcrDeviceTable &dst) {
    dst.has_filter_bitmask = src.has_filter_bitmask;
    if (src.has_filter_bitmask) {
        dst.filter_bitmask = src.filter_bitmask.Share();
        dst.has_filter_surviving_count = src.has_filter_surviving_count;
        dst.filter_surviving_count = src.filter_surviving_count;
        if (!src.filter_surviving_row_ids.Empty()) {
            dst.filter_surviving_row_ids = src.filter_surviving_row_ids.Share();
        } else {
            dst.filter_surviving_row_ids.Reset();
        }
    } else {
        dst.filter_bitmask.Reset();
        dst.has_filter_surviving_count = false;
        dst.filter_surviving_count = 0ULL;
        dst.filter_surviving_row_ids.Reset();
    }
}

// Counts valid-and-true rows in a flat BOOL column via ungrouped A0 SUM_I128 without allocating a
// full-table 4-byte/row selection buffer or running CUB select_nonzero.
bool TryCountBoolTrueOnGpu(TcrExecRuntimeState &state, const TcrDeviceColumn &bool_col,
                           uint64_t &count_out) {
    count_out = 0ULL;
    if (bool_col.dtype != TQEX_TCR_BOOL || !bool_col.IsFlat()) {
        return false;
    }
    if (bool_col.row_count == 0ULL || bool_col.data.Empty()) {
        return true;
    }
    if (bool_col.row_count >= static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        return false;
    }
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    if (!api.HasGroupedAggV2()) {
        return false;
    }

    TcrDeviceColumn bool_flat_holder;
    const TcrDeviceColumn *eff_bool = &bool_col;
    if (bool_col.IsIndexedStoreRef()) {
        bool_flat_holder = MaterializeStoreRefToFlatOnGpu(bool_col, state.device_id);
        eff_bool = &bool_flat_holder;
    }
    TqexTcrColumnView in_view = eff_bool->MakeView();
    if (!bool_col.has_nulls) {
        in_view.valid_bits = nullptr;
    }
    TqexTcrTableDesc in_desc;
    std::memset(&in_desc, 0, sizeof(in_desc));
    in_desc.num_cols = 1u;
    in_desc.row_count = bool_col.row_count;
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

    TcrDeviceColumn out_sum = AllocateDeviceColumn(LogicalType::HUGEINT, TQEX_TCR_I128, 1ULL, 0ULL,
                                                   true, state.device_id);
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

    if (out_view.has_nulls == 0u) {
        TqexTcrI128 sum_val;
        std::memset(&sum_val, 0, sizeof(sum_val));
        out_sum.data.CopyToHost(&sum_val, sizeof(sum_val));
        count_out = sum_val.lo;
    } else {
        count_out = 0ULL;
    }
    return true;
}

// Counts set bits in an LSB-first uint64_t row bitmask via ungrouped A0 COUNT without allocating
// a full-table 4-byte/row selection buffer or running CUB select_nonzero.
bool TryCountBitmaskSetBitsOnGpu(TcrExecRuntimeState &state, const TcrDeviceBuffer &bitmask,
                                 uint64_t row_count, uint64_t &count_out) {
    count_out = 0ULL;
    if (row_count == 0ULL || bitmask.Empty()) {
        return true;
    }
    if (row_count >= static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        return false;
    }
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    if (!api.HasGroupedAggV2()) {
        return false;
    }

    TqexTcrColumnView in_view;
    std::memset(&in_view, 0, sizeof(in_view));
    in_view.data = bitmask.Data();
    in_view.valid_bits = bitmask.As<uint64_t>();
    in_view.row_count = row_count;
    in_view.dtype = TQEX_TCR_U8;
    in_view.storage_kind = TQEX_TCR_STORAGE_FLAT;
    in_view.has_nulls = 1u;

    TqexTcrTableDesc in_desc;
    std::memset(&in_desc, 0, sizeof(in_desc));
    in_desc.num_cols = 1u;
    in_desc.row_count = row_count;
    in_desc.cols = &in_view;

    TqexGroupAggSpec agg_spec;
    std::memset(&agg_spec, 0, sizeof(agg_spec));
    agg_spec.agg_op = TQEX_GAGG_OP_COUNT;
    agg_spec.value_col_idx = 0u;
    agg_spec.distinct_tier_hint = TQEX_GAGG_DISTINCT_AUTO;

    TqexGroupAggPlanDesc plan;
    std::memset(&plan, 0, sizeof(plan));
    plan.variant_hint = TQEX_GAGG_VARIANT_A0_TREE_RLE;
    plan.num_keys = 0u;
    plan.num_aggs = 1u;
    plan.order_by_agg_idx = std::numeric_limits<uint32_t>::max();
    plan.aggs = &agg_spec;

    TcrDeviceColumn out_cnt =
        AllocateDeviceColumn(LogicalType::BIGINT, TQEX_TCR_I64, 1ULL, 0ULL, true, state.device_id);
    TqexTcrColumnView out_view = out_cnt.MakeMutableView();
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

    int64_t cnt_val = 0LL;
    out_cnt.data.CopyToHost(&cnt_val, sizeof(int64_t));
    count_out = (cnt_val > 0LL) ? static_cast<uint64_t>(cnt_val) : 0ULL;
    return true;
}

// Fuses packing a flat BOOL column (nullable or non-null) and intersecting it with an existing
// row bitmask into a single portable `tqex_tcr_pack_bool_to_bitmask_v1` launch (zero dummy
// byte-array copy, zero memset, zero intermediate bitmask).
TcrDeviceBuffer PackAndIntersectBoolWithBitmaskOnGpu(TcrExecRuntimeState &state,
                                                     const TcrDeviceColumn &bool_col,
                                                     const TcrDeviceBuffer &existing_bits) {
    const uint64_t n = bool_col.row_count;
    const uint64_t words = BitmaskWordCount(n);
    if (n == 0ULL || existing_bits.Empty() || bool_col.data.Empty()) {
        TcrDeviceBuffer empty_bits(words * sizeof(uint64_t), state.device_id);
        if (words > 0ULL) {
            empty_bits.Memset(0, words * sizeof(uint64_t));
        }
        return empty_bits;
    }
    const TcrPrimitivesApiTable &papi = GetTcrPrimitivesApi();
    if (papi.pack_bool_to_bitmask != nullptr && bool_col.dtype == TQEX_TCR_BOOL &&
        bool_col.IsFlat()) {
        TcrDeviceBuffer out_bits(words * sizeof(uint64_t), state.device_id);
        CheckTcrStatus(papi.pack_bool_to_bitmask(
                           bool_col.data.As<uint8_t>(),
                           bool_col.has_nulls ? bool_col.valid_bits.As<uint64_t>() : nullptr,
                           existing_bits.As<uint64_t>(), n, out_bits.As<uint64_t>(), 0u,
                           state.device_id),
                       "PackAndIntersectBoolWithBitmaskOnGpu:pack_bool_to_bitmask");
        state.RecordKernelLaunch(1ULL);
        return out_bits;
    }
    TcrDeviceBuffer u_bits = PackBoolColumnToBitmaskOnGpu(bool_col, state.device_id);
    TcrDeviceBuffer out_bits = IntersectBitmasksOnGpu(existing_bits, u_bits, n, state.device_id);
    state.RecordKernelLaunch(2ULL);
    return out_bits;
}

inline bool IsComputedVarcharExpr(const Expression &expr, const TcrDeviceTable &input) {
    if (expr.return_type.id() != LogicalTypeId::VARCHAR) {
        return false;
    }
    const ExpressionClass ecls = expr.GetExpressionClass();
    if (ecls == ExpressionClass::BOUND_COLUMN_REF) {
        const BoundColumnRefExpression &cr = expr.Cast<BoundColumnRefExpression>();
        idx_t col_idx = 0;
        if (input.FindColumnByBinding(cr.binding, col_idx) && col_idx < input.columns.size() &&
            input.columns[col_idx].logical_type == cr.return_type) {
            return false;
        }
    } else if (ecls == ExpressionClass::BOUND_REF) {
        const BoundReferenceExpression &br = expr.Cast<BoundReferenceExpression>();
        if (br.index < input.columns.size() &&
            input.columns[br.index].logical_type == br.return_type) {
            return false;
        }
    }
    return true;
}

struct CseExprKeyHash {
    size_t operator()(const Expression *e) const {
        return (e != nullptr) ? static_cast<size_t>(e->Hash()) : 0u;
    }
};

struct CseExprKeyEqual {
    bool operator()(const Expression *a, const Expression *b) const {
        if (a == b) {
            return true;
        }
        return a != nullptr && b != nullptr && a->Equals(*b);
    }
};

// Executes GPU grouped aggregation over `work_table` returning key/agg outputs and rep row IDs.
// When `fused_expr_or_null` is non-null, dispatches via `tqex_grouped_agg_v2_eval_fused_v1`
// for inline E3 bytecode filter/key/aggregate-input fusion (F1/F2).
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
                            TqexGroupAggResultDesc &final_res,
                            const TqexGroupFusedExprInput *fused_expr_or_null = nullptr,
                            const std::vector<LogicalType> *fused_key_types_or_null = nullptr,
                            const std::vector<TqexTcrDType> *fused_key_dtypes_or_null = nullptr,
                            bool *unsupported_out = nullptr) {
    if (unsupported_out != nullptr) {
        *unsupported_out = false;
    }
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    if (fused_expr_or_null != nullptr) {
        if (!api.HasGroupedAggV2Fused()) {
            throw NotImplementedException(
                "Zero-LibTorch grouped_agg_v2_eval_fused symbol unavailable in libtqex_rocm_fast.so");
        }
    } else if (!api.HasGroupedAggV2()) {
        throw NotImplementedException(
            "Zero-LibTorch grouped_agg_v2 symbol unavailable in libtqex_rocm_fast.so");
    }

    const GroupedAggExecOptions default_opts;
    const GroupedAggExecOptions &opts = opts_or_null ? *opts_or_null : default_opts;

    // grouped_agg_v2_eval natively consumes FLAT, FIXED_COMP_REF, VARCHAR_NATIVE_REF,
    // VARCHAR_DICT_REF, and IndexedStoreRef VARCHAR_NATIVE_REF keys (FlexStrColDev).
    std::vector<uint8_t> nonkey_col(work_table.columns.size(), 0u);
    for (size_t a = 0u; a < agg_specs.size(); ++a) {
        if (agg_specs[a].value_col_idx < nonkey_col.size()) {
            nonkey_col[agg_specs[a].value_col_idx] = 1u;
        }
    }
    std::vector<TcrDeviceColumn> mat_indexed_holders;
    mat_indexed_holders.reserve(work_table.columns.size());
    std::vector<const TcrDeviceColumn *> eff_cols(work_table.columns.size(), nullptr);
    std::vector<TqexTcrColumnView> work_views;
    work_views.reserve(work_table.columns.size());
    for (size_t c = 0; c < work_table.columns.size(); ++c) {
        const TcrDeviceColumn &col = work_table.columns[c];
        if (col.IsIndexedStoreRef() &&
            (fused_expr_or_null != nullptr || nonkey_col[c] != 0u || !col.CanUseIndexedFlexStr())) {
            mat_indexed_holders.push_back(MaterializeStoreRefToFlatOnGpu(col, state.device_id));
            eff_cols[c] = &mat_indexed_holders.back();
            work_views.push_back(mat_indexed_holders.back().MakeView());
        } else {
            eff_cols[c] = &col;
            work_views.push_back(col.MakeViewAllowIndexed());
        }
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

    const uint64_t eff_input_rows =
        (work_table.has_filter_bitmask && work_table.has_filter_surviving_count &&
         work_table.filter_surviving_count <= work_table.row_count)
            ? work_table.filter_surviving_count
            : work_table.row_count;
    const uint64_t max_possible_groups =
        (plan.num_keys == 0u) ? 1ULL : std::max<uint64_t>(1ULL, eff_input_rows);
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
            (eff_input_rows >= 2000000ULL) ? 4194304ULL : 1048576ULL;
        cap_groups = std::min<uint64_t>(
            max_possible_groups,
            std::max<uint64_t>(64ULL, std::min<uint64_t>(eff_input_rows, default_cap)));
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
                const bool has_inline_k =
                    (fused_expr_or_null != nullptr &&
                     fused_expr_or_null->key_progs_or_null != nullptr &&
                     fused_expr_or_null->key_progs_or_null[k] != nullptr);
                if (has_inline_k) {
                    const LogicalType &kltype =
                        (fused_key_types_or_null != nullptr &&
                         k < fused_key_types_or_null->size())
                            ? (*fused_key_types_or_null)[k]
                            : LogicalType::BIGINT;
                    const TqexTcrDType kdt =
                        (fused_key_dtypes_or_null != nullptr &&
                         k < fused_key_dtypes_or_null->size())
                            ? (*fused_key_dtypes_or_null)[k]
                            : static_cast<TqexTcrDType>(
                                  fused_expr_or_null->key_progs_or_null[k]->output_dtype);
                    out_key_cols.push_back(AllocateDeviceColumn(kltype, kdt, cap_groups, 0ULL, true,
                                                                state.device_id));
                    out_key_views.push_back(out_key_cols.back().MakeMutableView());
                    continue;
                }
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
                const bool has_inline_a =
                    (fused_expr_or_null != nullptr &&
                     fused_expr_or_null->agg_progs_or_null != nullptr &&
                     fused_expr_or_null->agg_progs_or_null[a] != nullptr);
                const TcrDeviceColumn *src_a =
                    (!has_inline_a && agg_specs[a].agg_op != TQEX_GAGG_OP_COUNT_STAR &&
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
            (fused_expr_or_null != nullptr)
                ? api.grouped_agg_v2_eval_fused(&work_desc, &plan, fused_expr_or_null, &final_res,
                                                state.device_id)
                : api.grouped_agg_v2_eval(&work_desc, &plan, &final_res, state.device_id);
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
        if (rc == TQEX_GAGG_ERR_UNSUPPORTED && unsupported_out != nullptr) {
            *unsupported_out = true;
            return;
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
    case TableFilterType::DYNAMIC_FILTER:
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
    case TableFilterType::DYNAMIC_FILTER:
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
    case TableFilterType::DYNAMIC_FILTER:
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

void FlattenConjunctionAndExprs(const Expression &expr, std::vector<const Expression *> &out) {
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_CONJUNCTION) {
        const BoundConjunctionExpression &conj = expr.Cast<BoundConjunctionExpression>();
        if (conj.GetExpressionType() == ExpressionType::CONJUNCTION_AND) {
            for (size_t i = 0u; i < conj.children.size(); ++i) {
                if (conj.children[i]) {
                    FlattenConjunctionAndExprs(*conj.children[i], out);
                }
            }
            return;
        }
    }
    out.push_back(&expr);
}

const Expression *UnwrapStrictColArg(const Expression &expr) {
    const Expression *cur = &expr;
    while (cur != nullptr && cur->GetExpressionClass() == ExpressionClass::BOUND_CAST) {
        const BoundCastExpression &bc = cur->Cast<BoundCastExpression>();
        if (!bc.child) {
            return nullptr;
        }
        cur = bc.child.get();
    }
    if (cur != nullptr && (cur->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF ||
                           cur->GetExpressionClass() == ExpressionClass::BOUND_REF)) {
        return cur;
    }
    return nullptr;
}

bool IsStrictNullPropagatingFnName(const std::string &lname) {
    return lname == "~~" || lname == "!~~" || lname == "~~*" || lname == "!~~*" ||
           lname == "like_escape" || lname == "not_like_escape" || lname == "ilike_escape" ||
           lname == "not_ilike_escape" || lname == "contains" || lname == "prefix" ||
           lname == "suffix" || lname == "starts_with" || lname == "regexp_matches" ||
           lname == "regexp_full_match" || lname == "strlen" || lname == "length" ||
           lname == "octet_length" || lname == "instr" || lname == "strpos";
}

bool TryResolveDirectColKey(const Expression &col_expr,
                            const std::unordered_map<uint64_t, uint64_t> &bind_to_key,
                            const std::vector<uint64_t> &slot_to_key, uint64_t &key_out) {
    const ExpressionClass cls = col_expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COLUMN_REF) {
        const BoundColumnRefExpression &cr = col_expr.Cast<BoundColumnRefExpression>();
        if (cr.depth != 0) {
            return false;
        }
        std::unordered_map<uint64_t, uint64_t>::const_iterator it =
            bind_to_key.find(PackBindingKey(cr.binding));
        if (it == bind_to_key.end()) {
            return false;
        }
        key_out = it->second;
        return true;
    }
    if (cls == ExpressionClass::BOUND_REF) {
        const idx_t idx = col_expr.Cast<BoundReferenceExpression>().index;
        if (idx >= slot_to_key.size()) {
            return false;
        }
        key_out = slot_to_key[idx];
        return true;
    }
    return false;
}

void CollectStrictNullRejectingColKeys(const Expression &expr,
                                       const std::unordered_map<uint64_t, uint64_t> &bind_to_key,
                                       const std::vector<uint64_t> &slot_to_key,
                                       std::unordered_set<uint64_t> &strict_keys,
                                       bool allow_not_unwrap) {
    auto add_arg_if_col = [&](const Expression *arg) {
        if (arg == nullptr) {
            return;
        }
        const Expression *base = UnwrapStrictColArg(*arg);
        uint64_t key = 0ULL;
        if (base != nullptr && TryResolveDirectColKey(*base, bind_to_key, slot_to_key, key)) {
            strict_keys.insert(key);
        }
    };

    const ExpressionClass cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_CONJUNCTION) {
        const BoundConjunctionExpression &conj = expr.Cast<BoundConjunctionExpression>();
        if (conj.GetExpressionType() == ExpressionType::CONJUNCTION_AND && allow_not_unwrap) {
            for (size_t i = 0u; i < conj.children.size(); ++i) {
                if (conj.children[i]) {
                    CollectStrictNullRejectingColKeys(*conj.children[i], bind_to_key, slot_to_key,
                                                      strict_keys, true);
                }
            }
        }
        return;
    }
    if (cls == ExpressionClass::BOUND_COMPARISON) {
        const BoundComparisonExpression &cmp = expr.Cast<BoundComparisonExpression>();
        const ExpressionType et = cmp.GetExpressionType();
        if (et == ExpressionType::COMPARE_EQUAL || et == ExpressionType::COMPARE_NOTEQUAL ||
            et == ExpressionType::COMPARE_LESSTHAN || et == ExpressionType::COMPARE_GREATERTHAN ||
            et == ExpressionType::COMPARE_LESSTHANOREQUALTO ||
            et == ExpressionType::COMPARE_GREATERTHANOREQUALTO) {
            add_arg_if_col(cmp.left.get());
            add_arg_if_col(cmp.right.get());
        }
        return;
    }
    if (cls == ExpressionClass::BOUND_BETWEEN) {
        const BoundBetweenExpression &btw = expr.Cast<BoundBetweenExpression>();
        add_arg_if_col(btw.input.get());
        add_arg_if_col(btw.lower.get());
        add_arg_if_col(btw.upper.get());
        return;
    }
    if (cls == ExpressionClass::BOUND_OPERATOR) {
        const BoundOperatorExpression &op = expr.Cast<BoundOperatorExpression>();
        const ExpressionType et = op.GetExpressionType();
        if ((et == ExpressionType::COMPARE_IN || et == ExpressionType::COMPARE_NOT_IN) &&
            op.children.size() >= 2u) {
            add_arg_if_col(op.children[0].get());
        } else if (et == ExpressionType::OPERATOR_NOT && allow_not_unwrap &&
                   op.children.size() == 1u && op.children[0]) {
            // Only unwrap NOT into expressions strictly returning NULL when the column is NULL.
            CollectStrictNullRejectingColKeys(*op.children[0], bind_to_key, slot_to_key,
                                              strict_keys, false);
        }
        return;
    }
    if (cls == ExpressionClass::BOUND_FUNCTION) {
        const BoundFunctionExpression &fn = expr.Cast<BoundFunctionExpression>();
        const std::string lname = StringUtil::Lower(fn.function.name);
        if (IsStrictNullPropagatingFnName(lname)) {
            for (size_t i = 0u; i < fn.children.size(); ++i) {
                add_arg_if_col(fn.children[i].get());
            }
        }
    }
}

// Removes redundant top-level `col IS NOT NULL` conjuncts in WHERE filters whenever another
// top-level conjunct provably rejects NULL on the same column or column metadata proves all rows
// are non-null. Preserves fail-closed collation validation before pruning.
void PruneRedundantIsNotNullPreds(vector<unique_ptr<Expression>> &preds_io,
                                  const std::unordered_map<uint64_t, uint64_t> &bind_to_key,
                                  const std::vector<uint64_t> &slot_to_key,
                                  const std::unordered_set<uint64_t> &all_valid_keys) {
    if (preds_io.empty()) {
        return;
    }
    std::vector<const Expression *> flat;
    flat.reserve(preds_io.size());
    for (size_t i = 0u; i < preds_io.size(); ++i) {
        if (preds_io[i]) {
            FlattenConjunctionAndExprs(*preds_io[i], flat);
        }
    }
    if (flat.empty()) {
        return;
    }
    bool any_is_not_null = false;
    for (size_t i = 0u; i < flat.size(); ++i) {
        const Expression *e = flat[i];
        CheckNonBinaryCollationOrThrow(*e);
        if (e->IsVolatile() || e->HasSubquery() || ExprContainsErrorFunction(*e)) {
            return;
        }
        if (e->GetExpressionClass() == ExpressionClass::BOUND_OPERATOR &&
            e->GetExpressionType() == ExpressionType::OPERATOR_IS_NOT_NULL) {
            any_is_not_null = true;
        }
    }
    if (!any_is_not_null) {
        return;
    }

    std::unordered_set<uint64_t> strict_keys;
    for (size_t i = 0u; i < flat.size(); ++i) {
        const Expression *e = flat[i];
        if (e->GetExpressionClass() == ExpressionClass::BOUND_OPERATOR &&
            e->GetExpressionType() == ExpressionType::OPERATOR_IS_NOT_NULL) {
            continue;
        }
        CollectStrictNullRejectingColKeys(*e, bind_to_key, slot_to_key, strict_keys, true);
    }

    std::unordered_set<uint64_t> kept_is_not_null;
    std::vector<const Expression *> kept_ptrs;
    kept_ptrs.reserve(flat.size());
    bool pruned_any = false;
    for (size_t i = 0u; i < flat.size(); ++i) {
        const Expression *e = flat[i];
        if (e->GetExpressionClass() == ExpressionClass::BOUND_OPERATOR &&
            e->GetExpressionType() == ExpressionType::OPERATOR_IS_NOT_NULL) {
            const BoundOperatorExpression &op = e->Cast<BoundOperatorExpression>();
            if (op.children.size() == 1u && op.children[0]) {
                const Expression *base = UnwrapStrictColArg(*op.children[0]);
                uint64_t key = 0ULL;
                if (base != nullptr &&
                    TryResolveDirectColKey(*base, bind_to_key, slot_to_key, key)) {
                    if (strict_keys.find(key) != strict_keys.end() ||
                        all_valid_keys.find(key) != all_valid_keys.end() ||
                        kept_is_not_null.find(key) != kept_is_not_null.end()) {
                        pruned_any = true;
                        continue;
                    }
                    kept_is_not_null.insert(key);
                }
            }
        }
        kept_ptrs.push_back(e);
    }
    if (!pruned_any) {
        return;
    }
    vector<unique_ptr<Expression>> rebuilt;
    rebuilt.reserve(kept_ptrs.size());
    for (size_t i = 0u; i < kept_ptrs.size(); ++i) {
        rebuilt.push_back(kept_ptrs[i]->Copy());
    }
    preds_io = std::move(rebuilt);
}

bool IsLowCardFlagTypeId(LogicalTypeId tid) {
    return tid == LogicalTypeId::BOOLEAN || tid == LogicalTypeId::TINYINT ||
           tid == LogicalTypeId::UTINYINT;
}

bool IsTrivialFlagScalarConst(const Expression &expr) {
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) {
        return false;
    }
    const BoundConstantExpression &ce = expr.Cast<BoundConstantExpression>();
    if (ce.value.IsNull()) {
        return false;
    }
    switch (ce.value.type().id()) {
    case LogicalTypeId::BOOLEAN:
        return true;
    case LogicalTypeId::TINYINT: {
        const int8_t v = TinyIntValue::Get(ce.value);
        return v == 0 || v == 1;
    }
    case LogicalTypeId::SMALLINT: {
        const int16_t v = SmallIntValue::Get(ce.value);
        return v == 0 || v == 1;
    }
    case LogicalTypeId::INTEGER: {
        const int32_t v = IntegerValue::Get(ce.value);
        return v == 0 || v == 1;
    }
    case LogicalTypeId::BIGINT: {
        const int64_t v = BigIntValue::Get(ce.value);
        return v == 0LL || v == 1LL;
    }
    case LogicalTypeId::UTINYINT: {
        const uint8_t v = UTinyIntValue::Get(ce.value);
        return v == 0u || v == 1u;
    }
    case LogicalTypeId::USMALLINT: {
        const uint16_t v = USmallIntValue::Get(ce.value);
        return v == 0u || v == 1u;
    }
    case LogicalTypeId::UINTEGER: {
        const uint32_t v = UIntegerValue::Get(ce.value);
        return v == 0u || v == 1u;
    }
    case LogicalTypeId::UBIGINT: {
        const uint64_t v = UBigIntValue::Get(ce.value);
        return v == 0ULL || v == 1ULL;
    }
    default:
        return false;
    }
}

bool IsNonNullBoundConst(const Expression &expr) {
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) {
        return false;
    }
    return !expr.Cast<BoundConstantExpression>().value.IsNull();
}

bool TryExtractSimpleFixedColType(const Expression &expr, LogicalType &col_type_out) {
    const Expression *cur = &expr;
    while (cur != nullptr && cur->GetExpressionClass() == ExpressionClass::BOUND_CAST) {
        const BoundCastExpression &bc = cur->Cast<BoundCastExpression>();
        if (bc.try_cast || !bc.child || bc.child->return_type.id() == LogicalTypeId::VARCHAR) {
            return false;
        }
        cur = bc.child.get();
    }
    if (cur == nullptr || (cur->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF &&
                           cur->GetExpressionClass() != ExpressionClass::BOUND_REF)) {
        return false;
    }
    if (cur->return_type.id() == LogicalTypeId::VARCHAR) {
        return false;
    }
    col_type_out = cur->return_type;
    return true;
}

bool ExprTouchesVarcharType(const Expression &expr) {
    if (expr.return_type.id() == LogicalTypeId::VARCHAR) {
        return true;
    }
    bool found = false;
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) {
        if (!found && ExprTouchesVarcharType(child)) {
            found = true;
        }
    });
    return found;
}

bool IsPositiveStringPatternFn(const std::string &lname) {
    return lname == "~~" || lname == "~~*" || lname == "like_escape" || lname == "ilike_escape" ||
           lname == "contains" || lname == "prefix" || lname == "suffix" ||
           lname == "starts_with" || lname == "regexp_matches" || lname == "regexp_full_match";
}

bool IsNegatedStringPatternFn(const std::string &lname) {
    return lname == "!~~" || lname == "!~~*" || lname == "not_like_escape" ||
           lname == "not_ilike_escape";
}

struct CostOrderedPred {
    int tier;
    int sub_rank;
    uint64_t est_bytes;
    size_t orig_idx;
    bool touches_varchar;
    bool has_compressed_varchar;
    const Expression *expr;
    std::vector<size_t> ref_slots;

    CostOrderedPred()
        : tier(2),
          sub_rank(0),
          est_bytes(0ULL),
          orig_idx(0u),
          touches_varchar(false),
          has_compressed_varchar(false),
          expr(nullptr) {}
};

CostOrderedPred ClassifyCostOrderedPred(const Expression &expr, size_t orig_idx,
                                        const TcrDeviceTable &input,
                                        const std::vector<uint64_t> &col_est_bytes,
                                        const std::vector<size_t> &ref_slots) {
    CostOrderedPred r;
    r.orig_idx = orig_idx;
    r.expr = &expr;
    r.ref_slots = ref_slots;

    bool touches_vc = ExprTouchesVarcharType(expr);
    bool has_comp_vc = false;
    uint64_t vc_bytes = 0ULL;
    uint64_t fixed_bytes = 0ULL;
    for (size_t i = 0u; i < ref_slots.size(); ++i) {
        const size_t s = ref_slots[i];
        const uint64_t sb = (s < col_est_bytes.size()) ? col_est_bytes[s] : 0ULL;
        if (s < input.columns.size() && input.columns[s].dtype == TQEX_TCR_VARCHAR) {
            touches_vc = true;
            const TqexTcrStorageKind sk = input.columns[s].storage_kind;
            if (input.columns[s].IsDirectStoreRef() &&
                (sk == TQEX_TCR_STORAGE_VARCHAR_NATIVE_REF ||
                 sk == TQEX_TCR_STORAGE_VARCHAR_DICT_REF)) {
                has_comp_vc = true;
            }
            vc_bytes += sb;
        } else {
            fixed_bytes += sb;
        }
    }
    r.touches_varchar = touches_vc;
    r.has_compressed_varchar = has_comp_vc;
    r.est_bytes = touches_vc ? vc_bytes : fixed_bytes;

    const ExpressionClass cls = expr.GetExpressionClass();
    if (touches_vc) {
        // Tier 3: cheap VARCHAR comparison / null check ordered by ascending resident column bytes.
        if (cls == ExpressionClass::BOUND_COMPARISON) {
            const BoundComparisonExpression &cmp = expr.Cast<BoundComparisonExpression>();
            const bool lhs_col_rhs_const =
                cmp.left && cmp.right && (UnwrapStrictColArg(*cmp.left) != nullptr) &&
                IsNonNullBoundConst(*cmp.right);
            const bool rhs_col_lhs_const =
                cmp.left && cmp.right && (UnwrapStrictColArg(*cmp.right) != nullptr) &&
                IsNonNullBoundConst(*cmp.left);
            if (lhs_col_rhs_const || rhs_col_lhs_const) {
                r.tier = 3;
                const ExpressionType et = cmp.GetExpressionType();
                if (et == ExpressionType::COMPARE_EQUAL) {
                    r.sub_rank = 0;
                } else if (et == ExpressionType::COMPARE_NOTEQUAL) {
                    r.sub_rank = 1;
                } else {
                    r.sub_rank = 2;
                }
                return r;
            }
        }
        if (cls == ExpressionClass::BOUND_OPERATOR &&
            (expr.GetExpressionType() == ExpressionType::OPERATOR_IS_NULL ||
             expr.GetExpressionType() == ExpressionType::OPERATOR_IS_NOT_NULL)) {
            r.tier = 3;
            r.sub_rank = 2;
            return r;
        }
        // Tier 4: expensive VARCHAR pattern/substring/regex predicates (positive before negated,
        // then ascending resident column bytes).
        r.tier = 4;
        r.sub_rank = 2;
        if (cls == ExpressionClass::BOUND_FUNCTION) {
            const std::string lname =
                StringUtil::Lower(expr.Cast<BoundFunctionExpression>().function.name);
            if (IsPositiveStringPatternFn(lname)) {
                r.sub_rank = 0;
            } else if (IsNegatedStringPatternFn(lname)) {
                r.sub_rank = 1;
            }
        } else if (cls == ExpressionClass::BOUND_OPERATOR &&
                   expr.GetExpressionType() == ExpressionType::OPERATOR_NOT) {
            const BoundOperatorExpression &op = expr.Cast<BoundOperatorExpression>();
            if (op.children.size() == 1u && op.children[0] &&
                op.children[0]->GetExpressionClass() == ExpressionClass::BOUND_FUNCTION) {
                const std::string lname =
                    StringUtil::Lower(op.children[0]->Cast<BoundFunctionExpression>().function.name);
                if (IsPositiveStringPatternFn(lname)) {
                    r.sub_rank = 1;
                } else if (IsNegatedStringPatternFn(lname)) {
                    r.sub_rank = 0;
                }
            }
        }
        return r;
    }

    // Fixed-width predicates: Tier 0 (selective equality / small IN), Tier 1 (range / flag / ineq),
    // Tier 2 (general fixed expression).
    if (cls == ExpressionClass::BOUND_COMPARISON) {
        const BoundComparisonExpression &cmp = expr.Cast<BoundComparisonExpression>();
        const ExpressionType et = cmp.GetExpressionType();
        LogicalType col_t;
        const Expression *const_side = nullptr;
        bool is_col_const = false;
        if (cmp.left && cmp.right) {
            if (TryExtractSimpleFixedColType(*cmp.left, col_t) && IsNonNullBoundConst(*cmp.right)) {
                is_col_const = true;
                const_side = cmp.right.get();
            } else if (TryExtractSimpleFixedColType(*cmp.right, col_t) &&
                       IsNonNullBoundConst(*cmp.left)) {
                is_col_const = true;
                const_side = cmp.left.get();
            }
        }
        if (is_col_const && et == ExpressionType::COMPARE_EQUAL) {
            const LogicalTypeId cid = col_t.id();
            const bool is_flag_val = (const_side != nullptr && IsTrivialFlagScalarConst(*const_side));
            if (!IsLowCardFlagTypeId(cid) && !is_flag_val) {
                r.tier = 0;
                if (cid == LogicalTypeId::BIGINT || cid == LogicalTypeId::UBIGINT ||
                    cid == LogicalTypeId::TIMESTAMP || cid == LogicalTypeId::TIMESTAMP_TZ ||
                    cid == LogicalTypeId::DOUBLE) {
                    r.sub_rank = 0;
                } else if (cid == LogicalTypeId::INTEGER || cid == LogicalTypeId::UINTEGER ||
                           cid == LogicalTypeId::DATE || cid == LogicalTypeId::FLOAT) {
                    r.sub_rank = 1;
                } else {
                    r.sub_rank = 2;
                }
                return r;
            }
            r.tier = 1;
            r.sub_rank = 1;
            return r;
        }
        if (is_col_const && (et == ExpressionType::COMPARE_LESSTHAN ||
                             et == ExpressionType::COMPARE_LESSTHANOREQUALTO ||
                             et == ExpressionType::COMPARE_GREATERTHAN ||
                             et == ExpressionType::COMPARE_GREATERTHANOREQUALTO)) {
            r.tier = 1;
            r.sub_rank = 0;
            return r;
        }
        if (is_col_const && et == ExpressionType::COMPARE_NOTEQUAL) {
            r.tier = 1;
            r.sub_rank = 2;
            return r;
        }
        r.tier = 2;
        r.sub_rank = 0;
        return r;
    }

    if (cls == ExpressionClass::BOUND_BETWEEN) {
        r.tier = 1;
        r.sub_rank = 0;
        return r;
    }

    if (cls == ExpressionClass::BOUND_OPERATOR) {
        const BoundOperatorExpression &op = expr.Cast<BoundOperatorExpression>();
        const ExpressionType et = op.GetExpressionType();
        if (et == ExpressionType::COMPARE_IN && op.children.size() >= 2u &&
            op.children.size() <= 9u && op.children[0]) {
            LogicalType col_t;
            if (TryExtractSimpleFixedColType(*op.children[0], col_t) &&
                !IsLowCardFlagTypeId(col_t.id())) {
                bool all_const = true;
                bool any_non_flag = false;
                for (size_t i = 1u; i < op.children.size(); ++i) {
                    if (!op.children[i] || !IsNonNullBoundConst(*op.children[i])) {
                        all_const = false;
                        break;
                    }
                    if (!IsTrivialFlagScalarConst(*op.children[i])) {
                        any_non_flag = true;
                    }
                }
                if (all_const) {
                    r.tier = any_non_flag ? 0 : 1;
                    r.sub_rank = any_non_flag ? 3 : 2;
                    return r;
                }
            }
        }
        if (et == ExpressionType::OPERATOR_IS_NULL || et == ExpressionType::OPERATOR_IS_NOT_NULL ||
            et == ExpressionType::COMPARE_NOT_IN) {
            r.tier = 1;
            r.sub_rank = 2;
            return r;
        }
    }

    r.tier = 2;
    r.sub_rank = 0;
    return r;
}

enum StoreVarcharZeroLenPredKind {
    SVZ_NONE = 0,
    SVZ_NONEMPTY = 1,
    SVZ_EMPTY = 2,
    SVZ_IS_NOT_NULL = 3,
    SVZ_IS_NULL = 4
};

struct StoreVarcharZeroLenPredSpec {
    StoreVarcharZeroLenPredKind kind;
    size_t slot;

    StoreVarcharZeroLenPredSpec() : kind(SVZ_NONE), slot(0u) {}
};

bool TryMatchStoreVarcharZeroLenOrNullPred(
    const Expression &expr, const TcrDeviceTable &input,
    const std::unordered_map<uint64_t, size_t> &bind_to_slot,
    StoreVarcharZeroLenPredSpec &spec_out) {
    spec_out = StoreVarcharZeroLenPredSpec();

    auto resolve_vc_store_slot = [&](const Expression &ex, size_t &slot_out) -> bool {
        const ExpressionClass cls = ex.GetExpressionClass();
        size_t slot = 0u;
        if (cls == ExpressionClass::BOUND_COLUMN_REF) {
            const BoundColumnRefExpression &cr = ex.Cast<BoundColumnRefExpression>();
            if (cr.depth != 0) {
                return false;
            }
            std::unordered_map<uint64_t, size_t>::const_iterator it =
                bind_to_slot.find(PackBindingKey(cr.binding));
            if (it == bind_to_slot.end()) {
                return false;
            }
            slot = it->second;
        } else if (cls == ExpressionClass::BOUND_REF) {
            slot = static_cast<size_t>(ex.Cast<BoundReferenceExpression>().index);
        } else {
            return false;
        }
        if (slot >= input.columns.size()) {
            return false;
        }
        const TcrDeviceColumn &col = input.columns[slot];
        if (col.dtype != TQEX_TCR_VARCHAR || !col.IsStoreRef() ||
            col.logical_type != ex.return_type ||
            col.logical_type.id() != LogicalTypeId::VARCHAR) {
            return false;
        }
        slot_out = slot;
        return true;
    };

    auto is_empty_varchar_lit = [](const Expression &ex) -> bool {
        if (ex.GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) {
            return false;
        }
        const Value &v = ex.Cast<BoundConstantExpression>().value;
        return !v.IsNull() && v.type().id() == LogicalTypeId::VARCHAR &&
               StringValue::Get(v).empty();
    };

    const ExpressionClass cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COMPARISON) {
        const BoundComparisonExpression &cmp = expr.Cast<BoundComparisonExpression>();
        if (!cmp.left || !cmp.right) {
            return false;
        }
        const ExpressionType et = cmp.GetExpressionType();
        size_t slot = 0u;
        if (resolve_vc_store_slot(*cmp.left, slot) && is_empty_varchar_lit(*cmp.right)) {
            if (et == ExpressionType::COMPARE_NOTEQUAL ||
                et == ExpressionType::COMPARE_GREATERTHAN) {
                spec_out.kind = SVZ_NONEMPTY;
                spec_out.slot = slot;
                return true;
            }
            if (et == ExpressionType::COMPARE_EQUAL ||
                et == ExpressionType::COMPARE_LESSTHANOREQUALTO) {
                spec_out.kind = SVZ_EMPTY;
                spec_out.slot = slot;
                return true;
            }
        } else if (is_empty_varchar_lit(*cmp.left) && resolve_vc_store_slot(*cmp.right, slot)) {
            if (et == ExpressionType::COMPARE_NOTEQUAL ||
                et == ExpressionType::COMPARE_LESSTHAN) {
                spec_out.kind = SVZ_NONEMPTY;
                spec_out.slot = slot;
                return true;
            }
            if (et == ExpressionType::COMPARE_EQUAL ||
                et == ExpressionType::COMPARE_GREATERTHANOREQUALTO) {
                spec_out.kind = SVZ_EMPTY;
                spec_out.slot = slot;
                return true;
            }
        }
        return false;
    }

    if (cls == ExpressionClass::BOUND_OPERATOR) {
        const BoundOperatorExpression &op = expr.Cast<BoundOperatorExpression>();
        if (op.children.size() != 1u || !op.children[0]) {
            return false;
        }
        const ExpressionType et = op.GetExpressionType();
        size_t slot = 0u;
        if ((et == ExpressionType::OPERATOR_IS_NOT_NULL ||
             et == ExpressionType::OPERATOR_IS_NULL) &&
            resolve_vc_store_slot(*op.children[0], slot)) {
            spec_out.kind =
                (et == ExpressionType::OPERATOR_IS_NOT_NULL) ? SVZ_IS_NOT_NULL : SVZ_IS_NULL;
            spec_out.slot = slot;
            return true;
        }
    }
    return false;
}

// Evaluates a single top-level WHERE/FILTER empty-string comparison (`col <> ''`, `col = ''`,
// `col > ''`, `col <= ''`, or commuted literal-on-left) on a resident VARCHAR_NATIVE_REF column
// directly into a packed LSB-first filter bitmask via S1 Mode A (zero BOOL materialization).
// MUST ONLY be invoked in filter contexts where SQL NULL and FALSE both filter the row out.
bool TryEvalSingleVNativeEmptyPredToBitmask(TcrExecRuntimeState &state,
                                            const TcrDeviceTable &input, const Expression &expr,
                                            TcrDeviceBuffer &bitmask_out) {
    if (input.row_count == 0ULL) {
        return false;
    }
    if (!state.forced_variant.empty() && state.forced_variant != "str.s1_compressed") {
        return false;
    }
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_COMPARISON) {
        return false;
    }
    const BoundComparisonExpression &cmp = expr.Cast<BoundComparisonExpression>();
    if (!cmp.left || !cmp.right) {
        return false;
    }

    auto resolve_vnative_slot = [&](const Expression &ex, size_t &slot_out) -> bool {
        const ExpressionClass cls = ex.GetExpressionClass();
        size_t slot = 0u;
        if (cls == ExpressionClass::BOUND_COLUMN_REF) {
            const BoundColumnRefExpression &cr = ex.Cast<BoundColumnRefExpression>();
            if (cr.depth != 0) {
                return false;
            }
            idx_t found_idx = 0;
            if (!input.FindColumnByBinding(cr.binding, found_idx)) {
                return false;
            }
            slot = static_cast<size_t>(found_idx);
        } else if (cls == ExpressionClass::BOUND_REF) {
            slot = static_cast<size_t>(ex.Cast<BoundReferenceExpression>().index);
        } else {
            return false;
        }
        if (slot >= input.columns.size()) {
            return false;
        }
        const TcrDeviceColumn &col = input.columns[slot];
        if (col.dtype != TQEX_TCR_VARCHAR || !col.IsDirectStoreRef() ||
            col.storage_kind != TQEX_TCR_STORAGE_VARCHAR_NATIVE_REF ||
            col.row_count != input.row_count ||
            col.logical_type.id() != LogicalTypeId::VARCHAR ||
            col.logical_type != ex.return_type) {
            return false;
        }
        slot_out = slot;
        return true;
    };

    auto is_empty_varchar_lit = [](const Expression &ex) -> bool {
        if (ex.GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) {
            return false;
        }
        const Value &v = ex.Cast<BoundConstantExpression>().value;
        return !v.IsNull() && v.type().id() == LogicalTypeId::VARCHAR &&
               StringValue::Get(v).empty();
    };

    const ExpressionType et = cmp.GetExpressionType();
    size_t slot = 0u;
    bool want_non_empty = false;
    bool matched = false;
    if (resolve_vnative_slot(*cmp.left, slot) && is_empty_varchar_lit(*cmp.right)) {
        if (et == ExpressionType::COMPARE_NOTEQUAL ||
            et == ExpressionType::COMPARE_GREATERTHAN) {
            want_non_empty = true;
            matched = true;
        } else if (et == ExpressionType::COMPARE_EQUAL ||
                   et == ExpressionType::COMPARE_LESSTHANOREQUALTO) {
            want_non_empty = false;
            matched = true;
        }
    } else if (is_empty_varchar_lit(*cmp.left) && resolve_vnative_slot(*cmp.right, slot)) {
        if (et == ExpressionType::COMPARE_NOTEQUAL || et == ExpressionType::COMPARE_LESSTHAN) {
            want_non_empty = true;
            matched = true;
        } else if (et == ExpressionType::COMPARE_EQUAL ||
                   et == ExpressionType::COMPARE_GREATERTHANOREQUALTO) {
            want_non_empty = false;
            matched = true;
        }
    }
    if (!matched) {
        return false;
    }

    CheckNonBinaryCollationOrThrow(expr);
    CheckNonBinaryCollationInTypeOrThrow(input.columns[slot].logical_type);
    if (!TryEvalVNativeEmptyPredToBitmaskOnGpu(input.columns[slot], want_non_empty,
                                               state.device_id, bitmask_out)) {
        return false;
    }
    state.RecordVariant("str.s1_compressed", "filtered_string_contains_count");
    state.RecordKernelLaunch(1ULL);
    return true;
}

bool TryEvalSingleVNativeEmptyPredListToBitmask(TcrExecRuntimeState &state,
                                                const TcrDeviceTable &input,
                                                const vector<unique_ptr<Expression>> &predicates,
                                                TcrDeviceBuffer &bitmask_out) {
    if (input.row_count == 0ULL || predicates.empty()) {
        return false;
    }
    std::vector<const Expression *> flat;
    flat.reserve(predicates.size());
    for (size_t i = 0u; i < predicates.size(); ++i) {
        if (!predicates[i]) {
            return false;
        }
        FlattenConjunctionAndExprs(*predicates[i], flat);
    }
    if (flat.size() != 1u || flat[0] == nullptr) {
        return false;
    }
    return TryEvalSingleVNativeEmptyPredToBitmask(state, input, *flat[0], bitmask_out);
}

// Evaluates zero-length or NULL predicates (`col <> ''`, `col = ''`, `col > ''`, `col <= ''`,
// `col IS [NOT] NULL`) directly on a compacted row-ID subset over a compressed VARCHAR store-ref
// using metadata-only Mode A gather (`data=nullptr, offsets=nullptr`): reads only lengths/validity
// for `cur_surv` rows with zero string-byte copying and zero full-table broadcast.
bool TryEvalIndexedStoreVarcharZeroLenOrNullPred(TcrExecRuntimeState &state,
                                                 const TcrDeviceColumn &col,
                                                 StoreVarcharZeroLenPredKind kind,
                                                 TcrDeviceBuffer &cur_ids, uint64_t &cur_surv) {
    if (cur_surv == 0ULL) {
        return true;
    }
    if (col.dtype != TQEX_TCR_VARCHAR || !col.IsDirectStoreRef() || cur_ids.Empty()) {
        return false;
    }

    const TcrPrimitivesApiTable &papi = GetTcrPrimitivesApi();
    TcrDeviceBuffer d_lengths(cur_surv * sizeof(uint32_t), state.device_id);
    const uint64_t words = BitmaskWordCount(cur_surv);
    TcrDeviceBuffer d_valid(words * sizeof(uint64_t), state.device_id);

    const TqexTcrColumnView src_view = col.MakeView();
    TqexTcrColumnView probe_view;
    std::memset(&probe_view, 0, sizeof(probe_view));
    probe_view.data = nullptr;
    probe_view.offsets = nullptr;
    probe_view.lengths = d_lengths.As<uint32_t>();
    probe_view.valid_bits = d_valid.As<uint64_t>();
    probe_view.row_count = cur_surv;
    probe_view.dtype = TQEX_TCR_VARCHAR;
    probe_view.storage_kind = TQEX_TCR_STORAGE_FLAT;
    probe_view.byte_count = 0ULL;

    const int32_t rc = papi.gather(&src_view, cur_ids.As<int32_t>(), cur_surv, 0u, &probe_view,
                                   state.device_id);
    if (rc != TQEX_TCR_OK) {
        return false;
    }
    state.RecordKernelLaunch(1ULL);
    const bool has_nulls = (probe_view.has_nulls != 0u);
    const uint64_t total_bytes = probe_view.byte_count;

    auto remap_cur_ids = [&](const TcrDeviceBuffer &d_sub_ids, uint64_t next_surv) {
        if (next_surv == 0ULL) {
            cur_ids.Reset();
            cur_surv = 0ULL;
            return;
        }
        if (next_surv == cur_surv) {
            return;
        }
        TcrDeviceBuffer d_mapped(next_surv * sizeof(uint32_t), state.device_id);
        TqexTcrColumnView src_ids_v;
        std::memset(&src_ids_v, 0, sizeof(src_ids_v));
        src_ids_v.data = cur_ids.Data();
        src_ids_v.row_count = cur_surv;
        src_ids_v.dtype = TQEX_TCR_U32;
        src_ids_v.storage_kind = TQEX_TCR_STORAGE_FLAT;

        TqexTcrColumnView dst_ids_v;
        std::memset(&dst_ids_v, 0, sizeof(dst_ids_v));
        dst_ids_v.data = d_mapped.Data();
        dst_ids_v.row_count = next_surv;
        dst_ids_v.dtype = TQEX_TCR_U32;
        dst_ids_v.storage_kind = TQEX_TCR_STORAGE_FLAT;

        CheckTcrStatus(papi.gather(&src_ids_v, d_sub_ids.As<int32_t>(), next_surv, 0u, &dst_ids_v,
                                   state.device_id),
                       "CostOrderedConj:svz_map_sub_ids");
        state.RecordKernelLaunch(1ULL);
        cur_ids = std::move(d_mapped);
        cur_surv = next_surv;
    };

    if (kind == SVZ_IS_NOT_NULL) {
        if (!has_nulls) {
            return true;
        }
        TcrDeviceBuffer d_sub_ids(cur_surv * sizeof(uint32_t), state.device_id);
        uint64_t next_surv = 0ULL;
        CheckTcrStatus(papi.select_nonzero(nullptr, d_valid.As<uint64_t>(), cur_surv,
                                           d_sub_ids.As<uint32_t>(), &next_surv, state.device_id),
                       "CostOrderedConj:svz_is_not_null");
        state.RecordKernelLaunch(1ULL);
        remap_cur_ids(d_sub_ids, next_surv);
        return true;
    }

    if (kind == SVZ_IS_NULL) {
        if (!has_nulls) {
            cur_ids.Reset();
            cur_surv = 0ULL;
            return true;
        }
        TcrDeviceBuffer d_inv(words * sizeof(uint64_t), state.device_id);
        TqexTcrColumnView v_in;
        std::memset(&v_in, 0, sizeof(v_in));
        v_in.valid_bits = d_valid.As<uint64_t>();
        v_in.row_count = cur_surv;
        v_in.dtype = TQEX_TCR_U8;
        v_in.storage_kind = TQEX_TCR_STORAGE_FLAT;
        v_in.has_nulls = 1u;

        TqexTcrColumnView v_out;
        std::memset(&v_out, 0, sizeof(v_out));
        v_out.valid_bits = d_inv.As<uint64_t>();
        v_out.row_count = cur_surv;
        v_out.dtype = TQEX_TCR_U8;
        v_out.storage_kind = TQEX_TCR_STORAGE_FLAT;
        v_out.has_nulls = 1u;

        CheckTcrStatus(papi.elementwise_where(TQEX_TCR_EW_VALIDITY_NOT, nullptr, &v_in, nullptr,
                                              0LL, 0LL, &v_out, state.device_id),
                       "CostOrderedConj:svz_validity_not");
        state.RecordKernelLaunch(1ULL);

        TcrDeviceBuffer d_sub_ids(cur_surv * sizeof(uint32_t), state.device_id);
        uint64_t next_surv = 0ULL;
        CheckTcrStatus(papi.select_nonzero(nullptr, d_inv.As<uint64_t>(), cur_surv,
                                           d_sub_ids.As<uint32_t>(), &next_surv, state.device_id),
                       "CostOrderedConj:svz_is_null");
        state.RecordKernelLaunch(1ULL);
        remap_cur_ids(d_sub_ids, next_surv);
        return true;
    }

    if (kind == SVZ_NONEMPTY && total_bytes == 0ULL) {
        cur_ids.Reset();
        cur_surv = 0ULL;
        return true;
    }
    if (kind == SVZ_EMPTY && !has_nulls && total_bytes == 0ULL) {
        return true;
    }

    // GatherStoreVarcharMetaKernel stores length 0 for both SQL NULLs and "".
    // For SVZ_NONEMPTY, `len != 0u` is bit-exact without checking validity;
    // for SVZ_EMPTY, attach `d_valid` when `has_nulls` so NULLs evaluate to SQL NULL.
    TcrDeviceColumn len_col;
    len_col.logical_type = LogicalType::UINTEGER;
    len_col.dtype = TQEX_TCR_U32;
    len_col.row_count = cur_surv;
    len_col.device_id = state.device_id;
    len_col.data = std::move(d_lengths);
    if (kind == SVZ_EMPTY && has_nulls) {
        len_col.valid_bits = std::move(d_valid);
        len_col.has_nulls = true;
    } else {
        len_col.has_nulls = false;
    }

    TqexExprProgramDesc prog;
    std::memset(&prog, 0, sizeof(prog));
    prog.num_instructions = 3u;
    prog.output_reg = 2u;
    prog.output_dtype = TQEX_TCR_BOOL;
    prog.num_inputs = 1u;
    prog.max_live_regs = 3u;

    prog.instructions[0].opcode = TQEX_EOP_COLUMN;
    prog.instructions[0].dst_reg = 0u;
    prog.instructions[0].src0_reg = 0u;
    prog.instructions[0].result_type = TQEX_TCR_U32;

    prog.instructions[1].opcode = TQEX_EOP_CONSTANT;
    prog.instructions[1].dst_reg = 1u;
    prog.instructions[1].result_type = TQEX_TCR_U32;
    prog.instructions[1].imm_u64 = 0ULL;

    prog.instructions[2].opcode =
        (kind == SVZ_NONEMPTY) ? TQEX_EOP_NOT_EQUAL : TQEX_EOP_EQUAL;
    prog.instructions[2].dst_reg = 2u;
    prog.instructions[2].src0_reg = 0u;
    prog.instructions[2].src1_reg = 1u;
    prog.instructions[2].result_type = TQEX_TCR_BOOL;

    std::vector<const TcrDeviceColumn *> ins(1u, &len_col);
    TcrDeviceColumn sub_mask = RunCompiledProgramOnGpu(state, prog, ins, LogicalType::BOOLEAN);

    TcrDeviceBuffer d_sub_ids(cur_surv * sizeof(uint32_t), state.device_id);
    uint64_t next_surv = 0ULL;
    CheckTcrStatus(
        papi.select_nonzero(sub_mask.data.As<uint8_t>(),
                            sub_mask.has_nulls ? sub_mask.valid_bits.As<uint64_t>() : nullptr,
                            cur_surv, d_sub_ids.As<uint32_t>(), &next_surv, state.device_id),
        "CostOrderedConj:svz_select_nonzero");
    state.RecordKernelLaunch(1ULL);
    remap_cur_ids(d_sub_ids, next_surv);
    return true;
}

struct CostOrderedConjResult {
    bool handled;
    bool is_row_ids;
    bool has_surviving;
    uint64_t surviving;
    TcrDeviceBuffer d_row_ids;
    TcrDeviceBuffer bitmask;

    CostOrderedConjResult()
        : handled(false), is_row_ids(false), has_surviving(false), surviving(0ULL) {}
};

// General 5-tier cost-ordered staged conjunction evaluator with selective short-circuiting.
// Evaluates cheaper/more-selective predicates first in bitmask mode (0.015 ms GPU popcount,
// zero EvalVmFixedKernel AND overhead), short-circuiting immediately on 0 survivors and switching
// to exact-sized compacted row-ID subset evaluation once selectivity drops low enough.
CostOrderedConjResult TryEvalCostOrderedConjunctionOnGpu(
    TcrExecRuntimeState &state, const TcrDeviceTable &input,
    const vector<unique_ptr<Expression>> &predicates, ExprLoweringSite site,
    const std::vector<uint64_t> &col_est_bytes, const TcrDeviceBuffer *d_init_ids_or_null,
    uint64_t init_ids_count, const TcrDeviceBuffer *init_bitmask_or_null,
    bool has_init_bitmask_surv, uint64_t init_bitmask_surv,
    const TcrDeviceBuffer *init_cached_ids_or_null, bool skip_final_popcnt) {
    CostOrderedConjResult result;
    const uint64_t n = input.row_count;
    if (!state.forced_variant.empty() || n < 131072ULL ||
        n > static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) || predicates.empty()) {
        return result;
    }

    std::vector<const Expression *> flat_preds;
    flat_preds.reserve(predicates.size());
    for (size_t i = 0u; i < predicates.size(); ++i) {
        if (predicates[i]) {
            FlattenConjunctionAndExprs(*predicates[i], flat_preds);
        }
    }
    const bool has_init_ids = (d_init_ids_or_null != nullptr);
    const bool has_init_bits = (!has_init_ids && init_bitmask_or_null != nullptr &&
                                !init_bitmask_or_null->Empty());
    if (flat_preds.empty()) {
        return result;
    }

    std::unordered_map<uint64_t, size_t> bind_to_slot;
    bind_to_slot.reserve(input.bindings.size());
    for (size_t i = 0u; i < input.bindings.size() && i < input.columns.size(); ++i) {
        bind_to_slot[PackBindingKey(input.bindings[i])] = i;
    }

    std::vector<CostOrderedPred> ranked;
    ranked.reserve(flat_preds.size());
    for (size_t i = 0u; i < flat_preds.size(); ++i) {
        const Expression *pe = flat_preds[i];
        if (!pe) {
            return result;
        }
        CheckNonBinaryCollationOrThrow(*pe);
        if (pe->IsVolatile() || pe->HasSubquery() || ExprContainsErrorFunction(*pe)) {
            return result;
        }
        std::unordered_set<uint64_t> pbinds;
        std::unordered_set<idx_t> prefs;
        bool bad = false;
        if (!CollectExprRefsRecursive(*pe, pbinds, prefs, bad) || bad) {
            return result;
        }
        std::unordered_set<size_t> slot_set;
        for (std::unordered_set<uint64_t>::const_iterator it = pbinds.begin(); it != pbinds.end();
             ++it) {
            std::unordered_map<uint64_t, size_t>::const_iterator sit = bind_to_slot.find(*it);
            if (sit == bind_to_slot.end() || sit->second >= input.columns.size()) {
                return result;
            }
            slot_set.insert(sit->second);
        }
        for (std::unordered_set<idx_t>::const_iterator it = prefs.begin(); it != prefs.end();
             ++it) {
            if (*it >= input.columns.size()) {
                return result;
            }
            slot_set.insert(static_cast<size_t>(*it));
        }
        std::vector<size_t> ref_slots(slot_set.begin(), slot_set.end());
        std::sort(ref_slots.begin(), ref_slots.end());
        ranked.push_back(ClassifyCostOrderedPred(*pe, i, input, col_est_bytes, ref_slots));
    }

    std::stable_sort(ranked.begin(), ranked.end(),
                     [](const CostOrderedPred &a, const CostOrderedPred &b) {
                         if (a.tier != b.tier) {
                             return a.tier < b.tier;
                         }
                         if (a.tier == 3) {
                             if (a.est_bytes != b.est_bytes) {
                                 return a.est_bytes < b.est_bytes;
                             }
                             if (a.sub_rank != b.sub_rank) {
                                 return a.sub_rank < b.sub_rank;
                             }
                             return a.orig_idx < b.orig_idx;
                         }
                         if (a.sub_rank != b.sub_rank) {
                             return a.sub_rank < b.sub_rank;
                         }
                         if (a.est_bytes != b.est_bytes) {
                             return a.est_bytes < b.est_bytes;
                         }
                         return a.orig_idx < b.orig_idx;
                     });

    struct StageUnit {
        int tier;
        int sub_rank;
        bool touches_varchar;
        bool has_compressed_varchar;
        bool has_fused_str_ops;
        size_t str_slot;
        std::vector<LoweredStringOp> str_ops;
        std::vector<const Expression *> preds;
        std::vector<size_t> ref_slots;

        StageUnit()
            : tier(2),
              sub_rank(0),
              touches_varchar(false),
              has_compressed_varchar(false),
              has_fused_str_ops(false),
              str_slot(0u) {}
    };

    auto merge_slots = [](std::vector<size_t> &dst, const std::vector<size_t> &src_slots) {
        for (size_t i = 0u; i < src_slots.size(); ++i) {
            if (std::find(dst.begin(), dst.end(), src_slots[i]) == dst.end()) {
                dst.push_back(src_slots[i]);
            }
        }
    };

    std::vector<StageUnit> units;
    size_t idx = 0u;

    // Fuse sibling cheap fixed-width predicates (=, <, <=, >, >=, BETWEEN, AND, OR, IS [NOT] NULL,
    // small IN) across fixed columns into ONE combined direct-to-bitmask E3 bytecode program
    // (1 kernel launch, zero 100 MB BOOL alloc, zero GatherTcrColumn). Keep non-cheap fixed
    // predicates in a trailing fixed stage unit so expensive fixed UDFs still benefit from staging.
    {
        StageUnit cheap_fixed_u;
        cheap_fixed_u.tier = 2;
        cheap_fixed_u.touches_varchar = false;
        cheap_fixed_u.has_compressed_varchar = false;
        StageUnit extra_fixed_u;
        extra_fixed_u.tier = 2;
        extra_fixed_u.touches_varchar = false;
        extra_fixed_u.has_compressed_varchar = false;
        while (idx < ranked.size() && !ranked[idx].touches_varchar) {
            const bool is_cheap = pruner_helpers::IsCheapFusableFixedPred(*ranked[idx].expr);
            StageUnit &dst_u = is_cheap ? cheap_fixed_u : extra_fixed_u;
            if (ranked[idx].tier < dst_u.tier) {
                dst_u.tier = ranked[idx].tier;
            }
            dst_u.preds.push_back(ranked[idx].expr);
            merge_slots(dst_u.ref_slots, ranked[idx].ref_slots);
            ++idx;
        }
        if (!cheap_fixed_u.preds.empty()) {
            units.push_back(std::move(cheap_fixed_u));
        }
        if (!extra_fixed_u.preds.empty()) {
            units.push_back(std::move(extra_fixed_u));
        }
    }

    // Fuse 1..8 direct string predicates targeting the SAME column into ONE masked multi-predicate
    // bitmask unit (evaluating all K predicates in O(|dict|) on LocalDict/GlobalDict and pushing
    // `cur_bits` directly into `d_in_mask` at any selectivity). Keep non-extractable VARCHAR
    // predicates (e.g. regex / multi-column) in cost-ordered units.
    while (idx < ranked.size()) {
        size_t s_slot = 0u;
        LoweredStringOp s_op;
        if (pruner_helpers::TryExtractDirectStringPredOp(*ranked[idx].expr, input, bind_to_slot,
                                                         s_slot, s_op)) {
            size_t merge_u_idx = units.size();
            for (size_t ui = 0u; ui < units.size(); ++ui) {
                if (units[ui].has_fused_str_ops && units[ui].str_slot == s_slot &&
                    units[ui].str_ops.size() < TQEX_STRING_MASK_PRED_MAX_OPS) {
                    merge_u_idx = ui;
                    break;
                }
            }
            if (merge_u_idx < units.size()) {
                StageUnit &mu = units[merge_u_idx];
                mu.preds.push_back(ranked[idx].expr);
                merge_slots(mu.ref_slots, ranked[idx].ref_slots);
                const bool new_pos =
                    (s_op.op_kind != TQEX_STR_OP_NEQ && s_op.like_desc.negated == 0u);
                const bool front_neg =
                    !mu.str_ops.empty() &&
                    (mu.str_ops[0].op_kind == TQEX_STR_OP_NEQ ||
                     mu.str_ops[0].like_desc.negated != 0u);
                mu.str_ops.push_back(std::move(s_op));
                if (new_pos && front_neg) {
                    std::swap(mu.str_ops[0], mu.str_ops.back());
                }
                ++idx;
                continue;
            }
            StageUnit vu;
            vu.tier = ranked[idx].tier;
            vu.sub_rank = ranked[idx].sub_rank;
            vu.touches_varchar = true;
            vu.has_compressed_varchar = ranked[idx].has_compressed_varchar;
            vu.has_fused_str_ops = true;
            vu.str_slot = s_slot;
            vu.str_ops.push_back(std::move(s_op));
            vu.preds.push_back(ranked[idx].expr);
            vu.ref_slots = ranked[idx].ref_slots;
            units.push_back(std::move(vu));
            ++idx;
            continue;
        }
        StageUnit vu;
        vu.tier = ranked[idx].tier;
        vu.sub_rank = ranked[idx].sub_rank;
        vu.touches_varchar = true;
        vu.has_compressed_varchar = ranked[idx].has_compressed_varchar;
        vu.preds.push_back(ranked[idx].expr);
        vu.ref_slots = ranked[idx].ref_slots;
        units.push_back(std::move(vu));
        ++idx;
    }

    bool single_direct_ok = false;
    if (units.size() == 1u) {
        if (units[0].has_fused_str_ops) {
            single_direct_ok = true;
        } else if (!units[0].touches_varchar && !units[0].preds.empty()) {
            single_direct_ok = true;
            for (size_t i = 0u; i < units[0].preds.size(); ++i) {
                if (!units[0].preds[i] ||
                    !pruner_helpers::IsSafeDirectBitmaskFixedExpr(*units[0].preds[i])) {
                    single_direct_ok = false;
                    break;
                }
            }
        }
    }
    if (units.empty() ||
        (!has_init_ids && !has_init_bits && units.size() < 2u && !single_direct_ok)) {
        return result;
    }

    const TcrPrimitivesApiTable &papi = GetTcrPrimitivesApi();

    enum ActiveMode { MODE_NONE = 0, MODE_BITMASK = 1, MODE_ROW_IDS = 2 };
    ActiveMode cur_mode = MODE_NONE;
    TcrDeviceBuffer cur_bits;
    TcrDeviceBuffer cur_ids;
    bool have_cur_surv = true;
    uint64_t cur_surv = n;
    const TcrDeviceBuffer *avail_cached_ids = nullptr;

    if (has_init_ids) {
        if (init_ids_count == 0ULL) {
            result.handled = true;
            result.is_row_ids = true;
            result.has_surviving = true;
            result.surviving = 0ULL;
            return result;
        }
        cur_mode = MODE_ROW_IDS;
        cur_ids = d_init_ids_or_null->Share();
        cur_surv = init_ids_count;
        have_cur_surv = true;
    } else if (has_init_bits) {
        cur_mode = MODE_BITMASK;
        cur_bits = init_bitmask_or_null->Share();
        have_cur_surv = has_init_bitmask_surv && init_bitmask_surv <= n;
        cur_surv = have_cur_surv ? init_bitmask_surv : n;
        if (have_cur_surv && cur_surv == 0ULL) {
            result.handled = true;
            result.is_row_ids = true;
            result.has_surviving = true;
            result.surviving = 0ULL;
            return result;
        }
        if (!have_cur_surv) {
            if (TryCountBitmaskSetBitsOnGpu(state, cur_bits, n, cur_surv)) {
                have_cur_surv = true;
                if (cur_surv == 0ULL) {
                    result.handled = true;
                    result.is_row_ids = true;
                    result.has_surviving = true;
                    result.surviving = 0ULL;
                    return result;
                }
            }
        }
        if (have_cur_surv && init_cached_ids_or_null != nullptr &&
            !init_cached_ids_or_null->Empty() &&
            cur_surv * sizeof(uint32_t) <= init_cached_ids_or_null->SizeBytes()) {
            avail_cached_ids = init_cached_ids_or_null;
        }
    }

    auto should_subset_eval = [&](const StageUnit &u, uint64_t surv) -> bool {
        if (surv == 0ULL || surv >= n) {
            return false;
        }
        if (!u.touches_varchar) {
            return surv <= 8000000ULL && surv * 8ULL < n;
        }
        if (u.has_compressed_varchar) {
            if (u.tier >= 4) {
                return surv <= 300000ULL && surv * 50ULL < n;
            }
            return surv <= kDirectVarcharPredMinFixedRows && surv * 50ULL < n;
        }
        return surv <= 300000ULL && surv * 8ULL < n;
    };

    auto can_indexed_svz = [&](const StageUnit &u, uint64_t surv,
                               StoreVarcharZeroLenPredSpec &svz_out) -> bool {
        return u.preds.size() == 1u && u.has_compressed_varchar && surv > 0ULL &&
               surv <= 16000000ULL && surv * 4ULL < n &&
               TryMatchStoreVarcharZeroLenOrNullPred(*u.preds[0], input, bind_to_slot, svz_out);
    };

    auto try_eval_unit_empty_bitmask = [&](const StageUnit &u,
                                           TcrDeviceBuffer &bits_out) -> bool {
        if (u.preds.size() != 1u || !u.has_compressed_varchar || u.preds[0] == nullptr) {
            return false;
        }
        StoreVarcharZeroLenPredSpec svz;
        if (!TryMatchStoreVarcharZeroLenOrNullPred(*u.preds[0], input, bind_to_slot, svz)) {
            return false;
        }
        if (svz.kind != SVZ_NONEMPTY && svz.kind != SVZ_EMPTY) {
            return false;
        }
        const TcrDeviceColumn &vcol = input.columns[svz.slot];
        if (!vcol.IsDirectStoreRef() || vcol.storage_kind != TQEX_TCR_STORAGE_VARCHAR_NATIVE_REF) {
            return false;
        }
        CheckNonBinaryCollationOrThrow(*u.preds[0]);
        CheckNonBinaryCollationInTypeOrThrow(vcol.logical_type);
        if (!TryEvalVNativeEmptyPredToBitmaskOnGpu(vcol, svz.kind == SVZ_NONEMPTY,
                                                   state.device_id, bits_out)) {
            return false;
        }
        state.RecordVariant("str.s1_compressed", "filtered_string_contains_count");
        state.RecordKernelLaunch(1ULL);
        return true;
    };

    auto eval_unit_on_table = [&](const TcrDeviceTable &tbl,
                                  const StageUnit &u) -> TcrDeviceColumn {
        TcrDeviceColumn mask;
        if (u.preds.size() == 1u) {
            mask = EvaluateExprOnGpu(state, tbl, *u.preds[0], site);
        } else {
            vector<unique_ptr<Expression>> copies;
            copies.reserve(u.preds.size());
            for (size_t i = 0u; i < u.preds.size(); ++i) {
                copies.push_back(u.preds[i]->Copy());
            }
            mask = EvaluateConjunctionOnGpu(state, tbl, copies, site);
        }
        if (mask.IsStoreRef()) {
            EnsureFlatOnGpu(mask, state.device_id);
        }
        if (mask.dtype != TQEX_TCR_BOOL) {
            mask = CastColumnOnGpu(state, mask, LogicalType::BOOLEAN);
        }
        return mask;
    };

    auto transition_bitmask_to_ids = [&]() {
        if (cur_mode != MODE_BITMASK) {
            return;
        }
        if (avail_cached_ids != nullptr && have_cur_surv) {
            cur_ids = avail_cached_ids->Share();
            avail_cached_ids = nullptr;
            cur_bits.Reset();
            cur_mode = MODE_ROW_IDS;
            return;
        }
        const uint64_t alloc_rows =
            (have_cur_surv && cur_surv <= n) ? std::max<uint64_t>(1ULL, cur_surv) : n;
        cur_ids.Allocate(alloc_rows * sizeof(uint32_t), state.device_id);
        uint64_t selected = 0ULL;
        CheckTcrStatus(papi.select_nonzero(nullptr, cur_bits.As<uint64_t>(), n,
                                           cur_ids.As<uint32_t>(), &selected, state.device_id),
                       "CostOrderedConj:bitmask_to_ids");
        state.RecordKernelLaunch(1ULL);
        cur_bits.Reset();
        avail_cached_ids = nullptr;
        cur_surv = selected;
        have_cur_surv = true;
        cur_mode = MODE_ROW_IDS;
    };

    auto compact_ids_with_sub_mask = [&](const TcrDeviceColumn &sub_mask) {
        TcrDeviceBuffer d_sub_ids(cur_surv * sizeof(uint32_t), state.device_id);
        uint64_t next_surv = 0ULL;
        CheckTcrStatus(
            papi.select_nonzero(sub_mask.data.As<uint8_t>(),
                                sub_mask.has_nulls ? sub_mask.valid_bits.As<uint64_t>() : nullptr,
                                cur_surv, d_sub_ids.As<uint32_t>(), &next_surv, state.device_id),
            "CostOrderedConj:sub_select_nonzero");
        state.RecordKernelLaunch(1ULL);
        if (next_surv == 0ULL) {
            cur_ids.Reset();
            cur_surv = 0ULL;
            have_cur_surv = true;
            return;
        }
        if (next_surv == cur_surv) {
            return;
        }
        TcrDeviceBuffer d_mapped(next_surv * sizeof(uint32_t), state.device_id);
        TqexTcrColumnView src_ids_v;
        std::memset(&src_ids_v, 0, sizeof(src_ids_v));
        src_ids_v.data = cur_ids.Data();
        src_ids_v.row_count = cur_surv;
        src_ids_v.dtype = TQEX_TCR_U32;
        src_ids_v.storage_kind = TQEX_TCR_STORAGE_FLAT;

        TqexTcrColumnView dst_ids_v;
        std::memset(&dst_ids_v, 0, sizeof(dst_ids_v));
        dst_ids_v.data = d_mapped.Data();
        dst_ids_v.row_count = next_surv;
        dst_ids_v.dtype = TQEX_TCR_U32;
        dst_ids_v.storage_kind = TQEX_TCR_STORAGE_FLAT;

        CheckTcrStatus(papi.gather(&src_ids_v, d_sub_ids.As<int32_t>(), next_surv, 0u, &dst_ids_v,
                                   state.device_id),
                       "CostOrderedConj:map_sub_ids");
        state.RecordKernelLaunch(1ULL);
        cur_ids = std::move(d_mapped);
        cur_surv = next_surv;
        have_cur_surv = true;
    };

    auto eval_unit_subset_in_row_ids = [&](const StageUnit &u) -> bool {
        TcrDeviceTable sub_table;
        sub_table.row_count = cur_surv;
        sub_table.device_id = state.device_id;
        sub_table.bindings = input.bindings;
        sub_table.columns.resize(input.columns.size());
        std::vector<uint8_t> needed(input.columns.size(), 0u);
        for (size_t i = 0u; i < u.ref_slots.size(); ++i) {
            needed[u.ref_slots[i]] = 1u;
        }
        try {
            for (size_t c = 0u; c < input.columns.size(); ++c) {
                if (needed[c] != 0u) {
                    sub_table.columns[c] = GatherTcrColumn(
                        input.columns[c], cur_ids.As<int32_t>(), cur_surv, false, state.device_id);
                    state.RecordKernelLaunch(1ULL);
                } else {
                    sub_table.columns[c].logical_type = input.columns[c].logical_type;
                    sub_table.columns[c].dtype = input.columns[c].dtype;
                    sub_table.columns[c].row_count = cur_surv;
                    sub_table.columns[c].device_id = state.device_id;
                }
            }
        } catch (const OutOfRangeException &) {
            return false;
        }
        TcrDeviceColumn sub_mask = eval_unit_on_table(sub_table, u);
        compact_ids_with_sub_mask(sub_mask);
        return true;
    };

    for (size_t u_idx = 0u; u_idx < units.size(); ++u_idx) {
        const StageUnit &u = units[u_idx];
        const bool is_last = (u_idx + 1u == units.size());

        if (cur_mode == MODE_NONE) {
            TcrDeviceBuffer direct_bits;
            if (try_eval_unit_empty_bitmask(u, direct_bits)) {
                cur_bits = std::move(direct_bits);
            } else if (u.has_fused_str_ops &&
                       pruner_helpers::TryEvalMaskedStringPredsOnGpu(
                           state, input.columns[u.str_slot], u.str_ops, nullptr, direct_bits,
                           false)) {
                cur_bits = std::move(direct_bits);
            } else if (!u.touches_varchar &&
                       pruner_helpers::TryEvalFixedPredsDirectToBitmaskOnGpu(
                           state, input, u.preds, site, direct_bits)) {
                cur_bits = std::move(direct_bits);
            } else {
                TcrDeviceColumn mask = eval_unit_on_table(input, u);
                // For a leading Tier-0 selective equality followed by further stages, count true
                // rows directly on the BOOL buffer; when the next stage wants compacted row IDs,
                // select directly into exact-sized `cur_ids` and skip packing a full-table bitmask.
                if (!is_last && u.tier == 0) {
                    uint64_t cnt = 0ULL;
                    if (TryCountBoolTrueOnGpu(state, mask, cnt)) {
                        if (cnt == 0ULL) {
                            result.handled = true;
                            result.is_row_ids = true;
                            result.has_surviving = true;
                            result.surviving = 0ULL;
                            return result;
                        }
                        if (cnt == n) {
                            cur_mode = MODE_NONE;
                            cur_surv = n;
                            have_cur_surv = true;
                            continue;
                        }
                        StoreVarcharZeroLenPredSpec next_svz;
                        const bool next_wants_ids =
                            should_subset_eval(units[u_idx + 1u], cnt) ||
                            can_indexed_svz(units[u_idx + 1u], cnt, next_svz);
                        if (next_wants_ids) {
                            cur_ids.Allocate(cnt * sizeof(uint32_t), state.device_id);
                            uint64_t selected = 0ULL;
                            CheckTcrStatus(
                                papi.select_nonzero(
                                    mask.data.As<uint8_t>(),
                                    mask.has_nulls ? mask.valid_bits.As<uint64_t>() : nullptr, n,
                                    cur_ids.As<uint32_t>(), &selected, state.device_id),
                                "CostOrderedConj:tier0_direct_select_nonzero");
                            state.RecordKernelLaunch(1ULL);
                            cur_surv = selected;
                            have_cur_surv = true;
                            avail_cached_ids = nullptr;
                            cur_mode = MODE_ROW_IDS;
                            if (cur_surv == 0ULL) {
                                result.handled = true;
                                result.is_row_ids = true;
                                result.has_surviving = true;
                                result.surviving = 0ULL;
                                return result;
                            }
                            continue;
                        }
                        cur_bits = PackBoolColumnToBitmaskOnGpu(mask, state.device_id);
                        state.RecordKernelLaunch(1ULL);
                        cur_mode = MODE_BITMASK;
                        cur_surv = cnt;
                        have_cur_surv = true;
                        avail_cached_ids = nullptr;
                        continue;
                    }
                }
                cur_bits = PackBoolColumnToBitmaskOnGpu(mask, state.device_id);
                state.RecordKernelLaunch(1ULL);
            }
            cur_mode = MODE_BITMASK;
            avail_cached_ids = nullptr;
            if (is_last && skip_final_popcnt) {
                have_cur_surv = false;
                break;
            }
            // Skip an intermediate popcount sync after a non-equality compressed VARCHAR predicate
            // when the next stage is also a compressed VARCHAR predicate (which rarely triggers
            // subset compaction).
            if (!is_last && u.tier == 3 && u.sub_rank >= 1 &&
                units[u_idx + 1u].has_compressed_varchar) {
                have_cur_surv = false;
                continue;
            }
            if (TryCountBitmaskSetBitsOnGpu(state, cur_bits, n, cur_surv)) {
                have_cur_surv = true;
                if (cur_surv == 0ULL) {
                    result.handled = true;
                    result.is_row_ids = true;
                    result.has_surviving = true;
                    result.surviving = 0ULL;
                    return result;
                }
                if (cur_surv == n) {
                    cur_bits.Reset();
                    cur_mode = MODE_NONE;
                }
            } else {
                have_cur_surv = false;
                transition_bitmask_to_ids();
                if (cur_surv == 0ULL) {
                    result.handled = true;
                    result.is_row_ids = true;
                    result.has_surviving = true;
                    result.surviving = 0ULL;
                    return result;
                }
                if (cur_surv == n) {
                    cur_ids.Reset();
                    cur_mode = MODE_NONE;
                }
            }
            continue;
        }

        bool tried_svz = false;
        if (cur_mode == MODE_BITMASK) {
            // Early input bitmask pushdown into fused 1..8 string predicate bitmask kernel at ANY
            // selectivity (skips dead 64-bit words in 1 instruction, eliminates < 2% cliff,
            // GatherTcrColumn, and 100 MB BOOL allocations).
            if (u.has_fused_str_ops &&
                pruner_helpers::TryEvalMaskedStringPredsOnGpu(
                    state, input.columns[u.str_slot], u.str_ops, &cur_bits, cur_bits, true)) {
                avail_cached_ids = nullptr;
                if (is_last && skip_final_popcnt) {
                    have_cur_surv = false;
                    break;
                }
                if (TryCountBitmaskSetBitsOnGpu(state, cur_bits, n, cur_surv)) {
                    have_cur_surv = true;
                    if (cur_surv == 0ULL) {
                        result.handled = true;
                        result.is_row_ids = true;
                        result.has_surviving = true;
                        result.surviving = 0ULL;
                        return result;
                    }
                } else {
                    have_cur_surv = false;
                    transition_bitmask_to_ids();
                    if (cur_surv == 0ULL) {
                        result.handled = true;
                        result.is_row_ids = true;
                        result.has_surviving = true;
                        result.surviving = 0ULL;
                        return result;
                    }
                }
                continue;
            }
            StoreVarcharZeroLenPredSpec svz;
            const bool allow_indexed_svz =
                have_cur_surv && can_indexed_svz(u, cur_surv, svz) &&
                (!(svz.kind == SVZ_NONEMPTY || svz.kind == SVZ_EMPTY) ||
                 !input.columns[svz.slot].IsDirectStoreRef() ||
                 input.columns[svz.slot].storage_kind != TQEX_TCR_STORAGE_VARCHAR_NATIVE_REF ||
                 cur_surv <= 1000000ULL);
            if (allow_indexed_svz) {
                tried_svz = true;
                transition_bitmask_to_ids();
                if (cur_surv == 0ULL) {
                    result.handled = true;
                    result.is_row_ids = true;
                    result.has_surviving = true;
                    result.surviving = 0ULL;
                    return result;
                }
                if (TryEvalIndexedStoreVarcharZeroLenOrNullPred(state, input.columns[svz.slot],
                                                                svz.kind, cur_ids, cur_surv)) {
                    have_cur_surv = true;
                    if (cur_surv == 0ULL) {
                        result.handled = true;
                        result.is_row_ids = true;
                        result.has_surviving = true;
                        result.surviving = 0ULL;
                        return result;
                    }
                    continue;
                }
                // Metadata probe overflowed (>4 GiB subset bytes): fall through to MODE_ROW_IDS.
            } else if (have_cur_surv && should_subset_eval(u, cur_surv)) {
                transition_bitmask_to_ids();
                if (cur_surv == 0ULL) {
                    result.handled = true;
                    result.is_row_ids = true;
                    result.has_surviving = true;
                    result.surviving = 0ULL;
                    return result;
                }
                if (eval_unit_subset_in_row_ids(u)) {
                    if (cur_surv == 0ULL) {
                        result.handled = true;
                        result.is_row_ids = true;
                        result.has_surviving = true;
                        result.surviving = 0ULL;
                        return result;
                    }
                    continue;
                }
                // Subset gather threw (e.g. >4 GiB string bytes): fall through to ROW_IDS full eval.
            } else {
                TcrDeviceBuffer unit_bits;
                if (try_eval_unit_empty_bitmask(u, unit_bits)) {
                    cur_bits = IntersectBitmasksOnGpu(cur_bits, unit_bits, n, state.device_id);
                    state.RecordKernelLaunch(1ULL);
                    avail_cached_ids = nullptr;
                    if (is_last && skip_final_popcnt) {
                        have_cur_surv = false;
                        break;
                    }
                    if (TryCountBitmaskSetBitsOnGpu(state, cur_bits, n, cur_surv)) {
                        have_cur_surv = true;
                        if (cur_surv == 0ULL) {
                            result.handled = true;
                            result.is_row_ids = true;
                            result.has_surviving = true;
                            result.surviving = 0ULL;
                            return result;
                        }
                    } else {
                        have_cur_surv = false;
                        transition_bitmask_to_ids();
                        if (cur_surv == 0ULL) {
                            result.handled = true;
                            result.is_row_ids = true;
                            result.has_surviving = true;
                            result.surviving = 0ULL;
                            return result;
                        }
                    }
                    continue;
                }
                if (!u.touches_varchar) {
                    TcrDeviceBuffer fixed_bits;
                    bool fixed_direct_ok = false;
                    bool fixed_threw = false;
                    try {
                        fixed_direct_ok = pruner_helpers::TryEvalFixedPredsDirectToBitmaskOnGpu(
                            state, input, u.preds, site, fixed_bits);
                    } catch (const OutOfRangeException &) {
                        fixed_threw = true;
                    } catch (const ConversionException &) {
                        fixed_threw = true;
                    }
                    if (fixed_direct_ok) {
                        cur_bits = IntersectBitmasksOnGpu(cur_bits, fixed_bits, n, state.device_id);
                        state.RecordKernelLaunch(1ULL);
                        avail_cached_ids = nullptr;
                        if (is_last && skip_final_popcnt) {
                            have_cur_surv = false;
                            break;
                        }
                        if (TryCountBitmaskSetBitsOnGpu(state, cur_bits, n, cur_surv)) {
                            have_cur_surv = true;
                            if (cur_surv == 0ULL) {
                                result.handled = true;
                                result.is_row_ids = true;
                                result.has_surviving = true;
                                result.surviving = 0ULL;
                                return result;
                            }
                        } else {
                            have_cur_surv = false;
                            transition_bitmask_to_ids();
                            if (cur_surv == 0ULL) {
                                result.handled = true;
                                result.is_row_ids = true;
                                result.has_surviving = true;
                                result.surviving = 0ULL;
                                return result;
                            }
                        }
                        continue;
                    }
                    if (fixed_threw) {
                        transition_bitmask_to_ids();
                        if (cur_surv == 0ULL) {
                            result.handled = true;
                            result.is_row_ids = true;
                            result.has_surviving = true;
                            result.surviving = 0ULL;
                            return result;
                        }
                        goto mode_row_ids_eval;
                    }
                }
                TcrDeviceColumn mask;
                bool direct_ok = false;
                try {
                    mask = eval_unit_on_table(input, u);
                    direct_ok = true;
                } catch (const OutOfRangeException &) {
                    direct_ok = false;
                } catch (const ConversionException &) {
                    direct_ok = false;
                }
                if (direct_ok) {
                    cur_bits = PackAndIntersectBoolWithBitmaskOnGpu(state, mask, cur_bits);
                    avail_cached_ids = nullptr;
                    if (is_last && skip_final_popcnt) {
                        have_cur_surv = false;
                        break;
                    }
                    if (TryCountBitmaskSetBitsOnGpu(state, cur_bits, n, cur_surv)) {
                        have_cur_surv = true;
                        if (cur_surv == 0ULL) {
                            result.handled = true;
                            result.is_row_ids = true;
                            result.has_surviving = true;
                            result.surviving = 0ULL;
                            return result;
                        }
                    } else {
                        have_cur_surv = false;
                        transition_bitmask_to_ids();
                        if (cur_surv == 0ULL) {
                            result.handled = true;
                            result.is_row_ids = true;
                            result.has_surviving = true;
                            result.surviving = 0ULL;
                            return result;
                        }
                    }
                    continue;
                }
                // Masked-out row triggered an arithmetic/conversion error: compact to surviving IDs
                // and evaluate strictly on surviving rows.
                transition_bitmask_to_ids();
                if (cur_surv == 0ULL) {
                    result.handled = true;
                    result.is_row_ids = true;
                    result.has_surviving = true;
                    result.surviving = 0ULL;
                    return result;
                }
            }
        }

        // MODE_ROW_IDS: evaluate zero-length/NULL store-ref VARCHAR predicates directly on `cur_ids`
        // via metadata-only gather; otherwise choose full compressed eval vs subset gather.
    mode_row_ids_eval:
        if (!tried_svz) {
            StoreVarcharZeroLenPredSpec svz;
            if (can_indexed_svz(u, cur_surv, svz) &&
                TryEvalIndexedStoreVarcharZeroLenOrNullPred(state, input.columns[svz.slot],
                                                            svz.kind, cur_ids, cur_surv)) {
                have_cur_surv = true;
                if (cur_surv == 0ULL) {
                    result.handled = true;
                    result.is_row_ids = true;
                    result.has_surviving = true;
                    result.surviving = 0ULL;
                    return result;
                }
                continue;
            }
        }
        if (u.has_compressed_varchar && !should_subset_eval(u, cur_surv)) {
            TcrDeviceColumn full_mask;
            bool direct_ok = false;
            try {
                full_mask = eval_unit_on_table(input, u);
                direct_ok = true;
            } catch (const OutOfRangeException &) {
                direct_ok = false;
            } catch (const ConversionException &) {
                direct_ok = false;
            }
            if (direct_ok) {
                TcrDeviceColumn sub_mask = GatherTcrColumn(
                    full_mask, cur_ids.As<int32_t>(), cur_surv, false, state.device_id);
                state.RecordKernelLaunch(1ULL);
                compact_ids_with_sub_mask(sub_mask);
                if (cur_surv == 0ULL) {
                    result.handled = true;
                    result.is_row_ids = true;
                    result.has_surviving = true;
                    result.surviving = 0ULL;
                    return result;
                }
                continue;
            }
        }

        if (!eval_unit_subset_in_row_ids(u)) {
            // Fallback for >4 GiB string gather when direct evaluation was not tried yet.
            TcrDeviceColumn full_mask = eval_unit_on_table(input, u);
            TcrDeviceColumn sub_mask = GatherTcrColumn(
                full_mask, cur_ids.As<int32_t>(), cur_surv, false, state.device_id);
            state.RecordKernelLaunch(1ULL);
            compact_ids_with_sub_mask(sub_mask);
        }
        if (cur_surv == 0ULL) {
            result.handled = true;
            result.is_row_ids = true;
            result.has_surviving = true;
            result.surviving = 0ULL;
            return result;
        }
    }

    result.handled = true;
    if (cur_mode == MODE_NONE) {
        result.is_row_ids = true;
        result.has_surviving = true;
        result.surviving = n;
        return result;
    }
    if (cur_mode == MODE_ROW_IDS) {
        result.is_row_ids = true;
        result.has_surviving = true;
        result.surviving = cur_surv;
        result.d_row_ids = std::move(cur_ids);
        return result;
    }
    result.is_row_ids = false;
    result.has_surviving = have_cur_surv;
    result.surviving = have_cur_surv ? cur_surv : n;
    result.bitmask = std::move(cur_bits);
    return result;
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
        const auto info = ResolveTcrType(lt);
        const auto layout = info.ResidentLayout();
        if (layout == TcrResidentLayout::NONE) return false;
        const bool ok_str = layout == TcrResidentLayout::TEXT;
        const TqexTcrDType dt = info.dtype;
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
    std::vector<StoreColSpec> missing_wide;
    std::unordered_set<uint32_t> checked_cidx;

    for (size_t i = 0; i < specs.size(); ++i) {
        const StoreColSpec &sp = specs[i];
        if (sp.is_row_id || refs_out.count(sp.cidx) || !checked_cidx.insert(sp.cidx).second) continue;
        if (src.dt && sp.dtype == TQEX_TCR_I128) {
            missing_wide.push_back(sp);
            continue;
        }
        const tqex_gpu_store::ColKey key{src.table_hash, src.total_rows, sp.cidx, 0u};
        const int32_t layout = src.store->has_col(key);
        TqexTcrStorageKind sk = TQEX_TCR_STORAGE_FLAT;
        if (MapStoreLayoutToStorageKind(layout, sp.is_varchar, sk)) {
            refs_out[sp.cidx] = MakeStoreRefColumn(sp.logical_type, sp.dtype, sk, src.table_hash,
                                                   src.total_rows, sp.cidx, true, state.device_id);
        } else {
            (sp.is_varchar ? missing_str : missing_fixed).push_back(sp);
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
            for (const auto &sp : missing_fixed) fspecs.emplace_back(sp.storage_idx, sp.logical_type);
            std::vector<StorageIndex> sspecs;
            sspecs.reserve(missing_str.size());
            for (const auto &sp : missing_str) sspecs.push_back(sp.storage_idx);
            auto &client = state.exec_ctx.client;
            const bool loaded = sspecs.empty()
                ? EnsureGpuFixedCompColumns(client, *src.dt, src.table_hash, src.total_rows,
                                            fspecs, src.store, true)
                : fspecs.empty()
                    ? EnsureGpuVarcharNativeCompColumns(client, *src.dt, src.table_hash,
                                                        src.total_rows, sspecs, src.store, true)
                    : EnsureGpuMixedCompColumns(client, *src.dt, src.table_hash, src.total_rows,
                                                fspecs, sspecs, src.store, true);
            if (!loaded) return false;
        } else {
            return false;
        }

        // Populate zero-copy refs for newly loaded base columns.
        for (const auto *batch : {&missing_fixed, &missing_str}) {
            for (const auto &sp : *batch) {
                const tqex_gpu_store::ColKey key{src.table_hash, src.total_rows, sp.cidx, 0u};
                TqexTcrStorageKind sk = TQEX_TCR_STORAGE_FLAT;
                if (!MapStoreLayoutToStorageKind(src.store->has_col(key), sp.is_varchar, sk)) return false;
                refs_out[sp.cidx] = MakeStoreRefColumn(sp.logical_type, sp.dtype, sk, src.table_hash,
                                                       src.total_rows, sp.cidx, true, state.device_id);
            }
        }
    }

    for (const auto &sp : missing_wide) {
        TcrDeviceColumn col;
        if (!TryLoadWideBaseColumn(state.exec_ctx.client, *src.dt, src.table_hash, src.total_rows,
                                   sp.storage_idx, sp.logical_type, state.device_id, col)) return false;
        refs_out.emplace(sp.cidx, std::move(col));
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

typedef int (*TqexMemGetInfoFn)(size_t *, size_t *);

TqexMemGetInfoFn ResolveGpuMemGetInfoFn() {
#if !defined(_WIN32)
    static std::mutex mu;
    static TqexMemGetInfoFn fn = nullptr;
    std::lock_guard<std::mutex> lk(mu);
    if (fn != nullptr) {
        return fn;
    }
    auto try_lookup = [](void *h) -> void * {
        if (!h) {
            return nullptr;
        }
        void *s = dlsym(h, "hipMemGetInfo");
        if (!s) {
            s = dlsym(h, "cudaMemGetInfo");
        }
        return s;
    };
    void *sym = try_lookup(RTLD_DEFAULT);
    if (!sym) {
        const TcrPrimitivesApiTable &papi = GetTcrPrimitivesApi();
        if (!papi.library_path.empty()) {
            void *h = dlopen(papi.library_path.c_str(), RTLD_LAZY | RTLD_LOCAL | RTLD_NOLOAD);
            sym = try_lookup(h);
        }
    }
    if (!sym) {
        const tqex_gpu_store::GpuColumnStoreAPI *store =
            NativeAggregateBackend::FastGpuColumnStoreAPI();
        if (store && store->has_col) {
            Dl_info info;
            if (dladdr(reinterpret_cast<const void *>(store->has_col), &info) != 0 &&
                info.dli_fname != nullptr) {
                void *h = dlopen(info.dli_fname, RTLD_LAZY | RTLD_LOCAL | RTLD_NOLOAD);
                sym = try_lookup(h);
            }
        }
    }
    if (!sym) {
        const char *libs[] = {"libamdhip64.so", "libcudart.so.13", "libcudart.so.12",
                              "libcudart.so"};
        for (size_t i = 0u; i < sizeof(libs) / sizeof(libs[0]) && !sym; ++i) {
            void *h = dlopen(libs[i], RTLD_LAZY | RTLD_LOCAL | RTLD_NOLOAD);
            sym = try_lookup(h);
        }
    }
    if (sym) {
        std::memcpy(&fn, &sym, sizeof(fn));
    }
    return fn;
#else
    return nullptr;
#endif
}

uint64_t QueryGpuTotalVramBytesCached() {
    static std::mutex mu;
    static uint64_t cached_total = 0ULL;
    std::lock_guard<std::mutex> lk(mu);
    if (cached_total > 0ULL) {
        return cached_total;
    }
    TqexMemGetInfoFn fn = ResolveGpuMemGetInfoFn();
    size_t free_b = 0u;
    size_t total_b = 0u;
    if (fn && fn(&free_b, &total_b) == 0 && total_b > 0u) {
        cached_total = static_cast<uint64_t>(total_b);
    }
    return cached_total;
}

uint64_t QueryGpuFreeVramBytesLive() {
    TqexMemGetInfoFn fn = ResolveGpuMemGetInfoFn();
    size_t free_b = 0u;
    size_t total_b = 0u;
    if (fn && fn(&free_b, &total_b) == 0 && total_b > 0u) {
        return static_cast<uint64_t>(free_b);
    }
    return 0ULL;
}

bool IsVramTightForColdCol(uint64_t running_resident_bytes, uint64_t est_col_bytes,
                           uint64_t budget_bytes) {
    if (budget_bytes > 0ULL &&
        (est_col_bytes > budget_bytes || running_resident_bytes > budget_bytes - est_col_bytes)) {
        return true;
    }
    const uint64_t total_b = QueryGpuTotalVramBytesCached();
    if (total_b > 0ULL) {
        const uint64_t free_b = QueryGpuFreeVramBytesLive();
        if (free_b > 0ULL) {
            const uint64_t raw_res =
                (total_b < (40ULL << 30)) ? (1536ULL << 20) : (4096ULL << 20);
            const uint64_t reserve = std::min<uint64_t>(raw_res, total_b / 3ULL);
            const uint64_t need = (est_col_bytes <= std::numeric_limits<uint64_t>::max() - reserve)
                                      ? (est_col_bytes + reserve)
                                      : est_col_bytes;
            if (free_b < need) {
                return true;
            }
        }
    }
    return false;
}

// Mirrors ComputeCoordinatedStoreBudget() in the GPU column store so cold secondary fetches
// avoid triggering LRU evictions of hot resident columns.
uint64_t EstimateCoordinatedStoreBudgetBytes() {
    if (const char *env = std::getenv("TQEX_GPU_STORE_BUDGET_BYTES")) {
        char *end = nullptr;
        const unsigned long long v = std::strtoull(env, &end, 10);
        if (end && end != env && v > 0ULL) {
            return static_cast<uint64_t>(v);
        }
    }
    const uint64_t total_b = QueryGpuTotalVramBytesCached();
    if (total_b == 0ULL) {
        return 8ULL << 30;
    }
    const uint64_t raw_budget = (total_b >= (40ULL << 30))
                                    ? ((total_b / 100ULL) * 80ULL)
                                    : ((total_b / 100ULL) * 71ULL);
    const uint64_t kSafetyMargin = 128ULL << 20;
    return (raw_budget > (256ULL << 20)) ? (raw_budget - kSafetyMargin) : raw_budget;
}

uint64_t GetStoreResidentBytesSafe(const StoreScanSource &src) {
    if (!src.store) {
        return 0ULL;
    }
    if (src.store->get_storage_stats != nullptr) {
        tqex_gpu_store::TqexGpuStorageStats st;
        std::memset(&st, 0, sizeof(st));
        if (src.store->get_storage_stats(&st) == 0) {
            return st.resident_bytes;
        }
    }
    if (src.store->resident_bytes != nullptr) {
        return src.store->resident_bytes();
    }
    return 0ULL;
}

uint64_t EstimateTzdbFullColGpuBytes(const TzdbTableHandle &tz, const StoreColSpec &sp) {
    if (sp.is_row_id || sp.cidx >= tz.num_cols()) {
        return 0ULL;
    }
    const uint32_t nrgs = tz.rg_count();
    const TzdbColSchema &sc = tz.col_schema(sp.cidx);
    if (!sp.is_varchar) {
        uint64_t total = static_cast<uint64_t>(nrgs) * 64ULL;
        const uint64_t elem_w = (sc.type_width > 0u) ? static_cast<uint64_t>(sc.type_width) : 8ULL;
        const uint64_t narrow_w = (elem_w == 8ULL) ? 4ULL : elem_w;
        for (uint32_t rg = 0u; rg < nrgs; ++rg) {
            const TzdbChunkDesc &cd = tz.chunk(sp.cidx, rg);
            if (cd.validity_mode == TZDB_VAL_ALL_NULL || cd.inner_codec == TZDB_INNER_CONSTANT) {
                continue;
            }
            bool keep_rle = false;
            uint64_t rle_vram = 0ULL;
            if (cd.inner_codec == TZDB_INNER_RLE && cd.outer_codec == TQEX_CODEC_NONE &&
                cd.validity_mode == TZDB_VAL_ALL_VALID && cd.uncompressed_bytes >= 8u) {
                const uint64_t max_runs =
                    (static_cast<uint64_t>(cd.uncompressed_bytes) / (elem_w + 4ULL)) +
                    (static_cast<uint64_t>(cd.row_count) / 65535ULL) + 4ULL;
                const uint64_t rle_bound =
                    (8ULL + max_runs * (elem_w + 2ULL) + 4ULL + 255ULL) & ~255ULL;
                rle_vram = rle_bound + (max_runs + 1ULL) * 4ULL;
                const uint64_t flat_narrow = static_cast<uint64_t>(cd.row_count) * narrow_w;
                keep_rle = (rle_vram * 100ULL < flat_narrow * 65ULL);
            }
            if (keep_rle) {
                total += rle_vram;
            } else {
                total += static_cast<uint64_t>(cd.row_count) * elem_w;
            }
            if (cd.validity_mode == TZDB_VAL_BITMASK) {
                total += ((static_cast<uint64_t>(cd.row_count) + 63ULL) >> 6u) * 8ULL;
            }
        }
        return total;
    }
    uint64_t total = static_cast<uint64_t>(nrgs) * 80ULL;
    uint64_t packed_bytes = 0ULL;
    for (uint32_t rg = 0u; rg < nrgs; ++rg) {
        const TzdbChunkDesc &cd = tz.chunk(sp.cidx, rg);
        if (cd.validity_mode == TZDB_VAL_ALL_NULL) {
            continue;
        }
        const uint64_t ent = (cd.extra_u32_0 > 0u) ? static_cast<uint64_t>(cd.extra_u32_0)
                                                 : (static_cast<uint64_t>(cd.row_count) + 1ULL);
        const uint64_t dbytes = (cd.extra_u32_1 > 0u) ? static_cast<uint64_t>(cd.extra_u32_1)
                                                      : static_cast<uint64_t>(cd.uncompressed_bytes);
        uint32_t bw = 0u;
        if (ent > 1ULL) {
            uint64_t v = ent - 1ULL;
            while (v > 0ULL && bw < 32u) {
                ++bw;
                v >>= 1u;
            }
        }
        if (bw > 0u && cd.row_count > 0u) {
            const uint64_t words =
                (static_cast<uint64_t>(cd.row_count) * static_cast<uint64_t>(bw) + 31ULL) / 32ULL;
            packed_bytes += ((words * 4ULL) + 15ULL) & ~15ULL;
        }
        total += ent * 8ULL + dbytes;
    }
    return total + packed_bytes;
}

bool ShouldSelectiveFetchColdTzdbCol(const StoreScanSource &src, const StoreColSpec &sp,
                                     uint64_t surviving_rows, uint64_t running_resident_bytes,
                                     uint64_t budget_bytes, uint64_t &est_col_bytes_out) {
    est_col_bytes_out = 0ULL;
    if (!src.tz || sp.is_row_id || surviving_rows == 0ULL) {
        return false;
    }
    // Hard cap: CPU row-list fetch is only eligible as a candidate for small surviving sets
    // (<= 32,768 rows, or <= 65,536 rows strictly when GPU column store headroom is tight).
    // Final CPU-vs-GPU placement also inspects exact touched row-group spread below so unclustered
    // subsets spanning many RGs cache in GpuColumnStore instead of thrashing PointBlockCache.
    if (surviving_rows > 65536ULL || surviving_rows * 20ULL >= src.total_rows) {
        return false;
    }
    est_col_bytes_out = EstimateTzdbFullColGpuBytes(*src.tz, sp);
    if (surviving_rows <= 32768ULL) {
        return true;
    }
    return IsVramTightForColdCol(running_resident_bytes, est_col_bytes_out, budget_bytes);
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

    // A cold point lookup must not materialize an entire wide column.
    if (src.dt && out_rows <= STANDARD_VECTOR_SIZE && src.total_rows > STANDARD_VECTOR_SIZE) {
        for (auto it = cold_specs.begin(); it != cold_specs.end();) {
            if (it->dtype != TQEX_TCR_I128) { ++it; continue; }
            TcrDeviceColumn selected;
            if (!TryLoadWideBaseColumn(state.exec_ctx.client, *src.dt, src.table_hash, src.total_rows,
                                       it->storage_idx, it->logical_type, state.device_id, selected,
                                       d_row_ids_or_null, out_rows)) return false;
            gathered_by_cidx.emplace(it->cidx, std::move(selected));
            it = cold_specs.erase(it);
        }
    }

    // Eviction-aware selective `.tzdb` point/row-list fetch for cold columns:
    //  - Always selective for tiny row sets (<= 4,096 rows).
    //  - For compact surviving subsets (< 5% of total_rows), selectively gather ONLY surviving
    //    rows into temporary GPU columns when surviving <= 32,768 (or <= 65,536 strictly when
    //    uploading the full column would exceed remaining GpuColumnStore VRAM headroom).
    if (src.tz && !cold_specs.empty()) {
        const uint64_t budget_bytes = EstimateCoordinatedStoreBudgetBytes();
        uint64_t running_resident = GetStoreResidentBytesSafe(src);
        std::vector<StoreColSpec> cand_selective;
        std::vector<uint64_t> cand_est_bytes;
        std::vector<StoreColSpec> upload_specs;
        cand_selective.reserve(cold_specs.size());
        cand_est_bytes.reserve(cold_specs.size());
        upload_specs.reserve(cold_specs.size());
        auto advance_resident = [&](uint64_t est_b) {
            if (est_b <= std::numeric_limits<uint64_t>::max() - running_resident) {
                running_resident += est_b;
            } else {
                running_resident = std::numeric_limits<uint64_t>::max();
            }
        };
        for (size_t i = 0u; i < cold_specs.size(); ++i) {
            uint64_t est_bytes = 0ULL;
            if (ShouldSelectiveFetchColdTzdbCol(src, cold_specs[i], out_rows, running_resident,
                                                budget_bytes, est_bytes)) {
                cand_selective.push_back(cold_specs[i]);
                cand_est_bytes.push_back(est_bytes);
            } else {
                if (est_bytes == 0ULL) {
                    est_bytes = EstimateTzdbFullColGpuBytes(*src.tz, cold_specs[i]);
                }
                advance_resident(est_bytes);
                upload_specs.push_back(cold_specs[i]);
            }
        }

        if (!cand_selective.empty()) {
            const TcrPrimitivesApiTable &papi = GetTcrPrimitivesApi();
            std::vector<uint32_t> h_row_ids(static_cast<size_t>(out_rows), 0u);
            CheckTcrStatus(papi.memcpy_d2h(&h_row_ids[0], d_row_ids_or_null,
                                           out_rows * sizeof(uint32_t), state.device_id),
                           "MaterializeSelectedStoreColsOnGpu:row_ids_d2h");

            // Compute exact touched row groups for the surviving row_ids (O(out_rows + nrgs)).
            const uint32_t total_rgs = src.tz->rg_count();
            const std::vector<uint64_t> &rg_starts = src.tz->rg_row_starts();
            const std::vector<uint32_t> &rg_counts = src.tz->rg_row_counts();
            std::vector<uint32_t> touched_rgs;
            if (out_rows > 64ULL && total_rgs > 0u) {
                std::vector<uint8_t> rg_seen(static_cast<size_t>(total_rgs), 0u);
                touched_rgs.reserve(std::min<size_t>(static_cast<size_t>(total_rgs),
                                                     static_cast<size_t>(out_rows)));
                uint32_t cur_rg = 0u;
                uint64_t cur_lo = rg_starts[0];
                uint64_t cur_hi = cur_lo + static_cast<uint64_t>(rg_counts[0]);
                for (size_t i = 0u; i < h_row_ids.size(); ++i) {
                    const uint64_t rid = static_cast<uint64_t>(h_row_ids[i]);
                    if (rid < cur_lo || rid >= cur_hi) {
                        if (cur_rg + 1u < total_rgs &&
                            rid >= rg_starts[cur_rg + 1u] &&
                            rid < rg_starts[cur_rg + 1u] +
                                      static_cast<uint64_t>(rg_counts[cur_rg + 1u])) {
                            ++cur_rg;
                        } else {
                            std::vector<uint64_t>::const_iterator it =
                                std::upper_bound(rg_starts.begin(), rg_starts.end(), rid);
                            cur_rg = (it == rg_starts.begin())
                                         ? 0u
                                         : static_cast<uint32_t>((it - rg_starts.begin()) - 1);
                        }
                        cur_lo = rg_starts[cur_rg];
                        cur_hi = cur_lo + static_cast<uint64_t>(rg_counts[cur_rg]);
                    }
                    if (!rg_seen[cur_rg]) {
                        rg_seen[cur_rg] = 1u;
                        touched_rgs.push_back(cur_rg);
                    }
                }
            }

            // RG-spread cost model: keep a cold column on CPU point/row-list fetch ONLY when:
            //   1) Tiny point/LIMIT-K lookup (`out_rows <= 64`, always fits PointBlockCache), OR
            //   2) Compact clustered subset (`touched_rgs <= 32` AND `touched_uncomp_bytes <= 64 MiB`), OR
            //   3) VRAM headroom is genuinely tight (prevents evicting hot resident columns).
            // Unclustered multi-RG subsets with available VRAM promote to GpuColumnStore so hot
            // runs execute GPU-native gathers instead of repeatedly decompressing full columns on CPU.
            std::vector<StoreColSpec> selective_specs;
            selective_specs.reserve(cand_selective.size());
            const bool tiny_point = (out_rows <= 64ULL);
            for (size_t i = 0u; i < cand_selective.size(); ++i) {
                const StoreColSpec &sp = cand_selective[i];
                const uint64_t est_bytes = cand_est_bytes[i];
                bool keep_selective = tiny_point;
                if (!keep_selective && touched_rgs.size() <= 32u) {
                    uint64_t touched_uncomp = 0ULL;
                    for (size_t k = 0u; k < touched_rgs.size(); ++k) {
                        const TzdbChunkDesc &cd = src.tz->chunk(sp.cidx, touched_rgs[k]);
                        if (cd.validity_mode == TZDB_VAL_ALL_NULL ||
                            cd.inner_codec == TZDB_INNER_CONSTANT) {
                            continue;
                        }
                        touched_uncomp += static_cast<uint64_t>(cd.uncompressed_bytes);
                    }
                    keep_selective = (touched_uncomp <= (64ULL << 20));
                }
                if (!keep_selective &&
                    IsVramTightForColdCol(running_resident, est_bytes, budget_bytes)) {
                    keep_selective = true;
                }
                if (keep_selective) {
                    selective_specs.push_back(sp);
                } else {
                    advance_resident(est_bytes);
                    upload_specs.push_back(sp);
                }
            }

            bool selective_ok = selective_specs.empty();
            std::vector<uint32_t> sel_cidxs;
            sel_cidxs.reserve(selective_specs.size());
            for (size_t i = 0u; i < selective_specs.size(); ++i) {
                sel_cidxs.push_back(selective_specs[i].cidx);
            }
            if (!selective_specs.empty()) {
            if (out_rows <= static_cast<uint64_t>(STANDARD_VECTOR_SIZE)) {
                DataChunk fetched;
                std::string ferr;
                if (src.tz->FetchRowsByIds(h_row_ids, sel_cidxs, fetched, ferr) &&
                    fetched.size() == static_cast<idx_t>(out_rows)) {
                    for (size_t i = 0u; i < selective_specs.size(); ++i) {
                        gathered_by_cidx[selective_specs[i].cidx] = UploadVectorToTcrColumn(
                            fetched.data[i], out_rows, selective_specs[i].logical_type,
                            state.device_id);
                    }
                    selective_ok = true;
                }
            } else {
                std::vector<uint64_t> rids64(h_row_ids.size());
                for (size_t i = 0u; i < h_row_ids.size(); ++i) {
                    rids64[i] = static_cast<uint64_t>(h_row_ids[i]);
                }
                vector<LogicalType> sel_types;
                sel_types.reserve(selective_specs.size());
                vector<ColumnBinding> sel_bindings;
                sel_bindings.reserve(selective_specs.size());
                for (size_t i = 0u; i < selective_specs.size(); ++i) {
                    sel_types.push_back(src.tz->duckdb_types()[selective_specs[i].cidx]);
                    sel_bindings.push_back(ColumnBinding(0, static_cast<idx_t>(i)));
                }
                ColumnDataCollection sel_coll(state.exec_ctx.client, sel_types);
                std::string rerr;
                if (src.tz->ReadRowsByRowIds(sel_cidxs, sel_types, rids64, sel_coll, rerr) &&
                    static_cast<uint64_t>(sel_coll.Count()) == out_rows) {
                    TcrDeviceTable tmp_tbl =
                        UploadCollectionToTcrTable(sel_coll, sel_bindings, state.device_id);
                    for (size_t i = 0u;
                         i < selective_specs.size() && i < tmp_tbl.columns.size(); ++i) {
                        tmp_tbl.columns[i].logical_type = selective_specs[i].logical_type;
                        gathered_by_cidx[selective_specs[i].cidx] = std::move(tmp_tbl.columns[i]);
                    }
                    selective_ok = true;
                }
            }
            }

            if (selective_ok) {
                if (!selective_specs.empty()) {
                    SetStorageBackend("tzdb");
                    SetStorageIoTransport(IoTransportKindToName(src.tz->transport_kind()));
                }
                cold_specs = std::move(upload_specs);
            }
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

// Evaluates exact per-RG `.tzdb` ZoneMaps recursively across AND/OR/BETWEEN/IN/IS [NOT] NULL
// predicates (zero data reads). Returns false if no pruneable predicate exists or must skip.
bool TryPruneTzdbRowGroupsFromGpuPreds(const TzdbTableHandle &tz,
                                       const std::vector<StoreColSpec> &filter_specs,
                                       const vector<ColumnBinding> &filter_bindings,
                                       const vector<unique_ptr<Expression>> &all_preds,
                                       RowGroupPruneResult &pr_out) {
    std::vector<pruner_helpers::TzdbPruneColMeta> cols(filter_specs.size());
    for (size_t i = 0u; i < filter_specs.size(); ++i) {
        cols[i].cidx = filter_specs[i].cidx;
        cols[i].logical_type = filter_specs[i].logical_type;
        cols[i].is_row_id = filter_specs[i].is_row_id;
    }
    return pruner_helpers::TryPruneTzdbRowGroupsRecursive(tz, cols, filter_bindings, all_preds,
                                                          pr_out);
}

// Eliminates top-level WHERE conjuncts provably tautologically TRUE across every RowGroup of a
// `.tzdb` table using exact per-RG ZoneMaps (strictly requires zero NULLs and discrete exact
// integer/temporal min-max bounds across all non-empty RowGroups). Preserves fail-closed
// collation validation prior to pruning.
void PruneTautologicalTzdbPreds(const TzdbTableHandle &tz,
                                const std::vector<StoreColSpec> &col_specs,
                                const vector<ColumnBinding> &col_bindings,
                                vector<unique_ptr<Expression>> &preds_io) {
    if (preds_io.empty() || tz.rg_count() == 0u) {
        return;
    }
    std::vector<const Expression *> flat;
    flat.reserve(preds_io.size());
    for (size_t i = 0u; i < preds_io.size(); ++i) {
        if (preds_io[i]) {
            FlattenConjunctionAndExprs(*preds_io[i], flat);
        }
    }
    if (flat.empty()) {
        return;
    }
    for (size_t i = 0u; i < flat.size(); ++i) {
        CheckNonBinaryCollationOrThrow(*flat[i]);
        if (flat[i]->IsVolatile() || flat[i]->HasSubquery() || ExprContainsErrorFunction(*flat[i])) {
            return;
        }
    }

    std::unordered_map<uint64_t, size_t> bind_to_slot;
    bind_to_slot.reserve(col_bindings.size());
    for (size_t i = 0u; i < col_bindings.size() && i < col_specs.size(); ++i) {
        bind_to_slot[PackBindingKey(col_bindings[i])] = i;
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

    auto resolve_direct_col = [&](const Expression &e, size_t &slot_out,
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
            const idx_t idx = cur->Cast<BoundReferenceExpression>().index;
            if (idx >= col_specs.size() || col_specs[idx].is_row_id ||
                col_specs[idx].cidx >= tz.num_cols() ||
                col_specs[idx].logical_type != cur->return_type) {
                return false;
            }
            slot_out = static_cast<size_t>(idx);
            return true;
        }
        if (cls == ExpressionClass::BOUND_COLUMN_REF) {
            const BoundColumnRefExpression &cr = cur->Cast<BoundColumnRefExpression>();
            if (cr.depth != 0) {
                return false;
            }
            std::unordered_map<uint64_t, size_t>::const_iterator it =
                bind_to_slot.find(PackBindingKey(cr.binding));
            if (it == bind_to_slot.end() || it->second >= col_specs.size() ||
                col_specs[it->second].is_row_id ||
                col_specs[it->second].cidx >= tz.num_cols() ||
                col_specs[it->second].logical_type != cur->return_type) {
                return false;
            }
            slot_out = it->second;
            return true;
        }
        return false;
    };

    struct ColGlobalBounds {
        bool valid;
        bool is_unsigned;
        int64_t gmin_s;
        int64_t gmax_s;
        uint64_t gmin_u;
        uint64_t gmax_u;
        ColGlobalBounds()
            : valid(false),
              is_unsigned(false),
              gmin_s(0LL),
              gmax_s(0LL),
              gmin_u(0ULL),
              gmax_u(0ULL) {}
    };
    std::unordered_map<uint32_t, ColGlobalBounds> bounds_cache;

    auto get_global_bounds = [&](uint32_t cidx, const LogicalType &ltype) -> const ColGlobalBounds & {
        std::unordered_map<uint32_t, ColGlobalBounds>::iterator it = bounds_cache.find(cidx);
        if (it != bounds_cache.end()) {
            return it->second;
        }
        ColGlobalBounds b;
        const LogicalTypeId tid = ltype.id();
        const bool is_s =
            (tid == LogicalTypeId::TINYINT || tid == LogicalTypeId::SMALLINT ||
             tid == LogicalTypeId::INTEGER || tid == LogicalTypeId::BIGINT ||
             tid == LogicalTypeId::DATE || tid == LogicalTypeId::TIMESTAMP ||
             tid == LogicalTypeId::TIMESTAMP_TZ);
        const bool is_u =
            (tid == LogicalTypeId::UTINYINT || tid == LogicalTypeId::USMALLINT ||
             tid == LogicalTypeId::UINTEGER || tid == LogicalTypeId::UBIGINT ||
             tid == LogicalTypeId::BOOLEAN);
        if (cidx < tz.num_cols() && (is_s || is_u)) {
            bool ok = true;
            bool any_nonempty = false;
            int64_t mn_s = std::numeric_limits<int64_t>::max();
            int64_t mx_s = std::numeric_limits<int64_t>::min();
            uint64_t mn_u = std::numeric_limits<uint64_t>::max();
            uint64_t mx_u = 0ULL;
            const uint32_t nrgs = tz.rg_count();
            for (uint32_t rg = 0u; rg < nrgs; ++rg) {
                const TzdbChunkDesc &cd = tz.chunk(cidx, rg);
                if (cd.row_count == 0u) {
                    continue;
                }
                const TzdbRgZoneMap &zm = cd.zone_map;
                if (cd.validity_mode != TZDB_VAL_ALL_VALID || zm.null_count != 0ULL ||
                    zm.has_min_max == 0u || zm.is_floating != 0u ||
                    (is_u && zm.is_unsigned == 0u) || (is_s && zm.is_unsigned != 0u)) {
                    ok = false;
                    break;
                }
                any_nonempty = true;
                if (is_u) {
                    uint64_t lo = 0ULL;
                    uint64_t hi = 0ULL;
                    std::memcpy(&lo, &zm.min_i64, sizeof(uint64_t));
                    std::memcpy(&hi, &zm.max_i64, sizeof(uint64_t));
                    if (lo < mn_u) mn_u = lo;
                    if (hi > mx_u) mx_u = hi;
                } else {
                    if (zm.min_i64 < mn_s) mn_s = zm.min_i64;
                    if (zm.max_i64 > mx_s) mx_s = zm.max_i64;
                }
            }
            if (ok && any_nonempty) {
                b.valid = true;
                b.is_unsigned = is_u;
                b.gmin_s = mn_s;
                b.gmax_s = mx_s;
                b.gmin_u = mn_u;
                b.gmax_u = mx_u;
            }
        }
        return bounds_cache.insert(std::make_pair(cidx, b)).first->second;
    };

    auto is_cmp_tautology = [&](size_t slot, bool was_widened, ExpressionType et,
                                const Value &raw_val) -> bool {
        if (raw_val.IsNull()) {
            return false;
        }
        const StoreColSpec &sp = col_specs[slot];
        const ColGlobalBounds &b = get_global_bounds(sp.cidx, sp.logical_type);
        if (!b.valid) {
            return false;
        }
        Value eff_val = raw_val;
        if (was_widened || raw_val.type() != sp.logical_type) {
            if (!try_narrow_const_value(raw_val, sp.logical_type, eff_val)) {
                return false;
            }
        }
        if (b.is_unsigned) {
            uint64_t c = 0ULL;
            switch (eff_val.type().InternalType()) {
            case PhysicalType::BOOL:
                c = eff_val.GetValueUnsafe<bool>() ? 1ULL : 0ULL;
                break;
            case PhysicalType::UINT8:
                c = static_cast<uint64_t>(eff_val.GetValueUnsafe<uint8_t>());
                break;
            case PhysicalType::UINT16:
                c = static_cast<uint64_t>(eff_val.GetValueUnsafe<uint16_t>());
                break;
            case PhysicalType::UINT32:
                c = static_cast<uint64_t>(eff_val.GetValueUnsafe<uint32_t>());
                break;
            case PhysicalType::UINT64:
                c = eff_val.GetValueUnsafe<uint64_t>();
                break;
            default:
                return false;
            }
            switch (et) {
            case ExpressionType::COMPARE_GREATERTHANOREQUALTO:
                return b.gmin_u >= c;
            case ExpressionType::COMPARE_GREATERTHAN:
                return b.gmin_u > c;
            case ExpressionType::COMPARE_LESSTHANOREQUALTO:
                return b.gmax_u <= c;
            case ExpressionType::COMPARE_LESSTHAN:
                return b.gmax_u < c;
            case ExpressionType::COMPARE_EQUAL:
                return b.gmin_u == c && b.gmax_u == c;
            case ExpressionType::COMPARE_NOTEQUAL:
                return b.gmax_u < c || b.gmin_u > c;
            default:
                return false;
            }
        } else {
            int64_t c = 0LL;
            switch (eff_val.type().InternalType()) {
            case PhysicalType::INT8:
                c = static_cast<int64_t>(eff_val.GetValueUnsafe<int8_t>());
                break;
            case PhysicalType::INT16:
                c = static_cast<int64_t>(eff_val.GetValueUnsafe<int16_t>());
                break;
            case PhysicalType::INT32:
                c = static_cast<int64_t>(eff_val.GetValueUnsafe<int32_t>());
                break;
            case PhysicalType::INT64:
                c = eff_val.GetValueUnsafe<int64_t>();
                break;
            default:
                return false;
            }
            switch (et) {
            case ExpressionType::COMPARE_GREATERTHANOREQUALTO:
                return b.gmin_s >= c;
            case ExpressionType::COMPARE_GREATERTHAN:
                return b.gmin_s > c;
            case ExpressionType::COMPARE_LESSTHANOREQUALTO:
                return b.gmax_s <= c;
            case ExpressionType::COMPARE_LESSTHAN:
                return b.gmax_s < c;
            case ExpressionType::COMPARE_EQUAL:
                return b.gmin_s == c && b.gmax_s == c;
            case ExpressionType::COMPARE_NOTEQUAL:
                return b.gmax_s < c || b.gmin_s > c;
            default:
                return false;
            }
        }
    };

    std::vector<const Expression *> kept_ptrs;
    kept_ptrs.reserve(flat.size());
    bool pruned_any = false;
    for (size_t i = 0u; i < flat.size(); ++i) {
        const Expression *e = flat[i];
        bool taut = false;
        const ExpressionClass cls = e->GetExpressionClass();
        if (cls == ExpressionClass::BOUND_COMPARISON) {
            const BoundComparisonExpression &cmp = e->Cast<BoundComparisonExpression>();
            if (cmp.left && cmp.right) {
                size_t slot = 0u;
                bool was_widened = false;
                if (resolve_direct_col(*cmp.left, slot, was_widened) &&
                    cmp.right->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
                    taut = is_cmp_tautology(slot, was_widened, cmp.GetExpressionType(),
                                            cmp.right->Cast<BoundConstantExpression>().value);
                } else if (resolve_direct_col(*cmp.right, slot, was_widened) &&
                           cmp.left->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
                    taut = is_cmp_tautology(
                        slot, was_widened, FlipGpuComparisonType(cmp.GetExpressionType()),
                        cmp.left->Cast<BoundConstantExpression>().value);
                }
            }
        } else if (cls == ExpressionClass::BOUND_BETWEEN) {
            const BoundBetweenExpression &bt = e->Cast<BoundBetweenExpression>();
            size_t slot = 0u;
            bool was_widened = false;
            if (bt.input && bt.lower && bt.upper &&
                resolve_direct_col(*bt.input, slot, was_widened) &&
                bt.lower->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT &&
                bt.upper->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
                const ExpressionType lo_op = bt.lower_inclusive
                                                 ? ExpressionType::COMPARE_GREATERTHANOREQUALTO
                                                 : ExpressionType::COMPARE_GREATERTHAN;
                const ExpressionType hi_op = bt.upper_inclusive
                                                 ? ExpressionType::COMPARE_LESSTHANOREQUALTO
                                                 : ExpressionType::COMPARE_LESSTHAN;
                taut = is_cmp_tautology(slot, was_widened, lo_op,
                                        bt.lower->Cast<BoundConstantExpression>().value) &&
                       is_cmp_tautology(slot, was_widened, hi_op,
                                        bt.upper->Cast<BoundConstantExpression>().value);
            }
        }
        if (taut) {
            pruned_any = true;
            continue;
        }
        kept_ptrs.push_back(e);
    }
    if (!pruned_any) {
        return;
    }
    vector<unique_ptr<Expression>> rebuilt;
    rebuilt.reserve(kept_ptrs.size());
    for (size_t i = 0u; i < kept_ptrs.size(); ++i) {
        rebuilt.push_back(kept_ptrs[i]->Copy());
    }
    preds_io = std::move(rebuilt);
}

// Collects minimal filter column specs/bindings and normalized predicate expressions from a
// StoreScan (table_filters + scan expressions + optional stacked FILTER node).
bool CollectStoreScanFilterSpecsAndPreds(const StoreScanSource &src, const TcrExecNode &scan_node,
                                         const TcrExecNode *extra_filter_or_null,
                                         const std::vector<StoreColSpec> &scan_out_specs,
                                         std::vector<StoreColSpec> &filter_specs,
                                         vector<ColumnBinding> &filter_bindings,
                                         vector<unique_ptr<Expression>> &all_preds,
                                         std::vector<uint8_t> &filter_slot_used) {
    filter_specs.clear();
    filter_bindings.clear();
    all_preds.clear();
    filter_slot_used.clear();

    const bool has_tf = (scan_node.table_filters && !scan_node.table_filters->filters.empty());
    const bool has_scan_exprs = !scan_node.expressions.empty();
    const bool has_extra_exprs =
        (extra_filter_or_null != nullptr && !extra_filter_or_null->expressions.empty());
    if (!has_tf && !has_scan_exprs && !has_extra_exprs) {
        return true;
    }

    const bool pushdown_proj = scan_node.table_function.projection_pushdown;

    // Build a minimal filter_table containing ONLY the columns referenced by predicates.
    std::unordered_map<idx_t, idx_t> scan_out_ref_to_fslot;
    std::unordered_map<idx_t, idx_t> tf_rel_to_fslot;

    auto add_filter_col = [&](const StoreColSpec &sp, const ColumnBinding &cb) -> idx_t {
        const idx_t slot = static_cast<idx_t>(filter_specs.size());
        filter_specs.push_back(sp);
        filter_bindings.push_back(cb);
        return slot;
    };

    const idx_t kDummyTableIdx = std::numeric_limits<idx_t>::max();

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

    // Prune provably redundant top-level `col IS NOT NULL` predicates (implied by another strict
    // predicate on the same physical column or proven non-null across all `.tzdb` RowGroups) so
    // single-predicate compressed string scans avoid unnecessary VM conjunction passes.
    {
        std::unordered_map<uint64_t, uint64_t> fbind_to_cidx;
        fbind_to_cidx.reserve(filter_bindings.size());
        std::vector<uint64_t> fslot_to_cidx(filter_specs.size(), 0ULL);
        std::unordered_set<uint64_t> all_valid_cidxs;
        for (size_t i = 0u; i < filter_specs.size(); ++i) {
            const uint64_t ck = static_cast<uint64_t>(filter_specs[i].cidx);
            fslot_to_cidx[i] = ck;
            if (i < filter_bindings.size()) {
                fbind_to_cidx[PackBindingKey(filter_bindings[i])] = ck;
            }
            if (src.tz && filter_specs[i].cidx < src.tz->num_cols() &&
                all_valid_cidxs.find(ck) == all_valid_cidxs.end()) {
                bool all_valid = true;
                const uint32_t nrgs = src.tz->rg_count();
                for (uint32_t rg = 0u; rg < nrgs; ++rg) {
                    const TzdbChunkDesc &cd = src.tz->chunk(filter_specs[i].cidx, rg);
                    if (cd.row_count > 0u && cd.validity_mode != TZDB_VAL_ALL_VALID) {
                        all_valid = false;
                        break;
                    }
                }
                if (all_valid) {
                    all_valid_cidxs.insert(ck);
                }
            }
        }
        PruneRedundantIsNotNullPreds(all_preds, fbind_to_cidx, fslot_to_cidx, all_valid_cidxs);
        if (src.tz && !all_preds.empty()) {
            PruneTautologicalTzdbPreds(*src.tz, filter_specs, filter_bindings, all_preds);
        }
        if (all_preds.empty()) {
            return true;
        }
    }

    // Track which `filter_specs` slots are still referenced by surviving predicates after
    // IS-NOT-NULL & ZoneMap tautology pruning so eliminated filter columns are never loaded.
    filter_slot_used.assign(filter_specs.size(), 1u);
    {
        std::unordered_map<uint64_t, size_t> fbind_to_slot;
        fbind_to_slot.reserve(filter_bindings.size());
        for (size_t i = 0u; i < filter_bindings.size() && i < filter_specs.size(); ++i) {
            fbind_to_slot[PackBindingKey(filter_bindings[i])] = i;
        }
        std::unordered_set<uint64_t> ref_binds;
        std::unordered_set<idx_t> ref_idxs;
        bool bad_refs = false;
        for (size_t i = 0u; i < all_preds.size() && !bad_refs; ++i) {
            if (all_preds[i] &&
                !CollectExprRefsRecursive(*all_preds[i], ref_binds, ref_idxs, bad_refs)) {
                bad_refs = true;
            }
        }
        if (!bad_refs) {
            std::vector<uint8_t> used(filter_specs.size(), 0u);
            bool all_mapped = true;
            for (std::unordered_set<uint64_t>::const_iterator it = ref_binds.begin();
                 it != ref_binds.end(); ++it) {
                std::unordered_map<uint64_t, size_t>::const_iterator sit = fbind_to_slot.find(*it);
                if (sit == fbind_to_slot.end() || sit->second >= used.size()) {
                    all_mapped = false;
                    break;
                }
                used[sit->second] = 1u;
            }
            for (std::unordered_set<idx_t>::const_iterator it = ref_idxs.begin();
                 all_mapped && it != ref_idxs.end(); ++it) {
                if (*it >= used.size()) {
                    all_mapped = false;
                    break;
                }
                used[*it] = 1u;
            }
            if (all_mapped) {
                filter_slot_used = std::move(used);
            }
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
    bool allow_varchar_lazy_mask = true, bool defer_select_nonzero_for_lazy_mask = false,
    TcrDeviceBuffer *bitmask_out_or_null = nullptr) {
    has_selection_out = false;
    surviving_out = src.total_rows;
    if (bitmask_out_or_null != nullptr) {
        bitmask_out_or_null->Reset();
    }

    std::vector<StoreColSpec> filter_specs;
    vector<ColumnBinding> filter_bindings;
    vector<unique_ptr<Expression>> all_preds;
    std::vector<uint8_t> filter_slot_used;
    if (!CollectStoreScanFilterSpecsAndPreds(src, scan_node, extra_filter_or_null, scan_out_specs,
                                             filter_specs, filter_bindings, all_preds,
                                             filter_slot_used)) {
        return false;
    }
    if (all_preds.empty()) {
        has_selection_out = false;
        surviving_out = src.total_rows;
        d_surv_ids_out.Reset();
        return true;
    }

    // Per-RG `.tzdb` ZoneMap pruning before loading any GPU columns: proves empty tables in O(1)
    // and clamps selective scans to ONLY surviving RowGroup row spans (row-IDs or span bitmask)!
    TcrDeviceBuffer d_zm_row_ids;
    TcrDeviceBuffer d_zm_bitmask;
    uint64_t zm_surviving_rows = 0ULL;
    bool has_zm_ids = false;
    bool has_zm_bits = false;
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
                const bool compact_span_eligible =
                    (!spans.empty() && spans.size() <= 4u &&
                     zm_pr.surviving_rows * 4ULL < src.total_rows * 3ULL);
                const bool multi_span_ids_eligible =
                    (spans.size() > 4u && zm_pr.surviving_rows * 4ULL < src.total_rows &&
                     zm_pr.surviving_rows <= 16000000ULL);
                if (spans.size() == 1u &&
                    (zm_pr.surviving_rows * 2ULL < src.total_rows ||
                     zm_pr.surviving_rows <= 16000000ULL)) {
                    d_zm_row_ids = MakeArangeI32OnGpu(static_cast<int64_t>(spans[0].first),
                                                      spans[0].second, state.device_id);
                    state.RecordKernelLaunch(1ULL);
                    zm_surviving_rows = spans[0].second;
                    has_zm_ids = true;
                } else if ((compact_span_eligible && zm_pr.surviving_rows <= 16000000ULL) ||
                           multi_span_ids_eligible) {
                    const TcrPrimitivesApiTable &papi = GetTcrPrimitivesApi();
                    if (papi.fill_spans_u32 != nullptr &&
                        spans.size() <= static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
                        std::vector<uint32_t> h_starts(spans.size());
                        std::vector<uint32_t> h_offs(spans.size());
                        std::vector<uint32_t> h_lens(spans.size());
                        uint64_t running = 0ULL;
                        for (size_t s = 0u; s < spans.size(); ++s) {
                            h_starts[s] = static_cast<uint32_t>(spans[s].first);
                            h_offs[s] = static_cast<uint32_t>(running);
                            h_lens[s] = static_cast<uint32_t>(spans[s].second);
                            running += spans[s].second;
                        }
                        if (running > 0ULL) {
                            d_zm_row_ids.Allocate(running * sizeof(uint32_t), state.device_id);
                            CheckTcrStatus(
                                papi.fill_spans_u32(&h_starts[0], &h_offs[0], &h_lens[0],
                                                    static_cast<uint32_t>(spans.size()), running,
                                                    d_zm_row_ids.As<uint32_t>(), state.device_id),
                                "TryEvalStoreScanFiltersToSelection:fill_spans_u32");
                            state.RecordKernelLaunch(1ULL);
                            zm_surviving_rows = running;
                            has_zm_ids = true;
                        }
                    } else {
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
                } else if (compact_span_eligible) {
                    d_zm_bitmask = pruner_helpers::BuildCompactSpanBitmaskOnGpu(
                        spans, src.total_rows, state.device_id);
                    zm_surviving_rows = zm_pr.surviving_rows;
                    has_zm_bits = !d_zm_bitmask.Empty();
                }
            }
        }
    }

    // Staged cold-column filter avoidance: evaluate resident or lightweight fixed filter
    // predicates first so zero or compact selective surviving sets never upload 100M-row cold
    // VARCHAR columns or cold secondary fixed columns that would trigger LRU VRAM eviction.
    if (state.forced_variant.empty() && src.total_rows >= 100000ULL &&
        src.total_rows <= static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
        const uint64_t budget_bytes = EstimateCoordinatedStoreBudgetBytes();
        const uint64_t cur_resident = GetStoreResidentBytesSafe(src);
        std::vector<uint8_t> is_deferred_cold(filter_specs.size(), 0u);
        std::vector<StoreColSpec> stage1_fspecs;
        bool has_deferred_cold_filter = false;
        bool any_resident_filter = false;
        for (size_t i = 0u; i < filter_specs.size(); ++i) {
            if (filter_slot_used[i] == 0u) {
                continue;
            }
            bool is_res = (resident_refs.find(filter_specs[i].cidx) != resident_refs.end());
            if (!is_res && src.store) {
                const tqex_gpu_store::ColKey key{
                    src.table_hash, src.total_rows, filter_specs[i].cidx, 0u};
                TqexTcrStorageKind sk = TQEX_TCR_STORAGE_FLAT;
                is_res = MapStoreLayoutToStorageKind(src.store->has_col(key),
                                                     filter_specs[i].is_varchar, sk);
            }
            if (is_res) {
                any_resident_filter = true;
                stage1_fspecs.push_back(filter_specs[i]);
            } else if (filter_specs[i].is_varchar) {
                is_deferred_cold[i] = 1u;
                has_deferred_cold_filter = true;
            } else {
                const uint64_t est_b =
                    src.tz ? EstimateTzdbFullColGpuBytes(*src.tz, filter_specs[i]) : 0ULL;
                const bool high_vram_pressure =
                    (src.tz &&
                     (IsVramTightForColdCol(cur_resident, est_b, budget_bytes) ||
                      (budget_bytes > 0ULL && cur_resident >= (budget_bytes * 3ULL) / 4ULL)));
                if (high_vram_pressure) {
                    is_deferred_cold[i] = 1u;
                    has_deferred_cold_filter = true;
                } else {
                    stage1_fspecs.push_back(filter_specs[i]);
                }
            }
        }

        if (has_deferred_cold_filter && !stage1_fspecs.empty() &&
            (!skip_select_nonzero || any_resident_filter)) {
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
            vector<unique_ptr<Expression>> stage1_preds;
            vector<unique_ptr<Expression>> stage2_rem_preds;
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
                bool touches_deferred = false;
                for (std::unordered_set<uint64_t>::const_iterator it = pbinds.begin();
                     it != pbinds.end(); ++it) {
                    std::unordered_map<uint64_t, size_t>::const_iterator sit =
                        fbind_to_slot.find(*it);
                    if (sit == fbind_to_slot.end()) {
                        split_safe = false;
                        break;
                    }
                    if (is_deferred_cold[sit->second] != 0u) {
                        touches_deferred = true;
                    }
                }
                for (std::unordered_set<idx_t>::const_iterator it = prefs.begin();
                     split_safe && it != prefs.end(); ++it) {
                    if (*it >= filter_specs.size()) {
                        split_safe = false;
                        break;
                    }
                    if (is_deferred_cold[*it] != 0u) {
                        touches_deferred = true;
                    }
                }
                if (!split_safe) {
                    break;
                }
                if (touches_deferred) {
                    stage2_rem_preds.push_back(pe->Copy());
                } else {
                    stage1_preds.push_back(pe->Copy());
                }
            }

            if (split_safe && !stage1_preds.empty() && !stage2_rem_preds.empty()) {
                for (size_t i = 0u; i < all_preds.size(); ++i) {
                    if (all_preds[i]) {
                        CheckNonBinaryCollationOrThrow(*all_preds[i]);
                    }
                }
                if (!EnsureStoreBaseColumnRefs(state, src, stage1_fspecs, resident_refs)) {
                    return false;
                }
                TcrDeviceTable stage1_tbl;
                stage1_tbl.row_count = src.total_rows;
                stage1_tbl.device_id = state.device_id;
                stage1_tbl.bindings = filter_bindings;
                stage1_tbl.columns.resize(filter_specs.size());
                for (size_t i = 0u; i < filter_specs.size(); ++i) {
                    if (filter_slot_used[i] != 0u && is_deferred_cold[i] == 0u) {
                        std::unordered_map<uint32_t, TcrDeviceColumn>::const_iterator rit =
                            resident_refs.find(filter_specs[i].cidx);
                        if (rit == resident_refs.end()) {
                            return false;
                        }
                        TcrDeviceColumn c = ShareTcrColumn(rit->second);
                        c.logical_type = filter_specs[i].logical_type;
                        stage1_tbl.columns[i] = std::move(c);
                    } else {
                        stage1_tbl.columns[i].logical_type = filter_specs[i].logical_type;
                        stage1_tbl.columns[i].dtype = filter_specs[i].dtype;
                        stage1_tbl.columns[i].row_count = src.total_rows;
                        stage1_tbl.columns[i].device_id = state.device_id;
                    }
                }

                TcrDeviceBuffer d_stage1_ids;
                uint64_t stage1_surv = 0ULL;
                bool got_stage1_ids = TryEvaluateConjunctionToRowIdsOnGpu(
                    state, stage1_tbl, stage1_preds, ExprLoweringSite::WHERE_FILTER,
                    has_zm_ids ? &d_zm_row_ids : nullptr, zm_surviving_rows, d_stage1_ids,
                    stage1_surv);
                if (!got_stage1_ids) {
                    TcrDeviceColumn fpred = EvaluateConjunctionOnGpu(
                        state, stage1_tbl, stage1_preds, ExprLoweringSite::WHERE_FILTER);
                    if (fpred.IsStoreRef()) {
                        EnsureFlatOnGpu(fpred, state.device_id);
                    }
                    d_stage1_ids.Allocate(src.total_rows * sizeof(uint32_t), state.device_id);
                    const TcrPrimitivesApiTable &papi = GetTcrPrimitivesApi();
                    CheckTcrStatus(
                        papi.select_nonzero(
                            fpred.data.As<uint8_t>(),
                            fpred.has_nulls ? fpred.valid_bits.As<uint64_t>() : nullptr,
                            src.total_rows, d_stage1_ids.As<uint32_t>(), &stage1_surv,
                            state.device_id),
                        "StoreScanStagedFilter:select_nonzero");
                    state.RecordKernelLaunch(1ULL);
                }

                if (stage1_surv == 0ULL) {
                    has_selection_out = true;
                    surviving_out = 0ULL;
                    d_surv_ids_out.Reset();
                    if (pred_out_or_null != nullptr) {
                        *pred_out_or_null = TcrDeviceColumn();
                    }
                    return true;
                }

                bool use_selective_stage2 = false;
                if (src.tz) {
                    const uint64_t post_stage1_res = GetStoreResidentBytesSafe(src);
                    for (size_t i = 0u; i < filter_specs.size(); ++i) {
                        if (is_deferred_cold[i] != 0u) {
                            uint64_t est_b = 0ULL;
                            if (ShouldSelectiveFetchColdTzdbCol(src, filter_specs[i], stage1_surv,
                                                                post_stage1_res, budget_bytes,
                                                                est_b)) {
                                use_selective_stage2 = true;
                                break;
                            }
                        }
                    }
                }

                if (use_selective_stage2) {
                    std::vector<TcrDeviceColumn> sub_filter_cols;
                    if (MaterializeSelectedStoreColsOnGpu(state, src, filter_specs,
                                                          d_stage1_ids.As<int32_t>(), stage1_surv,
                                                          resident_refs, sub_filter_cols,
                                                          &d_stage1_ids)) {
                        TcrDeviceTable sub_tbl;
                        sub_tbl.row_count = stage1_surv;
                        sub_tbl.device_id = state.device_id;
                        sub_tbl.bindings = filter_bindings;
                        sub_tbl.columns = std::move(sub_filter_cols);
                        TcrDeviceColumn vpred = EvaluateConjunctionOnGpu(
                            state, sub_tbl, stage2_rem_preds, ExprLoweringSite::WHERE_FILTER);
                        if (vpred.IsStoreRef()) {
                            EnsureFlatOnGpu(vpred, state.device_id);
                        }
                        if (vpred.dtype != TQEX_TCR_BOOL) {
                            vpred = CastColumnOnGpu(state, vpred, LogicalType::BOOLEAN);
                        }
                        TcrDeviceBuffer d_sub_ids(stage1_surv * sizeof(uint32_t), state.device_id);
                        uint64_t final_surv = 0ULL;
                        const TcrPrimitivesApiTable &papi = GetTcrPrimitivesApi();
                        CheckTcrStatus(
                            papi.select_nonzero(
                                vpred.data.As<uint8_t>(),
                                vpred.has_nulls ? vpred.valid_bits.As<uint64_t>() : nullptr,
                                stage1_surv, d_sub_ids.As<uint32_t>(), &final_surv,
                                state.device_id),
                            "StoreScanStagedRem:select_nonzero");
                        state.RecordKernelLaunch(1ULL);
                        has_selection_out = true;
                        surviving_out = final_surv;
                        if (final_surv == 0ULL) {
                            d_surv_ids_out.Reset();
                        } else if (final_surv == stage1_surv) {
                            d_surv_ids_out = std::move(d_stage1_ids);
                        } else {
                            d_surv_ids_out.Allocate(final_surv * sizeof(uint32_t),
                                                    state.device_id);
                            TqexTcrColumnView src_ids_v;
                            std::memset(&src_ids_v, 0, sizeof(src_ids_v));
                            src_ids_v.data = d_stage1_ids.Data();
                            src_ids_v.row_count = stage1_surv;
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
                                           "StoreScanStagedRem:map_ids");
                            state.RecordKernelLaunch(1ULL);
                        }
                        if (pred_out_or_null != nullptr) {
                            *pred_out_or_null = TcrDeviceColumn();
                        }
                        return true;
                    }
                }

                // Stage-1 predicates already narrowed the scan: carry d_stage1_ids forward so we
                // never re-evaluate stage-1 predicates when finishing stage-2 predicates below.
                if (stage1_surv * 2ULL < src.total_rows) {
                    d_zm_row_ids = std::move(d_stage1_ids);
                    zm_surviving_rows = stage1_surv;
                    has_zm_ids = true;
                    all_preds = std::move(stage2_rem_preds);
                }
            }
        }
    }

    // Load ONLY active filter columns into GpuColumnStore (non-filter & pruned columns untouched!).
    std::vector<StoreColSpec> active_filter_specs;
    active_filter_specs.reserve(filter_specs.size());
    for (size_t i = 0u; i < filter_specs.size(); ++i) {
        if (filter_slot_used[i] != 0u) {
            active_filter_specs.push_back(filter_specs[i]);
        }
    }
    if (!EnsureStoreBaseColumnRefs(state, src, active_filter_specs, resident_refs)) {
        return false;
    }

    TcrDeviceTable filter_table;
    filter_table.row_count = src.total_rows;
    filter_table.device_id = state.device_id;
    filter_table.bindings = filter_bindings;
    filter_table.columns.resize(filter_specs.size());
    for (size_t i = 0; i < filter_specs.size(); ++i) {
        if (filter_slot_used[i] == 0u) {
            filter_table.columns[i].logical_type = filter_specs[i].logical_type;
            filter_table.columns[i].dtype = filter_specs[i].dtype;
            filter_table.columns[i].row_count = src.total_rows;
            filter_table.columns[i].device_id = state.device_id;
            continue;
        }
        std::unordered_map<uint32_t, TcrDeviceColumn>::const_iterator rit =
            resident_refs.find(filter_specs[i].cidx);
        if (rit == resident_refs.end()) {
            return false;
        }
        TcrDeviceColumn c = ShareTcrColumn(rit->second);
        c.logical_type = filter_specs[i].logical_type;
        filter_table.columns[i] = std::move(c);
    }

    // Mixed fixed + compressed VARCHAR conjunction: evaluate fixed predicates first so when the
    // surviving fixed subset exceeds `kDirectVarcharPredMinFixedRows`, compressed VARCHAR
    // predicates run directly over resident store-refs (zero string decompression/copy) and are
    // intersected against the compact fixed row-ID list via a 1-byte/row boolean gather.
    auto emit_direct_row_ids = [&](TcrDeviceBuffer &&ids_buf, uint64_t direct_surv) -> bool {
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
                    Value::BOOLEAN(true), LogicalType::BOOLEAN, src.total_rows, state.device_id);
            }
            return true;
        }
        has_selection_out = true;
        surviving_out = direct_surv;
        d_surv_ids_out = std::move(ids_buf);
        if (pred_out_or_null != nullptr) {
            if (direct_surv > src.total_rows / 4ULL ||
                (allow_varchar_lazy_mask && direct_surv > kMaxDirectRowIdsCompactVarcharRows)) {
                TcrDeviceColumn all_true = MakeConstantColumnOnGpu(
                    Value::BOOLEAN(true), LogicalType::BOOLEAN, direct_surv, state.device_id);
                TcrDeviceColumn scattered;
                if (TryScatterBoolMaskOnGpu(all_true, d_surv_ids_out.As<uint32_t>(), direct_surv,
                                            src.total_rows, state.device_id, scattered)) {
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
    };

    // General 5-tier cost-ordered staged conjunction evaluation across fixed, VARCHAR, and mixed
    // predicates with exact bitmask popcount and selective low-cardinality subset short-circuiting.
    {
        std::vector<uint64_t> col_est_bytes(filter_specs.size(), 0ULL);
        for (size_t i = 0u; i < filter_specs.size(); ++i) {
            if (src.tz) {
                col_est_bytes[i] = EstimateTzdbFullColGpuBytes(*src.tz, filter_specs[i]);
            } else if (filter_specs[i].is_varchar) {
                col_est_bytes[i] = 1073741824ULL;
            } else {
                col_est_bytes[i] = src.total_rows * TcrDTypeElementBytes(filter_specs[i].dtype);
            }
        }
        const bool skip_final_pop = (skip_select_nonzero && bitmask_out_or_null != nullptr);
        CostOrderedConjResult co = TryEvalCostOrderedConjunctionOnGpu(
            state, filter_table, all_preds, ExprLoweringSite::WHERE_FILTER, col_est_bytes,
            has_zm_ids ? &d_zm_row_ids : nullptr, zm_surviving_rows,
            has_zm_bits ? &d_zm_bitmask : nullptr, has_zm_bits,
            has_zm_bits ? zm_surviving_rows : 0ULL, nullptr, skip_final_pop);
        if (co.handled) {
            if (co.is_row_ids) {
                return emit_direct_row_ids(std::move(co.d_row_ids), co.surviving);
            }
            if (co.has_surviving && co.surviving == 0ULL) {
                return emit_direct_row_ids(TcrDeviceBuffer(), 0ULL);
            }
            if (co.has_surviving && co.surviving == src.total_rows) {
                has_selection_out = false;
                surviving_out = src.total_rows;
                d_surv_ids_out.Reset();
                return true;
            }
            if (skip_select_nonzero && bitmask_out_or_null != nullptr) {
                has_selection_out = true;
                surviving_out = co.has_surviving ? co.surviving : src.total_rows;
                d_surv_ids_out.Reset();
                *bitmask_out_or_null = std::move(co.bitmask);
                return true;
            }
            if (skip_select_nonzero && pred_out_or_null != nullptr &&
                bitmask_out_or_null == nullptr && co.has_surviving) {
                has_selection_out = true;
                surviving_out = co.surviving;
                d_surv_ids_out.Reset();
                *pred_out_or_null = TcrDeviceColumn();
                return true;
            }
            if (defer_select_nonzero_for_lazy_mask && bitmask_out_or_null != nullptr &&
                co.has_surviving &&
                (co.surviving > src.total_rows / 4ULL ||
                 (allow_varchar_lazy_mask && co.surviving > kLazyVarcharBitmaskMinRows))) {
                has_selection_out = true;
                surviving_out = co.surviving;
                d_surv_ids_out.Reset();
                *bitmask_out_or_null = std::move(co.bitmask);
                return true;
            }
            const uint64_t alloc_rows =
                (co.has_surviving && co.surviving <= src.total_rows)
                    ? std::max<uint64_t>(1ULL, co.surviving)
                    : src.total_rows;
            d_surv_ids_out.Allocate(alloc_rows * sizeof(uint32_t), state.device_id);
            uint64_t final_surv = 0ULL;
            const TcrPrimitivesApiTable &papi = GetTcrPrimitivesApi();
            CheckTcrStatus(papi.select_nonzero(nullptr, co.bitmask.As<uint64_t>(), src.total_rows,
                                               d_surv_ids_out.As<uint32_t>(), &final_surv,
                                               state.device_id),
                           "StoreScanCostOrdered:select_nonzero");
            state.RecordKernelLaunch(1ULL);
            has_selection_out = (final_surv < src.total_rows);
            surviving_out = final_surv;
            if (bitmask_out_or_null != nullptr) {
                *bitmask_out_or_null = std::move(co.bitmask);
            }
            return true;
        }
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
            return emit_direct_row_ids(std::move(d_direct_ids), direct_surv);
        }
    }

    // Single-predicate empty-string comparison on a resident VARCHAR_NATIVE_REF column:
    // evaluate directly to a packed 1-bit/row filter bitmask via S1 Mode A (zero BOOL alloc).
    if (bitmask_out_or_null != nullptr || pred_out_or_null == nullptr) {
        TcrDeviceBuffer direct_bits;
        if (TryEvalSingleVNativeEmptyPredListToBitmask(state, filter_table, all_preds,
                                                       direct_bits)) {
            if (skip_select_nonzero && bitmask_out_or_null != nullptr) {
                has_selection_out = true;
                surviving_out = src.total_rows;
                d_surv_ids_out.Reset();
                *bitmask_out_or_null = std::move(direct_bits);
                return true;
            }
            if (defer_select_nonzero_for_lazy_mask && src.total_rows >= 262144ULL &&
                bitmask_out_or_null != nullptr) {
                uint64_t popcnt_surv = 0ULL;
                if (TryCountBitmaskSetBitsOnGpu(state, direct_bits, src.total_rows, popcnt_surv)) {
                    if (popcnt_surv == 0ULL) {
                        has_selection_out = true;
                        surviving_out = 0ULL;
                        d_surv_ids_out.Reset();
                        if (pred_out_or_null != nullptr) {
                            *pred_out_or_null = TcrDeviceColumn();
                        }
                        return true;
                    }
                    if (popcnt_surv == src.total_rows) {
                        has_selection_out = false;
                        surviving_out = src.total_rows;
                        d_surv_ids_out.Reset();
                        return true;
                    }
                    if (popcnt_surv > src.total_rows / 4ULL ||
                        (allow_varchar_lazy_mask && popcnt_surv > kLazyVarcharBitmaskMinRows)) {
                        has_selection_out = true;
                        surviving_out = popcnt_surv;
                        d_surv_ids_out.Reset();
                        *bitmask_out_or_null = std::move(direct_bits);
                        return true;
                    }
                    d_surv_ids_out.Allocate(popcnt_surv * sizeof(uint32_t), state.device_id);
                    uint64_t surviving = 0ULL;
                    const TcrPrimitivesApiTable &papi = GetTcrPrimitivesApi();
                    CheckTcrStatus(papi.select_nonzero(nullptr, direct_bits.As<uint64_t>(),
                                                       src.total_rows,
                                                       d_surv_ids_out.As<uint32_t>(), &surviving,
                                                       state.device_id),
                                   "StoreScanDirectEmptyBits:select_nonzero_packed");
                    state.RecordKernelLaunch(1ULL);
                    surviving_out = surviving;
                    has_selection_out = (surviving < src.total_rows);
                    *bitmask_out_or_null = std::move(direct_bits);
                    return true;
                }
            }
            d_surv_ids_out.Allocate(src.total_rows * sizeof(uint32_t), state.device_id);
            uint64_t surviving = 0ULL;
            const TcrPrimitivesApiTable &papi = GetTcrPrimitivesApi();
            CheckTcrStatus(papi.select_nonzero(nullptr, direct_bits.As<uint64_t>(), src.total_rows,
                                               d_surv_ids_out.As<uint32_t>(), &surviving,
                                               state.device_id),
                           "StoreScanDirectEmptyBits:select_nonzero");
            state.RecordKernelLaunch(1ULL);
            surviving_out = surviving;
            has_selection_out = (surviving < src.total_rows);
            if (surviving == 0ULL) {
                d_surv_ids_out.Reset();
            }
            if (bitmask_out_or_null != nullptr) {
                *bitmask_out_or_null = std::move(direct_bits);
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

    if (defer_select_nonzero_for_lazy_mask && src.total_rows >= 262144ULL &&
        (bitmask_out_or_null != nullptr || pred_out_or_null != nullptr)) {
        if (bitmask_out_or_null != nullptr) {
            TcrDeviceBuffer packed_bits = PackBoolColumnToBitmaskOnGpu(pred, state.device_id);
            state.RecordKernelLaunch(1ULL);
            uint64_t popcnt_surv = 0ULL;
            if (TryCountBitmaskSetBitsOnGpu(state, packed_bits, src.total_rows, popcnt_surv)) {
                if (popcnt_surv == 0ULL) {
                    has_selection_out = true;
                    surviving_out = 0ULL;
                    d_surv_ids_out.Reset();
                    if (pred_out_or_null != nullptr) {
                        *pred_out_or_null = TcrDeviceColumn();
                    }
                    return true;
                }
                if (popcnt_surv == src.total_rows) {
                    has_selection_out = false;
                    surviving_out = src.total_rows;
                    d_surv_ids_out.Reset();
                    return true;
                }
                if (popcnt_surv > src.total_rows / 4ULL ||
                    (allow_varchar_lazy_mask && popcnt_surv > kLazyVarcharBitmaskMinRows)) {
                    has_selection_out = true;
                    surviving_out = popcnt_surv;
                    d_surv_ids_out.Reset();
                    *bitmask_out_or_null = std::move(packed_bits);
                    return true;
                }
                d_surv_ids_out.Allocate(popcnt_surv * sizeof(uint32_t), state.device_id);
                uint64_t surviving = 0ULL;
                const TcrPrimitivesApiTable &papi = GetTcrPrimitivesApi();
                CheckTcrStatus(papi.select_nonzero(nullptr, packed_bits.As<uint64_t>(),
                                                   src.total_rows, d_surv_ids_out.As<uint32_t>(),
                                                   &surviving, state.device_id),
                               "StoreScanLateMat:select_nonzero_packed");
                state.RecordKernelLaunch(1ULL);
                surviving_out = surviving;
                has_selection_out = (surviving < src.total_rows);
                *bitmask_out_or_null = std::move(packed_bits);
                return true;
            }
            *bitmask_out_or_null = std::move(packed_bits);
        } else if (pred_out_or_null != nullptr) {
            uint64_t popcnt_surv = 0ULL;
            if (TryCountBoolTrueOnGpu(state, pred, popcnt_surv)) {
                if (popcnt_surv == 0ULL) {
                    has_selection_out = true;
                    surviving_out = 0ULL;
                    d_surv_ids_out.Reset();
                    *pred_out_or_null = TcrDeviceColumn();
                    return true;
                }
                if (popcnt_surv == src.total_rows) {
                    has_selection_out = false;
                    surviving_out = src.total_rows;
                    d_surv_ids_out.Reset();
                    *pred_out_or_null = std::move(pred);
                    return true;
                }
                if (popcnt_surv > src.total_rows / 4ULL ||
                    (allow_varchar_lazy_mask && popcnt_surv > kLazyVarcharBitmaskMinRows)) {
                    has_selection_out = true;
                    surviving_out = popcnt_surv;
                    d_surv_ids_out.Reset();
                    *pred_out_or_null = std::move(pred);
                    return true;
                }
            }
        }
    }

    d_surv_ids_out.Allocate(src.total_rows * sizeof(uint32_t), state.device_id);
    uint64_t surviving = 0ULL;
    const TcrPrimitivesApiTable &papi = GetTcrPrimitivesApi();
    CheckTcrStatus(
        papi.select_nonzero(pred.data.As<uint8_t>(),
                            pred.has_nulls ? pred.valid_bits.As<uint64_t>() : nullptr,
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
    // Apply the same RG-spread cost model as MaterializeSelectedStoreColsOnGpu so unclustered
    // 65..4,096-row subsets spanning many RGs over cold columns cache in GpuColumnStore instead
    // of repeatedly thrashing CPU PointBlockCache across every hot run.
    if (out_count > 64ULL && src.tz->rg_count() > 0u) {
        const uint32_t total_rgs = src.tz->rg_count();
        const std::vector<uint64_t> &rg_starts = src.tz->rg_row_starts();
        const std::vector<uint32_t> &rg_counts = src.tz->rg_row_counts();
        std::vector<uint8_t> rg_seen(static_cast<size_t>(total_rgs), 0u);
        std::vector<uint32_t> touched_rgs;
        touched_rgs.reserve(std::min<size_t>(static_cast<size_t>(total_rgs),
                                             static_cast<size_t>(out_count)));
        uint32_t cur_rg = 0u;
        uint64_t cur_lo = rg_starts[0];
        uint64_t cur_hi = cur_lo + static_cast<uint64_t>(rg_counts[0]);
        for (size_t i = 0u; i < h_row_ids.size(); ++i) {
            const uint64_t rid = static_cast<uint64_t>(h_row_ids[i]);
            if (rid < cur_lo || rid >= cur_hi) {
                if (cur_rg + 1u < total_rgs && rid >= rg_starts[cur_rg + 1u] &&
                    rid < rg_starts[cur_rg + 1u] +
                              static_cast<uint64_t>(rg_counts[cur_rg + 1u])) {
                    ++cur_rg;
                } else {
                    std::vector<uint64_t>::const_iterator it =
                        std::upper_bound(rg_starts.begin(), rg_starts.end(), rid);
                    cur_rg = (it == rg_starts.begin())
                                 ? 0u
                                 : static_cast<uint32_t>((it - rg_starts.begin()) - 1);
                }
                cur_lo = rg_starts[cur_rg];
                cur_hi = cur_lo + static_cast<uint64_t>(rg_counts[cur_rg]);
            }
            if (!rg_seen[cur_rg]) {
                rg_seen[cur_rg] = 1u;
                touched_rgs.push_back(cur_rg);
            }
        }
        const uint64_t budget_bytes = EstimateCoordinatedStoreBudgetBytes();
        const uint64_t cur_resident = GetStoreResidentBytesSafe(src);
        uint64_t total_cold_est = 0ULL;
        uint64_t total_touched_uncomp = 0ULL;
        std::unordered_set<uint32_t> seen_cold;
        for (size_t i = 0u; i < final_specs.size(); ++i) {
            const StoreColSpec &sp = final_specs[i];
            if (sp.is_row_id || !seen_cold.insert(sp.cidx).second) {
                continue;
            }
            const tqex_gpu_store::ColKey key{src.table_hash, src.total_rows, sp.cidx, 0u};
            TqexTcrStorageKind sk = TQEX_TCR_STORAGE_FLAT;
            if (src.store &&
                MapStoreLayoutToStorageKind(src.store->has_col(key), sp.is_varchar, sk)) {
                continue;
            }
            const uint64_t est_b = EstimateTzdbFullColGpuBytes(*src.tz, sp);
            total_cold_est = (est_b <= std::numeric_limits<uint64_t>::max() - total_cold_est)
                                 ? (total_cold_est + est_b)
                                 : std::numeric_limits<uint64_t>::max();
            if (touched_rgs.size() <= 32u) {
                for (size_t k = 0u; k < touched_rgs.size(); ++k) {
                    const TzdbChunkDesc &cd = src.tz->chunk(sp.cidx, touched_rgs[k]);
                    if (cd.validity_mode == TZDB_VAL_ALL_NULL ||
                        cd.inner_codec == TZDB_INNER_CONSTANT) {
                        continue;
                    }
                    total_touched_uncomp += static_cast<uint64_t>(cd.uncompressed_bytes);
                }
            }
        }
        const bool compact_clustered =
            (touched_rgs.size() <= 32u && total_touched_uncomp <= (64ULL << 20));
        if (total_cold_est > 0ULL && !compact_clustered &&
            !IsVramTightForColdCol(cur_resident, total_cold_est, budget_bytes)) {
            return false;
        }
    }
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
                                 TcrDeviceTable &out_table,
                                 bool allow_lazy_varchar_mask = true) {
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
    TcrDeviceBuffer direct_bitmask;
    if (!TryEvalStoreScanFiltersToSelection(
            state, src, scan_node, extra_filter_or_null, scan_out_specs, resident_refs, has_sel,
            d_surv_ids, surviving, any_rowid_out ? nullptr : &pred_col, false,
            allow_lazy_varchar_mask && any_varchar_out, !any_rowid_out,
            any_rowid_out ? nullptr : &direct_bitmask)) {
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
    // potentially >4 GiB of flat VARCHAR bytes, EXCEPT when selective `.tzdb` fetch is preferred
    // to avoid uploading cold secondary columns that would evict hot resident columns.
    bool prefer_selective_cold_out = false;
    if (has_sel && src.tz && surviving > 0ULL && surviving <= 65536ULL &&
        surviving * 20ULL < src.total_rows) {
        const uint64_t budget_bytes = EstimateCoordinatedStoreBudgetBytes();
        const uint64_t cur_resident = GetStoreResidentBytesSafe(src);
        for (size_t i = 0u; i < final_out_specs.size(); ++i) {
            const StoreColSpec &sp = final_out_specs[i];
            if (sp.is_row_id || resident_refs.find(sp.cidx) != resident_refs.end()) {
                continue;
            }
            const tqex_gpu_store::ColKey key{src.table_hash, src.total_rows, sp.cidx, 0u};
            TqexTcrStorageKind sk = TQEX_TCR_STORAGE_FLAT;
            if (!src.store ||
                !MapStoreLayoutToStorageKind(src.store->has_col(key), sp.is_varchar, sk)) {
                uint64_t est_b = 0ULL;
                if (ShouldSelectiveFetchColdTzdbCol(src, sp, surviving, cur_resident, budget_bytes,
                                                    est_b)) {
                    prefer_selective_cold_out = true;
                    break;
                }
            }
        }
    }
    const bool has_lazy_mask_source =
        !direct_bitmask.Empty() ||
        (pred_col.row_count == src.total_rows && pred_col.dtype == TQEX_TCR_BOOL) ||
        (!d_surv_ids.Empty() && surviving > 0ULL);
    const bool has_direct_row_ids = !d_surv_ids.Empty();
    const uint64_t varchar_lazy_min =
        has_direct_row_ids ? kMaxDirectRowIdsCompactVarcharRows : kLazyVarcharBitmaskMinRows;
    const bool allow_rowid_lazy =
        (!any_rowid_out) || (any_varchar_out && surviving > varchar_lazy_min);
    const bool keep_lazy_bitmask =
        has_sel && allow_rowid_lazy && !prefer_selective_cold_out && surviving > 0ULL &&
        has_lazy_mask_source &&
        ((src.total_rows > 4096ULL && surviving > src.total_rows / 4ULL) ||
         (allow_lazy_varchar_mask && any_varchar_out && surviving > varchar_lazy_min));

    auto emit_lazy_bitmask_table = [&]() -> bool {
        std::vector<TcrDeviceColumn> out_cols;
        if (!MaterializeSelectedStoreColsOnGpu(state, src, final_out_specs, nullptr,
                                               src.total_rows, resident_refs, out_cols)) {
            return false;
        }
        TcrDeviceBuffer lazy_bits;
        if (!direct_bitmask.Empty()) {
            lazy_bits = std::move(direct_bitmask);
        } else if (pred_col.row_count == src.total_rows && pred_col.dtype == TQEX_TCR_BOOL) {
            lazy_bits = PackBoolColumnToBitmaskOnGpu(pred_col, state.device_id);
            state.RecordKernelLaunch(1ULL);
        } else if (!d_surv_ids.Empty() && surviving > 0ULL) {
            TcrDeviceColumn all_true = MakeConstantColumnOnGpu(
                Value::BOOLEAN(true), LogicalType::BOOLEAN, surviving, state.device_id);
            TcrDeviceColumn scattered;
            if (!TryScatterBoolMaskOnGpu(all_true, d_surv_ids.As<uint32_t>(), surviving,
                                         src.total_rows, state.device_id, scattered)) {
                return false;
            }
            state.RecordKernelLaunch(1ULL);
            lazy_bits = PackBoolColumnToBitmaskOnGpu(scattered, state.device_id);
            state.RecordKernelLaunch(1ULL);
        } else {
            return false;
        }
        out_table = TcrDeviceTable();
        out_table.row_count = src.total_rows;
        out_table.device_id = state.device_id;
        out_table.bindings = final_bindings;
        out_table.columns = std::move(out_cols);
        out_table.filter_bitmask = std::move(lazy_bits);
        out_table.has_filter_bitmask = true;
        out_table.has_filter_surviving_count = true;
        out_table.filter_surviving_count = surviving;
        if (!d_surv_ids.Empty() && d_surv_ids.SizeBytes() <= kMaxCachedFilterRowIdsBytes &&
            surviving * sizeof(uint32_t) <= d_surv_ids.SizeBytes()) {
            out_table.filter_surviving_row_ids = std::move(d_surv_ids);
        }
        return true;
    };

    if (keep_lazy_bitmask) {
        return emit_lazy_bitmask_table();
    }

    if (has_sel && !keep_lazy_bitmask && d_surv_ids.Empty() && surviving > 0ULL) {
        const uint64_t alloc_rows =
            (surviving <= src.total_rows) ? surviving : src.total_rows;
        d_surv_ids.Allocate(alloc_rows * sizeof(uint32_t), state.device_id);
        const TcrPrimitivesApiTable &papi = GetTcrPrimitivesApi();
        if (!direct_bitmask.Empty()) {
            CheckTcrStatus(papi.select_nonzero(nullptr, direct_bitmask.As<uint64_t>(),
                                               src.total_rows, d_surv_ids.As<uint32_t>(),
                                               &surviving, state.device_id),
                           "TryExecuteStoreScanOrFilter:select_nonzero_bitmask");
        } else if (pred_col.row_count == src.total_rows && pred_col.dtype == TQEX_TCR_BOOL) {
            CheckTcrStatus(
                papi.select_nonzero(pred_col.data.As<uint8_t>(),
                                    pred_col.has_nulls ? pred_col.valid_bits.As<uint64_t>()
                                                       : nullptr,
                                    src.total_rows, d_surv_ids.As<uint32_t>(), &surviving,
                                    state.device_id),
                "TryExecuteStoreScanOrFilter:select_nonzero_fallback");
        } else {
            return false;
        }
        state.RecordKernelLaunch(1ULL);
        if (surviving == 0ULL) {
            const vector<LogicalType> &final_types =
                extra_filter_or_null ? extra_filter_or_null->output_types : scan_node.output_types;
            out_table = MakeEmptyTableFromSchema(final_types, final_bindings, state.device_id);
            return true;
        }
        has_sel = (surviving < src.total_rows);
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
    try {
        if (!MaterializeSelectedStoreColsOnGpu(
                state, src, final_out_specs, has_sel ? d_surv_ids.As<int32_t>() : nullptr,
                has_sel ? surviving : src.total_rows, resident_refs, out_cols,
                has_sel ? &d_surv_ids : nullptr)) {
            return false;
        }
    } catch (const OutOfRangeException &) {
        if (has_sel && !any_rowid_out && allow_lazy_varchar_mask && any_varchar_out &&
            surviving > 0ULL && emit_lazy_bitmask_table()) {
            return true;
        }
        throw;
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
                                        CapturedAggWorkTable *captured_work_out = nullptr,
                                        TcrDeviceTable *precomputed_input_or_null = nullptr);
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
            CheckTcrStatus(
                papi.select_nonzero(pred.data.As<uint8_t>(),
                                    pred.has_nulls ? pred.valid_bits.As<uint64_t>() : nullptr,
                                    table.row_count, d_ids.As<uint32_t>(), &out_n,
                                    state.device_id),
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
    // F9: Fused QUALIFY ROW_NUMBER() / RANK() / DENSE_RANK() <= K Top-K directly over
    // the WINDOW child's input without materializing wide non-surviving rows.
    if (node.children.size() == 1u && node.children[0] &&
        node.children[0]->kind == TcrExecNodeKind::WINDOW) {
        TcrDeviceTable qualify_out;
        if (TryExecuteQualifyTopKFilter(state, node, qualify_out)) {
            return qualify_out;
        }
    }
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
            out.has_filter_surviving_count = src.has_filter_surviving_count;
            out.filter_surviving_count = src.filter_surviving_count;
            out.filter_surviving_row_ids = std::move(src.filter_surviving_row_ids);
            src.has_filter_bitmask = false;
            src.has_filter_surviving_count = false;
            src.filter_surviving_count = 0ULL;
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

    // Prune provably redundant `col IS NOT NULL` conjuncts (implied by another strict predicate
    // on the same input column or proven non-null on a flat input column).
    vector<unique_ptr<Expression>> pruned_preds;
    const vector<unique_ptr<Expression>> *active_preds = &node.expressions;
    {
        std::unordered_map<uint64_t, uint64_t> in_bind_to_slot;
        in_bind_to_slot.reserve(input.bindings.size());
        std::vector<uint64_t> in_slot_to_key(input.columns.size(), 0ULL);
        std::unordered_set<uint64_t> all_valid_slots;
        for (size_t c = 0u; c < input.columns.size(); ++c) {
            in_slot_to_key[c] = static_cast<uint64_t>(c);
            if (c < input.bindings.size()) {
                in_bind_to_slot[PackBindingKey(input.bindings[c])] = static_cast<uint64_t>(c);
            }
            if (!input.columns[c].IsStoreRef() && !input.columns[c].has_nulls) {
                all_valid_slots.insert(static_cast<uint64_t>(c));
            }
        }
        pruned_preds.reserve(node.expressions.size());
        for (size_t i = 0u; i < node.expressions.size(); ++i) {
            if (node.expressions[i]) {
                pruned_preds.push_back(node.expressions[i]->Copy());
            }
        }
        PruneRedundantIsNotNullPreds(pruned_preds, in_bind_to_slot, in_slot_to_key,
                                     all_valid_slots);
        if (pruned_preds.empty()) {
            return apply_proj_map(input);
        }
        active_preds = &pruned_preds;
    }

    if (input.has_filter_bitmask) {
        for (size_t i = 0; i < active_preds->size(); ++i) {
            if ((*active_preds)[i] && ExprContainsErrorFunction(*(*active_preds)[i])) {
                EnsureCompactedOnGpu(input, state.device_id);
                break;
            }
        }
        if (input.row_count == 0ULL) {
            return MakeEmptyTableFromSchema(node.output_types, node.output_bindings,
                                            state.device_id);
        }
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

    TcrDeviceBuffer d_row_ids;
    bool have_row_ids = false;
    uint64_t surviving = 0ULL;
    const TcrPrimitivesApiTable &papi = GetTcrPrimitivesApi();
    TcrDeviceBuffer combined_bits;
    bool have_combined_bits = false;
    TcrDeviceColumn pred;
    bool handled_by_cost_ordered = false;

    {
        std::vector<uint64_t> col_est_bytes(input.columns.size(), 0ULL);
        for (size_t c = 0u; c < input.columns.size(); ++c) {
            const TcrDeviceColumn &col = input.columns[c];
            if (col.dtype == TQEX_TCR_VARCHAR) {
                col_est_bytes[c] = col.IsStoreRef()
                                       ? 1073741824ULL
                                       : (col.byte_count + col.row_count * 8ULL);
            } else {
                col_est_bytes[c] = col.row_count * TcrDTypeElementBytes(col.dtype);
            }
        }
        const bool cached_ids_ok =
            input.has_filter_bitmask && input.has_filter_surviving_count &&
            !input.filter_surviving_row_ids.Empty() &&
            input.filter_surviving_count <= input.row_count &&
            input.filter_surviving_count * sizeof(uint32_t) <=
                input.filter_surviving_row_ids.SizeBytes();
        CostOrderedConjResult co = TryEvalCostOrderedConjunctionOnGpu(
            state, input, *active_preds, ExprLoweringSite::WHERE_FILTER, col_est_bytes, nullptr,
            0ULL, input.has_filter_bitmask ? &input.filter_bitmask : nullptr,
            input.has_filter_surviving_count, input.filter_surviving_count,
            cached_ids_ok ? &input.filter_surviving_row_ids : nullptr, false);
        if (co.handled) {
            handled_by_cost_ordered = true;
            if (co.is_row_ids) {
                surviving = co.surviving;
                d_row_ids = std::move(co.d_row_ids);
                have_row_ids = true;
                if (surviving == 0ULL) {
                    return MakeEmptyTableFromSchema(node.output_types, node.output_bindings,
                                                    state.device_id);
                }
                if (surviving == input.row_count) {
                    input.has_filter_bitmask = false;
                    input.filter_bitmask.Reset();
                    input.has_filter_surviving_count = false;
                    input.filter_surviving_count = 0ULL;
                    input.filter_surviving_row_ids.Reset();
                    return apply_proj_map(input);
                }
                if ((any_store_ref && surviving > input.row_count / 4ULL) ||
                    (any_varchar_ref && surviving > kMaxDirectRowIdsCompactVarcharRows)) {
                    TcrDeviceColumn all_true = MakeConstantColumnOnGpu(
                        Value::BOOLEAN(true), LogicalType::BOOLEAN, surviving, state.device_id);
                    TcrDeviceColumn scattered;
                    if (TryScatterBoolMaskOnGpu(all_true, d_row_ids.As<uint32_t>(), surviving,
                                                input.row_count, state.device_id, scattered)) {
                        state.RecordKernelLaunch(1ULL);
                        combined_bits = PackBoolColumnToBitmaskOnGpu(scattered, state.device_id);
                        state.RecordKernelLaunch(1ULL);
                        have_combined_bits = true;
                    }
                }
            } else {
                combined_bits = std::move(co.bitmask);
                have_combined_bits = true;
                if (co.has_surviving) {
                    surviving = co.surviving;
                } else if (!TryCountBitmaskSetBitsOnGpu(state, combined_bits, input.row_count,
                                                        surviving)) {
                    d_row_ids.Allocate(input.row_count * sizeof(uint32_t), state.device_id);
                    CheckTcrStatus(papi.select_nonzero(nullptr, combined_bits.As<uint64_t>(),
                                                       input.row_count, d_row_ids.As<uint32_t>(),
                                                       &surviving, state.device_id),
                                   "ExecuteFilterNode:select_nonzero_co");
                    state.RecordKernelLaunch(1ULL);
                    have_row_ids = true;
                }
            }
        }
    }

    if (!handled_by_cost_ordered) {
        TcrDeviceBuffer direct_empty_bits;
        if (TryEvalSingleVNativeEmptyPredListToBitmask(state, input, *active_preds,
                                                       direct_empty_bits)) {
            if (input.has_filter_bitmask) {
                combined_bits = IntersectBitmasksOnGpu(input.filter_bitmask, direct_empty_bits,
                                                       input.row_count, state.device_id);
                state.RecordKernelLaunch(1ULL);
            } else {
                combined_bits = std::move(direct_empty_bits);
            }
            have_combined_bits = true;
            const bool try_popcnt_first =
                (any_store_ref || any_varchar_ref) && input.row_count >= 262144ULL;
            if (!try_popcnt_first ||
                !TryCountBitmaskSetBitsOnGpu(state, combined_bits, input.row_count, surviving)) {
                d_row_ids.Allocate(input.row_count * sizeof(uint32_t), state.device_id);
                CheckTcrStatus(papi.select_nonzero(nullptr, combined_bits.As<uint64_t>(),
                                                   input.row_count, d_row_ids.As<uint32_t>(),
                                                   &surviving, state.device_id),
                               "ExecuteFilterNode:select_nonzero_direct_empty");
                state.RecordKernelLaunch(1ULL);
                have_row_ids = true;
            }
        } else {
            if (input.has_filter_bitmask) {
                try {
                    pred = EvaluateConjunctionOnGpu(state, input, *active_preds,
                                                    ExprLoweringSite::WHERE_FILTER);
                } catch (const OutOfRangeException &) {
                    EnsureCompactedOnGpu(input, state.device_id);
                    if (input.row_count == 0ULL) {
                        return MakeEmptyTableFromSchema(node.output_types, node.output_bindings,
                                                        state.device_id);
                    }
                    pred = EvaluateConjunctionOnGpu(state, input, *active_preds,
                                                    ExprLoweringSite::WHERE_FILTER);
                } catch (const ConversionException &) {
                    EnsureCompactedOnGpu(input, state.device_id);
                    if (input.row_count == 0ULL) {
                        return MakeEmptyTableFromSchema(node.output_types, node.output_bindings,
                                                        state.device_id);
                    }
                    pred = EvaluateConjunctionOnGpu(state, input, *active_preds,
                                                    ExprLoweringSite::WHERE_FILTER);
                }
            } else {
                pred = EvaluateConjunctionOnGpu(state, input, *active_preds,
                                                ExprLoweringSite::WHERE_FILTER);
            }
            if (pred.IsStoreRef()) {
                EnsureFlatOnGpu(pred, state.device_id);
            }

            const bool try_popcnt_first =
                (any_store_ref || any_varchar_ref) && input.row_count >= 262144ULL;
            if (input.has_filter_bitmask) {
                combined_bits =
                    PackAndIntersectBoolWithBitmaskOnGpu(state, pred, input.filter_bitmask);
                have_combined_bits = true;
                if (!try_popcnt_first ||
                    !TryCountBitmaskSetBitsOnGpu(state, combined_bits, input.row_count,
                                                 surviving)) {
                    d_row_ids.Allocate(input.row_count * sizeof(uint32_t), state.device_id);
                    CheckTcrStatus(papi.select_nonzero(nullptr, combined_bits.As<uint64_t>(),
                                                       input.row_count, d_row_ids.As<uint32_t>(),
                                                       &surviving, state.device_id),
                                   "ExecuteFilterNode:select_nonzero_masked");
                    state.RecordKernelLaunch(1ULL);
                    have_row_ids = true;
                }
            } else if (try_popcnt_first) {
                combined_bits = PackBoolColumnToBitmaskOnGpu(pred, state.device_id);
                have_combined_bits = true;
                state.RecordKernelLaunch(1ULL);
                if (!TryCountBitmaskSetBitsOnGpu(state, combined_bits, input.row_count,
                                                 surviving)) {
                    d_row_ids.Allocate(input.row_count * sizeof(uint32_t), state.device_id);
                    CheckTcrStatus(papi.select_nonzero(nullptr, combined_bits.As<uint64_t>(),
                                                       input.row_count, d_row_ids.As<uint32_t>(),
                                                       &surviving, state.device_id),
                                   "ExecuteFilterNode:select_nonzero_packed");
                    state.RecordKernelLaunch(1ULL);
                    have_row_ids = true;
                }
            } else {
                d_row_ids.Allocate(input.row_count * sizeof(uint32_t), state.device_id);
                CheckTcrStatus(
                    papi.select_nonzero(pred.data.As<uint8_t>(),
                                        pred.has_nulls ? pred.valid_bits.As<uint64_t>() : nullptr,
                                        input.row_count, d_row_ids.As<uint32_t>(), &surviving,
                                        state.device_id),
                    "ExecuteFilterNode:select_nonzero");
                state.RecordKernelLaunch(1ULL);
                have_row_ids = true;
            }
        }
    }

    if (surviving == 0ULL) {
        return MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id);
    }
    if (surviving == input.row_count) {
        input.has_filter_bitmask = false;
        input.filter_bitmask.Reset();
        input.has_filter_surviving_count = false;
        input.filter_surviving_count = 0ULL;
        input.filter_surviving_row_ids.Reset();
        return apply_proj_map(input);
    }
    const bool has_mask_for_lazy =
        have_combined_bits || (pred.row_count == input.row_count && pred.dtype == TQEX_TCR_BOOL);
    const uint64_t filter_varchar_lazy_min =
        have_row_ids ? kMaxDirectRowIdsCompactVarcharRows : kLazyVarcharBitmaskMinRows;
    if (has_mask_for_lazy &&
        ((any_store_ref && surviving > input.row_count / 4ULL) ||
         (any_varchar_ref && surviving > filter_varchar_lazy_min))) {
        if (!have_combined_bits) {
            combined_bits = PackBoolColumnToBitmaskOnGpu(pred, state.device_id);
            state.RecordKernelLaunch(1ULL);
        }
        input.has_filter_bitmask = true;
        input.filter_bitmask = std::move(combined_bits);
        input.has_filter_surviving_count = true;
        input.filter_surviving_count = surviving;
        if (have_row_ids && !d_row_ids.Empty() &&
            d_row_ids.SizeBytes() <= kMaxCachedFilterRowIdsBytes &&
            surviving * sizeof(uint32_t) <= d_row_ids.SizeBytes()) {
            input.filter_surviving_row_ids = std::move(d_row_ids);
        } else {
            input.filter_surviving_row_ids.Reset();
        }
        return apply_proj_map(input);
    }

    if (!have_row_ids) {
        const uint64_t alloc_rows =
            (surviving <= input.row_count) ? std::max<uint64_t>(1ULL, surviving) : input.row_count;
        d_row_ids.Allocate(alloc_rows * sizeof(uint32_t), state.device_id);
        if (have_combined_bits) {
            CheckTcrStatus(papi.select_nonzero(nullptr, combined_bits.As<uint64_t>(),
                                               input.row_count, d_row_ids.As<uint32_t>(),
                                               &surviving, state.device_id),
                           "ExecuteFilterNode:select_nonzero_masked_compact");
        } else {
            CheckTcrStatus(
                papi.select_nonzero(pred.data.As<uint8_t>(),
                                    pred.has_nulls ? pred.valid_bits.As<uint64_t>() : nullptr,
                                    input.row_count, d_row_ids.As<uint32_t>(), &surviving,
                                    state.device_id),
                "ExecuteFilterNode:select_nonzero_compact");
        }
        state.RecordKernelLaunch(1ULL);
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
    std::unordered_map<uint64_t, idx_t> bind_to_src_col;
    bind_to_src_col.reserve(in_bindings.size());
    for (size_t i = 0u; i < in_bindings.size(); ++i) {
        bind_to_src_col[PackBindingKey(in_bindings[i])] = static_cast<idx_t>(i);
    }

    // Partition expressions into zero-copy pass-through column refs vs evaluated expressions.
    std::vector<int64_t> passthrough_src(node.expressions.size(), -1LL);
    std::vector<size_t> eval_out_slots;
    std::unordered_map<idx_t, idx_t> col_to_in_slot;
    std::vector<idx_t> used_input_cols;
    vector<unique_ptr<Expression>> rewritten;
    vector<LogicalType> eval_out_types;
    for (size_t i = 0u; i < node.expressions.size(); ++i) {
        const Expression &e = *node.expressions[i];
        const ExpressionClass cls = e.GetExpressionClass();
        bool is_passthrough = false;
        if (cls == ExpressionClass::BOUND_COLUMN_REF) {
            const BoundColumnRefExpression &cr = e.Cast<BoundColumnRefExpression>();
            if (cr.depth == 0) {
                std::unordered_map<uint64_t, idx_t>::const_iterator it =
                    bind_to_src_col.find(PackBindingKey(cr.binding));
                if (it != bind_to_src_col.end() && src_types[it->second] == out_types[i]) {
                    passthrough_src[i] = static_cast<int64_t>(it->second);
                    is_passthrough = true;
                }
            }
        } else if (cls == ExpressionClass::BOUND_REF) {
            const BoundReferenceExpression &br = e.Cast<BoundReferenceExpression>();
            if (br.index < src_types.size() && src_types[br.index] == out_types[i]) {
                passthrough_src[i] = static_cast<int64_t>(br.index);
                is_passthrough = true;
            }
        }
        if (!is_passthrough) {
            unique_ptr<Expression> cp = e.Copy();
            if (!RewriteExprForHostBatchSchema(cp, in_bindings, src_types, col_to_in_slot,
                                               used_input_cols)) {
                return false;
            }
            eval_out_slots.push_back(i);
            eval_out_types.push_back(out_types[i]);
            rewritten.push_back(std::move(cp));
        }
    }

    ColumnDataScanState scan_state;
    in_coll.InitializeScan(scan_state);
    DataChunk src_chunk;
    in_coll.InitializeScanChunk(src_chunk);

    ColumnDataAppendState append_state;
    out_collection.InitializeAppend(append_state);

    // Zero-ExpressionExecutor fast path for pure column-reference projections.
    if (rewritten.empty()) {
        DataChunk out_chunk;
        out_chunk.InitializeEmpty(out_types);
        while (in_coll.Scan(scan_state, src_chunk)) {
            for (size_t i = 0u; i < node.expressions.size(); ++i) {
                out_chunk.data[i].Reference(src_chunk.data[static_cast<idx_t>(passthrough_src[i])]);
            }
            out_chunk.SetCardinality(src_chunk.size());
            out_collection.Append(append_state, out_chunk);
        }
        return true;
    }

    vector<LogicalType> used_types;
    used_types.reserve(used_input_cols.size());
    for (size_t i = 0u; i < used_input_cols.size(); ++i) {
        used_types.push_back(src_types[used_input_cols[i]]);
    }

    ExpressionExecutor executor(state.exec_ctx.client);
    for (size_t i = 0u; i < rewritten.size(); ++i) {
        executor.AddExpression(*rewritten[i]);
    }

    DataChunk in_chunk;
    if (!used_types.empty()) {
        in_chunk.InitializeEmpty(used_types);
    }

    DataChunk eval_out_chunk;
    eval_out_chunk.Initialize(Allocator::Get(state.exec_ctx.client), eval_out_types);

    DataChunk combined_chunk;
    combined_chunk.InitializeEmpty(out_types);

    while (in_coll.Scan(scan_state, src_chunk)) {
        if (!used_types.empty()) {
            for (size_t i = 0u; i < used_input_cols.size(); ++i) {
                in_chunk.data[i].Reference(src_chunk.data[used_input_cols[i]]);
            }
        }
        in_chunk.SetCardinality(src_chunk.size());
        eval_out_chunk.Reset();
        executor.Execute(in_chunk, eval_out_chunk);
        state.stats.host_projection_rows += in_chunk.size();
        size_t epos = 0u;
        for (size_t i = 0u; i < node.expressions.size(); ++i) {
            if (passthrough_src[i] >= 0LL) {
                combined_chunk.data[i].Reference(
                    src_chunk.data[static_cast<idx_t>(passthrough_src[i])]);
            } else {
                combined_chunk.data[i].Reference(eval_out_chunk.data[epos]);
                ++epos;
            }
        }
        combined_chunk.SetCardinality(src_chunk.size());
        out_collection.Append(append_state, combined_chunk);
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
    state.stats.host_projection_rows += in_chunk.size();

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
        bool need_compact = false;
        bool has_computed_varchar = false;
        bool has_computed_fixed = false;
        for (size_t i = 0; i < node.expressions.size(); ++i) {
            if (!node.expressions[i]) {
                continue;
            }
            const Expression &e = *node.expressions[i];
            // Compact filtered-out dead rows before evaluating expressions that can throw
            // or fail-closed on invalid/non-1:1 inputs (error(), UPPER/LOWER, non-TRY CAST).
            auto expr_can_trap_dead_row = [](const Expression &root_e) -> bool {
                std::function<bool(const Expression &, int)> walk =
                    [&](const Expression &cur, int depth) -> bool {
                    if (depth > 32) return true;
                    const ExpressionClass cls = cur.GetExpressionClass();
                    if (cls == ExpressionClass::BOUND_FUNCTION) {
                        const auto &fn = cur.Cast<BoundFunctionExpression>();
                        const std::string ln = StringUtil::Lower(fn.function.name);
                        if (ln == "error") {
                            return true;
                        }
                        for (size_t k = 0u; k < fn.children.size(); ++k) {
                            if (fn.children[k] && walk(*fn.children[k], depth + 1)) return true;
                        }
                        return false;
                    }
                    if (cls == ExpressionClass::BOUND_CAST) {
                        const auto &ce = cur.Cast<BoundCastExpression>();
                        if (!ce.try_cast && ce.child &&
                            ce.child->return_type.id() == LogicalTypeId::VARCHAR &&
                            ce.return_type.id() != LogicalTypeId::VARCHAR) {
                            return true;
                        }
                        return ce.child && walk(*ce.child, depth + 1);
                    }
                    if (cls == ExpressionClass::BOUND_CASE) {
                        const auto &cse = cur.Cast<BoundCaseExpression>();
                        for (size_t k = 0u; k < cse.case_checks.size(); ++k) {
                            if ((cse.case_checks[k].when_expr &&
                                 walk(*cse.case_checks[k].when_expr, depth + 1)) ||
                                (cse.case_checks[k].then_expr &&
                                 walk(*cse.case_checks[k].then_expr, depth + 1))) {
                                return true;
                            }
                        }
                        return cse.else_expr && walk(*cse.else_expr, depth + 1);
                    }
                    if (cls == ExpressionClass::BOUND_OPERATOR) {
                        const auto &op = cur.Cast<BoundOperatorExpression>();
                        for (size_t k = 0u; k < op.children.size(); ++k) {
                            if (op.children[k] && walk(*op.children[k], depth + 1)) return true;
                        }
                        return false;
                    }
                    if (cls == ExpressionClass::BOUND_COMPARISON) {
                        const auto &cmp = cur.Cast<BoundComparisonExpression>();
                        return (cmp.left && walk(*cmp.left, depth + 1)) ||
                               (cmp.right && walk(*cmp.right, depth + 1));
                    }
                    if (cls == ExpressionClass::BOUND_CONJUNCTION) {
                        const auto &cj = cur.Cast<BoundConjunctionExpression>();
                        for (size_t k = 0u; k < cj.children.size(); ++k) {
                            if (cj.children[k] && walk(*cj.children[k], depth + 1)) return true;
                        }
                        return false;
                    }
                    return false;
                };
                return walk(root_e, 0);
            };
            if (ExprContainsErrorFunction(e) || expr_can_trap_dead_row(e)) {
                need_compact = true;
                break;
            }
            if (IsComputedVarcharExpr(e, input) || ExprHasComputedVarcharTransform(e, false)) {
                has_computed_varchar = true;
            } else {
                const ExpressionClass ecls = e.GetExpressionClass();
                bool is_direct_ref = false;
                if (ecls == ExpressionClass::BOUND_COLUMN_REF) {
                    const BoundColumnRefExpression &cr = e.Cast<BoundColumnRefExpression>();
                    idx_t col_idx = 0;
                    if (input.FindColumnByBinding(cr.binding, col_idx) &&
                        col_idx < input.columns.size() &&
                        input.columns[col_idx].logical_type == cr.return_type) {
                        is_direct_ref = true;
                    }
                } else if (ecls == ExpressionClass::BOUND_REF) {
                    const BoundReferenceExpression &br = e.Cast<BoundReferenceExpression>();
                    if (br.index < input.columns.size() &&
                        input.columns[br.index].logical_type == br.return_type) {
                        is_direct_ref = true;
                    }
                }
                if (!is_direct_ref && ecls != ExpressionClass::BOUND_CONSTANT) {
                    has_computed_fixed = true;
                }
            }
        }
        // Evaluating computed expressions over an uncompacted masked table wastes memory/compute
        // on filtered-out rows; compact first when selectivity is low (reusing cached row IDs).
        if (!need_compact && (has_computed_varchar || has_computed_fixed) &&
            input.row_count >= 262144ULL) {
            uint64_t surv = 0ULL;
            bool have_surv = false;
            if (input.has_filter_surviving_count && input.filter_surviving_count <= input.row_count) {
                surv = input.filter_surviving_count;
                have_surv = true;
            } else if (TryCountBitmaskSetBitsOnGpu(state, input.filter_bitmask, input.row_count,
                                                   surv)) {
                input.has_filter_surviving_count = true;
                input.filter_surviving_count = surv;
                have_surv = true;
            }
            if (have_surv) {
                const bool under_35pct = (surv * 100ULL < input.row_count * 35ULL);
                if (has_computed_varchar) {
                    if (surv <= 16777216ULL && under_35pct) {
                        need_compact = true;
                    }
                } else if (has_computed_fixed) {
                    bool any_varchar_col = false;
                    for (size_t c = 0u; c < input.columns.size(); ++c) {
                        if (input.columns[c].dtype == TQEX_TCR_VARCHAR) {
                            any_varchar_col = true;
                            break;
                        }
                    }
                    if (!any_varchar_col) {
                        if (under_35pct) {
                            need_compact = true;
                        }
                    } else if (surv <= kLazyVarcharBitmaskMinRows && under_35pct) {
                        need_compact = true;
                    }
                }
            }
        }
        if (need_compact) {
            EnsureCompactedOnGpu(input, state.device_id);
        }
    }

    auto eval_proj = [&]() -> TcrDeviceTable {
        TcrDeviceTable out;
        out.row_count = input.row_count;
        out.device_id = state.device_id;
        out.bindings = node.output_bindings;
        ShareFilterBitmaskMeta(input, out);
        out.columns.reserve(node.expressions.size());
        std::unordered_map<const Expression *, size_t, CseExprKeyHash, CseExprKeyEqual> cse_cache;
        cse_cache.reserve(node.expressions.size());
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
            const bool cse_ok = IsExprEligibleForCse(e);
            if (cse_ok) {
                std::unordered_map<const Expression *, size_t, CseExprKeyHash,
                                   CseExprKeyEqual>::const_iterator cit = cse_cache.find(&e);
                if (cit != cse_cache.end()) {
                    out.columns.push_back(ShareTcrColumn(out.columns[cit->second]));
                    continue;
                }
            }
            const size_t out_idx = out.columns.size();
            out.columns.push_back(
                EvaluateExprOnGpu(state, input, e, ExprLoweringSite::PROJECTION));
            if (cse_ok) {
                cse_cache[&e] = out_idx;
            }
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

namespace {

struct HostDecompressVerifySpec {
    idx_t base_col;
    bool is_string;
    bool is_unsigned;
    int64_t min_s;
    uint64_t min_u;
    uint64_t max_delta_or_len;

    HostDecompressVerifySpec()
        : base_col(0),
          is_string(false),
          is_unsigned(false),
          min_s(0LL),
          min_u(0ULL),
          max_delta_or_len(0ULL) {}
};

bool ResolveDirectColSlotInBindings(const Expression &expr,
                                    const std::unordered_map<uint64_t, idx_t> &bind_map,
                                    size_t num_cols, idx_t &slot_out) {
    const ExpressionClass cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COLUMN_REF) {
        const BoundColumnRefExpression &cr = expr.Cast<BoundColumnRefExpression>();
        if (cr.depth != 0) {
            return false;
        }
        std::unordered_map<uint64_t, idx_t>::const_iterator it =
            bind_map.find(PackBindingKey(cr.binding));
        if (it == bind_map.end()) {
            return false;
        }
        slot_out = it->second;
        return true;
    }
    if (cls == ExpressionClass::BOUND_REF) {
        const BoundReferenceExpression &br = expr.Cast<BoundReferenceExpression>();
        if (br.index >= num_cols) {
            return false;
        }
        slot_out = br.index;
        return true;
    }
    return false;
}

bool RewriteOrderExprThroughPassthroughProj(
    unique_ptr<Expression> &expr_ptr,
    const std::unordered_map<uint64_t, idx_t> &inner_bind_map,
    const TcrExecNode &inner_proj,
    const std::vector<int64_t> &inner_passthrough_base_slot,
    const vector<ColumnBinding> &base_bindings) {
    if (!expr_ptr) {
        return false;
    }
    const ExpressionClass cls = expr_ptr->GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COLUMN_REF || cls == ExpressionClass::BOUND_REF) {
        idx_t inner_slot = 0;
        if (!ResolveDirectColSlotInBindings(*expr_ptr, inner_bind_map,
                                            inner_proj.expressions.size(), inner_slot) ||
            inner_slot >= inner_passthrough_base_slot.size() ||
            inner_passthrough_base_slot[inner_slot] < 0LL) {
            return false;
        }
        const idx_t base_slot = static_cast<idx_t>(inner_passthrough_base_slot[inner_slot]);
        if (base_slot >= base_bindings.size()) {
            return false;
        }
        expr_ptr = make_uniq<BoundColumnRefExpression>(expr_ptr->return_type,
                                                       base_bindings[base_slot]);
        return true;
    }
    if (cls == ExpressionClass::BOUND_SUBQUERY || cls == ExpressionClass::BOUND_LAMBDA ||
        cls == ExpressionClass::BOUND_LAMBDA_REF || cls == ExpressionClass::BOUND_PARAMETER) {
        return false;
    }
    bool ok = true;
    ExpressionIterator::EnumerateChildren(*expr_ptr, [&](unique_ptr<Expression> &ch) {
        if (ok && ch &&
            !RewriteOrderExprThroughPassthroughProj(ch, inner_bind_map, inner_proj,
                                                    inner_passthrough_base_slot, base_bindings)) {
            ok = false;
        }
    });
    return ok;
}

bool VerifyHostCompressBounds(const ColumnDataCollection &coll,
                              const std::vector<HostDecompressVerifySpec> &specs) {
    if (specs.empty() || coll.Count() == 0u) {
        return true;
    }
    if (coll.Count() > static_cast<idx_t>(STANDARD_VECTOR_SIZE) || coll.ChunkCount() != 1u) {
        return false;
    }
    ColumnDataScanState scan_state;
    coll.InitializeScan(scan_state);
    DataChunk ch;
    coll.InitializeScanChunk(ch);
    if (!coll.Scan(scan_state, ch)) {
        return false;
    }
    ch.Flatten();
    const idx_t n = ch.size();
    for (size_t s = 0u; s < specs.size(); ++s) {
        const HostDecompressVerifySpec &sp = specs[s];
        if (sp.base_col >= ch.ColumnCount()) {
            return false;
        }
        const Vector &vec = ch.data[sp.base_col];
        const ValidityMask &vm = FlatVector::Validity(vec);
        if (sp.is_string) {
            if (vec.GetType().InternalType() != PhysicalType::VARCHAR) {
                return false;
            }
            const string_t *data = FlatVector::GetData<string_t>(vec);
            for (idx_t r = 0; r < n; ++r) {
                if (vm.RowIsValid(r) && static_cast<uint64_t>(data[r].GetSize()) >
                                            sp.max_delta_or_len) {
                    return false;
                }
            }
            continue;
        }
        const PhysicalType pt = vec.GetType().InternalType();
        if (sp.is_unsigned) {
            for (idx_t r = 0; r < n; ++r) {
                if (!vm.RowIsValid(r)) {
                    continue;
                }
                uint64_t v = 0ULL;
                switch (pt) {
                case PhysicalType::UINT8:
                    v = static_cast<uint64_t>(FlatVector::GetData<uint8_t>(vec)[r]);
                    break;
                case PhysicalType::UINT16:
                    v = static_cast<uint64_t>(FlatVector::GetData<uint16_t>(vec)[r]);
                    break;
                case PhysicalType::UINT32:
                    v = static_cast<uint64_t>(FlatVector::GetData<uint32_t>(vec)[r]);
                    break;
                case PhysicalType::UINT64:
                    v = FlatVector::GetData<uint64_t>(vec)[r];
                    break;
                default:
                    return false;
                }
                if (v < sp.min_u || (v - sp.min_u) > sp.max_delta_or_len) {
                    return false;
                }
            }
        } else {
            for (idx_t r = 0; r < n; ++r) {
                if (!vm.RowIsValid(r)) {
                    continue;
                }
                int64_t v = 0LL;
                switch (pt) {
                case PhysicalType::INT8:
                    v = static_cast<int64_t>(FlatVector::GetData<int8_t>(vec)[r]);
                    break;
                case PhysicalType::INT16:
                    v = static_cast<int64_t>(FlatVector::GetData<int16_t>(vec)[r]);
                    break;
                case PhysicalType::INT32:
                    v = static_cast<int64_t>(FlatVector::GetData<int32_t>(vec)[r]);
                    break;
                case PhysicalType::INT64:
                    v = FlatVector::GetData<int64_t>(vec)[r];
                    break;
                default:
                    return false;
                }
                if (v < sp.min_s ||
                    (static_cast<uint64_t>(v) - static_cast<uint64_t>(sp.min_s)) >
                        sp.max_delta_or_len) {
                    return false;
                }
            }
        }
    }
    return true;
}

// Bypasses redundant CompressedMaterialization `PROJECTION(decompress) -> ORDER_BY/TOP_N ->
// PROJECTION(compress)` roundtrips when the child evaluates to a tiny host-backed wide table
// (e.g. RowID SEMI-join point fetch), while reusing the evaluated child with zero duplicate work
// if the child is GPU-resident or fails exact host range verification.
bool TryExecuteHostCompressSortDecompressBypass(TcrExecRuntimeState &state,
                                                const TcrExecNode &outer_proj,
                                                TcrDeviceTable &out_table) {
    if (!state.forced_variant.empty() || outer_proj.children.size() != 1u ||
        !outer_proj.children[0] || outer_proj.expressions.size() < 16u) {
        return false;
    }
    const TcrExecNode &sort_node = *outer_proj.children[0];
    if ((sort_node.kind != TcrExecNodeKind::ORDER_BY && sort_node.kind != TcrExecNodeKind::TOP_N) ||
        !sort_node.projection_map.empty() || sort_node.children.size() != 1u ||
        !sort_node.children[0]) {
        return false;
    }
    const TcrExecNode &inner_proj = *sort_node.children[0];
    if (inner_proj.kind != TcrExecNodeKind::PROJECTION || inner_proj.children.size() != 1u ||
        !inner_proj.children[0] ||
        inner_proj.expressions.size() != inner_proj.output_bindings.size() ||
        outer_proj.expressions.size() != outer_proj.output_bindings.size() ||
        outer_proj.expressions.size() != outer_proj.output_types.size()) {
        return false;
    }

    std::unordered_map<uint64_t, idx_t> sort_bind_map;
    sort_bind_map.reserve(sort_node.output_bindings.size());
    for (size_t i = 0u; i < sort_node.output_bindings.size(); ++i) {
        sort_bind_map[PackBindingKey(sort_node.output_bindings[i])] = static_cast<idx_t>(i);
    }
    std::unordered_map<uint64_t, idx_t> inner_bind_map;
    inner_bind_map.reserve(inner_proj.output_bindings.size());
    for (size_t i = 0u; i < inner_proj.output_bindings.size(); ++i) {
        inner_bind_map[PackBindingKey(inner_proj.output_bindings[i])] = static_cast<idx_t>(i);
    }

    // Quick syntactic pre-check BEFORE executing `inner_proj.children[0]` so we only engage on
    // genuine decompress/compress wrappers.
    size_t decompress_pairs = 0u;
    for (size_t i = 0u; i < outer_proj.expressions.size(); ++i) {
        if (!outer_proj.expressions[i]) {
            return false;
        }
        const Expression &oe = *outer_proj.expressions[i];
        if (oe.GetExpressionClass() == ExpressionClass::BOUND_FUNCTION) {
            const std::string lname =
                StringUtil::Lower(oe.Cast<BoundFunctionExpression>().function.name);
            if (lname.compare(0u, 21u, "__internal_decompress") == 0) {
                ++decompress_pairs;
            } else {
                return false;
            }
        } else if (oe.GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF &&
                   oe.GetExpressionClass() != ExpressionClass::BOUND_REF) {
            return false;
        }
    }
    if (decompress_pairs < 4u) {
        return false;
    }

    // Evaluate base child ONCE; if non-host-backed or any check declines, finish normally with it.
    TcrDeviceTable base_tbl = ExecuteTcrExecNode(state, *inner_proj.children[0]);

    auto finish_standard = [&]() -> bool {
        TcrDeviceTable stage1 =
            ExecuteProjectionNodeWithInput(state, inner_proj, std::move(base_tbl));
        TcrDeviceTable stage2 = ExecuteSortOrTopNOnTable(state, sort_node, std::move(stage1));
        out_table = ExecuteProjectionNodeWithInput(state, outer_proj, std::move(stage2));
        return true;
    };

    if (!IsHostBackedTcrTable(base_tbl) ||
        base_tbl.row_count > static_cast<uint64_t>(STANDARD_VECTOR_SIZE)) {
        return finish_standard();
    }
    shared_ptr<ColumnDataCollection> base_coll = GetHostBackedCollection(state, base_tbl);
    if (!base_coll || base_coll->ColumnCount() != base_tbl.bindings.size()) {
        return finish_standard();
    }
    const vector<LogicalType> &base_types = base_coll->Types();
    std::unordered_map<uint64_t, idx_t> base_bind_map;
    base_bind_map.reserve(base_tbl.bindings.size());
    for (size_t i = 0u; i < base_tbl.bindings.size(); ++i) {
        base_bind_map[PackBindingKey(base_tbl.bindings[i])] = static_cast<idx_t>(i);
    }

    std::vector<int64_t> inner_passthrough_base_slot(inner_proj.expressions.size(), -1LL);
    for (size_t i = 0u; i < inner_proj.expressions.size(); ++i) {
        if (!inner_proj.expressions[i]) {
            return finish_standard();
        }
        idx_t bslot = 0;
        if (ResolveDirectColSlotInBindings(*inner_proj.expressions[i], base_bind_map,
                                           base_types.size(), bslot) &&
            base_types[bslot] == inner_proj.expressions[i]->return_type) {
            inner_passthrough_base_slot[i] = static_cast<int64_t>(bslot);
        }
    }

    vector<idx_t> out_pmap;
    out_pmap.reserve(outer_proj.expressions.size());
    std::vector<HostDecompressVerifySpec> verify_specs;
    verify_specs.reserve(decompress_pairs);

    for (size_t i = 0u; i < outer_proj.expressions.size(); ++i) {
        const Expression &oe = *outer_proj.expressions[i];
        CheckNonBinaryCollationOrThrow(oe);
        if (oe.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF ||
            oe.GetExpressionClass() == ExpressionClass::BOUND_REF) {
            idx_t inner_slot = 0;
            if (!ResolveDirectColSlotInBindings(oe, sort_bind_map, inner_proj.expressions.size(),
                                                inner_slot) ||
                inner_passthrough_base_slot[inner_slot] < 0LL) {
                return finish_standard();
            }
            const idx_t bslot = static_cast<idx_t>(inner_passthrough_base_slot[inner_slot]);
            if (base_types[bslot] != outer_proj.output_types[i]) {
                return finish_standard();
            }
            out_pmap.push_back(bslot);
            continue;
        }
        const BoundFunctionExpression &ofn = oe.Cast<BoundFunctionExpression>();
        const std::string olname = StringUtil::Lower(ofn.function.name);
        if (olname.compare(0u, 30u, "__internal_decompress_integral") == 0 &&
            ofn.children.size() == 2u && ofn.children[0] && ofn.children[1] &&
            ofn.children[1]->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
            idx_t inner_slot = 0;
            if (!ResolveDirectColSlotInBindings(*ofn.children[0], sort_bind_map,
                                                inner_proj.expressions.size(), inner_slot)) {
                return finish_standard();
            }
            const Expression &ie = *inner_proj.expressions[inner_slot];
            if (ie.GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) {
                return finish_standard();
            }
            const BoundFunctionExpression &ifn = ie.Cast<BoundFunctionExpression>();
            const std::string ilname = StringUtil::Lower(ifn.function.name);
            uint64_t max_u = 0ULL;
            if (ilname == "__internal_compress_integral_utinyint") {
                max_u = 255ULL;
            } else if (ilname == "__internal_compress_integral_usmallint") {
                max_u = 65535ULL;
            } else if (ilname == "__internal_compress_integral_uinteger") {
                max_u = 4294967295ULL;
            } else if (ilname == "__internal_compress_integral_ubigint") {
                max_u = std::numeric_limits<uint64_t>::max();
            } else {
                return finish_standard();
            }
            if (ifn.children.size() != 2u || !ifn.children[0] || !ifn.children[1] ||
                ifn.children[1]->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT ||
                ifn.return_type != ofn.children[0]->return_type) {
                return finish_standard();
            }
            const Value &ov = ofn.children[1]->Cast<BoundConstantExpression>().value;
            const Value &iv = ifn.children[1]->Cast<BoundConstantExpression>().value;
            if (ov.IsNull() || iv.IsNull() || ov.type() != iv.type() || ov != iv) {
                return finish_standard();
            }
            idx_t bslot = 0;
            if (!ResolveDirectColSlotInBindings(*ifn.children[0], base_bind_map, base_types.size(),
                                                bslot) ||
                base_types[bslot] != outer_proj.output_types[i] ||
                base_types[bslot] != iv.type()) {
                return finish_standard();
            }
            HostDecompressVerifySpec vs;
            vs.base_col = bslot;
            vs.is_string = false;
            const LogicalTypeId tid = base_types[bslot].id();
            vs.is_unsigned = (tid == LogicalTypeId::UTINYINT || tid == LogicalTypeId::USMALLINT ||
                              tid == LogicalTypeId::UINTEGER || tid == LogicalTypeId::UBIGINT);
            if (vs.is_unsigned) {
                vs.min_u = iv.GetValue<uint64_t>();
            } else {
                vs.min_s = iv.GetValue<int64_t>();
            }
            vs.max_delta_or_len = max_u;
            verify_specs.push_back(vs);
            out_pmap.push_back(bslot);
        } else if (olname == "__internal_decompress_string" && ofn.children.size() == 1u &&
                   ofn.children[0]) {
            idx_t inner_slot = 0;
            if (!ResolveDirectColSlotInBindings(*ofn.children[0], sort_bind_map,
                                                inner_proj.expressions.size(), inner_slot)) {
                return finish_standard();
            }
            const Expression &ie = *inner_proj.expressions[inner_slot];
            if (ie.GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) {
                return finish_standard();
            }
            const BoundFunctionExpression &ifn = ie.Cast<BoundFunctionExpression>();
            const std::string ilname = StringUtil::Lower(ifn.function.name);
            uint64_t max_len = 0ULL;
            if (ilname == "__internal_compress_string_utinyint") {
                max_len = 1ULL;
            } else if (ilname == "__internal_compress_string_usmallint") {
                max_len = 2ULL;
            } else if (ilname == "__internal_compress_string_uinteger") {
                max_len = 4ULL;
            } else if (ilname == "__internal_compress_string_ubigint") {
                max_len = 8ULL;
            } else if (ilname == "__internal_compress_string_hugeint") {
                max_len = 16ULL;
            } else {
                return finish_standard();
            }
            if (ifn.children.size() != 1u || !ifn.children[0] ||
                ifn.return_type != ofn.children[0]->return_type) {
                return finish_standard();
            }
            idx_t bslot = 0;
            if (!ResolveDirectColSlotInBindings(*ifn.children[0], base_bind_map, base_types.size(),
                                                bslot) ||
                base_types[bslot] != outer_proj.output_types[i]) {
                return finish_standard();
            }
            HostDecompressVerifySpec vs;
            vs.base_col = bslot;
            vs.is_string = true;
            vs.max_delta_or_len = max_len;
            verify_specs.push_back(vs);
            out_pmap.push_back(bslot);
        } else {
            return finish_standard();
        }
    }

    if (!VerifyHostCompressBounds(*base_coll, verify_specs)) {
        return finish_standard();
    }

    // Rewrite ORDER BY expressions directly onto base_tbl bindings and fuse projection_map.
    TcrExecNode fused_sort;
    fused_sort.kind = sort_node.kind;
    fused_sort.has_limit = sort_node.has_limit;
    fused_sort.limit_val = sort_node.limit_val;
    fused_sort.has_offset = sort_node.has_offset;
    fused_sort.offset_val = sort_node.offset_val;
    fused_sort.projection_map = std::move(out_pmap);
    fused_sort.output_types = outer_proj.output_types;
    fused_sort.output_bindings = outer_proj.output_bindings;
    fused_sort.orders.reserve(sort_node.orders.size());
    for (size_t k = 0u; k < sort_node.orders.size(); ++k) {
        if (!sort_node.orders[k].expression) {
            return finish_standard();
        }
        TcrExecOrderSpec ocopy;
        ocopy.type = sort_node.orders[k].type;
        ocopy.null_order = sort_node.orders[k].null_order;
        ocopy.expression = sort_node.orders[k].expression->Copy();
        if (!RewriteOrderExprThroughPassthroughProj(ocopy.expression, inner_bind_map, inner_proj,
                                                    inner_passthrough_base_slot,
                                                    base_tbl.bindings)) {
            return finish_standard();
        }
        fused_sort.orders.push_back(std::move(ocopy));
    }

    out_table = ExecuteSortOrTopNOnTable(state, fused_sort, std::move(base_tbl));
    return true;
}

#ifdef TQEX_PACKED_VARCHAR_130

// Updates `gathered_col.valid_bits` in-place after a conditional `GatherTcrColumn(..., true)`
// with `-1` sentinels for an empty-string (`""`) branch when the source VARCHAR column may
// contain SQL NULLs: `out_valid = gathered_valid | lit_taken_bits`, where `lit_taken_bits` is
// `~cond_bits` when `col_on_then == true` and `cond_bits` when `col_on_then == false`.
void UnionValidBitmaskForCondEmptyStrOnGpu(TcrExecRuntimeState &state,
                                           TcrDeviceColumn &gathered_col,
                                           const TcrDeviceColumn &cond_col, bool col_on_then) {
    const uint64_t n = gathered_col.row_count;
    if (n == 0ULL || !gathered_col.has_nulls || gathered_col.valid_bits.Empty()) {
        return;
    }
    const TcrPrimitivesApiTable &papi = GetTcrPrimitivesApi();
    const uint64_t words = BitmaskWordCount(n);

    TcrDeviceBuffer cond_bits = PackBoolColumnToBitmaskOnGpu(cond_col, state.device_id);
    state.RecordKernelLaunch(1ULL);

    TcrDeviceBuffer lit_bits;
    if (col_on_then) {
        lit_bits.Allocate(words * sizeof(uint64_t), state.device_id);
        TqexTcrColumnView v_in;
        std::memset(&v_in, 0, sizeof(v_in));
        v_in.valid_bits = cond_bits.As<uint64_t>();
        v_in.row_count = n;
        v_in.dtype = TQEX_TCR_U8;
        v_in.storage_kind = TQEX_TCR_STORAGE_FLAT;
        v_in.has_nulls = 1u;

        TqexTcrColumnView v_not;
        std::memset(&v_not, 0, sizeof(v_not));
        v_not.valid_bits = lit_bits.As<uint64_t>();
        v_not.row_count = n;
        v_not.dtype = TQEX_TCR_U8;
        v_not.storage_kind = TQEX_TCR_STORAGE_FLAT;
        v_not.has_nulls = 1u;

        CheckTcrStatus(papi.elementwise_where(TQEX_TCR_EW_VALIDITY_NOT, nullptr, &v_in, nullptr,
                                              0LL, 0LL, &v_not, state.device_id),
                       "FusedCondVarcharProj:VALIDITY_NOT");
        state.RecordKernelLaunch(1ULL);
    } else {
        lit_bits = std::move(cond_bits);
    }

    TcrDeviceBuffer out_valid(words * sizeof(uint64_t), state.device_id);
    TqexTcrColumnView v_gath;
    std::memset(&v_gath, 0, sizeof(v_gath));
    v_gath.valid_bits = gathered_col.valid_bits.As<uint64_t>();
    v_gath.row_count = n;
    v_gath.dtype = TQEX_TCR_U8;
    v_gath.storage_kind = TQEX_TCR_STORAGE_FLAT;
    v_gath.has_nulls = 1u;

    TqexTcrColumnView v_lit;
    std::memset(&v_lit, 0, sizeof(v_lit));
    v_lit.valid_bits = lit_bits.As<uint64_t>();
    v_lit.row_count = n;
    v_lit.dtype = TQEX_TCR_U8;
    v_lit.storage_kind = TQEX_TCR_STORAGE_FLAT;
    v_lit.has_nulls = 1u;

    TqexTcrColumnView v_out;
    std::memset(&v_out, 0, sizeof(v_out));
    v_out.valid_bits = out_valid.As<uint64_t>();
    v_out.row_count = n;
    v_out.dtype = TQEX_TCR_U8;
    v_out.storage_kind = TQEX_TCR_STORAGE_FLAT;
    v_out.has_nulls = 1u;

    CheckTcrStatus(papi.elementwise_where(TQEX_TCR_EW_VALIDITY_OR, nullptr, &v_gath, &v_lit, 0LL,
                                          0LL, &v_out, state.device_id),
                   "FusedCondVarcharProj:VALIDITY_OR");
    state.RecordKernelLaunch(1ULL);

    gathered_col.has_nulls = (v_out.has_nulls != 0u);
    if (gathered_col.has_nulls) {
        gathered_col.valid_bits = std::move(out_valid);
    } else {
        gathered_col.valid_bits.Reset();
    }
}

struct CondZeroLitVarcharCaseSpec {
    bool active;
    const Expression *when_expr;
    size_t src_slot;
    bool col_on_then;
    bool lit_is_null;

    CondZeroLitVarcharCaseSpec()
        : active(false),
          when_expr(nullptr),
          src_slot(0u),
          col_on_then(true),
          lit_is_null(false) {}
};

// Single-pass fused projection over `[FILTER]? -> SEQ_SCAN` for conditional zero-literal VARCHAR
// CASE expressions (`CASE WHEN <cond> THEN <str_col> ELSE ''|NULL END` and symmetric forms):
// skips eagerly materializing `<str_col>` across all surviving rows, evaluates `<cond>` on the
// compact surviving subset, and performs ONE conditional `GatherTcrColumn` directly from the
// zero-copy compressed store reference (eliminating inactive string decoding, a duplicate flat
// VARCHAR buffer, and two-pass microtile string copying).
bool TryExecuteFusedStoreScanProjection(TcrExecRuntimeState &state, const TcrExecNode &node,
                                        TcrDeviceTable &out_table) {
    if (!state.forced_variant.empty() || node.children.size() != 1u || !node.children[0] ||
        node.expressions.empty() || node.expressions.size() != node.output_bindings.size()) {
        return false;
    }

    const TcrExecNode *child = node.children[0].get();
    const TcrExecNode *scan_node = nullptr;
    const TcrExecNode *extra_filter = nullptr;
    if (child->kind == TcrExecNodeKind::SEQ_SCAN && child->table_function.function) {
        scan_node = child;
    } else if (child->kind == TcrExecNodeKind::FILTER && child->children.size() == 1u &&
               child->children[0] && child->children[0]->kind == TcrExecNodeKind::SEQ_SCAN &&
               child->children[0]->table_function.function) {
        extra_filter = child;
        scan_node = child->children[0].get();
    } else {
        return false;
    }

    StoreScanSource src;
    if (!TryResolveStoreScanSource(state, *scan_node, src)) {
        return false;
    }
    if (src.total_rows == 0ULL ||
        src.total_rows > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
        return false;
    }

    std::vector<StoreColSpec> scan_out_specs;
    if (!ResolveScanOutputSpecs(src, *scan_node, scan_out_specs)) {
        return false;
    }
    std::vector<StoreColSpec> final_out_specs;
    const vector<ColumnBinding> &final_bindings =
        extra_filter ? extra_filter->output_bindings : scan_node->output_bindings;
    if (extra_filter && !extra_filter->projection_map.empty()) {
        final_out_specs.reserve(extra_filter->projection_map.size());
        for (size_t i = 0u; i < extra_filter->projection_map.size(); ++i) {
            const idx_t src_i = extra_filter->projection_map[i];
            if (src_i >= scan_out_specs.size()) {
                return false;
            }
            final_out_specs.push_back(scan_out_specs[src_i]);
        }
    } else {
        final_out_specs = scan_out_specs;
    }
    if (final_out_specs.size() != final_bindings.size()) {
        return false;
    }

    std::unordered_map<uint64_t, size_t> bind_to_slot;
    bind_to_slot.reserve(final_bindings.size());
    for (size_t i = 0u; i < final_bindings.size(); ++i) {
        bind_to_slot[PackBindingKey(final_bindings[i])] = i;
    }

    auto try_zero_lit = [](const Expression *ex, bool &is_null_out) -> bool {
        if (ex == nullptr) {
            is_null_out = true;
            return true;
        }
        if (ex->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
            const Value &v = ex->Cast<BoundConstantExpression>().value;
            if (v.IsNull()) {
                is_null_out = true;
                return true;
            }
            if (v.type().id() == LogicalTypeId::VARCHAR && StringValue::Get(v).empty()) {
                is_null_out = false;
                return true;
            }
        }
        return false;
    };

    auto try_varchar_slot = [&](const Expression *ex, const LogicalType &expected_type,
                                size_t &slot_out) -> bool {
        if (ex == nullptr) {
            return false;
        }
        const ExpressionClass cls = ex->GetExpressionClass();
        if (cls == ExpressionClass::BOUND_COLUMN_REF) {
            const BoundColumnRefExpression &cr = ex->Cast<BoundColumnRefExpression>();
            if (cr.depth != 0) {
                return false;
            }
            std::unordered_map<uint64_t, size_t>::const_iterator it =
                bind_to_slot.find(PackBindingKey(cr.binding));
            if (it == bind_to_slot.end() || it->second >= final_out_specs.size()) {
                return false;
            }
            const StoreColSpec &sp = final_out_specs[it->second];
            if (!sp.is_varchar || sp.is_row_id || sp.logical_type != expected_type) {
                return false;
            }
            slot_out = it->second;
            return true;
        }
        if (cls == ExpressionClass::BOUND_REF) {
            const BoundReferenceExpression &br = ex->Cast<BoundReferenceExpression>();
            if (br.index >= final_out_specs.size()) {
                return false;
            }
            const StoreColSpec &sp = final_out_specs[br.index];
            if (!sp.is_varchar || sp.is_row_id || sp.logical_type != expected_type) {
                return false;
            }
            slot_out = static_cast<size_t>(br.index);
            return true;
        }
        return false;
    };

    std::vector<CondZeroLitVarcharCaseSpec> case_specs(node.expressions.size());
    std::vector<uint8_t> direct_needed_slot(final_out_specs.size(), 0u);
    bool any_candidate_case = false;

    auto mark_expr_slots = [&](const Expression &expr) -> bool {
        std::unordered_set<uint64_t> binds;
        std::unordered_set<idx_t> refs;
        bool bad = false;
        if (!CollectExprRefsRecursive(expr, binds, refs, bad) || bad) {
            return false;
        }
        for (std::unordered_set<uint64_t>::const_iterator it = binds.begin(); it != binds.end();
             ++it) {
            std::unordered_map<uint64_t, size_t>::const_iterator sit = bind_to_slot.find(*it);
            if (sit == bind_to_slot.end() || sit->second >= direct_needed_slot.size()) {
                return false;
            }
            direct_needed_slot[sit->second] = 1u;
        }
        for (std::unordered_set<idx_t>::const_iterator it = refs.begin(); it != refs.end(); ++it) {
            if (*it >= direct_needed_slot.size()) {
                return false;
            }
            direct_needed_slot[*it] = 1u;
        }
        return true;
    };

    for (size_t i = 0u; i < node.expressions.size(); ++i) {
        if (!node.expressions[i]) {
            return false;
        }
        const Expression &e = *node.expressions[i];
        CheckNonBinaryCollationOrThrow(e);
        if (ExprContainsErrorFunction(e)) {
            return false;
        }
        bool matched = false;
        if (e.GetExpressionClass() == ExpressionClass::BOUND_CASE &&
            e.return_type.id() == LogicalTypeId::VARCHAR) {
            const BoundCaseExpression &ce = e.Cast<BoundCaseExpression>();
            if (ce.case_checks.size() == 1u && ce.case_checks[0].when_expr &&
                ce.case_checks[0].then_expr && !ce.case_checks[0].when_expr->IsVolatile() &&
                !ce.case_checks[0].when_expr->HasSubquery()) {
                size_t vslot = 0u;
                bool lit_null = false;
                if (try_varchar_slot(ce.case_checks[0].then_expr.get(), ce.return_type, vslot) &&
                    try_zero_lit(ce.else_expr.get(), lit_null)) {
                    case_specs[i].active = true;
                    case_specs[i].when_expr = ce.case_checks[0].when_expr.get();
                    case_specs[i].src_slot = vslot;
                    case_specs[i].col_on_then = true;
                    case_specs[i].lit_is_null = lit_null;
                    matched = true;
                } else if (try_zero_lit(ce.case_checks[0].then_expr.get(), lit_null) &&
                           try_varchar_slot(ce.else_expr.get(), ce.return_type, vslot)) {
                    case_specs[i].active = true;
                    case_specs[i].when_expr = ce.case_checks[0].when_expr.get();
                    case_specs[i].src_slot = vslot;
                    case_specs[i].col_on_then = false;
                    case_specs[i].lit_is_null = lit_null;
                    matched = true;
                }
            }
        }
        if (matched) {
            if (!mark_expr_slots(*case_specs[i].when_expr)) {
                return false;
            }
            any_candidate_case = true;
        } else {
            if (!mark_expr_slots(e)) {
                return false;
            }
        }
    }

    if (!any_candidate_case) {
        return false;
    }

    // Fuse only conditional CASE columns that are NOT also required unmasked by another output.
    bool any_fused_case = false;
    for (size_t i = 0u; i < case_specs.size(); ++i) {
        if (!case_specs[i].active) {
            continue;
        }
        if (direct_needed_slot[case_specs[i].src_slot] != 0u) {
            case_specs[i].active = false;
        } else {
            any_fused_case = true;
        }
    }
    if (!any_fused_case) {
        return false;
    }

    // Step 1: Evaluate scan/filter predicates to compact surviving row IDs (no 400 MB over-alloc).
    std::unordered_map<uint32_t, TcrDeviceColumn> resident_refs;
    bool has_sel = false;
    TcrDeviceBuffer d_surv_ids;
    uint64_t surviving = src.total_rows;
    TcrDeviceBuffer direct_bitmask;
    if (!TryEvalStoreScanFiltersToSelection(state, src, *scan_node, extra_filter, scan_out_specs,
                                            resident_refs, has_sel, d_surv_ids, surviving, nullptr,
                                            false, /*allow_varchar_lazy_mask=*/false,
                                            /*defer_select_nonzero_for_lazy_mask=*/true,
                                            &direct_bitmask)) {
        return false;
    }

    if (has_sel && surviving == 0ULL) {
        out_table =
            MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id);
        return true;
    }
    if (has_sel && d_surv_ids.Empty() && surviving > 0ULL) {
        if (direct_bitmask.Empty()) {
            return false;
        }
        const uint64_t alloc_rows =
            (surviving <= src.total_rows) ? surviving : src.total_rows;
        d_surv_ids.Allocate(alloc_rows * sizeof(uint32_t), state.device_id);
        const TcrPrimitivesApiTable &papi = GetTcrPrimitivesApi();
        CheckTcrStatus(papi.select_nonzero(nullptr, direct_bitmask.As<uint64_t>(), src.total_rows,
                                           d_surv_ids.As<uint32_t>(), &surviving, state.device_id),
                       "FusedCondVarcharProj:select_nonzero");
        state.RecordKernelLaunch(1ULL);
        if (surviving == 0ULL) {
            out_table =
                MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id);
            return true;
        }
        has_sel = (surviving < src.total_rows);
    }

    const uint64_t out_rows = has_sel ? surviving : src.total_rows;

    auto finish_standard_with_sel = [&]() -> bool {
        std::vector<TcrDeviceColumn> full_cols;
        if (!MaterializeSelectedStoreColsOnGpu(
                state, src, final_out_specs, has_sel ? d_surv_ids.As<int32_t>() : nullptr, out_rows,
                resident_refs, full_cols, has_sel ? &d_surv_ids : nullptr)) {
            return false;
        }
        TcrDeviceTable full_tbl;
        full_tbl.row_count = out_rows;
        full_tbl.device_id = state.device_id;
        full_tbl.bindings = final_bindings;
        full_tbl.columns = std::move(full_cols);
        out_table = ExecuteProjectionNodeWithInput(state, node, std::move(full_tbl));
        return true;
    };

    // Step 2: Ensure every fused conditional VARCHAR column is a resident compressed store-ref
    // (deferring to selective `.tzdb` fetch with our already-computed `d_surv_ids` if cold & tiny).
    std::vector<StoreColSpec> fused_ensure_specs;
    std::unordered_set<uint32_t> fused_seen_cidx;
    const uint64_t budget_bytes = EstimateCoordinatedStoreBudgetBytes();
    const uint64_t cur_resident = GetStoreResidentBytesSafe(src);
    for (size_t i = 0u; i < case_specs.size(); ++i) {
        if (!case_specs[i].active) {
            continue;
        }
        const StoreColSpec &sp = final_out_specs[case_specs[i].src_slot];
        if (fused_seen_cidx.find(sp.cidx) != fused_seen_cidx.end()) {
            continue;
        }
        fused_seen_cidx.insert(sp.cidx);
        if (resident_refs.find(sp.cidx) != resident_refs.end()) {
            continue;
        }
        const tqex_gpu_store::ColKey key{src.table_hash, src.total_rows, sp.cidx, 0u};
        TqexTcrStorageKind sk = TQEX_TCR_STORAGE_FLAT;
        if (MapStoreLayoutToStorageKind(src.store->has_col(key), true, sk)) {
            resident_refs[sp.cidx] = MakeStoreRefColumn(
                sp.logical_type, sp.dtype, sk, src.table_hash, src.total_rows, sp.cidx, true,
                state.device_id);
        } else {
            uint64_t est_b = 0ULL;
            if (has_sel && src.tz &&
                ShouldSelectiveFetchColdTzdbCol(src, sp, out_rows, cur_resident, budget_bytes,
                                                est_b)) {
                return finish_standard_with_sel();
            }
            fused_ensure_specs.push_back(sp);
        }
    }
    if (!fused_ensure_specs.empty() &&
        !EnsureStoreBaseColumnRefs(state, src, fused_ensure_specs, resident_refs)) {
        return finish_standard_with_sel();
    }
    for (size_t i = 0u; i < case_specs.size(); ++i) {
        if (!case_specs[i].active) {
            continue;
        }
        const uint32_t cidx = final_out_specs[case_specs[i].src_slot].cidx;
        std::unordered_map<uint32_t, TcrDeviceColumn>::const_iterator rit =
            resident_refs.find(cidx);
        if (rit == resident_refs.end() || !rit->second.IsStoreRef() ||
            rit->second.dtype != TQEX_TCR_VARCHAR) {
            return finish_standard_with_sel();
        }
    }

    // Step 3: Materialize ONLY the directly-needed scan columns (skipping fused conditional cols).
    std::vector<StoreColSpec> direct_specs;
    std::vector<size_t> direct_slot_indices;
    direct_specs.reserve(final_out_specs.size());
    direct_slot_indices.reserve(final_out_specs.size());
    for (size_t s = 0u; s < final_out_specs.size(); ++s) {
        if (direct_needed_slot[s] != 0u) {
            direct_specs.push_back(final_out_specs[s]);
            direct_slot_indices.push_back(s);
        }
    }
    std::vector<TcrDeviceColumn> direct_cols;
    if (!MaterializeSelectedStoreColsOnGpu(
            state, src, direct_specs, has_sel ? d_surv_ids.As<int32_t>() : nullptr, out_rows,
            resident_refs, direct_cols, has_sel ? &d_surv_ids : nullptr)) {
        return finish_standard_with_sel();
    }

    TcrDeviceTable mat_table;
    mat_table.row_count = out_rows;
    mat_table.device_id = state.device_id;
    mat_table.bindings = final_bindings;
    mat_table.columns.resize(final_out_specs.size());
    for (size_t s = 0u; s < final_out_specs.size(); ++s) {
        mat_table.columns[s].logical_type = final_out_specs[s].logical_type;
        mat_table.columns[s].dtype = final_out_specs[s].dtype;
        mat_table.columns[s].row_count = out_rows;
        mat_table.columns[s].device_id = state.device_id;
    }
    for (size_t j = 0u; j < direct_slot_indices.size(); ++j) {
        mat_table.columns[direct_slot_indices[j]] = std::move(direct_cols[j]);
    }

    // Step 4: Evaluate projection outputs, fusing each conditional VARCHAR CASE into a single
    // conditional `GatherTcrColumn` directly over the compressed store reference.
    TcrDeviceColumn base_rids_col;
    base_rids_col.logical_type = LogicalType::INTEGER;
    base_rids_col.dtype = TQEX_TCR_I32;
    base_rids_col.row_count = out_rows;
    base_rids_col.device_id = state.device_id;
    if (has_sel) {
        base_rids_col.data = d_surv_ids.Share();
    } else {
        base_rids_col.data = MakeArangeI32OnGpu(0LL, out_rows, state.device_id);
        state.RecordKernelLaunch(1ULL);
    }

    auto is_store_col_all_valid = [&](const StoreColSpec &sp,
                                      const TcrDeviceColumn &ref_col) -> bool {
        if (!ref_col.has_nulls) {
            return true;
        }
        if (src.tz && sp.cidx < src.tz->num_cols()) {
            const uint32_t nrgs = src.tz->rg_count();
            for (uint32_t rg = 0u; rg < nrgs; ++rg) {
                const TzdbChunkDesc &cd = src.tz->chunk(sp.cidx, rg);
                if (cd.row_count > 0u &&
                    (cd.validity_mode != TZDB_VAL_ALL_VALID || cd.zone_map.null_count != 0ULL)) {
                    return false;
                }
            }
            return true;
        }
        return false;
    };

    TcrDeviceTable out;
    out.row_count = out_rows;
    out.device_id = state.device_id;
    out.bindings = node.output_bindings;
    out.columns.reserve(node.expressions.size());
    std::unordered_map<const Expression *, size_t, CseExprKeyHash, CseExprKeyEqual> cse_cache;
    cse_cache.reserve(node.expressions.size());

    for (size_t i = 0u; i < node.expressions.size(); ++i) {
        const Expression &e = *node.expressions[i];
        const bool cse_ok = IsExprEligibleForCse(e);
        if (cse_ok) {
            std::unordered_map<const Expression *, size_t, CseExprKeyHash,
                               CseExprKeyEqual>::const_iterator cit = cse_cache.find(&e);
            if (cit != cse_cache.end()) {
                out.columns.push_back(ShareTcrColumn(out.columns[cit->second]));
                continue;
            }
        }
        if (case_specs[i].active) {
            const CondZeroLitVarcharCaseSpec &fc = case_specs[i];
            TcrDeviceColumn cond =
                EvaluateExprOnGpu(state, mat_table, *fc.when_expr, ExprLoweringSite::PROJECTION);
            if (cond.IsStoreRef()) {
                EnsureFlatOnGpu(cond, state.device_id);
            }
            if (cond.dtype != TQEX_TCR_BOOL) {
                cond = CastColumnOnGpu(state, cond, LogicalType::BOOLEAN);
            }

            TqexExprProgramDesc idx_prog;
            std::memset(&idx_prog, 0, sizeof(idx_prog));
            idx_prog.num_instructions = 4u;
            idx_prog.output_reg = 3u;
            idx_prog.output_dtype = TQEX_TCR_I32;
            idx_prog.num_inputs = 2u;
            idx_prog.max_live_regs = 4u;

            idx_prog.instructions[0].opcode = TQEX_EOP_COLUMN;
            idx_prog.instructions[0].dst_reg = 0u;
            idx_prog.instructions[0].src0_reg = 0u;
            idx_prog.instructions[0].result_type = TQEX_TCR_I32;

            idx_prog.instructions[1].opcode = TQEX_EOP_COLUMN;
            idx_prog.instructions[1].dst_reg = 1u;
            idx_prog.instructions[1].src0_reg = 1u;
            idx_prog.instructions[1].result_type = TQEX_TCR_BOOL;

            idx_prog.instructions[2].opcode = TQEX_EOP_CONSTANT;
            idx_prog.instructions[2].dst_reg = 2u;
            idx_prog.instructions[2].result_type = TQEX_TCR_I32;
            idx_prog.instructions[2].imm_i64 = -1LL;

            idx_prog.instructions[3].opcode = TQEX_EOP_CASE_WHEN;
            idx_prog.instructions[3].dst_reg = 3u;
            idx_prog.instructions[3].src0_reg = 1u;
            idx_prog.instructions[3].src1_reg = fc.col_on_then ? 0u : 2u;
            idx_prog.instructions[3].src2_reg = fc.col_on_then ? 2u : 0u;
            idx_prog.instructions[3].result_type = TQEX_TCR_I32;

            std::vector<const TcrDeviceColumn *> idx_ins;
            idx_ins.reserve(2u);
            idx_ins.push_back(&base_rids_col);
            idx_ins.push_back(&cond);
            TcrDeviceColumn gather_idx =
                RunCompiledProgramOnGpu(state, idx_prog, idx_ins, LogicalType::INTEGER);

            const StoreColSpec &src_sp = final_out_specs[fc.src_slot];
            const TcrDeviceColumn &store_ref = resident_refs[src_sp.cidx];
            TcrDeviceColumn res = GatherTcrColumn(store_ref, gather_idx.data.As<int32_t>(),
                                                  out_rows, /*allow_null_sentinel=*/true,
                                                  state.device_id);
            state.RecordKernelLaunch(1ULL);
            res.logical_type = e.return_type;
            if (!fc.lit_is_null) {
                if (res.IsIndexedStoreRef()) {
                    EnsureFlatOnGpu(res, state.device_id);
                }
                if (is_store_col_all_valid(src_sp, store_ref)) {
                    res.has_nulls = false;
                    res.valid_bits.Reset();
                } else if (res.has_nulls && !res.valid_bits.Empty()) {
                    UnionValidBitmaskForCondEmptyStrOnGpu(state, res, cond, fc.col_on_then);
                }
            }
            const size_t out_idx = out.columns.size();
            out.columns.push_back(std::move(res));
            if (cse_ok) {
                cse_cache[&e] = out_idx;
            }
            continue;
        }

        const ExpressionClass ecls = e.GetExpressionClass();
        if (ecls == ExpressionClass::BOUND_COLUMN_REF) {
            const BoundColumnRefExpression &cr = e.Cast<BoundColumnRefExpression>();
            idx_t col_idx = 0;
            if (mat_table.FindColumnByBinding(cr.binding, col_idx) &&
                col_idx < mat_table.columns.size() &&
                mat_table.columns[col_idx].logical_type == cr.return_type) {
                TcrDeviceColumn shared = ShareTcrColumn(mat_table.columns[col_idx]);
                shared.logical_type = cr.return_type;
                const size_t out_idx = out.columns.size();
                out.columns.push_back(std::move(shared));
                if (cse_ok) {
                    cse_cache[&e] = out_idx;
                }
                continue;
            }
        } else if (ecls == ExpressionClass::BOUND_REF) {
            const BoundReferenceExpression &br = e.Cast<BoundReferenceExpression>();
            if (br.index < mat_table.columns.size() &&
                mat_table.columns[br.index].logical_type == br.return_type) {
                TcrDeviceColumn shared = ShareTcrColumn(mat_table.columns[br.index]);
                shared.logical_type = br.return_type;
                const size_t out_idx = out.columns.size();
                out.columns.push_back(std::move(shared));
                if (cse_ok) {
                    cse_cache[&e] = out_idx;
                }
                continue;
            }
        }
        const size_t out_idx = out.columns.size();
        out.columns.push_back(
            EvaluateExprOnGpu(state, mat_table, e, ExprLoweringSite::PROJECTION));
        if (cse_ok) {
            cse_cache[&e] = out_idx;
        }
    }
    out_table = std::move(out);
    return true;
}

#endif // TQEX_PACKED_VARCHAR_130

} // namespace

TcrDeviceTable ExecuteProjectionNode(TcrExecRuntimeState &state, const TcrExecNode &node) {
    if (node.is_scalar_subquery_error_guard) {
        TcrDeviceTable guard_out;
        if (TryExecuteScalarSubqueryErrorGuardProjection(state, node, guard_out)) {
            return guard_out;
        }
    }
    TcrDeviceTable bypassed;
    if (TryExecuteHostCompressSortDecompressBypass(state, node, bypassed)) {
        return bypassed;
    }
#ifdef TQEX_PACKED_VARCHAR_130
    {
        TcrDeviceTable fused_proj;
        if (TryExecuteFusedStoreScanProjection(state, node, fused_proj)) {
            return fused_proj;
        }
    }
    // When a PROJECTION computes a non-passthrough VARCHAR expression (e.g. CASE WHEN) or an
    // error-raising expression directly over a filtered store scan, suppress lazy VARCHAR bitmask
    // emission so the scan compacts surviving rows once instead of scattering/packing/recompacting.
    if (node.children.size() == 1u && node.children[0]) {
        bool proj_prefers_compacted = false;
        for (size_t i = 0u; i < node.expressions.size(); ++i) {
            if (!node.expressions[i]) {
                continue;
            }
            const Expression &e = *node.expressions[i];
            if (ExprContainsErrorFunction(e)) {
                proj_prefers_compacted = true;
                break;
            }
            const ExpressionClass ecls = e.GetExpressionClass();
            if (e.return_type.id() == LogicalTypeId::VARCHAR &&
                ecls != ExpressionClass::BOUND_COLUMN_REF &&
                ecls != ExpressionClass::BOUND_REF) {
                proj_prefers_compacted = true;
                break;
            }
        }
        if (proj_prefers_compacted) {
            const TcrExecNode *child = node.children[0].get();
            TcrDeviceTable store_in;
            bool got_store = false;
            if (child->kind == TcrExecNodeKind::SEQ_SCAN && child->table_function.function) {
                got_store = TryExecuteStoreScanOrFilter(state, *child, nullptr, store_in,
                                                        /*allow_lazy_varchar_mask=*/false);
            } else if (child->kind == TcrExecNodeKind::FILTER && child->children.size() == 1u &&
                       child->children[0] &&
                       child->children[0]->kind == TcrExecNodeKind::SEQ_SCAN &&
                       child->children[0]->table_function.function) {
                got_store = TryExecuteStoreScanOrFilter(state, *child->children[0], child,
                                                        store_in,
                                                        /*allow_lazy_varchar_mask=*/false);
            }
            if (got_store) {
                return ExecuteProjectionNodeWithInput(state, node, std::move(store_in));
            }
        }
    }
#endif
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
    if (tf.filter_type == TableFilterType::OPTIONAL_FILTER ||
        tf.filter_type == TableFilterType::DYNAMIC_FILTER) {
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

    // Under selective filters on `.tzdb`, avoid eagerly uploading cold secondary aggregate columns
    // when VRAM is tight — defer to staged ZoneMap filter + selective `.tzdb` fetch instead.
    if (tz_direct && !ma_filters.empty() && !base_cols.empty()) {
        std::unordered_set<uint32_t> filter_cids;
        for (size_t fi = 0u; fi < ma_filters.size(); ++fi) {
            filter_cids.insert(ma_filters[fi].col_id);
        }
        const uint64_t budget_bytes = EstimateCoordinatedStoreBudgetBytes();
        uint64_t cur_resident = 0ULL;
        if (store->get_storage_stats != nullptr) {
            tqex_gpu_store::TqexGpuStorageStats st;
            std::memset(&st, 0, sizeof(st));
            if (store->get_storage_stats(&st) == 0) {
                cur_resident = st.resident_bytes;
            }
        } else if (store->resident_bytes != nullptr) {
            cur_resident = store->resident_bytes();
        }
        uint64_t total_cold_bytes = 0ULL;
        bool has_cold_secondary = false;
        for (size_t bi = 0u; bi < base_cols.size(); ++bi) {
            const uint32_t bcid = base_cols[bi].col.cidx;
            const tqex_gpu_store::ColKey ck{th, total_rows, bcid, 0u};
            TqexTcrStorageKind sk = TQEX_TCR_STORAGE_FLAT;
            if (MapStoreLayoutToStorageKind(store->has_col(ck), false, sk)) {
                continue;
            }
            if (filter_cids.find(bcid) == filter_cids.end()) {
                has_cold_secondary = true;
            }
            StoreColSpec sp;
            sp.cidx = bcid;
            sp.is_row_id = false;
            sp.is_varchar = false;
            const uint64_t est_b = EstimateTzdbFullColGpuBytes(*tz_direct, sp);
            if (est_b <= std::numeric_limits<uint64_t>::max() - total_cold_bytes) {
                total_cold_bytes += est_b;
            } else {
                total_cold_bytes = std::numeric_limits<uint64_t>::max();
            }
        }
        if (has_cold_secondary &&
            (IsVramTightForColdCol(cur_resident, total_cold_bytes, budget_bytes) ||
             (budget_bytes > 0ULL && cur_resident >= (budget_bytes * 3ULL) / 4ULL))) {
            return false;
        }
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
                if (rit != s1_refs.end() && rit->second.IsDirectStoreRef() &&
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
    TcrDeviceBuffer direct_bitmask;
    if (!TryEvalStoreScanFiltersToSelection(state, src, *scan_node, mid_filter, scan_out_specs,
                                            resident_refs, has_sel, d_surv_ids, surviving,
                                            &pred_col, /*skip_select_nonzero=*/true,
                                            /*allow_varchar_lazy_mask=*/false,
                                            /*defer_select_nonzero_for_lazy_mask=*/false,
                                            &direct_bitmask)) {
        return false;
    }

    uint64_t matched = src.total_rows;
    if (has_sel) {
        if (!direct_bitmask.Empty()) {
            if (!TryCountBitmaskSetBitsOnGpu(state, direct_bitmask, src.total_rows, matched)) {
                return false;
            }
        } else if (pred_col.row_count == 0ULL) {
            // Exact surviving count already computed by ZoneMap pruning or direct row-ID cascade.
            matched = surviving;
        } else {
            if (pred_col.dtype != TQEX_TCR_BOOL || pred_col.row_count != src.total_rows) {
                return false;
            }
            if (!TryCountBoolTrueOnGpu(state, pred_col, matched)) {
                return false;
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

    // Refine 1..2-key estimates using `.tzdb` ZoneMap distinct_count, integer range span,
    // integral compression width caps, and DATE_TRUNC bucket bounds.
    if ((agg_node.groups.size() == 1u || agg_node.groups.size() == 2u) &&
        !agg_node.children.empty() && agg_node.children[0]) {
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
                auto peel_ndv_wrapper = [](const Expression *e, uint64_t &compress_cap_out,
                                           uint64_t &trunc_div_out) -> const Expression * {
                    while (e != nullptr &&
                           e->GetExpressionClass() == ExpressionClass::BOUND_FUNCTION) {
                        const BoundFunctionExpression &fn = e->Cast<BoundFunctionExpression>();
                        const std::string lname = StringUtil::Lower(fn.function.name);
                        if ((lname == "__internal_compress_integral_utinyint" ||
                             lname == "__internal_compress_integral_usmallint" ||
                             lname == "__internal_compress_integral_uinteger" ||
                             lname == "__internal_compress_integral_ubigint") &&
                            fn.children.size() == 2u && fn.children[0]) {
                            if (lname == "__internal_compress_integral_utinyint") {
                                compress_cap_out = (compress_cap_out == 0ULL)
                                                       ? 257ULL
                                                       : std::min<uint64_t>(compress_cap_out, 257ULL);
                            } else if (lname == "__internal_compress_integral_usmallint") {
                                compress_cap_out =
                                    (compress_cap_out == 0ULL)
                                        ? 65537ULL
                                        : std::min<uint64_t>(compress_cap_out, 65537ULL);
                            }
                            e = fn.children[0].get();
                            continue;
                        }
                        if (lname == "date_trunc" && fn.children.size() == 2u && fn.children[0] &&
                            fn.children[1] &&
                            fn.children[0]->GetExpressionClass() ==
                                ExpressionClass::BOUND_CONSTANT) {
                            const Value &uv = fn.children[0]->Cast<BoundConstantExpression>().value;
                            if (!uv.IsNull() && uv.type().id() == LogicalTypeId::VARCHAR) {
                                const std::string unit = StringUtil::Lower(StringValue::Get(uv));
                                const LogicalTypeId tid = fn.children[1]->return_type.id();
                                uint64_t div_u = 0ULL;
                                if (tid == LogicalTypeId::TIMESTAMP ||
                                    tid == LogicalTypeId::TIMESTAMP_TZ) {
                                    if (unit == "second" || unit == "seconds" || unit == "s") {
                                        div_u = 1000000ULL;
                                    } else if (unit == "minute" || unit == "minutes" ||
                                               unit == "min") {
                                        div_u = 60000000ULL;
                                    } else if (unit == "hour" || unit == "hours" || unit == "h") {
                                        div_u = 3600000000ULL;
                                    } else if (unit == "day" || unit == "days" || unit == "d") {
                                        div_u = 86400000000ULL;
                                    } else if (unit == "week" || unit == "weeks") {
                                        div_u = 604800000000ULL;
                                    } else if (unit == "month" || unit == "months") {
                                        div_u = 2419200000000ULL;
                                    } else if (unit == "year" || unit == "years") {
                                        div_u = 31536000000000ULL;
                                    }
                                } else if (tid == LogicalTypeId::DATE) {
                                    if (unit == "day" || unit == "days" || unit == "d") {
                                        div_u = 1ULL;
                                    } else if (unit == "week" || unit == "weeks") {
                                        div_u = 7ULL;
                                    } else if (unit == "month" || unit == "months") {
                                        div_u = 28ULL;
                                    } else if (unit == "year" || unit == "years") {
                                        div_u = 365ULL;
                                    }
                                }
                                if (div_u > 0ULL) {
                                    trunc_div_out = std::max<uint64_t>(trunc_div_out, div_u);
                                    e = fn.children[1].get();
                                    continue;
                                }
                            }
                        }
                        break;
                    }
                    return e;
                };

                auto estimate_single_key = [&](const Expression *orig_key, uint64_t &zm_est_out,
                                               uint64_t &strict_upper_out) {
                    zm_est_out = 0ULL;
                    strict_upper_out = 0ULL;
                    uint64_t compress_cap = 0ULL;
                    uint64_t trunc_div = 0ULL;
                    const Expression *key_expr = peel_ndv_wrapper(orig_key, compress_cap, trunc_div);
                    for (size_t p = 0; p < proj_chain.size() && key_expr != nullptr; ++p) {
                        if (key_expr->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) {
                            key_expr = nullptr;
                            break;
                        }
                        const BoundColumnRefExpression &cr =
                            key_expr->Cast<BoundColumnRefExpression>();
                        const TcrExecNode *pn = proj_chain[p];
                        const Expression *next_e = nullptr;
                        for (size_t i = 0;
                             i < pn->output_bindings.size() && i < pn->expressions.size(); ++i) {
                            if (pn->output_bindings[i] == cr.binding) {
                                next_e = pn->expressions[i].get();
                                break;
                            }
                        }
                        key_expr = peel_ndv_wrapper(next_e, compress_cap, trunc_div);
                    }
                    if (compress_cap > 0ULL) {
                        strict_upper_out = compress_cap;
                    }
                    if (!key_expr ||
                        key_expr->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) {
                        return;
                    }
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
                    if (cidx >= tz->num_cols()) {
                        return;
                    }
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
                            zm_est = std::max<uint64_t>(est, max_rg_ndv * 2ULL);
                        }
                        zm_est_out = std::min<uint64_t>(input_row_count, zm_est);
                    }
                    if (all_have_mm && gmin <= gmax) {
                        const uint64_t span =
                            static_cast<uint64_t>(gmax) - static_cast<uint64_t>(gmin);
                        if (trunc_div > 0ULL) {
                            const uint64_t buckets = (span / trunc_div) + 3ULL;
                            strict_upper_out = (strict_upper_out == 0ULL)
                                                   ? buckets
                                                   : std::min<uint64_t>(strict_upper_out, buckets);
                        } else if (span < std::numeric_limits<uint64_t>::max() - 2ULL) {
                            const uint64_t upper = span + 2ULL; // +1 inclusive, +1 for NULL
                            strict_upper_out = (strict_upper_out == 0ULL)
                                                   ? upper
                                                   : std::min<uint64_t>(strict_upper_out, upper);
                        }
                    }
                };

                if (agg_node.groups.size() == 1u && agg_node.groups[0]) {
                    uint64_t zm_est = 0ULL;
                    uint64_t upper = 0ULL;
                    estimate_single_key(agg_node.groups[0].get(), zm_est, upper);
                    if (zm_est > 0ULL) {
                        est = std::max<uint64_t>(est, zm_est);
                    }
                    if (upper > 0ULL && (est == 0ULL || upper < est)) {
                        est = std::min<uint64_t>(input_row_count, upper);
                    }
                } else if (agg_node.groups.size() == 2u && agg_node.groups[0] &&
                           agg_node.groups[1]) {
                    uint64_t zm0 = 0ULL, up0 = 0ULL, zm1 = 0ULL, up1 = 0ULL;
                    estimate_single_key(agg_node.groups[0].get(), zm0, up0);
                    estimate_single_key(agg_node.groups[1].get(), zm1, up1);
                    if (up0 > 0ULL && up1 > 0ULL &&
                        up0 <= std::numeric_limits<uint64_t>::max() / up1) {
                        const uint64_t prod = up0 * up1;
                        if (est == 0ULL || prod < est) {
                            est = std::min<uint64_t>(input_row_count, prod);
                        }
                    }
                }
            }
        }
    }
    return est;
}

namespace {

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
            } else if (lname == "sum" || lname == "sum_no_overflow") {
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
            } else if (lname == "min") {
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
    if (!base_col.IsDirectStoreRef() || base_col.storage_kind != TQEX_TCR_STORAGE_VARCHAR_NATIVE_REF ||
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
        const TqexTcrTableDesc out_desc = BuildSortOrKeyTableDescFlexSafe(out, state.device_id, out_views);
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
    if (rit == refs.end() || !rit->second.IsDirectStoreRef() || rit->second.storage_kind != TQEX_TCR_STORAGE_VARCHAR_NATIVE_REF) {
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
            const TqexTcrTableDesc out_desc = BuildSortOrKeyTableDescFlexSafe(out, state.device_id, out_views);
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
    // Empty input selects no physical implementation. In particular it
    // cannot count as proof that a forced kernel ran.
    if (!state.forced_variant.empty()) return;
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

// ============================================================================
// F1/F2 Inline E3 Bytecode Filter / Key / Aggregate-Input Fusion
// ============================================================================

bool IsInlineE3Fixed64DType(TqexTcrDType dt) {
    return dt == TQEX_TCR_I8 || dt == TQEX_TCR_I16 || dt == TQEX_TCR_I32 || dt == TQEX_TCR_I64 ||
           dt == TQEX_TCR_U8 || dt == TQEX_TCR_U16 || dt == TQEX_TCR_U32 || dt == TQEX_TCR_U64 ||
           dt == TQEX_TCR_F32 || dt == TQEX_TCR_F64 || dt == TQEX_TCR_BOOL;
}

bool IsInlineE3ExprSafe(const Expression &expr) {
    if (expr.IsVolatile() || expr.HasSubquery() || ExprContainsErrorFunction(expr)) {
        return false;
    }
    CheckNonBinaryCollationOrThrow(expr);
    if (!ResolveTcrType(expr.return_type).InlineFixed64()) return false;
    switch (expr.GetExpressionClass()) {
    case ExpressionClass::BOUND_COLUMN_REF:
    case ExpressionClass::BOUND_REF:
    case ExpressionClass::BOUND_CONSTANT:
        return true;
    case ExpressionClass::BOUND_CAST: {
        const BoundCastExpression &ce = expr.Cast<BoundCastExpression>();
        return ce.child && IsInlineGpuCast(ce.child->return_type, ce.return_type) &&
               IsInlineE3ExprSafe(*ce.child);
    }
    case ExpressionClass::BOUND_FUNCTION: {
        const BoundFunctionExpression &fn = expr.Cast<BoundFunctionExpression>();
        const std::string lname = StringUtil::Lower(fn.function.name);
        if (lname == "substring" || lname == "substr" || lname == "left" || lname == "right" ||
            lname == "lower" || lname == "lcase" || lname == "upper" || lname == "ucase" ||
            lname == "trim" || lname == "ltrim" || lname == "rtrim" || lname == "strpos" ||
            lname == "instr" || lname == "position" ||
            lname == "__internal_compress_string_utinyint" ||
            lname == "__internal_compress_string_usmallint" ||
            lname == "__internal_compress_string_uinteger" ||
            lname == "__internal_compress_string_ubigint") {
            return false;
        }
        if ((lname == "date_trunc" || lname == "datetrunc") && fn.children.size() == 2u &&
            fn.return_type.id() == LogicalTypeId::TIMESTAMP && fn.children[0]) {
            if (fn.children[0]->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
                const Value &uv = fn.children[0]->Cast<BoundConstantExpression>().value;
                if (!uv.IsNull() && uv.type().id() == LogicalTypeId::VARCHAR) {
                    const std::string lu = StringUtil::Lower(StringValue::Get(uv));
                    if (lu == "day" || lu == "days") {
                        return false;
                    }
                }
            }
        }
        for (size_t i = 0u; i < fn.children.size(); ++i) {
            if (!fn.children[i]) {
                return false;
            }
            // Allow string literal unit argument in date_trunc/date_part/extract.
            if (i == 0u && fn.children[i]->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT &&
                fn.children[i]->return_type.id() == LogicalTypeId::VARCHAR &&
                (lname == "date_trunc" || lname == "datetrunc" || lname == "date_part" ||
                 lname == "datepart")) {
                continue;
            }
            if (!IsInlineE3ExprSafe(*fn.children[i])) {
                return false;
            }
        }
        return true;
    }
    case ExpressionClass::BOUND_COMPARISON: {
        const BoundComparisonExpression &cmp = expr.Cast<BoundComparisonExpression>();
        if (cmp.GetExpressionType() == ExpressionType::COMPARE_DISTINCT_FROM ||
            cmp.GetExpressionType() == ExpressionType::COMPARE_NOT_DISTINCT_FROM) {
            return false;
        }
        return cmp.left && cmp.right && IsInlineE3ExprSafe(*cmp.left) &&
               IsInlineE3ExprSafe(*cmp.right);
    }
    case ExpressionClass::BOUND_CONJUNCTION: {
        const BoundConjunctionExpression &conj = expr.Cast<BoundConjunctionExpression>();
        for (size_t i = 0u; i < conj.children.size(); ++i) {
            if (!conj.children[i] || !IsInlineE3ExprSafe(*conj.children[i])) {
                return false;
            }
        }
        return true;
    }
    case ExpressionClass::BOUND_OPERATOR: {
        const BoundOperatorExpression &op = expr.Cast<BoundOperatorExpression>();
        if (op.GetExpressionType() == ExpressionType::COMPARE_IN ||
            op.GetExpressionType() == ExpressionType::COMPARE_NOT_IN) {
            if (op.children.size() < 2u || op.children.size() > 9u || !op.children[0]) {
                return false;
            }
            TqexTcrDType lhs_dt = TQEX_TCR_I64;
            uint8_t lw = 0u, ls = 0u;
            if (!ExprProgramLowerer::TryMapLogicalTypeToTcrDType(op.children[0]->return_type,
                                                                 lhs_dt, lw, ls) ||
                !IsInlineE3Fixed64DType(lhs_dt)) {
                return false;
            }
            for (size_t i = 1u; i < op.children.size(); ++i) {
                if (!op.children[i]) {
                    return false;
                }
                const LogicalType &rt = op.children[i]->return_type;
                if (rt.id() == LogicalTypeId::SQLNULL) {
                    continue;
                }
                TqexTcrDType rdt = TQEX_TCR_I64;
                uint8_t rw = 0u, rs = 0u;
                if (!ExprProgramLowerer::TryMapLogicalTypeToTcrDType(rt, rdt, rw, rs) ||
                    rdt != lhs_dt ||
                    (op.children[0]->return_type.id() == LogicalTypeId::DECIMAL &&
                     (rt.id() != LogicalTypeId::DECIMAL || rs != ls))) {
                    return false;
                }
            }
        }
        for (size_t i = 0u; i < op.children.size(); ++i) {
            if (!op.children[i]) {
                return false;
            }
            if ((op.GetExpressionType() == ExpressionType::COMPARE_IN ||
                 op.GetExpressionType() == ExpressionType::COMPARE_NOT_IN) &&
                i > 0u && op.children[i]->return_type.id() == LogicalTypeId::SQLNULL) {
                continue;
            }
            if (!IsInlineE3ExprSafe(*op.children[i])) {
                return false;
            }
        }
        return true;
    }
    case ExpressionClass::BOUND_BETWEEN: {
        const BoundBetweenExpression &b = expr.Cast<BoundBetweenExpression>();
        return b.input && b.lower && b.upper && IsInlineE3ExprSafe(*b.input) &&
               IsInlineE3ExprSafe(*b.lower) && IsInlineE3ExprSafe(*b.upper);
    }
    case ExpressionClass::BOUND_CASE: {
        const BoundCaseExpression &ce = expr.Cast<BoundCaseExpression>();
        for (size_t i = 0u; i < ce.case_checks.size(); ++i) {
            if (!ce.case_checks[i].when_expr || !ce.case_checks[i].then_expr ||
                !IsInlineE3ExprSafe(*ce.case_checks[i].when_expr) ||
                !IsInlineE3ExprSafe(*ce.case_checks[i].then_expr)) {
                return false;
            }
        }
        return ce.else_expr && IsInlineE3ExprSafe(*ce.else_expr);
    }
    default:
        return false;
    }
}

bool IsInlineE3InstrSupported(const TqexExprInstr &ins) {
    if (ins.dst_reg >= TQEX_EXPR_MAX_REGISTERS) {
        return false;
    }
    if (!IsInlineE3Fixed64DType(static_cast<TqexTcrDType>(ins.result_type))) {
        return false;
    }
    switch (ins.opcode) {
    case TQEX_EOP_COLUMN:
    case TQEX_EOP_CONSTANT:
    case TQEX_EOP_REFERENCE:
    case TQEX_EOP_ADD:
    case TQEX_EOP_SUBTRACT:
    case TQEX_EOP_MULTIPLY:
    case TQEX_EOP_DIVIDE:
    case TQEX_EOP_INT_DIV:
    case TQEX_EOP_MOD:
    case TQEX_EOP_NEG:
    case TQEX_EOP_ABS:
    case TQEX_EOP_EQUAL:
    case TQEX_EOP_NOT_EQUAL:
    case TQEX_EOP_LESS_THAN:
    case TQEX_EOP_LESS_THAN_OR_EQUAL:
    case TQEX_EOP_GREATER_THAN:
    case TQEX_EOP_GREATER_THAN_OR_EQUAL:
    case TQEX_EOP_IS_DISTINCT_FROM:
    case TQEX_EOP_IS_NOT_DISTINCT_FROM:
    case TQEX_EOP_AND:
    case TQEX_EOP_OR:
    case TQEX_EOP_NOT:
    case TQEX_EOP_IS_NULL:
    case TQEX_EOP_IS_NOT_NULL:
    case TQEX_EOP_IS_TRUE:
    case TQEX_EOP_IS_FALSE:
    case TQEX_EOP_IS_NOT_TRUE:
    case TQEX_EOP_IS_NOT_FALSE:
    case TQEX_EOP_TRY_CAST:
    case TQEX_EOP_CAST:
    case TQEX_EOP_CASE_WHEN:
    case TQEX_EOP_COALESCE:
    case TQEX_EOP_NULLIF:
    case TQEX_EOP_GREATEST:
    case TQEX_EOP_LEAST:
    case TQEX_EOP_DATE_TRUNC_SECOND:
    case TQEX_EOP_DATE_TRUNC_MINUTE:
    case TQEX_EOP_DATE_TRUNC_HOUR:
    case TQEX_EOP_DATE_TRUNC_DAY:
    case TQEX_EOP_DATE_TRUNC_WEEK:
    case TQEX_EOP_DATE_TRUNC_MONTH:
    case TQEX_EOP_DATE_TRUNC_QUARTER:
    case TQEX_EOP_DATE_TRUNC_YEAR:
    case TQEX_EOP_TIMESTAMP_TO_DATE:
    case TQEX_EOP_EXTRACT_YEAR:
    case TQEX_EOP_EXTRACT_MINUTE:
    case TQEX_EOP_EXTRACT_SECOND:
    case TQEX_EOP_EXTRACT_HOUR:
    case TQEX_EOP_EXTRACT_DAY:
    case TQEX_EOP_EXTRACT_MONTH:
    case TQEX_EOP_EXTRACT_QUARTER:
    case TQEX_EOP_EXTRACT_DOW:
    case TQEX_EOP_EXTRACT_DOY:
    case TQEX_EOP_EXTRACT_WEEK:
    case TQEX_EOP_EXTRACT_EPOCH:
    case TQEX_EOP_FLOOR:
    case TQEX_EOP_CEIL:
    case TQEX_EOP_TRUNC:
    case TQEX_EOP_ROUND:
    case TQEX_EOP_SIGN:
    case TQEX_EOP_SQRT:
    case TQEX_EOP_LN:
    case TQEX_EOP_LOG10:
    case TQEX_EOP_EXP:
    case TQEX_EOP_POW:
    case TQEX_EOP_BIT_AND:
    case TQEX_EOP_BIT_OR:
    case TQEX_EOP_BIT_XOR:
    case TQEX_EOP_BIT_SHL:
    case TQEX_EOP_BIT_SHR:
    case TQEX_EOP_BIT_NOT:
        return true;
    case TQEX_EOP_DECIMAL_ADD:
    case TQEX_EOP_DECIMAL_SUBTRACT:
    case TQEX_EOP_DECIMAL_MULTIPLY:
        return (ins.result_type == TQEX_TCR_I32 && ins.aux_u8 <= 9u) ||
               (ins.result_type == TQEX_TCR_I64 && ins.aux_u8 <= 18u);
    default:
        return false;
    }
}

struct InlineE3SlotProgram {
    bool active;
    TqexExprProgramDesc program;
    std::vector<idx_t> input_base_slots;
    std::vector<TqexTcrDType> input_expected_dtypes;
    std::vector<TqexTcrColumnView> input_views;
    LogicalType out_logical_type;
    TqexTcrDType out_dtype;

    InlineE3SlotProgram() : active(false), out_dtype(TQEX_TCR_I64) {
        std::memset(&program, 0, sizeof(program));
    }
};

bool ValidateLoweredInlineE3Program(const LoweredExprProgram &lowered,
                                    const std::vector<LogicalType> &base_types,
                                    const LogicalType &expected_out_type,
                                    bool require_bool_out,
                                    InlineE3SlotProgram &out) {
    out = InlineE3SlotProgram();
    if (!lowered.ok) {
        if (lowered.fail_code == static_cast<int32_t>(TQEX_EXPR_ERR_NON_BINARY_COLLATION)) {
            MapExprEngineStatusToDuckDBException(lowered.fail_code, "inline_e3_fusion");
        }
        return false;
    }
    if (!lowered.string_ops.empty() || lowered.uses_int128 || lowered.produces_varchar) {
        return false;
    }
    const TqexExprProgramDesc &p = lowered.program;
    if (p.collation_is_non_binary != 0u) {
        MapExprEngineStatusToDuckDBException(
            static_cast<int32_t>(TQEX_EXPR_ERR_NON_BINARY_COLLATION), "inline_e3_fusion");
    }
    if ((p.flags & (TQEX_EXPR_PROG_FLAG_USES_INT128 | TQEX_EXPR_PROG_FLAG_PRODUCES_VARCHAR)) !=
        0u) {
        return false;
    }
    if (p.num_instructions == 0u || p.num_instructions > TQEX_EXPR_MAX_INSTRUCTIONS ||
        p.max_live_regs > TQEX_EXPR_MAX_REGISTERS || p.output_reg >= TQEX_EXPR_MAX_REGISTERS) {
        return false;
    }
    if (lowered.inputs.empty() || lowered.inputs.size() > 16u ||
        p.num_inputs > lowered.inputs.size()) {
        return false;
    }
    const TqexTcrDType out_dt = static_cast<TqexTcrDType>(p.output_dtype);
    if (!IsInlineE3Fixed64DType(out_dt)) {
        return false;
    }
    if (require_bool_out && out_dt != TQEX_TCR_BOOL) {
        return false;
    }
    for (uint16_t pc = 0u; pc < p.num_instructions; ++pc) {
        const auto &ins = p.instructions[pc];
        if (!IsInlineE3InstrSupported(ins)) {
            return false;
        }
    }
    out.input_base_slots.reserve(lowered.inputs.size());
    out.input_expected_dtypes.reserve(lowered.inputs.size());
    for (size_t i = 0u; i < lowered.inputs.size(); ++i) {
        const ExprInputColumn &ic = lowered.inputs[i];
        if (!ic.is_bound_ref || ic.ref_index >= base_types.size() ||
            !IsInlineE3Fixed64DType(ic.tcr_dtype)) {
            return false;
        }
        out.input_base_slots.push_back(ic.ref_index);
        out.input_expected_dtypes.push_back(ic.tcr_dtype);
    }
    out.program = p;
    out.program.num_inputs = static_cast<uint8_t>(out.input_base_slots.size());
    out.out_logical_type = expected_out_type;
    out.out_dtype = out_dt;
    out.active = true;
    return true;
}

bool SubstituteSingleProjLayerForInline(unique_ptr<Expression> &expr_ptr,
                                        const TcrExecNode &proj_node,
                                        const std::unordered_map<uint64_t, size_t> &bind_to_slot,
                                        std::vector<uint8_t> &used_slots,
                                        size_t &budget_remaining) {
    if (!expr_ptr || budget_remaining == 0u) {
        return false;
    }
    --budget_remaining;
    const ExpressionClass cls = expr_ptr->GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COLUMN_REF) {
        const BoundColumnRefExpression &cr = expr_ptr->Cast<BoundColumnRefExpression>();
        if (cr.depth != 0) {
            return false;
        }
        std::unordered_map<uint64_t, size_t>::const_iterator it =
            bind_to_slot.find(PackBindingKey(cr.binding));
        if (it == bind_to_slot.end()) {
            return false;
        }
        const size_t slot = it->second;
        if (slot >= proj_node.expressions.size() || !proj_node.expressions[slot] ||
            proj_node.expressions[slot]->return_type != cr.return_type) {
            return false;
        }
        used_slots[slot] = 1u;
        expr_ptr = proj_node.expressions[slot]->Copy();
        return true;
    }
    if (cls == ExpressionClass::BOUND_REF) {
        const BoundReferenceExpression &br = expr_ptr->Cast<BoundReferenceExpression>();
        const size_t slot = static_cast<size_t>(br.index);
        if (slot >= proj_node.expressions.size() || !proj_node.expressions[slot] ||
            proj_node.expressions[slot]->return_type != br.return_type) {
            return false;
        }
        used_slots[slot] = 1u;
        expr_ptr = proj_node.expressions[slot]->Copy();
        return true;
    }
    if (cls == ExpressionClass::BOUND_SUBQUERY || cls == ExpressionClass::BOUND_LAMBDA ||
        cls == ExpressionClass::BOUND_LAMBDA_REF || cls == ExpressionClass::BOUND_PARAMETER) {
        return false;
    }
    bool ok = true;
    ExpressionIterator::EnumerateChildren(*expr_ptr, [&](unique_ptr<Expression> &child) {
        if (ok && child &&
            !SubstituteSingleProjLayerForInline(child, proj_node, bind_to_slot, used_slots,
                                                budget_remaining)) {
            ok = false;
        }
    });
    return ok;
}

bool RewriteExprRefsToCompactSlots(
    unique_ptr<Expression> &expr_ptr,
    const std::unordered_map<uint64_t, size_t> &src_bind_to_src_idx,
    size_t src_col_count,
    const std::vector<idx_t> *src_proj_map_or_null,
    const std::function<bool(size_t, idx_t &, LogicalType &)> &alloc_slot_for_src_idx) {
    if (!expr_ptr) {
        return false;
    }
    const ExpressionClass cls = expr_ptr->GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COLUMN_REF) {
        const BoundColumnRefExpression &cr = expr_ptr->Cast<BoundColumnRefExpression>();
        if (cr.depth != 0) {
            return false;
        }
        std::unordered_map<uint64_t, size_t>::const_iterator it =
            src_bind_to_src_idx.find(PackBindingKey(cr.binding));
        if (it == src_bind_to_src_idx.end()) {
            return false;
        }
        size_t src_idx = it->second;
        if (src_proj_map_or_null != nullptr && !src_proj_map_or_null->empty()) {
            if (src_idx >= src_proj_map_or_null->size()) {
                return false;
            }
            src_idx = static_cast<size_t>((*src_proj_map_or_null)[src_idx]);
        }
        idx_t compact_slot = 0;
        LogicalType slot_type;
        if (!alloc_slot_for_src_idx(src_idx, compact_slot, slot_type) ||
            slot_type != cr.return_type) {
            return false;
        }
        expr_ptr = make_uniq<BoundReferenceExpression>(slot_type, compact_slot);
        return true;
    }
    if (cls == ExpressionClass::BOUND_REF) {
        const BoundReferenceExpression &br = expr_ptr->Cast<BoundReferenceExpression>();
        size_t src_idx = static_cast<size_t>(br.index);
        if (src_proj_map_or_null != nullptr && !src_proj_map_or_null->empty()) {
            if (src_idx >= src_proj_map_or_null->size()) {
                return false;
            }
            src_idx = static_cast<size_t>((*src_proj_map_or_null)[src_idx]);
        }
        if (src_idx >= src_col_count) {
            return false;
        }
        idx_t compact_slot = 0;
        LogicalType slot_type;
        if (!alloc_slot_for_src_idx(src_idx, compact_slot, slot_type) ||
            slot_type != br.return_type) {
            return false;
        }
        expr_ptr = make_uniq<BoundReferenceExpression>(slot_type, compact_slot);
        return true;
    }
    if (cls == ExpressionClass::BOUND_SUBQUERY || cls == ExpressionClass::BOUND_LAMBDA ||
        cls == ExpressionClass::BOUND_LAMBDA_REF || cls == ExpressionClass::BOUND_PARAMETER) {
        return false;
    }
    bool ok = true;
    ExpressionIterator::EnumerateChildren(*expr_ptr, [&](unique_ptr<Expression> &child) {
        if (ok && child &&
            !RewriteExprRefsToCompactSlots(child, src_bind_to_src_idx, src_col_count,
                                           src_proj_map_or_null, alloc_slot_for_src_idx)) {
            ok = false;
        }
    });
    return ok;
}

// Single-pass F1/F2 inline E3 bytecode fusion over `[PROJECTION]* -> [FILTER]? -> base_node`
// (both resident GpuColumnStore / `.tzdb` scans and generic GPU child tables), passing fixed-width
// E3 filter/key/agg-input programs directly to `tqex_grouped_agg_v2_eval_fused_v1` without
// materializing 100 MB BOOL masks or 400 MB temporary expression columns.
bool TryExecuteFusedExprAggregate(TcrExecRuntimeState &state, const TcrExecNode &node,
                                  const GroupedAggExecOptions *override_opts,
                                  CapturedAggWorkTable *captured_work_out,
                                  TcrDeviceTable &out_table) {
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    if (!api.HasGroupedAggV2Fused()) {
        return false;
    }
    if (node.children.size() != 1u || !node.children[0]) {
        return false;
    }
    const size_t num_keys = node.groups.size();
    const size_t num_aggs = node.expressions.size();
    const bool synthetic_count = (num_aggs == 0u);
    const size_t eff_num_aggs = synthetic_count ? 1u : num_aggs;
    if (num_keys > TQEX_GROUPED_AGG_MAX_KEYS || eff_num_aggs > TQEX_GROUPED_AGG_MAX_AGGS) {
        return false;
    }
    if (node.output_bindings.size() != num_keys + num_aggs ||
        node.output_types.size() != num_keys + num_aggs) {
        return false;
    }

    // Preserve exact forced variant reporting for tests pinning A1/A2/A3/A5/A6/A8 or E3/E4/S2,
    // while allowing A0, A4, and A7 (when Top-K override options are active).
    int32_t variant_hint = TQEX_GAGG_VARIANT_AUTO;
    if (!state.forced_variant.empty()) {
        if (num_keys == 0u && state.forced_variant == "agg.a0_tree_rle") {
            variant_hint = TQEX_GAGG_VARIANT_A0_TREE_RLE;
        } else if (num_keys > 0u && state.forced_variant == "agg.a4_global_hash") {
            variant_hint = TQEX_GAGG_VARIANT_A4_GLOBAL_HASH;
        } else if (num_keys > 0u && state.forced_variant == "agg.a7_bloom_topk" &&
                   override_opts != nullptr && override_opts->has_limit &&
                   override_opts->order_by_agg_idx != std::numeric_limits<uint32_t>::max()) {
            variant_hint = TQEX_GAGG_VARIANT_A7_BLOOM_TOPK;
        } else {
            return false;
        }
    }

    // Fail-closed collation checks and aggregate spec parsing before walking below AGGREGATE.
    for (size_t k = 0u; k < num_keys; ++k) {
        if (!node.groups[k]) {
            return false;
        }
        CheckNonBinaryCollationOrThrow(*node.groups[k]);
        if (node.groups[k]->IsVolatile() || node.groups[k]->HasSubquery() ||
            ExprContainsErrorFunction(*node.groups[k])) {
            return false;
        }
    }

    std::vector<PreparedAggItem> items;
    items.reserve(eff_num_aggs);
    bool any_distinct = false;
    bool any_var = false;
    if (synthetic_count) {
        PreparedAggItem dummy;
        dummy.agg_op = TQEX_GAGG_OP_COUNT_STAR;
        dummy.return_type = LogicalType::BIGINT;
        dummy.kernel_out_dtype = TQEX_TCR_I64;
        items.push_back(std::move(dummy));
    } else {
        for (size_t a = 0u; a < num_aggs; ++a) {
            if (!node.expressions[a] ||
                node.expressions[a]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) {
                return false;
            }
            const BoundAggregateExpression &agg =
                node.expressions[a]->Cast<BoundAggregateExpression>();
            CheckNonBinaryCollationOrThrow(agg);
            if ((agg.order_bys && !agg.order_bys->orders.empty()) || agg.filter) {
                return false;
            }
            const std::string lname = StringUtil::Lower(agg.function.name);
            const bool is_distinct = agg.IsDistinct();
            PreparedAggItem item;
            item.return_type = agg.return_type;

            if (lname == "count_star" || (lname == "count" && agg.children.empty())) {
                if (is_distinct) {
                    return false;
                }
                item.agg_op = TQEX_GAGG_OP_COUNT_STAR;
                item.kernel_out_dtype = TQEX_TCR_I64;
            } else if (lname == "count") {
                item.agg_op = is_distinct ? TQEX_GAGG_OP_COUNT_DISTINCT : TQEX_GAGG_OP_COUNT;
                item.has_value_col = true;
                item.kernel_out_dtype = TQEX_TCR_I64;
                if (is_distinct) {
                    any_distinct = true;
                }
            } else if (lname == "sum" || lname == "sum_no_overflow") {
                if (is_distinct) {
                    return false;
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
                    return false;
                }
                item.agg_op = TQEX_GAGG_OP_AVG;
                item.has_value_col = true;
                item.kernel_out_dtype = TQEX_TCR_F64;
            } else if (lname == "min") {
                item.agg_op = TQEX_GAGG_OP_MIN;
                item.has_value_col = true;
                if (!TryMapLogicalTypeToBridgeDType(agg.return_type, item.kernel_out_dtype)) {
                    return false;
                }
            } else if (lname == "max") {
                item.agg_op = TQEX_GAGG_OP_MAX;
                item.has_value_col = true;
                if (!TryMapLogicalTypeToBridgeDType(agg.return_type, item.kernel_out_dtype)) {
                    return false;
                }
            } else if (lname == "var_samp" || lname == "variance") {
                item.agg_op = TQEX_GAGG_OP_VAR_SAMP;
                item.has_value_col = true;
                item.kernel_out_dtype = TQEX_TCR_F64;
                any_var = true;
            } else if (lname == "var_pop") {
                item.agg_op = TQEX_GAGG_OP_VAR_POP;
                item.has_value_col = true;
                item.kernel_out_dtype = TQEX_TCR_F64;
                any_var = true;
            } else if (lname == "stddev_samp" || lname == "stddev") {
                item.agg_op = TQEX_GAGG_OP_STDDEV_SAMP;
                item.has_value_col = true;
                item.kernel_out_dtype = TQEX_TCR_F64;
                any_var = true;
            } else if (lname == "stddev_pop") {
                item.agg_op = TQEX_GAGG_OP_STDDEV_POP;
                item.has_value_col = true;
                item.kernel_out_dtype = TQEX_TCR_F64;
                any_var = true;
            } else {
                return false;
            }

            if (item.has_value_col) {
                if (agg.children.empty() || !agg.children[0]) {
                    return false;
                }
                if (agg.children[0]->IsVolatile() || agg.children[0]->HasSubquery() ||
                    ExprContainsErrorFunction(*agg.children[0])) {
                    return false;
                }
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
                        return false;
                    }
                }
            }
            items.push_back(std::move(item));
        }
    }

    // Peel 0..4 PROJECTION layers and an optional FILTER node below AGGREGATE.
    std::vector<const TcrExecNode *> proj_chain;
    const TcrExecNode *cur = node.children[0].get();
    while (cur != nullptr && cur->kind == TcrExecNodeKind::PROJECTION && proj_chain.size() < 4u) {
        if (cur->children.size() != 1u || !cur->children[0] ||
            cur->expressions.size() != cur->output_bindings.size()) {
            return false;
        }
        for (size_t i = 0u; i < cur->expressions.size(); ++i) {
            if (!cur->expressions[i]) {
                return false;
            }
            CheckNonBinaryCollationOrThrow(*cur->expressions[i]);
            if (cur->expressions[i]->IsVolatile() || cur->expressions[i]->HasSubquery() ||
                ExprContainsErrorFunction(*cur->expressions[i])) {
                return false;
            }
        }
        proj_chain.push_back(cur);
        cur = cur->children[0].get();
    }

    const TcrExecNode *mid_filter = nullptr;
    if (cur != nullptr && cur->kind == TcrExecNodeKind::FILTER && cur->children.size() == 1u &&
        cur->children[0]) {
        for (size_t i = 0u; i < cur->expressions.size(); ++i) {
            if (!cur->expressions[i]) {
                return false;
            }
            CheckNonBinaryCollationOrThrow(*cur->expressions[i]);
            if (cur->expressions[i]->IsVolatile() || cur->expressions[i]->HasSubquery() ||
                ExprContainsErrorFunction(*cur->expressions[i])) {
                return false;
            }
        }
        mid_filter = cur;
        cur = cur->children[0].get();
    }
    if (!cur) {
        return false;
    }
    const TcrExecNode *base_node = cur;

    // Inline group key & aggregate input expressions backwards through `proj_chain`.
    vector<unique_ptr<Expression>> inlined_keys;
    inlined_keys.reserve(num_keys);
    for (size_t k = 0u; k < num_keys; ++k) {
        inlined_keys.push_back(node.groups[k]->Copy());
    }
    vector<unique_ptr<Expression>> inlined_aggs;
    inlined_aggs.resize(eff_num_aggs);
    if (!synthetic_count) {
        for (size_t a = 0u; a < num_aggs; ++a) {
            if (items[a].has_value_col) {
                const BoundAggregateExpression &agg =
                    node.expressions[a]->Cast<BoundAggregateExpression>();
                inlined_aggs[a] = agg.children[0]->Copy();
            }
        }
    }

    for (size_t p = 0u; p < proj_chain.size(); ++p) {
        const TcrExecNode &pn = *proj_chain[p];
        std::unordered_map<uint64_t, size_t> bind_to_slot;
        bind_to_slot.reserve(pn.output_bindings.size());
        for (size_t i = 0u; i < pn.output_bindings.size(); ++i) {
            bind_to_slot[PackBindingKey(pn.output_bindings[i])] = i;
        }
        std::vector<uint8_t> used_slots(pn.expressions.size(), 0u);
        for (size_t k = 0u; k < num_keys; ++k) {
            size_t budget = 64u;
            if (!SubstituteSingleProjLayerForInline(inlined_keys[k], pn, bind_to_slot, used_slots,
                                                    budget)) {
                return false;
            }
        }
        for (size_t a = 0u; a < eff_num_aggs; ++a) {
            if (inlined_aggs[a]) {
                size_t budget = 64u;
                if (!SubstituteSingleProjLayerForInline(inlined_aggs[a], pn, bind_to_slot,
                                                        used_slots, budget)) {
                    return false;
                }
            }
        }
        // Never skip a throwing expression from an unreferenced projection slot.
        for (size_t s = 0u; s < pn.expressions.size(); ++s) {
            if (used_slots[s] == 0u && pn.expressions[s]->CanThrow()) {
                return false;
            }
        }
    }

    // Build compact base column schema + predicates + rewritten expressions for either:
    //  Path A: resident GpuColumnStore / `.tzdb` SEQ_SCAN (zero-copy store refs, ZoneMap-aware)
    //  Path B: generic child operator (e.g., JOIN / in-memory SEQ_SCAN / CTE)
    bool use_store_scan = false;
#ifdef TQEX_PACKED_VARCHAR_130
    StoreScanSource store_src;
    std::vector<StoreColSpec> base_store_specs;
    vector<ColumnBinding> base_store_bindings;
    if (base_node->kind == TcrExecNodeKind::SEQ_SCAN &&
        TryResolveStoreScanSource(state, *base_node, store_src)) {
        use_store_scan = true;
    }
#endif

    std::vector<LogicalType> base_types;
    std::vector<size_t> generic_base_col_indices;
    vector<unique_ptr<Expression>> all_preds;

    if (use_store_scan) {
#ifdef TQEX_PACKED_VARCHAR_130
        std::vector<StoreColSpec> scan_out_specs;
        if (!ResolveScanOutputSpecs(store_src, *base_node, scan_out_specs)) {
            return false;
        }
        const idx_t kDummyTableIdx = std::numeric_limits<idx_t>::max();
        std::unordered_map<uint32_t, idx_t> cidx_to_slot;
        auto get_or_add_store_spec = [&](const StoreColSpec &sp, idx_t &slot_out) -> bool {
            if (sp.is_row_id) {
                return false;
            }
            std::unordered_map<uint32_t, idx_t>::const_iterator it = cidx_to_slot.find(sp.cidx);
            if (it != cidx_to_slot.end()) {
                if (base_store_specs[it->second].logical_type == sp.logical_type) {
                    slot_out = it->second;
                    return true;
                }
            }
            slot_out = static_cast<idx_t>(base_store_specs.size());
            base_store_specs.push_back(sp);
            base_store_bindings.push_back(ColumnBinding(kDummyTableIdx, slot_out));
            base_types.push_back(sp.logical_type);
            if (it == cidx_to_slot.end()) {
                cidx_to_slot[sp.cidx] = slot_out;
            }
            return true;
        };

        // 1. Pushed TableFilterSet predicates
        if (base_node->table_filters && !base_node->table_filters->filters.empty()) {
            for (auto it = base_node->table_filters->filters.begin();
                 it != base_node->table_filters->filters.end(); ++it) {
                if (!it->second || IsTableFilterNoOpOptional(*it->second, 0)) {
                    continue;
                }
                if (!IsTableFilterGpuExprSafe(*it->second, 0)) {
                    return false;
                }
                const idx_t rel_col = it->first;
                if (rel_col >= base_node->column_ids.size()) {
                    return false;
                }
                StoreColSpec sp;
                if (!TryResolveStoreColSpec(store_src, base_node->column_ids[rel_col], sp)) {
                    return false;
                }
                idx_t slot = 0;
                if (!get_or_add_store_spec(sp, slot)) {
                    return false;
                }
                unique_ptr<Expression> ref =
                    make_uniq<BoundReferenceExpression>(sp.logical_type, slot);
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

        // 2. Scan residual expressions (BoundReferenceExpression -> scan output)
        if (!base_node->expressions.empty()) {
            const bool pushdown_proj = base_node->table_function.projection_pushdown;
            std::unordered_set<uint64_t> dummy_b;
            std::unordered_set<idx_t> ref_idxs;
            bool bad = false;
            for (size_t i = 0u; i < base_node->expressions.size(); ++i) {
                if (!base_node->expressions[i] ||
                    !CollectExprRefsRecursive(*base_node->expressions[i], dummy_b, ref_idxs, bad) ||
                    bad || !dummy_b.empty()) {
                    return false;
                }
            }
            std::unordered_map<idx_t, idx_t> remap;
            for (std::unordered_set<idx_t>::const_iterator it = ref_idxs.begin();
                 it != ref_idxs.end(); ++it) {
                const idx_t scan_out_col = *it;
                StoreColSpec sp;
                if (!pushdown_proj) {
                    if (!TryResolveStoreColByPrimaryIdx(store_src, scan_out_col, sp)) {
                        return false;
                    }
                } else if (!base_node->projection_ids.empty()) {
                    if (scan_out_col >= base_node->projection_ids.size()) {
                        return false;
                    }
                    const idx_t rel_col = base_node->projection_ids[scan_out_col];
                    if (rel_col >= base_node->column_ids.size() ||
                        !TryResolveStoreColSpec(store_src, base_node->column_ids[rel_col], sp)) {
                        return false;
                    }
                } else {
                    if (scan_out_col >= base_node->column_ids.size() ||
                        !TryResolveStoreColSpec(store_src, base_node->column_ids[scan_out_col],
                                                sp)) {
                        return false;
                    }
                }
                idx_t slot = 0;
                if (!get_or_add_store_spec(sp, slot)) {
                    return false;
                }
                remap[scan_out_col] = slot;
            }
            for (size_t i = 0u; i < base_node->expressions.size(); ++i) {
                unique_ptr<Expression> cp = base_node->expressions[i]->Copy();
                if (!RemapBoundRefsInPlace(*cp, remap)) {
                    return false;
                }
                CheckNonBinaryCollationOrThrow(*cp);
                all_preds.push_back(std::move(cp));
            }
        }

        // Build scan output binding map for mid_filter & key/agg rewriting.
        std::unordered_map<uint64_t, size_t> scan_bind_to_idx;
        scan_bind_to_idx.reserve(base_node->output_bindings.size());
        for (size_t i = 0u; i < base_node->output_bindings.size() && i < scan_out_specs.size();
             ++i) {
            scan_bind_to_idx[PackBindingKey(base_node->output_bindings[i])] = i;
        }
        auto alloc_store_scan_slot = [&](size_t scan_idx, idx_t &slot_out,
                                         LogicalType &type_out) -> bool {
            if (scan_idx >= scan_out_specs.size()) {
                return false;
            }
            if (!get_or_add_store_spec(scan_out_specs[scan_idx], slot_out)) {
                return false;
            }
            type_out = scan_out_specs[scan_idx].logical_type;
            return true;
        };

        // 3. Stacked FILTER node expressions (evaluated BEFORE mid_filter->projection_map).
        if (mid_filter != nullptr && !mid_filter->expressions.empty()) {
            for (size_t i = 0u; i < mid_filter->expressions.size(); ++i) {
                unique_ptr<Expression> cp = mid_filter->expressions[i]->Copy();
                if (!RewriteExprRefsToCompactSlots(cp, scan_bind_to_idx, scan_out_specs.size(),
                                                   nullptr, alloc_store_scan_slot)) {
                    return false;
                }
                all_preds.push_back(std::move(cp));
            }
        }

        // 4. Rewrite inlined keys & agg inputs to compact store slots (honoring mid_filter->projection_map).
        std::unordered_map<uint64_t, size_t> post_filter_bind_to_idx;
        const std::vector<idx_t> *filter_pmap = nullptr;
        if (mid_filter != nullptr) {
            filter_pmap = &mid_filter->projection_map;
            post_filter_bind_to_idx.reserve(mid_filter->output_bindings.size());
            for (size_t i = 0u; i < mid_filter->output_bindings.size(); ++i) {
                post_filter_bind_to_idx[PackBindingKey(mid_filter->output_bindings[i])] = i;
            }
        } else {
            post_filter_bind_to_idx = scan_bind_to_idx;
        }
        const size_t post_filter_cols =
            (mid_filter != nullptr && !mid_filter->projection_map.empty())
                ? mid_filter->projection_map.size()
                : scan_out_specs.size();

        for (size_t k = 0u; k < num_keys; ++k) {
            if (!RewriteExprRefsToCompactSlots(inlined_keys[k], post_filter_bind_to_idx,
                                               post_filter_cols, filter_pmap,
                                               alloc_store_scan_slot)) {
                return false;
            }
        }
        for (size_t a = 0u; a < eff_num_aggs; ++a) {
            if (inlined_aggs[a] &&
                !RewriteExprRefsToCompactSlots(inlined_aggs[a], post_filter_bind_to_idx,
                                               post_filter_cols, filter_pmap,
                                               alloc_store_scan_slot)) {
                return false;
            }
        }
        if (store_src.tz && !all_preds.empty()) {
            PruneTautologicalTzdbPreds(*store_src.tz, base_store_specs, base_store_bindings,
                                       all_preds);
        }
#endif
    } else {
        // Generic child table Path B: require static output schema on `base_node`.
        if (base_node->output_bindings.size() != base_node->output_types.size() ||
            base_node->output_types.empty()) {
            return false;
        }
        std::unordered_map<size_t, idx_t> src_to_compact;
        auto alloc_generic_slot = [&](size_t src_idx, idx_t &slot_out,
                                      LogicalType &type_out) -> bool {
            if (src_idx >= base_node->output_types.size()) {
                return false;
            }
            std::unordered_map<size_t, idx_t>::const_iterator it = src_to_compact.find(src_idx);
            if (it != src_to_compact.end()) {
                slot_out = it->second;
            } else {
                slot_out = static_cast<idx_t>(generic_base_col_indices.size());
                generic_base_col_indices.push_back(src_idx);
                base_types.push_back(base_node->output_types[src_idx]);
                src_to_compact[src_idx] = slot_out;
            }
            type_out = base_node->output_types[src_idx];
            return true;
        };

        std::unordered_map<uint64_t, size_t> base_bind_to_idx;
        base_bind_to_idx.reserve(base_node->output_bindings.size());
        for (size_t i = 0u; i < base_node->output_bindings.size(); ++i) {
            base_bind_to_idx[PackBindingKey(base_node->output_bindings[i])] = i;
        }
        if (mid_filter != nullptr && !mid_filter->expressions.empty()) {
            for (size_t i = 0u; i < mid_filter->expressions.size(); ++i) {
                unique_ptr<Expression> cp = mid_filter->expressions[i]->Copy();
                if (!RewriteExprRefsToCompactSlots(cp, base_bind_to_idx,
                                                   base_node->output_types.size(), nullptr,
                                                   alloc_generic_slot)) {
                    return false;
                }
                all_preds.push_back(std::move(cp));
            }
        }

        std::unordered_map<uint64_t, size_t> post_filter_bind_to_idx;
        const std::vector<idx_t> *filter_pmap = nullptr;
        if (mid_filter != nullptr) {
            filter_pmap = &mid_filter->projection_map;
            post_filter_bind_to_idx.reserve(mid_filter->output_bindings.size());
            for (size_t i = 0u; i < mid_filter->output_bindings.size(); ++i) {
                post_filter_bind_to_idx[PackBindingKey(mid_filter->output_bindings[i])] = i;
            }
        } else {
            post_filter_bind_to_idx = base_bind_to_idx;
        }
        const size_t post_filter_cols =
            (mid_filter != nullptr && !mid_filter->projection_map.empty())
                ? mid_filter->projection_map.size()
                : base_node->output_types.size();

        for (size_t k = 0u; k < num_keys; ++k) {
            if (!RewriteExprRefsToCompactSlots(inlined_keys[k], post_filter_bind_to_idx,
                                               post_filter_cols, filter_pmap,
                                               alloc_generic_slot)) {
                return false;
            }
        }
        for (size_t a = 0u; a < eff_num_aggs; ++a) {
            if (inlined_aggs[a] &&
                !RewriteExprRefsToCompactSlots(inlined_aggs[a], post_filter_bind_to_idx,
                                               post_filter_cols, filter_pmap,
                                               alloc_generic_slot)) {
                return false;
            }
        }
    }

    // Lower filter conjunction (if any) to an inline E3 program BEFORE loading/executing base_node!
    // When a `.tzdb` scan filter includes non-E3 (e.g. VARCHAR) predicates beneath a PROJECTION
    // chain, keep the filter inside `ExecuteTcrExecNode` while still peeling provably bijective
    // compressed-materialization group keys to compact post-agg outputs.
    InlineE3SlotProgram filter_prog;
    bool deferred_non_e3_store_filter = false;
    bool deferred_non_e3_generic_filter = false;
    if (!all_preds.empty()) {
        bool all_e3_safe = true;
        for (size_t i = 0u; i < all_preds.size(); ++i) {
            if (!all_preds[i] || !IsInlineE3ExprSafe(*all_preds[i])) {
                all_e3_safe = false;
                break;
            }
        }
        bool lowered_ok = false;
        if (all_e3_safe) {
            ExprLoweringOptions fopts;
            fopts.site = ExprLoweringSite::WHERE_FILTER;
            fopts.is_compressed_storage = use_store_scan;
            fopts.external_input_types = base_types;
            LoweredExprProgram lowered_f = ExprProgramLowerer::LowerConjunction(all_preds, fopts);
            lowered_ok = ValidateLoweredInlineE3Program(lowered_f, base_types, LogicalType::BOOLEAN,
                                                        /*require_bool_out=*/true, filter_prog);
        }
        if (!lowered_ok) {
            if (use_store_scan) {
                deferred_non_e3_store_filter = true;
                filter_prog = InlineE3SlotProgram();
            } else if (!proj_chain.empty() && mid_filter != nullptr) {
                deferred_non_e3_generic_filter = true;
                filter_prog = InlineE3SlotProgram();
            } else {
                return false;
            }
        }
    }

    // Lower non-bare group key & aggregate input expressions to inline E3 programs, deferring
    // provably bijective `__internal_compress_integral_*` wrappers on `.tzdb` columns to the
    // compact post-aggregation group outputs so 100M-row scans run directly over zero-copy refs.
    std::vector<InlineE3SlotProgram> key_progs(num_keys);
    std::vector<InlineE3SlotProgram> deferred_compress_progs(num_keys);
    std::vector<idx_t> plain_key_slots(num_keys, 0);
    bool any_inline_key = false;
    bool any_deferred_compress_key = false;
    bool all_keys_f2_fixed64 = (num_keys >= 1u && num_keys <= 2u);
    for (size_t k = 0u; k < num_keys; ++k) {
        const Expression &ke = *inlined_keys[k];
        if (ke.GetExpressionClass() == ExpressionClass::BOUND_REF) {
            const BoundReferenceExpression &br = ke.Cast<BoundReferenceExpression>();
            if (br.index < base_types.size() && base_types[br.index] == br.return_type) {
                plain_key_slots[k] = br.index;
                TqexTcrDType kdt = TQEX_TCR_I64;
                if (!TryMapLogicalTypeToBridgeDType(br.return_type, kdt) ||
                    !IsInlineE3Fixed64DType(kdt)) {
                    all_keys_f2_fixed64 = false;
                }
                continue;
            }
        }
#ifdef TQEX_PACKED_VARCHAR_130
        if (use_store_scan && store_src.tz &&
            ke.GetExpressionClass() == ExpressionClass::BOUND_FUNCTION) {
            const BoundFunctionExpression &fn = ke.Cast<BoundFunctionExpression>();
            const std::string lname = StringUtil::Lower(fn.function.name);
            uint64_t target_max_u64 = 0ULL;
            bool is_comp_int = false;
            if (lname == "__internal_compress_integral_utinyint" &&
                fn.return_type.id() == LogicalTypeId::UTINYINT) {
                target_max_u64 = 255ULL;
                is_comp_int = true;
            } else if (lname == "__internal_compress_integral_usmallint" &&
                       fn.return_type.id() == LogicalTypeId::USMALLINT) {
                target_max_u64 = 65535ULL;
                is_comp_int = true;
            } else if (lname == "__internal_compress_integral_uinteger" &&
                       fn.return_type.id() == LogicalTypeId::UINTEGER) {
                target_max_u64 = 4294967295ULL;
                is_comp_int = true;
            } else if (lname == "__internal_compress_integral_ubigint" &&
                       fn.return_type.id() == LogicalTypeId::UBIGINT) {
                target_max_u64 = std::numeric_limits<uint64_t>::max();
                is_comp_int = true;
            }
            if (is_comp_int && fn.children.size() == 2u && fn.children[0] && fn.children[1] &&
                fn.children[0]->GetExpressionClass() == ExpressionClass::BOUND_REF &&
                fn.children[1]->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT &&
                fn.return_type == node.output_types[k]) {
                const BoundReferenceExpression &br =
                    fn.children[0]->Cast<BoundReferenceExpression>();
                const Value &min_val = fn.children[1]->Cast<BoundConstantExpression>().value;
                if (br.index < base_types.size() && br.index < base_store_specs.size() &&
                    base_types[br.index] == br.return_type && br.return_type.IsIntegral() &&
                    !min_val.IsNull() && min_val.type() == br.return_type &&
                    !base_store_specs[br.index].is_varchar &&
                    !base_store_specs[br.index].is_row_id) {
                    const uint32_t cidx = base_store_specs[br.index].cidx;
                    const bool is_u = (br.return_type.id() == LogicalTypeId::UTINYINT ||
                                       br.return_type.id() == LogicalTypeId::USMALLINT ||
                                       br.return_type.id() == LogicalTypeId::UINTEGER ||
                                       br.return_type.id() == LogicalTypeId::UBIGINT);
                    const bool is_s = (br.return_type.id() == LogicalTypeId::TINYINT ||
                                       br.return_type.id() == LogicalTypeId::SMALLINT ||
                                       br.return_type.id() == LogicalTypeId::INTEGER ||
                                       br.return_type.id() == LogicalTypeId::BIGINT);
                    bool bijective = (cidx < store_src.tz->num_cols() && (is_u || is_s));
                    bool any_nonempty = false;
                    int64_t gmin_s = std::numeric_limits<int64_t>::max();
                    int64_t gmax_s = std::numeric_limits<int64_t>::min();
                    uint64_t gmin_u = std::numeric_limits<uint64_t>::max();
                    uint64_t gmax_u = 0ULL;
                    const uint32_t nrgs = store_src.tz->rg_count();
                    for (uint32_t rg = 0u; bijective && rg < nrgs; ++rg) {
                        const TzdbChunkDesc &cd = store_src.tz->chunk(cidx, rg);
                        if (cd.row_count == 0u || cd.validity_mode == TZDB_VAL_ALL_NULL) {
                            continue;
                        }
                        const TzdbRgZoneMap &zm = cd.zone_map;
                        if (zm.has_min_max == 0u || zm.is_floating != 0u ||
                            (is_u && zm.is_unsigned == 0u) || (is_s && zm.is_unsigned != 0u)) {
                            bijective = false;
                            break;
                        }
                        any_nonempty = true;
                        if (is_u) {
                            const uint64_t lo = static_cast<uint64_t>(zm.min_i64);
                            const uint64_t hi = static_cast<uint64_t>(zm.max_i64);
                            if (lo < gmin_u) gmin_u = lo;
                            if (hi > gmax_u) gmax_u = hi;
                        } else {
                            if (zm.min_i64 < gmin_s) gmin_s = zm.min_i64;
                            if (zm.max_i64 > gmax_s) gmax_s = zm.max_i64;
                        }
                    }
                    if (bijective && any_nonempty) {
                        if (is_u) {
                            const uint64_t mv = min_val.GetValue<uint64_t>();
                            if (gmin_u < mv || (gmax_u - mv) > target_max_u64) {
                                bijective = false;
                            }
                        } else {
                            const int64_t mv = min_val.GetValue<int64_t>();
                            if (gmin_s < mv ||
                                (static_cast<uint64_t>(gmax_s) - static_cast<uint64_t>(mv)) >
                                    target_max_u64) {
                                bijective = false;
                            }
                        }
                    }
                    if (bijective) {
                        unique_ptr<Expression> single_cp = ke.Copy();
                        BoundFunctionExpression &sfn = single_cp->Cast<BoundFunctionExpression>();
                        sfn.children[0] = make_uniq<BoundReferenceExpression>(br.return_type, 0);
                        std::vector<LogicalType> single_types(1u, br.return_type);
                        ExprLoweringOptions sopts;
                        sopts.site = ExprLoweringSite::GROUP_BY_KEY;
                        sopts.is_compressed_storage = false;
                        sopts.external_input_types = single_types;
                        LoweredExprProgram lowered_s =
                            ExprProgramLowerer::LowerExpression(*single_cp, sopts);
                        InlineE3SlotProgram def_prog;
                        if (ValidateLoweredInlineE3Program(lowered_s, single_types,
                                                           node.output_types[k],
                                                           /*require_bool_out=*/false, def_prog) &&
                            def_prog.input_base_slots.size() == 1u &&
                            def_prog.input_base_slots[0] == 0u) {
                            TqexTcrDType raw_dt = TQEX_TCR_I64;
                            if (!TryMapLogicalTypeToBridgeDType(br.return_type, raw_dt) ||
                                !IsInlineE3Fixed64DType(raw_dt)) {
                                all_keys_f2_fixed64 = false;
                            }
                            plain_key_slots[k] = br.index;
                            deferred_compress_progs[k] = std::move(def_prog);
                            any_deferred_compress_key = true;
                            continue;
                        }
                    }
                }
            }
        }
#endif
        if (!IsInlineE3ExprSafe(ke)) {
            return false;
        }
        ExprLoweringOptions kopts;
        kopts.site = ExprLoweringSite::GROUP_BY_KEY;
        kopts.is_compressed_storage = use_store_scan;
        kopts.external_input_types = base_types;
        LoweredExprProgram lowered_k = ExprProgramLowerer::LowerExpression(ke, kopts);
        if (!ValidateLoweredInlineE3Program(lowered_k, base_types, node.output_types[k],
                                            /*require_bool_out=*/false, key_progs[k])) {
            return false;
        }
        TqexTcrDType exp_kdt = key_progs[k].out_dtype;
        if (!TryMapLogicalTypeToBridgeDType(node.output_types[k], exp_kdt) ||
            exp_kdt != key_progs[k].out_dtype) {
            return false;
        }
        any_inline_key = true;
    }

    std::vector<InlineE3SlotProgram> agg_progs(eff_num_aggs);
    std::vector<idx_t> plain_agg_slots(eff_num_aggs, 0);
    std::vector<uint8_t> agg_val_transforms(eff_num_aggs,
                                            static_cast<uint8_t>(TQEX_GAGG_VAL_IDENTITY));
    bool any_inline_agg = false;
    bool any_val_transform_agg = false;
    bool any_varchar_plain_agg = false;
    bool any_i128_mm_agg = false;
    bool any_inline_distinct = false;
    const vector<ColumnBinding> empty_vlen_bindings;
    for (size_t a = 0u; a < eff_num_aggs; ++a) {
        if (!items[a].has_value_col || !inlined_aggs[a]) {
            continue;
        }
        const Expression &ae = *inlined_aggs[a];
        if (ae.GetExpressionClass() == ExpressionClass::BOUND_REF) {
            const BoundReferenceExpression &br = ae.Cast<BoundReferenceExpression>();
            if (br.index < base_types.size() && base_types[br.index] == br.return_type) {
                plain_agg_slots[a] = br.index;
                TqexTcrDType adt = TQEX_TCR_I64;
                if (TryMapLogicalTypeToBridgeDType(br.return_type, adt)) {
                    if (adt == TQEX_TCR_VARCHAR) {
                        any_varchar_plain_agg = true;
                    } else if (adt == TQEX_TCR_I128 &&
                               (items[a].agg_op == TQEX_GAGG_OP_MIN ||
                                items[a].agg_op == TQEX_GAGG_OP_MAX)) {
                        any_i128_mm_agg = true;
                    }
                }
                continue;
            }
        }
        if (IsAggOpEligibleForVarcharLenTransform(items[a].agg_op)) {
            uint32_t vlen_slot = 0u;
            uint8_t vlen_vt = static_cast<uint8_t>(TQEX_GAGG_VAL_IDENTITY);
            if (TryExtractVarcharLenAggInput(ae, empty_vlen_bindings, base_types, vlen_slot,
                                             vlen_vt)) {
                plain_agg_slots[a] = static_cast<idx_t>(vlen_slot);
                if (items[a].agg_op == TQEX_GAGG_OP_COUNT) {
                    agg_val_transforms[a] = static_cast<uint8_t>(TQEX_GAGG_VAL_IDENTITY);
                } else {
                    agg_val_transforms[a] = vlen_vt;
                    if (items[a].agg_op == TQEX_GAGG_OP_MIN ||
                        items[a].agg_op == TQEX_GAGG_OP_MAX) {
                        items[a].kernel_out_dtype = TQEX_TCR_I64;
                    }
                }
                any_val_transform_agg = true;
                continue;
            }
        }
        if (!IsInlineE3ExprSafe(ae)) {
            return false;
        }
        ExprLoweringOptions aopts;
        aopts.site = ExprLoweringSite::AGG_INPUT;
        aopts.is_compressed_storage = use_store_scan;
        aopts.external_input_types = base_types;
        LoweredExprProgram lowered_a = ExprProgramLowerer::LowerExpression(ae, aopts);
        if (!ValidateLoweredInlineE3Program(lowered_a, base_types, ae.return_type,
                                            /*require_bool_out=*/false, agg_progs[a])) {
            return false;
        }
        if (items[a].agg_op == TQEX_GAGG_OP_COUNT_DISTINCT) {
            any_inline_distinct = true;
        }
        any_inline_agg = true;
    }

    // Require at least one inline E3 expression, inline VARCHAR length transform, or deferred key.
    if (!filter_prog.active && !any_inline_key && !any_inline_agg && !any_deferred_compress_key &&
        !any_val_transform_agg) {
        return false;
    }

    // Route strictly to proven fast native paths:
    //  - Path F1 (ungrouped A0 single-pass register-fused)
    //  - Path F2 (grouped 1..2 fixed keys, <=8 aggs, single-pass register-fused)
    //  - Path F2-TopK (low/medium-NDV grouped Top-K / LIMIT via single-pass F2 + tiny GPU SortV2)
    //  - Path F-Bitmask / Deferred-A7 / Inline-Len (inline E3 filter -> bitmask with precomputed
    //    popcnt & selective <25% compaction, direct zero-copy A7 with post-agg deferred key
    //    compression, or direct zero-copy VARCHAR length val_transform without materialization)
    const bool has_limit = (override_opts != nullptr && override_opts->has_limit);
    const bool has_order_limit =
        has_limit && override_opts->order_by_agg_idx != std::numeric_limits<uint32_t>::max();
    const bool can_f1 = (num_keys == 0u) && !any_distinct && !any_varchar_plain_agg &&
                        (filter_prog.active || any_inline_agg || any_val_transform_agg);
    const bool can_f2_shape = (num_keys >= 1u && num_keys <= 2u) && all_keys_f2_fixed64 &&
                              eff_num_aggs <= 8u && !any_var && !any_varchar_plain_agg &&
                              !any_i128_mm_agg && !any_inline_distinct;
    const bool can_f2_direct =
        can_f2_shape && !has_limit &&
        (filter_prog.active || any_inline_key || any_inline_agg || any_val_transform_agg);
    const bool can_a7_or_bitmask_only =
        ((num_keys > 0u) && (filter_prog.active || any_deferred_compress_key) && !any_inline_key &&
         !any_inline_agg) ||
        ((num_keys == 0u) && filter_prog.active && !any_inline_agg);
    const bool can_val_transform_direct =
        any_val_transform_agg && !any_inline_key && !any_inline_agg;

    uint64_t pre_est_ndv = (override_opts != nullptr) ? override_opts->estimated_ndv : 0ULL;
    uint64_t pre_rows_est = 0ULL;
    if (use_store_scan) {
#ifdef TQEX_PACKED_VARCHAR_130
        pre_rows_est = store_src.total_rows;
#endif
    } else if (node.has_estimated_cardinality && node.estimated_cardinality > 0ULL) {
        pre_rows_est = node.estimated_cardinality;
    }
    if (pre_est_ndv == 0ULL && num_keys > 0u && pre_rows_est > 0ULL) {
        pre_est_ndv = EstimateGroupedAggNdv(state, node, pre_rows_est);
    }
    bool only_internal_compress_keys = any_inline_key && !filter_prog.active && !any_inline_agg;
    if (only_internal_compress_keys) {
        for (size_t k = 0u; k < num_keys; ++k) {
            if (!key_progs[k].active) continue;
            const Expression *ke = inlined_keys[k].get();
            while (ke && ke->GetExpressionClass() == ExpressionClass::BOUND_CAST) {
                ke = ke->Cast<BoundCastExpression>().child.get();
            }
            if (!ke || ke->GetExpressionClass() != ExpressionClass::BOUND_FUNCTION ||
                !StringUtil::StartsWith(
                    StringUtil::Lower(ke->Cast<BoundFunctionExpression>().function.name),
                    "__internal_compress_integral_")) {
                only_internal_compress_keys = false;
                break;
            }
        }
    }
    // Preserve dedicated A1 (ndv <= 32 direct SMEM) and A7 (Top-K Bloom/CMS) selection when
    // the only fused expression is DuckDB's internal integral key compression wrapper.
    const bool defer_compress_only_to_a1 =
        only_internal_compress_keys && !has_limit && num_keys == 1u &&
        pre_est_ndv > 0ULL && pre_est_ndv <= 32ULL &&
        state.forced_variant != "agg.a4_global_hash";
    const bool defer_compress_only_to_a7 =
        only_internal_compress_keys && has_limit && override_opts != nullptr &&
        override_opts->order_by_agg_idx != std::numeric_limits<uint32_t>::max() &&
        state.forced_variant != "agg.a4_global_hash";
    if (defer_compress_only_to_a1 || defer_compress_only_to_a7) {
        return false;
    }

    const bool f2_topk_ndv_ok =
        (use_store_scan && pre_rows_est <= 2097152ULL) ||
        (pre_est_ndv > 0ULL && pre_est_ndv <= 524288ULL);
    const bool can_f2_topk =
        can_f2_shape && has_limit && state.forced_variant != "agg.a7_bloom_topk" &&
        f2_topk_ndv_ok &&
        (filter_prog.active || any_inline_key || any_inline_agg);

    if (!can_f1 && !can_f2_direct && !can_a7_or_bitmask_only && !can_val_transform_direct &&
        !can_f2_topk) {
        return false;
    }

    // Materialize/resolve ONLY the referenced base columns.
    TcrDeviceTable base_table;
    if (use_store_scan && !deferred_non_e3_store_filter) {
#ifdef TQEX_PACKED_VARCHAR_130
        if (store_src.tz && !all_preds.empty()) {
            RowGroupPruneResult zm_pr;
            if (TryPruneTzdbRowGroupsFromGpuPreds(*store_src.tz, base_store_specs,
                                                  base_store_bindings, all_preds, zm_pr)) {
                if (zm_pr.pruned_rgs > 0u) {
                    AddStorageRgPruned(static_cast<int64_t>(zm_pr.pruned_rgs));
                }
                if (zm_pr.surviving.empty()) {
                    SetStorageBackend("tzdb");
                    SetStorageIoTransport(IoTransportKindToName(store_src.tz->transport_kind()));
                    if (num_keys > 0u) {
                        RecordEmptyGroupedAggVariant(state, override_opts);
                        out_table = MakeEmptyTableFromSchema(node.output_types,
                                                             node.output_bindings, state.device_id);
                        if (captured_work_out != nullptr) {
                            captured_work_out->valid = false;
                        }
                        return true;
                    }
                    // Let ungrouped 0-row standard path emit exact identity aggregates.
                    return false;
                }
                if (zm_pr.pruned_rgs > 0u && zm_pr.surviving_rows * 2ULL < store_src.total_rows) {
                    // ZoneMaps pruned >50% of RowGroups: defer to ZoneMap row-span scan.
                    return false;
                }
            }
        }
        std::vector<uint8_t> active_base_slot(base_store_specs.size(), 0u);
        if (filter_prog.active) {
            for (size_t i = 0u; i < filter_prog.input_base_slots.size(); ++i) {
                active_base_slot[filter_prog.input_base_slots[i]] = 1u;
            }
        }
        for (size_t k = 0u; k < num_keys; ++k) {
            if (key_progs[k].active) {
                for (size_t j = 0u; j < key_progs[k].input_base_slots.size(); ++j) {
                    active_base_slot[key_progs[k].input_base_slots[j]] = 1u;
                }
            } else {
                active_base_slot[plain_key_slots[k]] = 1u;
            }
        }
        for (size_t a = 0u; a < eff_num_aggs; ++a) {
            if (!items[a].has_value_col) {
                continue;
            }
            if (agg_progs[a].active) {
                for (size_t j = 0u; j < agg_progs[a].input_base_slots.size(); ++j) {
                    active_base_slot[agg_progs[a].input_base_slots[j]] = 1u;
                }
            } else {
                active_base_slot[plain_agg_slots[a]] = 1u;
            }
        }
        std::vector<StoreColSpec> needed_store_specs;
        needed_store_specs.reserve(base_store_specs.size());
        for (size_t i = 0u; i < base_store_specs.size(); ++i) {
            if (active_base_slot[i] != 0u) {
                needed_store_specs.push_back(base_store_specs[i]);
            }
        }
        // Avoid eagerly loading cold VARCHAR or eviction-triggering cold secondary key/agg
        // columns under a selective filter (defer to staged filter + selective `.tzdb` fetch).
        if (filter_prog.active) {
            std::unordered_set<idx_t> filt_slots;
            for (size_t i = 0u; i < filter_prog.input_base_slots.size(); ++i) {
                filt_slots.insert(filter_prog.input_base_slots[i]);
            }
            const uint64_t budget_bytes = EstimateCoordinatedStoreBudgetBytes();
            const uint64_t cur_resident = GetStoreResidentBytesSafe(store_src);
            uint64_t total_cold_bytes = 0ULL;
            bool has_cold_secondary = false;
            for (size_t i = 0u; i < base_store_specs.size(); ++i) {
                if (active_base_slot[i] == 0u) {
                    continue;
                }
                const StoreColSpec &sp = base_store_specs[i];
                const tqex_gpu_store::ColKey ck{
                    store_src.table_hash, store_src.total_rows, sp.cidx, 0u};
                TqexTcrStorageKind sk = TQEX_TCR_STORAGE_FLAT;
                if (MapStoreLayoutToStorageKind(store_src.store->has_col(ck), sp.is_varchar, sk)) {
                    continue;
                }
                if (sp.is_varchar) {
                    return false;
                }
                if (filt_slots.find(static_cast<idx_t>(i)) == filt_slots.end()) {
                    has_cold_secondary = true;
                }
                if (store_src.tz) {
                    const uint64_t est_b = EstimateTzdbFullColGpuBytes(*store_src.tz, sp);
                    if (est_b <= std::numeric_limits<uint64_t>::max() - total_cold_bytes) {
                        total_cold_bytes += est_b;
                    } else {
                        total_cold_bytes = std::numeric_limits<uint64_t>::max();
                    }
                }
            }
            if (has_cold_secondary && store_src.tz &&
                (IsVramTightForColdCol(cur_resident, total_cold_bytes, budget_bytes) ||
                 (budget_bytes > 0ULL && cur_resident >= (budget_bytes * 3ULL) / 4ULL))) {
                return false;
            }
        }
        std::unordered_map<uint32_t, TcrDeviceColumn> resident_refs;
        if (!EnsureStoreBaseColumnRefs(state, store_src, needed_store_specs, resident_refs)) {
            return false;
        }
        base_table.row_count = store_src.total_rows;
        base_table.device_id = state.device_id;
        base_table.columns.resize(base_store_specs.size());
        for (size_t i = 0u; i < base_store_specs.size(); ++i) {
            if (active_base_slot[i] == 0u) {
                base_table.columns[i].logical_type = base_store_specs[i].logical_type;
                base_table.columns[i].dtype = base_store_specs[i].dtype;
                base_table.columns[i].row_count = store_src.total_rows;
                base_table.columns[i].device_id = state.device_id;
                continue;
            }
            std::unordered_map<uint32_t, TcrDeviceColumn>::const_iterator rit =
                resident_refs.find(base_store_specs[i].cidx);
            if (rit == resident_refs.end()) {
                return false;
            }
            TcrDeviceColumn col = ShareTcrColumn(rit->second);
            col.logical_type = base_store_specs[i].logical_type;
            base_table.columns[i] = std::move(col);
        }
#endif
    } else if (use_store_scan && deferred_non_e3_store_filter) {
#ifdef TQEX_PACKED_VARCHAR_130
        // Execute the non-E3 (e.g. VARCHAR) filtered scan node normally, then bind only the
        // columns referenced by group keys and aggregate inputs for zero-EvalVm deferred keys.
        const TcrExecNode *filt_root = mid_filter ? mid_filter : base_node;
        std::vector<StoreColSpec> scan_out_specs;
        if (!ResolveScanOutputSpecs(store_src, *base_node, scan_out_specs)) {
            return false;
        }
        std::unordered_map<uint32_t, size_t> cidx_to_filt_out;
        const size_t n_filt_out = (mid_filter && !mid_filter->projection_map.empty())
                                      ? mid_filter->projection_map.size()
                                      : scan_out_specs.size();
        for (size_t i = 0u; i < n_filt_out; ++i) {
            const size_t si = (mid_filter && !mid_filter->projection_map.empty())
                                  ? static_cast<size_t>(mid_filter->projection_map[i])
                                  : i;
            if (si < scan_out_specs.size() && !scan_out_specs[si].is_row_id) {
                if (cidx_to_filt_out.find(scan_out_specs[si].cidx) == cidx_to_filt_out.end()) {
                    cidx_to_filt_out[scan_out_specs[si].cidx] = i;
                }
            }
        }
        std::vector<uint8_t> slot_needed(base_store_specs.size(), 0u);
        for (size_t k = 0u; k < num_keys; ++k) {
            if (key_progs[k].active) {
                for (size_t j = 0u; j < key_progs[k].input_base_slots.size(); ++j) {
                    slot_needed[key_progs[k].input_base_slots[j]] = 1u;
                }
            } else {
                slot_needed[plain_key_slots[k]] = 1u;
            }
        }
        for (size_t a = 0u; a < eff_num_aggs; ++a) {
            if (!items[a].has_value_col) {
                continue;
            }
            if (agg_progs[a].active) {
                for (size_t j = 0u; j < agg_progs[a].input_base_slots.size(); ++j) {
                    slot_needed[agg_progs[a].input_base_slots[j]] = 1u;
                }
            } else {
                slot_needed[plain_agg_slots[a]] = 1u;
            }
        }
        std::vector<int64_t> slot_to_filt_out(base_store_specs.size(), -1LL);
        for (size_t i = 0u; i < base_store_specs.size(); ++i) {
            if (slot_needed[i] == 0u) {
                continue;
            }
            std::unordered_map<uint32_t, size_t>::const_iterator it =
                cidx_to_filt_out.find(base_store_specs[i].cidx);
            if (it == cidx_to_filt_out.end()) {
                return false;
            }
            slot_to_filt_out[i] = static_cast<int64_t>(it->second);
        }

        TcrDeviceTable child_tbl = ExecuteTcrExecNode(state, *filt_root);
        EnsureHostTableUploadedToGpu(state, child_tbl);
        if (num_keys > 0u && child_tbl.row_count == 0ULL) {
            RecordEmptyGroupedAggVariant(state, override_opts);
            out_table =
                MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id);
            if (captured_work_out != nullptr) {
                captured_work_out->valid = false;
            }
            return true;
        }
        if (num_keys == 0u && child_tbl.row_count == 0ULL) {
            return false;
        }
        base_table.row_count = child_tbl.row_count;
        base_table.device_id = state.device_id;
        ShareFilterBitmaskMeta(child_tbl, base_table);
        base_table.columns.resize(base_store_specs.size());
        for (size_t i = 0u; i < base_store_specs.size(); ++i) {
            if (slot_to_filt_out[i] < 0LL) {
                continue;
            }
            const size_t fidx = static_cast<size_t>(slot_to_filt_out[i]);
            if (fidx >= child_tbl.columns.size()) {
                return false;
            }
            base_table.columns[i] = ShareTcrColumn(child_tbl.columns[fidx]);
        }
#endif
    } else if (deferred_non_e3_generic_filter && mid_filter != nullptr) {
        std::vector<uint8_t> slot_needed(generic_base_col_indices.size(), 0u);
        for (size_t k = 0u; k < num_keys; ++k) {
            if (key_progs[k].active) {
                for (size_t j = 0u; j < key_progs[k].input_base_slots.size(); ++j) {
                    slot_needed[key_progs[k].input_base_slots[j]] = 1u;
                }
            } else {
                slot_needed[plain_key_slots[k]] = 1u;
            }
        }
        for (size_t a = 0u; a < eff_num_aggs; ++a) {
            if (!items[a].has_value_col) {
                continue;
            }
            if (agg_progs[a].active) {
                for (size_t j = 0u; j < agg_progs[a].input_base_slots.size(); ++j) {
                    slot_needed[agg_progs[a].input_base_slots[j]] = 1u;
                }
            } else {
                slot_needed[plain_agg_slots[a]] = 1u;
            }
        }
        std::unordered_map<size_t, size_t> base_idx_to_filt_out;
        if (!mid_filter->projection_map.empty()) {
            for (size_t fi = 0u; fi < mid_filter->projection_map.size(); ++fi) {
                const size_t bi = static_cast<size_t>(mid_filter->projection_map[fi]);
                if (base_idx_to_filt_out.find(bi) == base_idx_to_filt_out.end()) {
                    base_idx_to_filt_out[bi] = fi;
                }
            }
        } else {
            for (size_t bi = 0u; bi < base_node->output_types.size(); ++bi) {
                base_idx_to_filt_out[bi] = bi;
            }
        }
        std::vector<int64_t> slot_to_filt_out(generic_base_col_indices.size(), -1LL);
        for (size_t i = 0u; i < generic_base_col_indices.size(); ++i) {
            if (slot_needed[i] == 0u) {
                continue;
            }
            std::unordered_map<size_t, size_t>::const_iterator it =
                base_idx_to_filt_out.find(generic_base_col_indices[i]);
            if (it == base_idx_to_filt_out.end()) {
                return false;
            }
            slot_to_filt_out[i] = static_cast<int64_t>(it->second);
        }

        TcrDeviceTable child_tbl = ExecuteTcrExecNode(state, *mid_filter);
        EnsureHostTableUploadedToGpu(state, child_tbl);
        if (num_keys > 0u && child_tbl.row_count == 0ULL) {
            RecordEmptyGroupedAggVariant(state, override_opts);
            out_table =
                MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id);
            if (captured_work_out != nullptr) {
                captured_work_out->valid = false;
            }
            return true;
        }
        if (num_keys == 0u && child_tbl.row_count == 0ULL) {
            return false;
        }
        base_table.row_count = child_tbl.row_count;
        base_table.device_id = state.device_id;
        ShareFilterBitmaskMeta(child_tbl, base_table);
        base_table.columns.resize(generic_base_col_indices.size());
        for (size_t i = 0u; i < generic_base_col_indices.size(); ++i) {
            if (slot_to_filt_out[i] < 0LL) {
                continue;
            }
            const size_t fidx = static_cast<size_t>(slot_to_filt_out[i]);
            if (fidx >= child_tbl.columns.size()) {
                return false;
            }
            base_table.columns[i] = ShareTcrColumn(child_tbl.columns[fidx]);
        }
    } else {
        TcrDeviceTable child_tbl = ExecuteTcrExecNode(state, *base_node);
        EnsureHostTableUploadedToGpu(state, child_tbl);
        if (num_keys > 0u && child_tbl.row_count == 0ULL) {
            RecordEmptyGroupedAggVariant(state, override_opts);
            out_table =
                MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id);
            if (captured_work_out != nullptr) {
                captured_work_out->valid = false;
            }
            return true;
        }
        base_table.row_count = child_tbl.row_count;
        base_table.device_id = state.device_id;
        ShareFilterBitmaskMeta(child_tbl, base_table);
        base_table.columns.reserve(generic_base_col_indices.size());
        for (size_t i = 0u; i < generic_base_col_indices.size(); ++i) {
            const size_t src_c = generic_base_col_indices[i];
            if (src_c >= child_tbl.columns.size()) {
                return false;
            }
            base_table.columns.push_back(ShareTcrColumn(child_tbl.columns[src_c]));
        }
    }

    // Bind per-program input column views and validate runtime storage kinds & dtypes.
    auto bind_prog_views = [&](InlineE3SlotProgram &sp) -> bool {
        if (!sp.active) {
            return true;
        }
        sp.input_views.clear();
        sp.input_views.reserve(sp.input_base_slots.size());
        for (size_t i = 0u; i < sp.input_base_slots.size(); ++i) {
            const idx_t slot = sp.input_base_slots[i];
            if (slot >= base_table.columns.size()) {
                return false;
            }
            const TcrDeviceColumn &col = base_table.columns[slot];
            if (col.IsIndexedStoreRef() ||
                (col.storage_kind != TQEX_TCR_STORAGE_FLAT &&
                 col.storage_kind != TQEX_TCR_STORAGE_FIXED_COMP_REF) ||
                col.dtype != sp.input_expected_dtypes[i]) {
                return false;
            }
            sp.input_views.push_back(col.MakeView());
        }
        return true;
    };
    if (!bind_prog_views(filter_prog)) {
        return false;
    }
    for (size_t k = 0u; k < num_keys; ++k) {
        if (!bind_prog_views(key_progs[k])) {
            return false;
        }
    }
    for (size_t a = 0u; a < eff_num_aggs; ++a) {
        if (!bind_prog_views(agg_progs[a])) {
            return false;
        }
    }

    // Assemble work_table containing ONLY plain (non-inline) key and agg columns, plus
    // TqexGroupFusedExprInput pointing to all inline E3 filter/key/agg-input programs.
    TcrDeviceTable work_table;
    work_table.row_count = base_table.row_count;
    work_table.device_id = state.device_id;
    ShareFilterBitmaskMeta(base_table, work_table);

    std::unordered_map<idx_t, uint32_t> base_slot_to_work_col;
    auto ensure_work_col = [&](idx_t base_slot) -> uint32_t {
        std::unordered_map<idx_t, uint32_t>::const_iterator it =
            base_slot_to_work_col.find(base_slot);
        if (it != base_slot_to_work_col.end()) {
            return it->second;
        }
        const uint32_t widx = static_cast<uint32_t>(work_table.columns.size());
        work_table.columns.push_back(ShareTcrColumn(base_table.columns[base_slot]));
        base_slot_to_work_col[base_slot] = widx;
        return widx;
    };

    std::vector<TqexGroupKeySpec> key_specs(num_keys);
    std::vector<const TqexExprProgramDesc *> key_prog_ptrs(num_keys, nullptr);
    std::vector<const TqexTcrColumnView *> key_prog_col_ptrs(num_keys, nullptr);
    std::vector<uint32_t> key_prog_num_cols(num_keys, 0u);
    std::vector<LogicalType> fused_key_types(num_keys, LogicalType::BIGINT);
    std::vector<TqexTcrDType> fused_key_dtypes(num_keys, TQEX_TCR_I64);
    for (size_t k = 0u; k < num_keys; ++k) {
        std::memset(&key_specs[k], 0, sizeof(TqexGroupKeySpec));
        if (key_progs[k].active) {
            key_prog_ptrs[k] = &key_progs[k].program;
            key_prog_col_ptrs[k] =
                key_progs[k].input_views.empty() ? nullptr : &key_progs[k].input_views[0];
            key_prog_num_cols[k] = static_cast<uint32_t>(key_progs[k].input_views.size());
            fused_key_types[k] = key_progs[k].out_logical_type;
            fused_key_dtypes[k] = key_progs[k].out_dtype;
        } else {
            key_specs[k].col_idx = ensure_work_col(plain_key_slots[k]);
            fused_key_types[k] = base_table.columns[plain_key_slots[k]].logical_type;
            fused_key_dtypes[k] = base_table.columns[plain_key_slots[k]].dtype;
        }
    }

    std::vector<TqexGroupAggSpec> agg_specs(eff_num_aggs);
    std::vector<const TqexExprProgramDesc *> agg_prog_ptrs(eff_num_aggs, nullptr);
    std::vector<const TqexTcrColumnView *> agg_prog_col_ptrs(eff_num_aggs, nullptr);
    std::vector<uint32_t> agg_prog_num_cols(eff_num_aggs, 0u);
    std::vector<LogicalType> out_agg_types;
    std::vector<TqexTcrDType> out_agg_dtypes;
    std::vector<uint64_t> out_agg_vcaps;
    out_agg_types.reserve(eff_num_aggs);
    out_agg_dtypes.reserve(eff_num_aggs);
    out_agg_vcaps.reserve(eff_num_aggs);
    for (size_t a = 0u; a < eff_num_aggs; ++a) {
        std::memset(&agg_specs[a], 0, sizeof(TqexGroupAggSpec));
        agg_specs[a].agg_op = static_cast<int32_t>(items[a].agg_op);
        agg_specs[a].distinct_tier_hint = TQEX_GAGG_DISTINCT_AUTO;
        agg_specs[a].val_transform = agg_val_transforms[a];
        if (items[a].has_value_col) {
            if (agg_progs[a].active) {
                agg_prog_ptrs[a] = &agg_progs[a].program;
                agg_prog_col_ptrs[a] =
                    agg_progs[a].input_views.empty() ? nullptr : &agg_progs[a].input_views[0];
                agg_prog_num_cols[a] = static_cast<uint32_t>(agg_progs[a].input_views.size());
            } else {
                const uint32_t widx = ensure_work_col(plain_agg_slots[a]);
                agg_specs[a].value_col_idx = widx;
                const TcrDeviceColumn &vcol = work_table.columns[widx];
                if ((items[a].agg_op == TQEX_GAGG_OP_MIN || items[a].agg_op == TQEX_GAGG_OP_MAX) &&
                    agg_val_transforms[a] == static_cast<uint8_t>(TQEX_GAGG_VAL_IDENTITY) &&
                    vcol.dtype == TQEX_TCR_VARCHAR) {
                    items[a].varchar_out_cap =
                        vcol.IsStoreRef() ? 0ULL : std::max<uint64_t>(16ULL, vcol.byte_count);
                }
            }
        }
        const bool min_max_vt =
            (agg_val_transforms[a] != static_cast<uint8_t>(TQEX_GAGG_VAL_IDENTITY)) &&
            (items[a].agg_op == TQEX_GAGG_OP_MIN || items[a].agg_op == TQEX_GAGG_OP_MAX);
        out_agg_types.push_back(min_max_vt ? LogicalType::BIGINT : items[a].return_type);
        out_agg_dtypes.push_back(items[a].kernel_out_dtype);
        out_agg_vcaps.push_back(items[a].varchar_out_cap);
    }

    // Ensure non-empty work_table.columns with zero extra allocation when all inputs are inline.
    if (work_table.columns.empty()) {
        for (size_t i = 0u; i < base_table.columns.size(); ++i) {
            if (base_table.columns[i].row_count == base_table.row_count &&
                (base_table.columns[i].IsStoreRef() || base_table.columns[i].data.Data() != nullptr ||
                 base_table.row_count == 0ULL)) {
                work_table.columns.push_back(ShareTcrColumn(base_table.columns[i]));
                break;
            }
        }
    }

    TqexGroupFusedExprInput fused_input;
    std::memset(&fused_input, 0, sizeof(fused_input));
    if (filter_prog.active) {
        fused_input.filter_prog_or_null = &filter_prog.program;
        fused_input.filter_cols_or_null =
            filter_prog.input_views.empty() ? nullptr : &filter_prog.input_views[0];
        fused_input.num_filter_cols = static_cast<uint32_t>(filter_prog.input_views.size());
    }
    if (any_inline_key && !key_prog_ptrs.empty()) {
        fused_input.key_progs_or_null = &key_prog_ptrs[0];
        fused_input.key_prog_cols_or_null = &key_prog_col_ptrs[0];
        fused_input.key_prog_num_cols_or_null = &key_prog_num_cols[0];
    }
    if (any_inline_agg && !agg_prog_ptrs.empty()) {
        fused_input.agg_progs_or_null = &agg_prog_ptrs[0];
        fused_input.agg_prog_cols_or_null = &agg_prog_col_ptrs[0];
        fused_input.agg_prog_num_cols_or_null = &agg_prog_num_cols[0];
    }

    GroupedAggExecOptions eff_opts;
    if (override_opts != nullptr) {
        eff_opts = *override_opts;
    }
    if (eff_opts.estimated_ndv == 0ULL && num_keys > 0u) {
        eff_opts.estimated_ndv = EstimateGroupedAggNdv(state, node, base_table.row_count);
    }
    const bool use_f2_topk =
        can_f2_topk &&
        (base_table.row_count <= 2097152ULL ||
         (eff_opts.estimated_ndv > 0ULL && eff_opts.estimated_ndv <= 524288ULL));
    if (has_limit && !use_f2_topk && !can_a7_or_bitmask_only && !can_val_transform_direct) {
        return false;
    }
    if (!has_limit && num_keys > 0u && any_inline_key && eff_opts.estimated_ndv == 0ULL &&
        base_table.row_count >= 2000000ULL) {
        eff_opts.estimated_ndv = std::min<uint64_t>(base_table.row_count, 262144ULL);
    }

    GroupedAggExecOptions dispatch_opts = eff_opts;
    if (use_f2_topk) {
        // Dispatch single-pass register-fused F2 over all surviving rows, then apply tiny GPU
        // SortV2 Top-K / Slice over the compact output groups.
        dispatch_opts.has_limit = false;
        dispatch_opts.limit_k = 0ULL;
        dispatch_opts.offset_m = 0ULL;
        dispatch_opts.order_by_agg_idx = std::numeric_limits<uint32_t>::max();
    }

    const bool has_any_fused_prog = filter_prog.active || any_inline_key || any_inline_agg;
    const TqexGroupFusedExprInput *fused_ptr = has_any_fused_prog ? &fused_input : nullptr;

    TcrDeviceBuffer d_rep_row_ids;
    std::vector<TcrDeviceColumn> out_key_cols;
    std::vector<TcrDeviceColumn> out_agg_cols;
    TqexGroupAggResultDesc res_desc;
    std::memset(&res_desc, 0, sizeof(res_desc));

    const bool has_any_filter = filter_prog.active || base_table.has_filter_bitmask;
    bool agg_unsupported = false;
    try {
        RunGroupedAggWithRetry(state, work_table, key_specs, agg_specs, out_agg_types,
                               out_agg_dtypes, out_agg_vcaps, variant_hint, true, &dispatch_opts,
                               d_rep_row_ids, out_key_cols, out_agg_cols, res_desc, fused_ptr,
                               has_any_fused_prog ? &fused_key_types : nullptr,
                               has_any_fused_prog ? &fused_key_dtypes : nullptr,
                               any_val_transform_agg ? &agg_unsupported : nullptr);
    } catch (const OutOfRangeException &) {
        // In F1 (`num_keys == 0`) or whenever no key/agg expression could have run on a
        // filtered-out row, overflow is guaranteed to be on a surviving row -> rethrow directly!
        // In F2 with both a filter and key/agg expressions, a high-NDV internal fallback could
        // evaluate expressions before masking; defer to compacted filter->agg which rethrows on
        // surviving-row overflow and returns exact SQL results if only filtered-out rows overflowed.
        if (num_keys > 0u && has_any_filter && (any_inline_key || any_inline_agg)) {
            return false;
        }
        throw;
    }
    if (agg_unsupported) {
        return false;
    }

    TcrDeviceTable out;
    out.row_count = res_desc.out_num_groups;
    out.device_id = state.device_id;
    out.bindings = node.output_bindings;
    out.columns.reserve(num_keys + num_aggs);

    for (size_t k = 0u; k < out_key_cols.size(); ++k) {
        out.columns.push_back(std::move(out_key_cols[k]));
    }
    if (!synthetic_count) {
        for (size_t a = 0u; a < out_agg_cols.size(); ++a) {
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

    // Complete F2-TopK (`ORDER BY agg ... LIMIT K` or unordered `LIMIT K`) on compact output groups.
    if (use_f2_topk) {
        if (out.row_count == 0ULL || eff_opts.offset_m >= out.row_count ||
            eff_opts.limit_k == 0ULL) {
            out = MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id);
        } else if (has_order_limit) {
            const uint64_t out_cap =
                std::min<uint64_t>(eff_opts.limit_k, out.row_count - eff_opts.offset_m);
            const size_t ord_col_idx = num_keys + static_cast<size_t>(eff_opts.order_by_agg_idx);
            TcrDeviceTable key_tbl;
            key_tbl.row_count = out.row_count;
            key_tbl.device_id = state.device_id;
            key_tbl.columns.push_back(ShareTcrColumn(out.columns[ord_col_idx]));

            TqexSortKeySpec ks;
            std::memset(&ks, 0, sizeof(ks));
            ks.col_idx = 0u;
            ks.order_flags = TQEX_TCR_ORDER_NULLS_LAST |
                             (eff_opts.order_desc ? TQEX_TCR_ORDER_DESC : TQEX_TCR_ORDER_ASC);
            std::vector<TqexTcrColumnView> kviews;
            const TqexTcrTableDesc kdesc = BuildSortOrKeyTableDescFlexSafe(key_tbl, state.device_id, kviews);

            TqexSortPlanDesc splan;
            std::memset(&splan, 0, sizeof(splan));
            splan.num_keys = 1u;
            splan.stable_tiebreak = 1u;
            splan.has_limit = 1u;
            splan.limit_k = out_cap;
            splan.offset_m = eff_opts.offset_m;
            splan.keys = &ks;

            TcrDeviceBuffer d_top_ids(out_cap * sizeof(uint32_t), state.device_id);
            uint64_t top_cnt = 0ULL;
            DispatchSortV2MultiKey(kdesc, splan, d_top_ids.As<uint32_t>(), &top_cnt,
                                   state.device_id);
            state.RecordKernelLaunch(1ULL);
            if (top_cnt == 0ULL) {
                out = MakeEmptyTableFromSchema(node.output_types, node.output_bindings,
                                               state.device_id);
            } else {
                out = GatherTcrTable(out, d_top_ids.As<int32_t>(), top_cnt, false, state.device_id);
                out.bindings = node.output_bindings;
            }
        } else {
            out = SliceTcrTable(out, eff_opts.offset_m, eff_opts.limit_k, state.device_id);
        }
    }

    // Apply any deferred bijective integral compression strictly to the compact final group keys.
    if (any_deferred_compress_key) {
        for (size_t k = 0u; k < num_keys && k < out.columns.size(); ++k) {
            if (!deferred_compress_progs[k].active) {
                continue;
            }
            if (out.row_count == 0ULL) {
                out.columns[k] = AllocateDeviceColumn(node.output_types[k],
                                                      deferred_compress_progs[k].out_dtype, 0ULL,
                                                      0ULL, true, state.device_id);
            } else {
                std::vector<const TcrDeviceColumn *> single_in(1u, &out.columns[k]);
                out.columns[k] = RunCompiledProgramOnGpu(state, deferred_compress_progs[k].program,
                                                         single_in, node.output_types[k]);
            }
        }
    }

    if (captured_work_out != nullptr) {
        captured_work_out->valid = false;
    }
    out_table = std::move(out);
    return true;
}

#ifdef TQEX_PACKED_VARCHAR_130

// Single-pass fused input preparation for `AGGREGATE -> [0..2 PROJECTION] -> [FILTER]? -> SEQ_SCAN`
// when at least one group key is a conditional zero-literal VARCHAR CASE expression
// (`CASE WHEN <cond> THEN <str_col> ELSE ''|NULL END` or symmetric) whose source VARCHAR column
// is not needed unmasked elsewhere: evaluates filters to compact row IDs, skips eager
// materialization of `<str_col>`, replays needed projection columns strictly on surviving rows,
// and computes each conditional key with ONE conditional `GatherTcrColumn` over the store-ref.
bool TryPrepareFusedCondCaseAggInput(TcrExecRuntimeState &state, const TcrExecNode &agg_node,
                                     TcrDeviceTable &input_out,
                                     std::vector<TcrDeviceColumn> &pre_eval_keys_out,
                                     std::vector<uint8_t> &has_pre_eval_key_out,
                                     bool &empty_result_out) {
    empty_result_out = false;
    pre_eval_keys_out.clear();
    has_pre_eval_key_out.clear();

    if (!state.forced_variant.empty() || agg_node.groups.empty() ||
        agg_node.children.size() != 1u || !agg_node.children[0]) {
        return false;
    }

    // Peel 0..2 PROJECTION nodes and an optional FILTER node down to a resident SEQ_SCAN.
    std::vector<const TcrExecNode *> proj_chain;
    const TcrExecNode *cur = agg_node.children[0].get();
    while (cur != nullptr && cur->kind == TcrExecNodeKind::PROJECTION && proj_chain.size() < 2u) {
        if (cur->children.size() != 1u || !cur->children[0] ||
            cur->expressions.size() != cur->output_bindings.size()) {
            return false;
        }
        for (size_t i = 0u; i < cur->expressions.size(); ++i) {
            if (!cur->expressions[i]) {
                return false;
            }
            CheckNonBinaryCollationOrThrow(*cur->expressions[i]);
            if (cur->expressions[i]->IsVolatile() || cur->expressions[i]->HasSubquery() ||
                ExprContainsErrorFunction(*cur->expressions[i])) {
                return false;
            }
        }
        proj_chain.push_back(cur);
        cur = cur->children[0].get();
    }

    const TcrExecNode *extra_filter = nullptr;
    if (cur != nullptr && cur->kind == TcrExecNodeKind::FILTER && cur->children.size() == 1u &&
        cur->children[0]) {
        extra_filter = cur;
        cur = cur->children[0].get();
    }
    if (cur == nullptr || cur->kind != TcrExecNodeKind::SEQ_SCAN || !cur->table_function.function) {
        return false;
    }
    const TcrExecNode *scan_node = cur;

    StoreScanSource src;
    if (!TryResolveStoreScanSource(state, *scan_node, src)) {
        return false;
    }
    if (src.total_rows == 0ULL ||
        src.total_rows > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
        return false;
    }

    std::vector<StoreColSpec> scan_out_specs;
    if (!ResolveScanOutputSpecs(src, *scan_node, scan_out_specs)) {
        return false;
    }
    std::vector<StoreColSpec> final_out_specs;
    const vector<ColumnBinding> &final_bindings =
        extra_filter ? extra_filter->output_bindings : scan_node->output_bindings;
    if (extra_filter && !extra_filter->projection_map.empty()) {
        final_out_specs.reserve(extra_filter->projection_map.size());
        for (size_t i = 0u; i < extra_filter->projection_map.size(); ++i) {
            const idx_t src_i = extra_filter->projection_map[i];
            if (src_i >= scan_out_specs.size()) {
                return false;
            }
            final_out_specs.push_back(scan_out_specs[src_i]);
        }
    } else {
        final_out_specs = scan_out_specs;
    }
    if (final_out_specs.size() != final_bindings.size()) {
        return false;
    }

    std::unordered_map<uint64_t, size_t> scan_bmap;
    scan_bmap.reserve(final_bindings.size());
    for (size_t i = 0u; i < final_bindings.size(); ++i) {
        scan_bmap[PackBindingKey(final_bindings[i])] = i;
    }

    std::vector<std::unordered_map<uint64_t, size_t>> proj_bmaps(proj_chain.size());
    for (size_t p = 0u; p < proj_chain.size(); ++p) {
        const TcrExecNode &pn = *proj_chain[p];
        proj_bmaps[p].reserve(pn.output_bindings.size());
        for (size_t i = 0u; i < pn.output_bindings.size(); ++i) {
            proj_bmaps[p][PackBindingKey(pn.output_bindings[i])] = i;
        }
    }

    auto try_zero_lit = [](const Expression *ex, bool &is_null_out) -> bool {
        if (ex == nullptr) {
            is_null_out = true;
            return true;
        }
        if (ex->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
            const Value &v = ex->Cast<BoundConstantExpression>().value;
            if (v.IsNull()) {
                is_null_out = true;
                return true;
            }
            if (v.type().id() == LogicalTypeId::VARCHAR && StringValue::Get(v).empty()) {
                is_null_out = false;
                return true;
            }
        }
        return false;
    };

    auto resolve_bare_slot = [](const Expression *ex,
                                const std::unordered_map<uint64_t, size_t> &bmap,
                                size_t num_cols, size_t &slot_out) -> bool {
        if (ex == nullptr) {
            return false;
        }
        const ExpressionClass cls = ex->GetExpressionClass();
        if (cls == ExpressionClass::BOUND_COLUMN_REF) {
            const BoundColumnRefExpression &cr = ex->Cast<BoundColumnRefExpression>();
            if (cr.depth != 0) {
                return false;
            }
            std::unordered_map<uint64_t, size_t>::const_iterator it =
                bmap.find(PackBindingKey(cr.binding));
            if (it == bmap.end() || it->second >= num_cols) {
                return false;
            }
            slot_out = it->second;
            return true;
        }
        if (cls == ExpressionClass::BOUND_REF) {
            const BoundReferenceExpression &br = ex->Cast<BoundReferenceExpression>();
            if (br.index >= num_cols) {
                return false;
            }
            slot_out = static_cast<size_t>(br.index);
            return true;
        }
        return false;
    };

    // Trace a bare column reference through `proj_chain` (passthroughs only) to a VARCHAR store col.
    auto trace_varchar_store_slot = [&](const Expression *ex, const LogicalType &expected_type,
                                        size_t &scan_slot_out) -> bool {
        const Expression *cur_ex = ex;
        for (size_t p = 0u; p < proj_chain.size(); ++p) {
            size_t slot = 0u;
            if (!resolve_bare_slot(cur_ex, proj_bmaps[p], proj_chain[p]->expressions.size(),
                                   slot)) {
                return false;
            }
            const Expression *pe = proj_chain[p]->expressions[slot].get();
            if (pe == nullptr || pe->return_type != expected_type) {
                return false;
            }
            cur_ex = pe;
        }
        size_t sslot = 0u;
        if (!resolve_bare_slot(cur_ex, scan_bmap, final_out_specs.size(), sslot)) {
            return false;
        }
        const StoreColSpec &sp = final_out_specs[sslot];
        if (!sp.is_varchar || sp.is_row_id || sp.logical_type != expected_type) {
            return false;
        }
        scan_slot_out = sslot;
        return true;
    };

    auto mark_expr_slots = [](const Expression &expr,
                              const std::unordered_map<uint64_t, size_t> &bmap,
                              std::vector<uint8_t> &needed) -> bool {
        std::unordered_set<uint64_t> binds;
        std::unordered_set<idx_t> refs;
        bool bad = false;
        if (!CollectExprRefsRecursive(expr, binds, refs, bad) || bad) {
            return false;
        }
        for (std::unordered_set<uint64_t>::const_iterator it = binds.begin(); it != binds.end();
             ++it) {
            std::unordered_map<uint64_t, size_t>::const_iterator sit = bmap.find(*it);
            if (sit == bmap.end() || sit->second >= needed.size()) {
                return false;
            }
            needed[sit->second] = 1u;
        }
        for (std::unordered_set<idx_t>::const_iterator it = refs.begin(); it != refs.end(); ++it) {
            if (*it >= needed.size()) {
                return false;
            }
            needed[*it] = 1u;
        }
        return true;
    };

    const size_t num_keys = agg_node.groups.size();
    std::vector<CondZeroLitVarcharCaseSpec> case_specs(num_keys);
    bool any_candidate_case = false;

    const std::unordered_map<uint64_t, size_t> &top_bmap =
        proj_chain.empty() ? scan_bmap : proj_bmaps[0];
    const size_t top_ncols =
        proj_chain.empty() ? final_out_specs.size() : proj_chain[0]->expressions.size();
    std::vector<uint8_t> top_needed(top_ncols, 0u);

    for (size_t k = 0u; k < num_keys; ++k) {
        if (!agg_node.groups[k]) {
            return false;
        }
        const Expression &ke = *agg_node.groups[k];
        CheckNonBinaryCollationOrThrow(ke);
        if (ExprContainsErrorFunction(ke)) {
            return false;
        }
        bool matched = false;
        if (ke.GetExpressionClass() == ExpressionClass::BOUND_CASE &&
            ke.return_type.id() == LogicalTypeId::VARCHAR) {
            const BoundCaseExpression &ce = ke.Cast<BoundCaseExpression>();
            if (ce.case_checks.size() == 1u && ce.case_checks[0].when_expr &&
                ce.case_checks[0].then_expr && !ce.case_checks[0].when_expr->IsVolatile() &&
                !ce.case_checks[0].when_expr->HasSubquery()) {
                size_t vslot = 0u;
                bool lit_null = false;
                if (trace_varchar_store_slot(ce.case_checks[0].then_expr.get(), ce.return_type,
                                             vslot) &&
                    try_zero_lit(ce.else_expr.get(), lit_null)) {
                    case_specs[k].active = true;
                    case_specs[k].when_expr = ce.case_checks[0].when_expr.get();
                    case_specs[k].src_slot = vslot;
                    case_specs[k].col_on_then = true;
                    case_specs[k].lit_is_null = lit_null;
                    matched = true;
                } else if (try_zero_lit(ce.case_checks[0].then_expr.get(), lit_null) &&
                           trace_varchar_store_slot(ce.else_expr.get(), ce.return_type, vslot)) {
                    case_specs[k].active = true;
                    case_specs[k].when_expr = ce.case_checks[0].when_expr.get();
                    case_specs[k].src_slot = vslot;
                    case_specs[k].col_on_then = false;
                    case_specs[k].lit_is_null = lit_null;
                    matched = true;
                }
            }
        }
        if (matched) {
            if (!mark_expr_slots(*case_specs[k].when_expr, top_bmap, top_needed)) {
                return false;
            }
            any_candidate_case = true;
        } else {
            if (!mark_expr_slots(ke, top_bmap, top_needed)) {
                return false;
            }
        }
    }
    if (!any_candidate_case) {
        return false;
    }

    for (size_t a = 0u; a < agg_node.expressions.size(); ++a) {
        if (!agg_node.expressions[a] ||
            agg_node.expressions[a]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) {
            return false;
        }
        const BoundAggregateExpression &agg =
            agg_node.expressions[a]->Cast<BoundAggregateExpression>();
        for (size_t c = 0u; c < agg.children.size(); ++c) {
            if (agg.children[c] && !mark_expr_slots(*agg.children[c], top_bmap, top_needed)) {
                return false;
            }
        }
        if (agg.filter && !mark_expr_slots(*agg.filter, top_bmap, top_needed)) {
            return false;
        }
    }

    std::vector<std::vector<uint8_t>> proj_needed(proj_chain.size());
    std::vector<uint8_t> direct_needed_slot(final_out_specs.size(), 0u);
    auto propagate_needed = [&]() -> bool {
        direct_needed_slot.assign(final_out_specs.size(), 0u);
        if (proj_chain.empty()) {
            direct_needed_slot = top_needed;
            return true;
        }
        proj_needed[0] = top_needed;
        for (size_t p = 1u; p < proj_chain.size(); ++p) {
            proj_needed[p].assign(proj_chain[p]->expressions.size(), 0u);
        }
        for (size_t p = 0u; p < proj_chain.size(); ++p) {
            const TcrExecNode &pn = *proj_chain[p];
            const std::unordered_map<uint64_t, size_t> &next_bmap =
                (p + 1u < proj_chain.size()) ? proj_bmaps[p + 1u] : scan_bmap;
            std::vector<uint8_t> &next_needed =
                (p + 1u < proj_chain.size()) ? proj_needed[p + 1u] : direct_needed_slot;
            for (size_t s = 0u; s < pn.expressions.size(); ++s) {
                if (pn.expressions[s]->CanThrow()) {
                    proj_needed[p][s] = 1u;
                }
                if (proj_needed[p][s] != 0u) {
                    if (!mark_expr_slots(*pn.expressions[s], next_bmap, next_needed)) {
                        return false;
                    }
                }
            }
        }
        return true;
    };
    if (!propagate_needed()) {
        return false;
    }

    // Disable fusion for any CASE key whose source VARCHAR column is also needed unmasked.
    bool any_fused_case = false;
    bool disabled_any = false;
    for (size_t k = 0u; k < num_keys; ++k) {
        if (!case_specs[k].active) {
            continue;
        }
        if (direct_needed_slot[case_specs[k].src_slot] != 0u) {
            case_specs[k].active = false;
            if (!mark_expr_slots(*agg_node.groups[k], top_bmap, top_needed)) {
                return false;
            }
            disabled_any = true;
        } else {
            any_fused_case = true;
        }
    }
    if (!any_fused_case) {
        return false;
    }
    if (disabled_any && !propagate_needed()) {
        return false;
    }

    // Step 1: Evaluate scan/filter predicates to compact surviving row IDs.
    std::unordered_map<uint32_t, TcrDeviceColumn> resident_refs;
    bool has_sel = false;
    TcrDeviceBuffer d_surv_ids;
    uint64_t surviving = src.total_rows;
    TcrDeviceBuffer direct_bitmask;
    if (!TryEvalStoreScanFiltersToSelection(state, src, *scan_node, extra_filter, scan_out_specs,
                                            resident_refs, has_sel, d_surv_ids, surviving, nullptr,
                                            false, /*allow_varchar_lazy_mask=*/false,
                                            /*defer_select_nonzero_for_lazy_mask=*/true,
                                            &direct_bitmask)) {
        return false;
    }

    if (has_sel && surviving == 0ULL) {
        empty_result_out = true;
        return true;
    }
    if (has_sel && !direct_bitmask.Empty() && surviving > src.total_rows / 4ULL &&
        surviving > kMaxDirectRowIdsCompactVarcharRows) {
        std::vector<TcrDeviceColumn> full_cols;
        if (!MaterializeSelectedStoreColsOnGpu(state, src, final_out_specs, nullptr, src.total_rows,
                                               resident_refs, full_cols)) {
            return false;
        }
        TcrDeviceTable cur_tbl;
        cur_tbl.row_count = src.total_rows;
        cur_tbl.device_id = state.device_id;
        cur_tbl.bindings = final_bindings;
        cur_tbl.columns = std::move(full_cols);
        cur_tbl.filter_bitmask = std::move(direct_bitmask);
        cur_tbl.has_filter_bitmask = true;
        cur_tbl.has_filter_surviving_count = true;
        cur_tbl.filter_surviving_count = surviving;
        for (size_t p = proj_chain.size(); p > 0u; --p) {
            cur_tbl = ExecuteProjectionNodeWithInput(state, *proj_chain[p - 1u], std::move(cur_tbl));
        }
        input_out = std::move(cur_tbl);
        return true;
    }
    if (has_sel && d_surv_ids.Empty() && surviving > 0ULL) {
        if (direct_bitmask.Empty()) {
            return false;
        }
        const uint64_t alloc_rows =
            (surviving <= src.total_rows) ? surviving : src.total_rows;
        d_surv_ids.Allocate(alloc_rows * sizeof(uint32_t), state.device_id);
        const TcrPrimitivesApiTable &papi = GetTcrPrimitivesApi();
        CheckTcrStatus(papi.select_nonzero(nullptr, direct_bitmask.As<uint64_t>(), src.total_rows,
                                           d_surv_ids.As<uint32_t>(), &surviving, state.device_id),
                       "FusedCondCaseAgg:select_nonzero");
        state.RecordKernelLaunch(1ULL);
        if (surviving == 0ULL) {
            empty_result_out = true;
            return true;
        }
        has_sel = (surviving < src.total_rows);
    }

    const uint64_t out_rows = has_sel ? surviving : src.total_rows;

    auto finish_standard_with_sel = [&]() -> bool {
        std::vector<TcrDeviceColumn> full_cols;
        try {
            if (!MaterializeSelectedStoreColsOnGpu(
                    state, src, final_out_specs, has_sel ? d_surv_ids.As<int32_t>() : nullptr,
                    out_rows, resident_refs, full_cols, has_sel ? &d_surv_ids : nullptr)) {
                return false;
            }
        } catch (const OutOfRangeException &) {
            return false;
        }
        TcrDeviceTable cur_tbl;
        cur_tbl.row_count = out_rows;
        cur_tbl.device_id = state.device_id;
        cur_tbl.bindings = final_bindings;
        cur_tbl.columns = std::move(full_cols);
        for (size_t p = proj_chain.size(); p > 0u; --p) {
            cur_tbl = ExecuteProjectionNodeWithInput(state, *proj_chain[p - 1u], std::move(cur_tbl));
        }
        pre_eval_keys_out.clear();
        has_pre_eval_key_out.clear();
        input_out = std::move(cur_tbl);
        return true;
    };

    // Step 2: Ensure every fused conditional VARCHAR source column is a resident store-ref.
    std::vector<StoreColSpec> fused_ensure_specs;
    std::unordered_set<uint32_t> fused_seen_cidx;
    const uint64_t budget_bytes = EstimateCoordinatedStoreBudgetBytes();
    const uint64_t cur_resident = GetStoreResidentBytesSafe(src);
    for (size_t k = 0u; k < num_keys; ++k) {
        if (!case_specs[k].active) {
            continue;
        }
        const StoreColSpec &sp = final_out_specs[case_specs[k].src_slot];
        if (fused_seen_cidx.find(sp.cidx) != fused_seen_cidx.end()) {
            continue;
        }
        fused_seen_cidx.insert(sp.cidx);
        if (resident_refs.find(sp.cidx) != resident_refs.end()) {
            continue;
        }
        const tqex_gpu_store::ColKey key{src.table_hash, src.total_rows, sp.cidx, 0u};
        TqexTcrStorageKind sk = TQEX_TCR_STORAGE_FLAT;
        if (MapStoreLayoutToStorageKind(src.store->has_col(key), true, sk)) {
            resident_refs[sp.cidx] = MakeStoreRefColumn(
                sp.logical_type, sp.dtype, sk, src.table_hash, src.total_rows, sp.cidx, true,
                state.device_id);
        } else {
            uint64_t est_b = 0ULL;
            if (has_sel && src.tz &&
                ShouldSelectiveFetchColdTzdbCol(src, sp, out_rows, cur_resident, budget_bytes,
                                                est_b)) {
                return finish_standard_with_sel();
            }
            fused_ensure_specs.push_back(sp);
        }
    }
    if (!fused_ensure_specs.empty() &&
        !EnsureStoreBaseColumnRefs(state, src, fused_ensure_specs, resident_refs)) {
        return finish_standard_with_sel();
    }
    for (size_t k = 0u; k < num_keys; ++k) {
        if (!case_specs[k].active) {
            continue;
        }
        const uint32_t cidx = final_out_specs[case_specs[k].src_slot].cidx;
        std::unordered_map<uint32_t, TcrDeviceColumn>::const_iterator rit =
            resident_refs.find(cidx);
        if (rit == resident_refs.end() || !rit->second.IsStoreRef() ||
            rit->second.dtype != TQEX_TCR_VARCHAR) {
            return finish_standard_with_sel();
        }
    }

    // Step 3: Materialize ONLY directly-needed scan columns (skipping fused conditional VARCHARs).
    std::vector<StoreColSpec> direct_specs;
    std::vector<size_t> direct_slot_indices;
    direct_specs.reserve(final_out_specs.size());
    direct_slot_indices.reserve(final_out_specs.size());
    for (size_t s = 0u; s < final_out_specs.size(); ++s) {
        if (direct_needed_slot[s] != 0u) {
            direct_specs.push_back(final_out_specs[s]);
            direct_slot_indices.push_back(s);
        }
    }
    std::vector<TcrDeviceColumn> direct_cols;
    try {
        if (!MaterializeSelectedStoreColsOnGpu(
                state, src, direct_specs, has_sel ? d_surv_ids.As<int32_t>() : nullptr, out_rows,
                resident_refs, direct_cols, has_sel ? &d_surv_ids : nullptr)) {
            return finish_standard_with_sel();
        }
    } catch (const OutOfRangeException &) {
        return finish_standard_with_sel();
    }

    TcrDeviceTable cur_tbl;
    cur_tbl.row_count = out_rows;
    cur_tbl.device_id = state.device_id;
    cur_tbl.bindings = final_bindings;
    cur_tbl.columns.resize(final_out_specs.size());
    for (size_t s = 0u; s < final_out_specs.size(); ++s) {
        cur_tbl.columns[s].logical_type = final_out_specs[s].logical_type;
        cur_tbl.columns[s].dtype = final_out_specs[s].dtype;
        cur_tbl.columns[s].row_count = out_rows;
        cur_tbl.columns[s].device_id = state.device_id;
    }
    for (size_t j = 0u; j < direct_slot_indices.size(); ++j) {
        cur_tbl.columns[direct_slot_indices[j]] = std::move(direct_cols[j]);
    }

    // Step 4: Replay needed slots of `proj_chain` strictly on the compact `out_rows` table.
    for (size_t p = proj_chain.size(); p > 0u; --p) {
        const TcrExecNode &pn = *proj_chain[p - 1u];
        const std::vector<uint8_t> &pneed = proj_needed[p - 1u];
        TcrDeviceTable next_tbl;
        next_tbl.row_count = cur_tbl.row_count;
        next_tbl.device_id = state.device_id;
        next_tbl.bindings = pn.output_bindings;
        next_tbl.columns.reserve(pn.expressions.size());
        std::unordered_map<const Expression *, size_t, CseExprKeyHash, CseExprKeyEqual> cse_cache;
        cse_cache.reserve(pn.expressions.size());
        for (size_t s = 0u; s < pn.expressions.size(); ++s) {
            const Expression &e = *pn.expressions[s];
            if (pneed[s] == 0u) {
                TcrDeviceColumn placeholder;
                placeholder.logical_type = e.return_type;
                TqexTcrDType pdt = TQEX_TCR_I64;
                TryMapLogicalTypeToBridgeDType(e.return_type, pdt);
                placeholder.dtype = pdt;
                placeholder.row_count = cur_tbl.row_count;
                placeholder.device_id = state.device_id;
                next_tbl.columns.push_back(std::move(placeholder));
                continue;
            }
            const bool cse_ok = IsExprEligibleForCse(e);
            if (cse_ok) {
                std::unordered_map<const Expression *, size_t, CseExprKeyHash,
                                   CseExprKeyEqual>::const_iterator cit = cse_cache.find(&e);
                if (cit != cse_cache.end()) {
                    next_tbl.columns.push_back(ShareTcrColumn(next_tbl.columns[cit->second]));
                    continue;
                }
            }
            const ExpressionClass ecls = e.GetExpressionClass();
            if (ecls == ExpressionClass::BOUND_COLUMN_REF) {
                const BoundColumnRefExpression &cr = e.Cast<BoundColumnRefExpression>();
                idx_t col_idx = 0;
                if (cur_tbl.FindColumnByBinding(cr.binding, col_idx) &&
                    col_idx < cur_tbl.columns.size() &&
                    cur_tbl.columns[col_idx].logical_type == cr.return_type) {
                    TcrDeviceColumn shared = ShareTcrColumn(cur_tbl.columns[col_idx]);
                    shared.logical_type = cr.return_type;
                    const size_t out_idx = next_tbl.columns.size();
                    next_tbl.columns.push_back(std::move(shared));
                    if (cse_ok) {
                        cse_cache[&e] = out_idx;
                    }
                    continue;
                }
            } else if (ecls == ExpressionClass::BOUND_REF) {
                const BoundReferenceExpression &br = e.Cast<BoundReferenceExpression>();
                if (br.index < cur_tbl.columns.size() &&
                    cur_tbl.columns[br.index].logical_type == br.return_type) {
                    TcrDeviceColumn shared = ShareTcrColumn(cur_tbl.columns[br.index]);
                    shared.logical_type = br.return_type;
                    const size_t out_idx = next_tbl.columns.size();
                    next_tbl.columns.push_back(std::move(shared));
                    if (cse_ok) {
                        cse_cache[&e] = out_idx;
                    }
                    continue;
                }
            }
            const size_t out_idx = next_tbl.columns.size();
            next_tbl.columns.push_back(
                EvaluateExprOnGpu(state, cur_tbl, e, ExprLoweringSite::PROJECTION));
            if (cse_ok) {
                cse_cache[&e] = out_idx;
            }
        }
        cur_tbl = std::move(next_tbl);
    }

    // Step 5: Evaluate each fused conditional VARCHAR CASE group key with ONE conditional gather.
    TcrDeviceColumn base_rids_col;
    base_rids_col.logical_type = LogicalType::INTEGER;
    base_rids_col.dtype = TQEX_TCR_I32;
    base_rids_col.row_count = out_rows;
    base_rids_col.device_id = state.device_id;
    if (has_sel) {
        base_rids_col.data = d_surv_ids.Share();
    } else {
        base_rids_col.data = MakeArangeI32OnGpu(0LL, out_rows, state.device_id);
        state.RecordKernelLaunch(1ULL);
    }

    auto is_store_col_all_valid = [&](const StoreColSpec &sp,
                                      const TcrDeviceColumn &ref_col) -> bool {
        if (!ref_col.has_nulls) {
            return true;
        }
        if (src.tz && sp.cidx < src.tz->num_cols()) {
            const uint32_t nrgs = src.tz->rg_count();
            for (uint32_t rg = 0u; rg < nrgs; ++rg) {
                const TzdbChunkDesc &cd = src.tz->chunk(sp.cidx, rg);
                if (cd.row_count > 0u &&
                    (cd.validity_mode != TZDB_VAL_ALL_VALID || cd.zone_map.null_count != 0ULL)) {
                    return false;
                }
            }
            return true;
        }
        return false;
    };

    pre_eval_keys_out.resize(num_keys);
    has_pre_eval_key_out.assign(num_keys, 0u);
    std::unordered_map<const Expression *, size_t, CseExprKeyHash, CseExprKeyEqual> key_cse;
    for (size_t k = 0u; k < num_keys; ++k) {
        if (!case_specs[k].active) {
            continue;
        }
        const Expression &ke = *agg_node.groups[k];
        const bool cse_ok = IsExprEligibleForCse(ke);
        if (cse_ok) {
            std::unordered_map<const Expression *, size_t, CseExprKeyHash,
                               CseExprKeyEqual>::const_iterator cit = key_cse.find(&ke);
            if (cit != key_cse.end()) {
                pre_eval_keys_out[k] = ShareTcrColumn(pre_eval_keys_out[cit->second]);
                has_pre_eval_key_out[k] = 1u;
                continue;
            }
        }
        const CondZeroLitVarcharCaseSpec &fc = case_specs[k];
        TcrDeviceColumn cond =
            EvaluateExprOnGpu(state, cur_tbl, *fc.when_expr, ExprLoweringSite::GROUP_BY_KEY);
        if (cond.IsStoreRef()) {
            EnsureFlatOnGpu(cond, state.device_id);
        }
        if (cond.dtype != TQEX_TCR_BOOL) {
            cond = CastColumnOnGpu(state, cond, LogicalType::BOOLEAN);
        }

        TqexExprProgramDesc idx_prog;
        std::memset(&idx_prog, 0, sizeof(idx_prog));
        idx_prog.num_instructions = 4u;
        idx_prog.output_reg = 3u;
        idx_prog.output_dtype = TQEX_TCR_I32;
        idx_prog.num_inputs = 2u;
        idx_prog.max_live_regs = 4u;

        idx_prog.instructions[0].opcode = TQEX_EOP_COLUMN;
        idx_prog.instructions[0].dst_reg = 0u;
        idx_prog.instructions[0].src0_reg = 0u;
        idx_prog.instructions[0].result_type = TQEX_TCR_I32;

        idx_prog.instructions[1].opcode = TQEX_EOP_COLUMN;
        idx_prog.instructions[1].dst_reg = 1u;
        idx_prog.instructions[1].src0_reg = 1u;
        idx_prog.instructions[1].result_type = TQEX_TCR_BOOL;

        idx_prog.instructions[2].opcode = TQEX_EOP_CONSTANT;
        idx_prog.instructions[2].dst_reg = 2u;
        idx_prog.instructions[2].result_type = TQEX_TCR_I32;
        idx_prog.instructions[2].imm_i64 = -1LL;

        idx_prog.instructions[3].opcode = TQEX_EOP_CASE_WHEN;
        idx_prog.instructions[3].dst_reg = 3u;
        idx_prog.instructions[3].src0_reg = 1u;
        idx_prog.instructions[3].src1_reg = fc.col_on_then ? 0u : 2u;
        idx_prog.instructions[3].src2_reg = fc.col_on_then ? 2u : 0u;
        idx_prog.instructions[3].result_type = TQEX_TCR_I32;

        std::vector<const TcrDeviceColumn *> idx_ins;
        idx_ins.reserve(2u);
        idx_ins.push_back(&base_rids_col);
        idx_ins.push_back(&cond);
        TcrDeviceColumn gather_idx =
            RunCompiledProgramOnGpu(state, idx_prog, idx_ins, LogicalType::INTEGER);

        const StoreColSpec &src_sp = final_out_specs[fc.src_slot];
        const TcrDeviceColumn &store_ref = resident_refs[src_sp.cidx];
        TcrDeviceColumn res;
        try {
            res = GatherTcrColumn(store_ref, gather_idx.data.As<int32_t>(), out_rows,
                                  /*allow_null_sentinel=*/true, state.device_id);
        } catch (const OutOfRangeException &) {
            return finish_standard_with_sel();
        }
        state.RecordKernelLaunch(1ULL);
        res.logical_type = ke.return_type;
        if (!fc.lit_is_null) {
            if (res.IsIndexedStoreRef()) {
                EnsureFlatOnGpu(res, state.device_id);
            }
            if (is_store_col_all_valid(src_sp, store_ref)) {
                res.has_nulls = false;
                res.valid_bits.Reset();
            } else if (res.has_nulls && !res.valid_bits.Empty()) {
                UnionValidBitmaskForCondEmptyStrOnGpu(state, res, cond, fc.col_on_then);
            }
        }
        pre_eval_keys_out[k] = std::move(res);
        has_pre_eval_key_out[k] = 1u;
        if (cse_ok) {
            key_cse[&ke] = k;
        }
    }

    input_out = std::move(cur_tbl);
    return true;
}

#endif // TQEX_PACKED_VARCHAR_130

struct SmallDomainExtractSpec {
    bool active;
    bool is_strftime;
    TqexExprOp extract_op;
    const Expression *arg_expr;
    LogicalType narrow_type;
    TqexTcrDType narrow_dtype;
    std::string strftime_fmt;
    uint64_t est_max_ndv;

    SmallDomainExtractSpec()
        : active(false),
          is_strftime(false),
          extract_op(TQEX_EOP_EXTRACT_MINUTE),
          arg_expr(nullptr),
          narrow_type(LogicalType::UTINYINT),
          narrow_dtype(TQEX_TCR_U8),
          est_max_ndv(0ULL) {}
};

// Matches bounded non-negative temporal EXTRACT / DATE_PART expressions whose exact value domain
// fits bijectively in UTINYINT (0..59 / 1..53) or USMALLINT (DOY 1..366), preserving NULL for
// NULL and +/-infinity inputs.
bool TryMatchSmallDomainExtractExpr(const Expression &expr, SmallDomainExtractSpec &spec_out) {
    spec_out = SmallDomainExtractSpec();
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) {
        return false;
    }
    const BoundFunctionExpression &fn = expr.Cast<BoundFunctionExpression>();
    const LogicalTypeId rid = fn.return_type.id();
    const std::string lname = StringUtil::Lower(fn.function.name);
    if (rid == LogicalTypeId::VARCHAR && lname == "strftime" && fn.children.size() == 2u &&
        fn.children[0] && fn.children[1] &&
        fn.children[1]->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
        const Value &fv = fn.children[1]->Cast<BoundConstantExpression>().value;
        const Expression *sarg = fn.children[0].get();
        const LogicalTypeId cid = sarg->return_type.id();
        if (!fv.IsNull() && fv.type().id() == LogicalTypeId::VARCHAR &&
            (cid == LogicalTypeId::DATE || cid == LogicalTypeId::TIMESTAMP) &&
            !sarg->IsVolatile() && !sarg->HasSubquery() && !ExprContainsErrorFunction(*sarg) &&
            GetStringExprEngineApi().expr_eval_strftime != nullptr) {
            const std::string fmt = StringValue::Get(fv);
            TqexExprOp trunc_op = TQEX_EOP_DATE_TRUNC_DAY;
            LogicalType ntype = LogicalType::DATE;
            TqexTcrDType ndt = TQEX_TCR_I32;
            uint64_t est_ndv = 0ULL;
            bool ok_fmt = false;
            if (fmt == "%Y-%m-%d" || fmt == "%F" || fmt == "%Y/%m/%d") {
                trunc_op = TQEX_EOP_DATE_TRUNC_DAY; ntype = LogicalType::DATE; ndt = TQEX_TCR_I32; est_ndv = 16384ULL; ok_fmt = true;
            } else if (fmt == "%Y-%m") {
                trunc_op = TQEX_EOP_DATE_TRUNC_MONTH; ntype = LogicalType::DATE; ndt = TQEX_TCR_I32; est_ndv = 2048ULL; ok_fmt = true;
            } else if (fmt == "%Y") {
                trunc_op = TQEX_EOP_DATE_TRUNC_YEAR; ntype = LogicalType::DATE; ndt = TQEX_TCR_I32; est_ndv = 256ULL; ok_fmt = true;
            } else if (fmt == "%Y-%m-%d %H") {
                trunc_op = TQEX_EOP_DATE_TRUNC_HOUR; ntype = LogicalType::TIMESTAMP; ndt = TQEX_TCR_I64; est_ndv = 65536ULL; ok_fmt = true;
            } else if (fmt == "%Y-%m-%d %H:%M") {
                trunc_op = TQEX_EOP_DATE_TRUNC_MINUTE; ntype = LogicalType::TIMESTAMP; ndt = TQEX_TCR_I64; est_ndv = 262144ULL; ok_fmt = true;
            } else if (fmt == "%Y-%m-%d %H:%M:%S" || fmt == "%F %T") {
                trunc_op = TQEX_EOP_DATE_TRUNC_SECOND; ntype = LogicalType::TIMESTAMP; ndt = TQEX_TCR_I64; est_ndv = 1048576ULL; ok_fmt = true;
            }
            if (ok_fmt) {
                spec_out.active = true;
                spec_out.is_strftime = true;
                spec_out.extract_op = trunc_op;
                spec_out.arg_expr = sarg;
                spec_out.narrow_type = ntype;
                spec_out.narrow_dtype = ndt;
                spec_out.strftime_fmt = fmt;
                spec_out.est_max_ndv = est_ndv;
                return true;
            }
        }
        return false;
    }
    if (rid != LogicalTypeId::BIGINT && rid != LogicalTypeId::INTEGER) {
        return false;
    }
    bool matched = false;
    TqexExprOp op = TQEX_EOP_EXTRACT_MINUTE;
    bool is_doy = false;
    const Expression *arg = nullptr;

    if (fn.children.size() == 1u && fn.children[0]) {
        if (lname == "quarter") { matched = true; op = TQEX_EOP_EXTRACT_QUARTER; }
        else if (lname == "month") { matched = true; op = TQEX_EOP_EXTRACT_MONTH; }
        else if (lname == "day" || lname == "dayofmonth") { matched = true; op = TQEX_EOP_EXTRACT_DAY; }
        else if (lname == "hour") { matched = true; op = TQEX_EOP_EXTRACT_HOUR; }
        else if (lname == "minute") { matched = true; op = TQEX_EOP_EXTRACT_MINUTE; }
        else if (lname == "second") { matched = true; op = TQEX_EOP_EXTRACT_SECOND; }
        else if (lname == "dow" || lname == "dayofweek") { matched = true; op = TQEX_EOP_EXTRACT_DOW; }
        else if (lname == "week") { matched = true; op = TQEX_EOP_EXTRACT_WEEK; }
        else if (lname == "doy" || lname == "dayofyear") { matched = true; op = TQEX_EOP_EXTRACT_DOY; is_doy = true; }
        if (matched) {
            arg = fn.children[0].get();
        }
    } else if ((lname == "date_part" || lname == "extract") && fn.children.size() == 2u &&
               fn.children[0] && fn.children[1] &&
               fn.children[0]->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
        const Value &uv = fn.children[0]->Cast<BoundConstantExpression>().value;
        if (!uv.IsNull() && uv.type().id() == LogicalTypeId::VARCHAR) {
            const std::string lu = StringUtil::Lower(StringValue::Get(uv));
            if (lu == "quarter" || lu == "quarters") { matched = true; op = TQEX_EOP_EXTRACT_QUARTER; }
            else if (lu == "month" || lu == "months") { matched = true; op = TQEX_EOP_EXTRACT_MONTH; }
            else if (lu == "day" || lu == "days" || lu == "dayofmonth") { matched = true; op = TQEX_EOP_EXTRACT_DAY; }
            else if (lu == "hour" || lu == "hours") { matched = true; op = TQEX_EOP_EXTRACT_HOUR; }
            else if (lu == "minute" || lu == "minutes") { matched = true; op = TQEX_EOP_EXTRACT_MINUTE; }
            else if (lu == "second" || lu == "seconds") { matched = true; op = TQEX_EOP_EXTRACT_SECOND; }
            else if (lu == "dow" || lu == "dayofweek") { matched = true; op = TQEX_EOP_EXTRACT_DOW; }
            else if (lu == "week" || lu == "weeks") { matched = true; op = TQEX_EOP_EXTRACT_WEEK; }
            else if (lu == "doy" || lu == "dayofyear") { matched = true; op = TQEX_EOP_EXTRACT_DOY; is_doy = true; }
            if (matched) {
                arg = fn.children[1].get();
            }
        }
    }

    if (!matched || arg == nullptr || arg->IsVolatile() || arg->HasSubquery() ||
        ExprContainsErrorFunction(*arg)) {
        return false;
    }
    const LogicalTypeId cid = arg->return_type.id();
    if (cid != LogicalTypeId::DATE && cid != LogicalTypeId::TIMESTAMP &&
        cid != LogicalTypeId::TIMESTAMP_TZ) {
        return false;
    }

    TqexTcrDType orig_dt = TQEX_TCR_I64;
    if (!TryMapLogicalTypeToBridgeDType(fn.return_type, orig_dt)) {
        return false;
    }
    const TqexTcrDType narrow_dt = is_doy ? TQEX_TCR_U16 : TQEX_TCR_U8;
    if (TcrDTypeElementBytes(orig_dt) <= TcrDTypeElementBytes(narrow_dt)) {
        return false;
    }

    spec_out.active = true;
    spec_out.extract_op = op;
    spec_out.arg_expr = arg;
    spec_out.narrow_type = is_doy ? LogicalType::USMALLINT : LogicalType::UTINYINT;
    spec_out.narrow_dtype = narrow_dt;
    spec_out.est_max_ndv = is_doy ? 366ULL : 64ULL;
    return true;
}

// Evaluates a bounded EXTRACT directly into a 1-byte (UTINYINT) or 2-byte (USMALLINT) column in a
// single 3-instruction E3 VM kernel (COLUMN -> EXTRACT -> CAST), slashing key write/read memory
// traffic by 4x-8x prior to grouped aggregation; compact group outputs are widened back after agg.
bool TryEvalNarrowedExtractKeyOnGpu(TcrExecRuntimeState &state, const TcrDeviceTable &tbl,
                                    const SmallDomainExtractSpec &spec, ExprLoweringSite site,
                                    TcrDeviceColumn &out_col) {
    if (!spec.active || spec.arg_expr == nullptr) {
        return false;
    }
    TcrDeviceColumn src = EvaluateExprOnGpu(state, tbl, *spec.arg_expr, site);
    if (src.dtype != TQEX_TCR_I32 && src.dtype != TQEX_TCR_I64) {
        return false;
    }

    if (spec.is_strftime) {
        if (src.logical_type.id() == LogicalTypeId::DATE &&
            spec.extract_op == TQEX_EOP_DATE_TRUNC_DAY) {
            out_col = std::move(src);
            return true;
        }
        TqexExprProgramDesc prog;
        std::memset(&prog, 0, sizeof(prog));
        prog.num_instructions = 2u;
        prog.output_reg = 1u;
        prog.output_dtype = static_cast<uint8_t>(spec.narrow_dtype);
        prog.num_inputs = 1u;
        prog.max_live_regs = 2u;

        prog.instructions[0].opcode = TQEX_EOP_COLUMN;
        prog.instructions[0].dst_reg = 0u;
        prog.instructions[0].src0_reg = 0u;
        prog.instructions[0].result_type = static_cast<uint8_t>(src.dtype);

        prog.instructions[1].opcode = static_cast<uint8_t>(spec.extract_op);
        prog.instructions[1].dst_reg = 1u;
        prog.instructions[1].src0_reg = 0u;
        prog.instructions[1].result_type = static_cast<uint8_t>(spec.narrow_dtype);
        prog.instructions[1].aux_u8 = static_cast<uint8_t>(src.dtype);

        std::vector<const TcrDeviceColumn *> ins(1u, &src);
        out_col = RunCompiledProgramOnGpu(state, prog, ins, spec.narrow_type);
        return true;
    }

    TqexExprProgramDesc prog;
    std::memset(&prog, 0, sizeof(prog));
    prog.num_instructions = 3u;
    prog.output_reg = 2u;
    prog.output_dtype = static_cast<uint8_t>(spec.narrow_dtype);
    prog.num_inputs = 1u;
    prog.max_live_regs = 3u;

    prog.instructions[0].opcode = TQEX_EOP_COLUMN;
    prog.instructions[0].dst_reg = 0u;
    prog.instructions[0].src0_reg = 0u;
    prog.instructions[0].result_type = static_cast<uint8_t>(src.dtype);

    prog.instructions[1].opcode = static_cast<uint8_t>(spec.extract_op);
    prog.instructions[1].dst_reg = 1u;
    prog.instructions[1].src0_reg = 0u;
    prog.instructions[1].result_type = TQEX_TCR_I32;
    prog.instructions[1].aux_u8 = static_cast<uint8_t>(src.dtype);

    prog.instructions[2].opcode = TQEX_EOP_CAST;
    prog.instructions[2].dst_reg = 2u;
    prog.instructions[2].src0_reg = 1u;
    prog.instructions[2].result_type = static_cast<uint8_t>(spec.narrow_dtype);

    std::vector<const TcrDeviceColumn *> ins(1u, &src);
    out_col = RunCompiledProgramOnGpu(state, prog, ins, spec.narrow_type);
    return true;
}

TcrDeviceColumn RestoreStrftimeKeyColumnOnGpu(TcrExecRuntimeState &state,
                                              const TcrDeviceColumn &temporal_col,
                                              const std::string &fmt_str,
                                              const LogicalType &target_type) {
    if (temporal_col.row_count == 0ULL) {
        return AllocateDeviceColumn(target_type, TQEX_TCR_VARCHAR, 0ULL, 0ULL, true,
                                    state.device_id);
    }
    TcrDeviceColumn flat_holder;
    const TcrDeviceColumn *eff = &temporal_col;
    if (temporal_col.IsStoreRef()) {
        flat_holder = MaterializeStoreRefToFlatOnGpu(temporal_col, state.device_id);
        eff = &flat_holder;
    }
    const StringExprEngineApiTable &sapi = GetStringExprEngineApi();
    uint64_t byte_cap = std::max<uint64_t>(64ULL, eff->row_count * 24ULL);
    for (int attempt = 0; attempt < 3; ++attempt) {
        TcrDeviceColumn dst = AllocateDeviceColumn(target_type, TQEX_TCR_VARCHAR, eff->row_count,
                                                   byte_cap, true, state.device_id);
        const TqexTcrColumnView sv = eff->MakeView();
        TqexTcrColumnView dv = dst.MakeMutableView();
        const int32_t rc = sapi.expr_eval_strftime(
            &sv, fmt_str.data(), static_cast<uint32_t>(fmt_str.size()), &dv, state.device_id);
        if (rc == TQEX_EXPR_ERR_BUFFER_TOO_SMALL && attempt < 2) {
            byte_cap = std::max<uint64_t>(dv.byte_count, byte_cap * 2ULL);
            continue;
        }
        if (rc != TQEX_EXPR_OK) {
            throw InternalException("RestoreStrftimeKeyColumnOnGpu failed: rc=" +
                                    std::to_string(rc));
        }
        dst.row_count = dv.row_count;
        dst.byte_count = dv.byte_count;
        dst.has_nulls = (dv.has_nulls != 0u);
        EnsureVarcharLengthsOnGpu(dst, state.device_id);
        state.RecordVariant("expr.strftime", "expr_strftime");
        state.RecordKernelLaunch(1ULL);
        return dst;
    }
    throw InternalException("RestoreStrftimeKeyColumnOnGpu exhausted resize attempts");
}

// Peels a single PROJECTION below AGGREGATE when at least one projection slot computes a
// small-domain EXTRACT used exclusively as bare group key(s): writes UTINYINT/USMALLINT directly
// into that projection slot (avoiding wide 8-byte/row materialization) while keeping the narrowed
// column inside `input_out` so any downstream bitmask compaction stays 100% coherent.
bool TryPrepareNarrowedExtractProjAggInput(TcrExecRuntimeState &state, const TcrExecNode &agg_node,
                                           TcrDeviceTable &input_out,
                                           std::vector<int32_t> &narrowed_input_slot_for_key_out,
                                           std::vector<std::string> &narrowed_strftime_fmt_out,
                                           bool &empty_result_out) {
    empty_result_out = false;
    narrowed_input_slot_for_key_out.clear();
    narrowed_strftime_fmt_out.clear();

    if (!state.forced_variant.empty() || agg_node.groups.empty() ||
        agg_node.children.size() != 1u || !agg_node.children[0] ||
        agg_node.children[0]->kind != TcrExecNodeKind::PROJECTION) {
        return false;
    }
    const TcrExecNode &proj = *agg_node.children[0];
    if (proj.children.size() != 1u || !proj.children[0] ||
        proj.expressions.size() != proj.output_bindings.size() || proj.expressions.empty()) {
        return false;
    }

    std::unordered_map<uint64_t, size_t> proj_bmap;
    proj_bmap.reserve(proj.output_bindings.size());
    for (size_t i = 0u; i < proj.output_bindings.size(); ++i) {
        proj_bmap[PackBindingKey(proj.output_bindings[i])] = i;
    }

    const size_t nslots = proj.expressions.size();
    std::vector<SmallDomainExtractSpec> slot_specs(nslots);
    bool any_slot_candidate = false;
    for (size_t s = 0u; s < nslots; ++s) {
        if (!proj.expressions[s]) {
            return false;
        }
        if (TryMatchSmallDomainExtractExpr(*proj.expressions[s], slot_specs[s])) {
            any_slot_candidate = true;
        }
    }
    if (!any_slot_candidate) {
        return false;
    }

    auto mark_blocked = [&](const Expression &expr, std::vector<uint8_t> &blocked) -> bool {
        std::unordered_set<uint64_t> binds;
        std::unordered_set<idx_t> refs;
        bool bad = false;
        if (!CollectExprRefsRecursive(expr, binds, refs, bad) || bad) {
            return false;
        }
        for (std::unordered_set<uint64_t>::const_iterator it = binds.begin(); it != binds.end();
             ++it) {
            std::unordered_map<uint64_t, size_t>::const_iterator sit = proj_bmap.find(*it);
            if (sit != proj_bmap.end() && sit->second < blocked.size()) {
                blocked[sit->second] = 1u;
            }
        }
        for (std::unordered_set<idx_t>::const_iterator it = refs.begin(); it != refs.end(); ++it) {
            if (*it < blocked.size()) {
                blocked[*it] = 1u;
            }
        }
        return true;
    };

    std::vector<uint8_t> blocked_slot(nslots, 0u);
    for (size_t a = 0u; a < agg_node.expressions.size(); ++a) {
        if (!agg_node.expressions[a] ||
            agg_node.expressions[a]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) {
            return false;
        }
        const BoundAggregateExpression &agg =
            agg_node.expressions[a]->Cast<BoundAggregateExpression>();
        for (size_t c = 0u; c < agg.children.size(); ++c) {
            if (agg.children[c] && !mark_blocked(*agg.children[c], blocked_slot)) {
                return false;
            }
        }
        if (agg.filter && !mark_blocked(*agg.filter, blocked_slot)) {
            return false;
        }
    }

    const size_t num_keys = agg_node.groups.size();
    std::vector<int32_t> key_slot(num_keys, -1);
    for (size_t k = 0u; k < num_keys; ++k) {
        if (!agg_node.groups[k]) {
            return false;
        }
        const Expression &ke = *agg_node.groups[k];
        size_t ps = 0u;
        bool is_bare = false;
        if (ke.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
            const BoundColumnRefExpression &cr = ke.Cast<BoundColumnRefExpression>();
            if (cr.depth == 0) {
                std::unordered_map<uint64_t, size_t>::const_iterator it =
                    proj_bmap.find(PackBindingKey(cr.binding));
                if (it != proj_bmap.end() && it->second < nslots) {
                    ps = it->second;
                    is_bare = true;
                }
            }
        } else if (ke.GetExpressionClass() == ExpressionClass::BOUND_REF) {
            const BoundReferenceExpression &br = ke.Cast<BoundReferenceExpression>();
            if (br.index < nslots) {
                ps = static_cast<size_t>(br.index);
                is_bare = true;
            }
        }
        if (is_bare && proj.expressions[ps] && slot_specs[ps].active &&
            proj.expressions[ps]->return_type == ke.return_type) {
            key_slot[k] = static_cast<int32_t>(ps);
        } else if (!mark_blocked(ke, blocked_slot)) {
            return false;
        }
    }

    std::vector<uint8_t> narrow_slot(nslots, 0u);
    bool any_narrow = false;
    for (size_t k = 0u; k < num_keys; ++k) {
        if (key_slot[k] >= 0) {
            const size_t ps = static_cast<size_t>(key_slot[k]);
            if (blocked_slot[ps] != 0u) {
                key_slot[k] = -1;
            } else {
                narrow_slot[ps] = 1u;
                any_narrow = true;
            }
        }
    }
    if (!any_narrow) {
        return false;
    }

    TcrDeviceTable proj_base = ExecuteTcrExecNode(state, *proj.children[0]);
    EnsureHostTableUploadedToGpu(state, proj_base);
    if (proj_base.row_count == 0ULL) {
        empty_result_out = true;
        return true;
    }
    bool any_strftime_slot = false;
    for (size_t s = 0u; s < nslots; ++s) {
        if (narrow_slot[s] != 0u && slot_specs[s].is_strftime) {
            any_strftime_slot = true;
            break;
        }
    }
    const uint64_t min_narrow_rows = any_strftime_slot ? 4096ULL : 262144ULL;
    if (proj_base.row_count < min_narrow_rows) {
        input_out = ExecuteProjectionNodeWithInput(state, proj, std::move(proj_base));
        EnsureHostTableUploadedToGpu(state, input_out);
        narrowed_input_slot_for_key_out.assign(num_keys, -1);
        narrowed_strftime_fmt_out.assign(num_keys, std::string());
        return true;
    }

    // Mirror ExecuteProjectionNodeWithInput's selective mask compaction & overflow retry policy.
    if (proj_base.has_filter_bitmask) {
        bool need_compact = false;
        bool has_computed_varchar = false;
        for (size_t s = 0u; !need_compact && s < nslots; ++s) {
            const Expression &e = *proj.expressions[s];
            if (ExprContainsErrorFunction(e)) {
                need_compact = true;
            } else if (IsComputedVarcharExpr(e, proj_base)) {
                has_computed_varchar = true;
            }
        }
        if (!need_compact && has_computed_varchar) {
            uint64_t surv = 0ULL;
            bool have_surv = false;
            if (proj_base.has_filter_surviving_count &&
                proj_base.filter_surviving_count <= proj_base.row_count) {
                surv = proj_base.filter_surviving_count;
                have_surv = true;
            } else if (TryCountBitmaskSetBitsOnGpu(state, proj_base.filter_bitmask,
                                                   proj_base.row_count, surv)) {
                proj_base.has_filter_surviving_count = true;
                proj_base.filter_surviving_count = surv;
                have_surv = true;
            }
            if (have_surv && surv * 4ULL < proj_base.row_count) {
                need_compact = true;
            }
        }
        if (need_compact) {
            EnsureCompactedOnGpu(proj_base, state.device_id);
            if (proj_base.row_count == 0ULL) {
                empty_result_out = true;
                return true;
            }
        }
    }

    auto eval_narrow_proj = [&](std::vector<uint8_t> &actually_narrowed_out) -> TcrDeviceTable {
        actually_narrowed_out.assign(nslots, 0u);
        TcrDeviceTable out;
        out.row_count = proj_base.row_count;
        out.device_id = state.device_id;
        out.bindings = proj.output_bindings;
        ShareFilterBitmaskMeta(proj_base, out);
        out.columns.reserve(nslots);
        std::unordered_map<const Expression *, size_t, CseExprKeyHash, CseExprKeyEqual> cse_cache;
        cse_cache.reserve(nslots);

        for (size_t s = 0u; s < nslots; ++s) {
            const Expression &e = *proj.expressions[s];
            if (narrow_slot[s] != 0u) {
                CheckNonBinaryCollationOrThrow(e);
                TcrDeviceColumn ncol;
                if (TryEvalNarrowedExtractKeyOnGpu(state, proj_base, slot_specs[s],
                                                   ExprLoweringSite::PROJECTION, ncol)) {
                    out.columns.push_back(std::move(ncol));
                    actually_narrowed_out[s] = 1u;
                    continue;
                }
            }
            const ExpressionClass ecls = e.GetExpressionClass();
            if (ecls == ExpressionClass::BOUND_COLUMN_REF) {
                const BoundColumnRefExpression &cr = e.Cast<BoundColumnRefExpression>();
                idx_t col_idx = 0;
                if (proj_base.FindColumnByBinding(cr.binding, col_idx) &&
                    col_idx < proj_base.columns.size() &&
                    proj_base.columns[col_idx].logical_type == cr.return_type) {
                    CheckNonBinaryCollationOrThrow(e);
                    TcrDeviceColumn shared = ShareTcrColumn(proj_base.columns[col_idx]);
                    shared.logical_type = cr.return_type;
                    out.columns.push_back(std::move(shared));
                    continue;
                }
            } else if (ecls == ExpressionClass::BOUND_REF) {
                const BoundReferenceExpression &br = e.Cast<BoundReferenceExpression>();
                if (br.index < proj_base.columns.size() &&
                    proj_base.columns[br.index].logical_type == br.return_type) {
                    CheckNonBinaryCollationOrThrow(e);
                    TcrDeviceColumn shared = ShareTcrColumn(proj_base.columns[br.index]);
                    shared.logical_type = br.return_type;
                    out.columns.push_back(std::move(shared));
                    continue;
                }
            }
            const bool cse_ok = IsExprEligibleForCse(e);
            if (cse_ok) {
                std::unordered_map<const Expression *, size_t, CseExprKeyHash,
                                   CseExprKeyEqual>::const_iterator cit = cse_cache.find(&e);
                if (cit != cse_cache.end()) {
                    out.columns.push_back(ShareTcrColumn(out.columns[cit->second]));
                    continue;
                }
            }
            const size_t out_idx = out.columns.size();
            out.columns.push_back(
                EvaluateExprOnGpu(state, proj_base, e, ExprLoweringSite::PROJECTION));
            if (cse_ok) {
                cse_cache[&e] = out_idx;
            }
        }
        return out;
    };

    std::vector<uint8_t> actually_narrowed(nslots, 0u);
    if (proj_base.has_filter_bitmask) {
        try {
            input_out = eval_narrow_proj(actually_narrowed);
        } catch (const OutOfRangeException &) {
            EnsureCompactedOnGpu(proj_base, state.device_id);
            if (proj_base.row_count == 0ULL) {
                empty_result_out = true;
                return true;
            }
            input_out = eval_narrow_proj(actually_narrowed);
        } catch (const ConversionException &) {
            EnsureCompactedOnGpu(proj_base, state.device_id);
            if (proj_base.row_count == 0ULL) {
                empty_result_out = true;
                return true;
            }
            input_out = eval_narrow_proj(actually_narrowed);
        }
    } else {
        input_out = eval_narrow_proj(actually_narrowed);
    }

    narrowed_input_slot_for_key_out.assign(num_keys, -1);
    narrowed_strftime_fmt_out.assign(num_keys, std::string());
    for (size_t k = 0u; k < num_keys; ++k) {
        if (key_slot[k] >= 0 && actually_narrowed[static_cast<size_t>(key_slot[k])] != 0u) {
            const size_t ps = static_cast<size_t>(key_slot[k]);
            narrowed_input_slot_for_key_out[k] = key_slot[k];
            if (slot_specs[ps].is_strftime) {
                narrowed_strftime_fmt_out[k] = slot_specs[ps].strftime_fmt;
            }
        }
    }
    return true;
}

// Fast GPU execution for composite `COUNT(DISTINCT row(a, b, ...))` / `struct_pack(a, b, ...)`:
//  - Handles both direct `row(...)` inside `agg.children[0]` and child `PROJECTION` emitting a
//    STRUCT slot (peeling the PROJECTION before `ExecuteProjectionNode` rejects STRUCT).
//  - Fast Path 1 (ungrouped single COUNT(DISTINCT row(...)), m <= 16): runs grouped_agg_v2 on
//    keys = [a, b, ...] with materialize_keys=false and emits BIGINT constant out_num_groups.
//  - Fast Path 2 (grouped or multi-agg with decomposable siblings COUNT/SUM/MIN/MAX, |g|+m <= 16):
//    Stage 1 grouped_agg_v2 on [g..., a, b, ...] + siblings -> Stage 2 grouped_agg_v2 on [g...]
//    with COUNT_STAR + rolled-up siblings. (2-field packable fixed tuples also handled in 1 pass.)
bool TryExecuteCompositeCountDistinctAgg(TcrExecRuntimeState &state, const TcrExecNode &node,
                                         const TcrDeviceTable *precomputed_input_or_null,
                                         const GroupedAggExecOptions *override_opts,
                                         TcrDeviceTable &out_table) {
    if (node.expressions.empty() || node.has_grouping_sets || override_opts != nullptr ||
        !state.forced_variant.empty()) {
        return false;
    }
    const size_t num_keys = node.groups.size();
    const size_t num_aggs = node.expressions.size();

    const TcrExecNode *peeled_proj = nullptr;
    std::unordered_map<uint64_t, size_t> proj_bmap;
    if (precomputed_input_or_null == nullptr && node.children.size() == 1u && node.children[0] &&
        node.children[0]->kind == TcrExecNodeKind::PROJECTION &&
        node.children[0]->children.size() == 1u && node.children[0]->children[0] &&
        node.children[0]->expressions.size() == node.children[0]->output_bindings.size()) {
        peeled_proj = node.children[0].get();
        proj_bmap.reserve(peeled_proj->output_bindings.size());
        for (size_t i = 0u; i < peeled_proj->output_bindings.size(); ++i) {
            proj_bmap[PackBindingKey(peeled_proj->output_bindings[i])] = i;
        }
    }

    auto resolve_struct_expr = [&](const Expression &e, const Expression *&struct_expr_out,
                                   bool &via_proj_out) -> bool {
        struct_expr_out = nullptr;
        via_proj_out = false;
        if (e.return_type.id() != LogicalTypeId::STRUCT) return false;
        if (e.GetExpressionClass() == ExpressionClass::BOUND_FUNCTION) {
            struct_expr_out = &e;
            return true;
        }
        if (peeled_proj == nullptr) return false;
        size_t ps = 0u;
        bool found = false;
        if (e.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
            const BoundColumnRefExpression &cr = e.Cast<BoundColumnRefExpression>();
            if (cr.depth == 0) {
                std::unordered_map<uint64_t, size_t>::const_iterator it =
                    proj_bmap.find(PackBindingKey(cr.binding));
                if (it != proj_bmap.end()) { ps = it->second; found = true; }
            }
        } else if (e.GetExpressionClass() == ExpressionClass::BOUND_REF) {
            const BoundReferenceExpression &br = e.Cast<BoundReferenceExpression>();
            if (br.index < peeled_proj->expressions.size()) { ps = br.index; found = true; }
        }
        if (found && peeled_proj->expressions[ps] &&
            peeled_proj->expressions[ps]->GetExpressionClass() == ExpressionClass::BOUND_FUNCTION) {
            struct_expr_out = peeled_proj->expressions[ps].get();
            via_proj_out = true;
            return true;
        }
        return false;
    };

    size_t comp_agg_idx = num_aggs;
    size_t comp_agg_count = 0u;
    std::vector<const Expression *> comp_fields;
    const Expression *comp_filter = nullptr;
    bool comp_via_proj = false;
    bool any_non_decomposable = false;
    for (size_t a = 0u; a < num_aggs; ++a) {
        if (!node.expressions[a] ||
            node.expressions[a]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) {
            return false;
        }
        const BoundAggregateExpression &agg =
            node.expressions[a]->Cast<BoundAggregateExpression>();
        if (agg.order_bys && !agg.order_bys->orders.empty()) return false;
        const std::string lname = StringUtil::Lower(agg.function.name);
        if (lname == "count" && agg.IsDistinct() && agg.children.size() == 1u && agg.children[0]) {
            const Expression *sexpr = nullptr;
            bool via_p = false;
            std::vector<const Expression *> flds;
            if (resolve_struct_expr(*agg.children[0], sexpr, via_p) &&
                TryMatchRowStructPackExpr(*sexpr, flds)) {
                ++comp_agg_count;
                comp_agg_idx = a;
                comp_fields = flds;
                comp_filter = agg.filter.get();
                comp_via_proj = via_p;
                continue;
            }
        }
        if (agg.IsDistinct() || agg.filter != nullptr ||
            (lname != "count_star" && lname != "count" && lname != "sum" &&
             lname != "sum_no_overflow" && lname != "min" && lname != "max")) {
            any_non_decomposable = true;
        }
    }
    if (comp_agg_count != 1u || comp_fields.size() < 2u) {
        return false;
    }
    const size_t M = comp_fields.size();
    if (num_keys + M > TQEX_GROUPED_AGG_MAX_KEYS) {
        return false;
    }
    if (num_aggs > 1u && (any_non_decomposable || comp_filter != nullptr)) {
        return false;
    }
    if (num_keys > 0u && comp_filter != nullptr) {
        return false;
    }

    // Resolve input table: if the STRUCT was produced by a child PROJECTION, execute the
    // projection's child and evaluate non-STRUCT projection columns alongside the peeled fields.
    TcrDeviceTable base_input;
    TcrDeviceTable agg_input;
    if (comp_via_proj && peeled_proj != nullptr) {
        base_input = ExecuteTcrExecNode(state, *peeled_proj->children[0]);
        EnsureHostTableUploadedToGpu(state, base_input);
        agg_input.row_count = base_input.row_count;
        agg_input.device_id = state.device_id;
        agg_input.bindings = peeled_proj->output_bindings;
        ShareFilterBitmaskMeta(base_input, agg_input);
        agg_input.columns.resize(peeled_proj->expressions.size());
        for (size_t s = 0u; s < peeled_proj->expressions.size(); ++s) {
            if (peeled_proj->expressions[s] &&
                peeled_proj->expressions[s]->return_type.id() != LogicalTypeId::STRUCT) {
                agg_input.columns[s] = EvaluateExprOnGpu(state, base_input,
                                                         *peeled_proj->expressions[s],
                                                         ExprLoweringSite::PROJECTION);
            }
        }
    } else if (precomputed_input_or_null != nullptr) {
        agg_input = ShareTcrTable(*precomputed_input_or_null);
        base_input = ShareTcrTable(agg_input);
    } else {
        agg_input = ExecuteTcrExecNode(state, *node.children[0]);
        EnsureHostTableUploadedToGpu(state, agg_input);
        base_input = ShareTcrTable(agg_input);
    }

    if (agg_input.row_count == 0ULL) {
        if (num_keys > 0u) {
            out_table = MakeEmptyTableFromSchema(node.output_types, node.output_bindings,
                                                 state.device_id);
            return true;
        }
        out_table = TcrDeviceTable();
        out_table.row_count = 1ULL;
        out_table.device_id = state.device_id;
        out_table.bindings = node.output_bindings;
        out_table.columns.reserve(num_aggs);
        for (size_t a = 0u; a < num_aggs; ++a) {
            const BoundAggregateExpression &agg =
                node.expressions[a]->Cast<BoundAggregateExpression>();
            const std::string lname = StringUtil::Lower(agg.function.name);
            if (lname == "count" || lname == "count_star") {
                out_table.columns.push_back(MakeConstantColumnOnGpu(
                    Value::BIGINT(0LL), node.output_types[a], 1ULL, state.device_id));
            } else {
                out_table.columns.push_back(
                    MakeAllNullColumnOnGpu(node.output_types[a], 1ULL, state.device_id));
            }
        }
        return true;
    }

    const TcrDeviceTable &field_src = comp_via_proj ? base_input : agg_input;

    // Fast Path 1: Ungrouped single COUNT(DISTINCT row(a, b, ...)) -> 1 grouped_agg_v2 pass,
    // materialize_keys = false, emit BIGINT constant out_num_groups (zero D2H/H2D!).
    if (num_keys == 0u && num_aggs == 1u) {
        TcrDeviceTable work;
        work.row_count = field_src.row_count;
        work.device_id = state.device_id;
        ShareFilterBitmaskMeta(field_src, work);
        if (comp_filter != nullptr) {
            TcrDeviceColumn fbool =
                EvaluateExprOnGpu(state, agg_input, *comp_filter, ExprLoweringSite::AGG_INPUT);
            if (fbool.dtype != TQEX_TCR_BOOL) {
                fbool = CastColumnOnGpu(state, fbool, LogicalType::BOOLEAN);
            }
            TcrDeviceBuffer fbits = PackBoolColumnToBitmaskOnGpu(fbool, state.device_id);
            if (work.has_filter_bitmask && !work.filter_bitmask.Empty()) {
                work.filter_bitmask = IntersectBitmasksOnGpu(work.filter_bitmask, fbits,
                                                             work.row_count, state.device_id);
            } else {
                work.filter_bitmask = std::move(fbits);
                work.has_filter_bitmask = true;
            }
            work.has_filter_surviving_count = false;
        }
        work.columns.reserve(M);
        std::vector<TqexGroupKeySpec> kspecs(M);
        for (size_t i = 0u; i < M; ++i) {
            TcrDeviceColumn fc =
                EvaluateExprOnGpu(state, field_src, *comp_fields[i], ExprLoweringSite::GROUP_BY_KEY);
            work.columns.push_back(TcrTemporalComparisonKey(state, fc));
            std::memset(&kspecs[i], 0, sizeof(TqexGroupKeySpec));
            kspecs[i].col_idx = static_cast<uint32_t>(i);
        }
        std::vector<TqexGroupAggSpec> aspecs(1u);
        std::memset(&aspecs[0], 0, sizeof(TqexGroupAggSpec));
        aspecs[0].agg_op = TQEX_GAGG_OP_COUNT_STAR;
        std::vector<LogicalType> atypes(1u, LogicalType::BIGINT);
        std::vector<TqexTcrDType> adtypes(1u, TQEX_TCR_I64);
        std::vector<uint64_t> avcaps(1u, 0ULL);

        TcrDeviceBuffer d_rep;
        std::vector<TcrDeviceColumn> out_k, out_a;
        TqexGroupAggResultDesc res_desc;
        std::memset(&res_desc, 0, sizeof(res_desc));
        RunGroupedAggWithRetry(state, work, kspecs, aspecs, atypes, adtypes, avcaps,
                               TQEX_GAGG_VARIANT_AUTO, /*materialize_keys=*/false, nullptr, d_rep,
                               out_k, out_a, res_desc);
        out_table = TcrDeviceTable();
        out_table.row_count = 1ULL;
        out_table.device_id = state.device_id;
        out_table.bindings = node.output_bindings;
        out_table.columns.push_back(MakeConstantColumnOnGpu(
            Value::BIGINT(static_cast<int64_t>(res_desc.out_num_groups)), node.output_types[0],
            1ULL, state.device_id));
        return true;
    }

    // Fast Path 2a: Grouped/multi-agg 2-field packable fixed tuple -> single-pass U64 distinct!
    // Defer to ExecuteAggregateNodeImpl's single-pass U64 packer when !comp_via_proj and m == 2
    // and both fields are <=32-bit fixed ints/dates (avoids 2-stage hash when 1 pass suffices).
    std::vector<TcrDeviceColumn> eval_fields;
    eval_fields.reserve(M);
    for (size_t i = 0u; i < M; ++i) {
        TcrDeviceColumn fc =
            EvaluateExprOnGpu(state, field_src, *comp_fields[i], ExprLoweringSite::GROUP_BY_KEY);
        eval_fields.push_back(TcrTemporalComparisonKey(state, fc));
    }
    if (!comp_via_proj && M == 2u) {
        TcrDeviceColumn packed_u64;
        if (TryPackTwoFieldStructToU64OnGpu(state, eval_fields[0], eval_fields[1], packed_u64)) {
            return false; // Single-pass ExecuteAggregateNodeImpl handles packed U64 directly.
        }
    }

    // Fast Path 2b: General 2-stage grouped_agg_v2 on keys = [g..., a, b, ...] -> [g...].
    TcrDeviceTable s1_work;
    s1_work.row_count = agg_input.row_count;
    s1_work.device_id = state.device_id;
    ShareFilterBitmaskMeta(agg_input, s1_work);
    s1_work.columns.reserve(num_keys + M + num_aggs);

    std::vector<TqexGroupKeySpec> s1_kspecs(num_keys + M);
    for (size_t k = 0u; k < num_keys; ++k) {
        TcrDeviceColumn kc =
            EvaluateExprOnGpu(state, agg_input, *node.groups[k], ExprLoweringSite::GROUP_BY_KEY);
        s1_work.columns.push_back(TcrTemporalComparisonKey(state, kc));
        std::memset(&s1_kspecs[k], 0, sizeof(TqexGroupKeySpec));
        s1_kspecs[k].col_idx = static_cast<uint32_t>(k);
    }
    for (size_t i = 0u; i < M; ++i) {
        s1_work.columns.push_back(std::move(eval_fields[i]));
        std::memset(&s1_kspecs[num_keys + i], 0, sizeof(TqexGroupKeySpec));
        s1_kspecs[num_keys + i].col_idx = static_cast<uint32_t>(num_keys + i);
    }

    std::vector<TqexGroupAggSpec> s1_aspecs;
    std::vector<LogicalType> s1_atypes;
    std::vector<TqexTcrDType> s1_adtypes;
    std::vector<uint64_t> s1_avcaps;
    std::vector<size_t> sib_to_s1_agg(num_aggs, 0u);
    std::vector<int32_t> s2_rollup_ops(num_aggs, TQEX_GAGG_OP_COUNT_STAR);
    for (size_t a = 0u; a < num_aggs; ++a) {
        if (a == comp_agg_idx) continue;
        const BoundAggregateExpression &agg =
            node.expressions[a]->Cast<BoundAggregateExpression>();
        const std::string lname = StringUtil::Lower(agg.function.name);
        TqexGroupAggSpec as;
        std::memset(&as, 0, sizeof(as));
        LogicalType at = agg.return_type;
        TqexTcrDType adt = TQEX_TCR_I64;
        uint64_t vcap = 0ULL;
        if (lname == "count_star" || (lname == "count" && agg.children.empty())) {
            as.agg_op = TQEX_GAGG_OP_COUNT_STAR; at = LogicalType::BIGINT; adt = TQEX_TCR_I64;
            s2_rollup_ops[a] = TQEX_GAGG_OP_SUM_I128;
        } else if (lname == "count") {
            as.agg_op = TQEX_GAGG_OP_COUNT; at = LogicalType::BIGINT; adt = TQEX_TCR_I64;
            TcrDeviceColumn vc = EvaluateExprOnGpu(state, agg_input, *agg.children[0], ExprLoweringSite::AGG_INPUT);
            as.value_col_idx = static_cast<uint32_t>(s1_work.columns.size());
            s1_work.columns.push_back(std::move(vc));
            s2_rollup_ops[a] = TQEX_GAGG_OP_SUM_I128;
        } else if (lname == "sum" || lname == "sum_no_overflow") {
            TcrDeviceColumn vc = EvaluateExprOnGpu(state, agg_input, *agg.children[0], ExprLoweringSite::AGG_INPUT);
            const bool is_f = (agg.return_type.id() == LogicalTypeId::DOUBLE ||
                               agg.return_type.id() == LogicalTypeId::FLOAT);
            if (is_f && vc.logical_type.id() == LogicalTypeId::DECIMAL &&
                DecimalType::GetScale(vc.logical_type) > 0u) {
                vc = CastColumnOnGpu(state, vc, LogicalType::DOUBLE);
            }
            as.agg_op = is_f ? TQEX_GAGG_OP_SUM_F64 : TQEX_GAGG_OP_SUM_I128;
            at = is_f ? LogicalType::DOUBLE : LogicalType::HUGEINT;
            adt = is_f ? TQEX_TCR_F64 : TQEX_TCR_I128;
            as.value_col_idx = static_cast<uint32_t>(s1_work.columns.size());
            s1_work.columns.push_back(std::move(vc));
            s2_rollup_ops[a] = static_cast<int32_t>(as.agg_op);
        } else {
            as.agg_op = (lname == "min") ? TQEX_GAGG_OP_MIN : TQEX_GAGG_OP_MAX;
            if (!TryMapLogicalTypeToBridgeDType(agg.return_type, adt)) return false;
            TcrDeviceColumn vc = EvaluateExprOnGpu(state, agg_input, *agg.children[0], ExprLoweringSite::AGG_INPUT);
            if (adt == TQEX_TCR_VARCHAR) {
                vcap = vc.IsStoreRef() ? 0ULL : std::max<uint64_t>(16ULL, vc.byte_count);
            }
            as.value_col_idx = static_cast<uint32_t>(s1_work.columns.size());
            s1_work.columns.push_back(std::move(vc));
            s2_rollup_ops[a] = static_cast<int32_t>(as.agg_op);
        }
        sib_to_s1_agg[a] = s1_aspecs.size();
        s1_aspecs.push_back(as);
        s1_atypes.push_back(at);
        s1_adtypes.push_back(adt);
        s1_avcaps.push_back(vcap);
    }
    if (s1_aspecs.empty()) {
        TqexGroupAggSpec dummy;
        std::memset(&dummy, 0, sizeof(dummy));
        dummy.agg_op = TQEX_GAGG_OP_COUNT_STAR;
        s1_aspecs.push_back(dummy);
        s1_atypes.push_back(LogicalType::BIGINT);
        s1_adtypes.push_back(TQEX_TCR_I64);
        s1_avcaps.push_back(0ULL);
    }

    TcrDeviceBuffer s1_rep;
    std::vector<TcrDeviceColumn> s1_out_k, s1_out_a;
    TqexGroupAggResultDesc s1_res;
    std::memset(&s1_res, 0, sizeof(s1_res));
    RunGroupedAggWithRetry(state, s1_work, s1_kspecs, s1_aspecs, s1_atypes, s1_adtypes, s1_avcaps,
                           TQEX_GAGG_VARIANT_AUTO, /*materialize_keys=*/(num_keys > 0u), nullptr,
                           s1_rep, s1_out_k, s1_out_a, s1_res);

    const uint64_t s1_groups = s1_res.out_num_groups;
    if (s1_groups == 0ULL) {
        if (num_keys > 0u) {
            out_table = MakeEmptyTableFromSchema(node.output_types, node.output_bindings,
                                                 state.device_id);
            return true;
        }
        out_table = TcrDeviceTable();
        out_table.row_count = 1ULL;
        out_table.device_id = state.device_id;
        out_table.bindings = node.output_bindings;
        for (size_t a = 0u; a < num_aggs; ++a) {
            const std::string lname =
                StringUtil::Lower(node.expressions[a]->Cast<BoundAggregateExpression>().function.name);
            if (lname == "count" || lname == "count_star") {
                out_table.columns.push_back(MakeConstantColumnOnGpu(
                    Value::BIGINT(0LL), node.output_types[a], 1ULL, state.device_id));
            } else {
                out_table.columns.push_back(
                    MakeAllNullColumnOnGpu(node.output_types[a], 1ULL, state.device_id));
            }
        }
        return true;
    }

    // Stage 2: roll up [g...] -> COUNT_STAR for composite distinct + rolled-up siblings.
    TcrDeviceTable s2_work;
    s2_work.row_count = s1_groups;
    s2_work.device_id = state.device_id;
    std::vector<TqexGroupKeySpec> s2_kspecs(num_keys);
    for (size_t k = 0u; k < num_keys; ++k) {
        s2_work.columns.push_back(std::move(s1_out_k[k]));
        std::memset(&s2_kspecs[k], 0, sizeof(TqexGroupKeySpec));
        s2_kspecs[k].col_idx = static_cast<uint32_t>(k);
    }
    const size_t s2_agg_base = s2_work.columns.size();
    for (size_t i = 0u; i < s1_out_a.size(); ++i) {
        s2_work.columns.push_back(std::move(s1_out_a[i]));
    }
    std::vector<TqexGroupAggSpec> s2_aspecs(num_aggs);
    std::vector<LogicalType> s2_atypes(num_aggs);
    std::vector<TqexTcrDType> s2_adtypes(num_aggs);
    std::vector<uint64_t> s2_avcaps(num_aggs, 0ULL);
    for (size_t a = 0u; a < num_aggs; ++a) {
        std::memset(&s2_aspecs[a], 0, sizeof(TqexGroupAggSpec));
        if (a == comp_agg_idx) {
            s2_aspecs[a].agg_op = TQEX_GAGG_OP_COUNT_STAR;
            s2_atypes[a] = LogicalType::BIGINT;
            s2_adtypes[a] = TQEX_TCR_I64;
        } else {
            const size_t si = sib_to_s1_agg[a];
            s2_aspecs[a].agg_op = static_cast<int32_t>(s2_rollup_ops[a]);
            s2_aspecs[a].value_col_idx = static_cast<uint32_t>(s2_agg_base + si);
            s2_atypes[a] = (s2_rollup_ops[a] == TQEX_GAGG_OP_SUM_I128)
                               ? LogicalType::HUGEINT
                               : s1_atypes[si];
            s2_adtypes[a] = (s2_rollup_ops[a] == TQEX_GAGG_OP_SUM_I128)
                                ? TQEX_TCR_I128
                                : s1_adtypes[si];
            if (s2_adtypes[a] == TQEX_TCR_VARCHAR) {
                s2_avcaps[a] = std::max<uint64_t>(16ULL, s2_work.columns[s2_agg_base + si].byte_count);
            }
        }
    }

    TcrDeviceBuffer s2_rep;
    std::vector<TcrDeviceColumn> s2_out_k, s2_out_a;
    TqexGroupAggResultDesc s2_res;
    std::memset(&s2_res, 0, sizeof(s2_res));
    RunGroupedAggWithRetry(state, s2_work, s2_kspecs, s2_aspecs, s2_atypes, s2_adtypes, s2_avcaps,
                           TQEX_GAGG_VARIANT_AUTO, /*materialize_keys=*/true, nullptr, s2_rep,
                           s2_out_k, s2_out_a, s2_res);

    out_table = TcrDeviceTable();
    out_table.row_count = s2_res.out_num_groups;
    out_table.device_id = state.device_id;
    out_table.bindings = node.output_bindings;
    out_table.columns.reserve(num_keys + num_aggs);
    for (size_t k = 0u; k < num_keys; ++k) {
        TcrDeviceColumn kc = std::move(s2_out_k[k]);
        if (k < node.output_types.size() && kc.logical_type != node.output_types[k]) {
            kc = CastColumnOnGpu(state, kc, node.output_types[k]);
        }
        out_table.columns.push_back(std::move(kc));
    }
    for (size_t a = 0u; a < num_aggs; ++a) {
        TcrDeviceColumn ac = std::move(s2_out_a[a]);
        const LogicalType &target_t = node.output_types[num_keys + a];
        TqexTcrDType target_dt = ac.dtype;
        TryMapLogicalTypeToBridgeDType(target_t, target_dt);
        if (ac.dtype != target_dt) {
            ac = CastColumnOnGpu(state, ac, target_t);
        } else {
            ac.logical_type = target_t;
        }
        out_table.columns.push_back(std::move(ac));
    }
    return true;
}

TcrDeviceTable ExecuteAggregateNodeImpl(TcrExecRuntimeState &state, const TcrExecNode &node,
                                        const GroupedAggExecOptions *override_opts,
                                        CapturedAggWorkTable *captured_work_out,
                                        TcrDeviceTable *precomputed_input_or_null) {
    if (node.has_extended_aggs || node.has_grouping_sets) {
        TcrDeviceTable ext_out;
        if (!TryExecuteExtendedOrGroupingSetsAggregate(state, node, ext_out, precomputed_input_or_null))
            throw NotImplementedException("Unsupported grouped aggregate contract");
        if (captured_work_out) captured_work_out->valid = false;
        return ext_out;
    }
    if (precomputed_input_or_null == nullptr && override_opts == nullptr) {
        TcrDeviceTable meta_out;
        if (TryTzdbMetadataCountStar(state, node, meta_out)) {
            return meta_out;
        }
#ifdef TQEX_PACKED_VARCHAR_130
        if (TryResidentAlgebraicCseUngroupedAgg(state, node, meta_out)) {
            return meta_out;
        }
#endif
        TcrDeviceTable star_agg_out;
        if (TryExecuteStarJoinAggFusion(state, node, star_agg_out)) {
            if (captured_work_out != nullptr) {
                captured_work_out->valid = false;
            }
            return star_agg_out;
        }
    }

    if (precomputed_input_or_null == nullptr && !node.is_two_stage_gpu_agg && node.groups.size() >= 2u) {
        TcrDeviceTable stripped_out;
        if (TryExecuteAggregateWithStrippedGroupKeys(state, node, override_opts, captured_work_out,
                                                     stripped_out)) {
            return stripped_out;
        }
    }

    {
        TcrDeviceTable comp_out;
        if (!captured_work_out &&
            TryExecuteCompositeCountDistinctAgg(state, node, precomputed_input_or_null,
                                                override_opts, comp_out)) {
            return comp_out;
        }
    }

    if (!precomputed_input_or_null) {
        TcrDeviceTable fast;
        if (!override_opts && !captured_work_out && state.forced_variant.empty() &&
            TryExecuteExtendedOrGroupingSetsAggregate(state, node, fast)) return fast;
        if (TryExecuteFusedExprAggregate(state, node, override_opts, captured_work_out, fast))
            return fast;
    }

#ifdef TQEX_PACKED_VARCHAR_130
    if (precomputed_input_or_null == nullptr && override_opts == nullptr) {
        TcrDeviceTable meta_out;
        if (TryStoreFilteredCountStar(state, node, meta_out)) {
            return meta_out;
        }
    }
#endif

    TcrDeviceTable input;
    std::vector<TcrDeviceColumn> pre_eval_keys;
    std::vector<uint8_t> has_pre_eval_key;
    std::vector<int32_t> narrowed_input_slot_for_key;
    std::vector<std::string> narrowed_strftime_fmt_for_key;
    LocalDictPreAggPlan ld_plan;
    const bool block_a3_for_a8 =
        (state.forced_variant != "agg.a3_compressed_preagg" && override_opts != nullptr &&
         override_opts->has_limit &&
         override_opts->order_by_agg_idx == std::numeric_limits<uint32_t>::max());
#ifdef TQEX_PACKED_VARCHAR_130
    if (precomputed_input_or_null == nullptr && !block_a3_for_a8 && node.groups.size() == 1u) {
        TcrDeviceTable s1_slice_out;
        if (TryExecuteZeroCopyLocalDictSliceGroupAgg(state, node, override_opts, s1_slice_out)) {
            if (captured_work_out != nullptr) {
                captured_work_out->valid = false;
            }
            return s1_slice_out;
        }
    }
#endif
    if (precomputed_input_or_null != nullptr) {
        input = std::move(*precomputed_input_or_null);
        EnsureHostTableUploadedToGpu(state, input);
    } else if (!block_a3_for_a8 && AnalyzeLocalDictPreAggPlan(state, node, ld_plan)) {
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
        // Ineligible at runtime (e.g. FSST segments or cardinality ratio above cap):
        // route large non-shrinking/overflowing VARCHAR transforms through bounded chunked agg
        // on the already-computed `base_input` with zero duplicate scan work and zero evictions.
        const bool ld_chunk_elig =
            IsAggregateEligibleForChunkedVarchar(node, ld_plan.below_projs, false);
        bool ld_any_vref = false;
        for (size_t c = 0u; c < base_input.columns.size(); ++c) {
            if (base_input.columns[c].dtype == TQEX_TCR_VARCHAR &&
                base_input.columns[c].IsStoreRef()) {
                ld_any_vref = true;
                break;
            }
        }
        const uint64_t ld_eff_rows =
            (base_input.has_filter_bitmask && base_input.has_filter_surviving_count &&
             base_input.filter_surviving_count <= base_input.row_count)
                ? base_input.filter_surviving_count
                : base_input.row_count;
        if (ld_chunk_elig && ld_any_vref && ld_eff_rows > 8388608ULL &&
            IsAggregateEligibleForChunkedVarchar(node, ld_plan.below_projs, true)) {
            if (override_opts != nullptr) {
                throw TcrFlatVarcharOverflowException(
                    "NATIVE_PLAN_UNAVAILABLE: chunked_varchar_agg: defer TopN-over-Agg fusion");
            }
            TcrDeviceTable chunked_out;
            if (TryExecuteChunkedVarcharAggregateOnBase(state, node, ld_plan.below_projs,
                                                        base_input, chunked_out)) {
                if (captured_work_out != nullptr) {
                    captured_work_out->valid = false;
                }
                return chunked_out;
            }
        }
        try {
            TcrDeviceTable stage = ld_chunk_elig ? ShareTcrTable(base_input) : std::move(base_input);
            for (size_t p = ld_plan.below_projs.size(); p > 0u; --p) {
                stage = ExecuteProjectionNodeWithInput(state, *ld_plan.below_projs[p - 1u],
                                                       std::move(stage));
            }
            EnsureHostTableUploadedToGpu(state, stage);
            input = std::move(stage);
        } catch (const TcrFlatVarcharOverflowException &) {
            if (!ld_chunk_elig || override_opts != nullptr) {
                throw;
            }
            TcrDeviceTable chunked_out;
            if (TryExecuteChunkedVarcharAggregateOnBase(state, node, ld_plan.below_projs,
                                                        base_input, chunked_out)) {
                if (captured_work_out != nullptr) {
                    captured_work_out->valid = false;
                }
                return chunked_out;
            }
            throw;
        }
    } else {
        bool prepared_special = false;
        bool empty_special = false;
        if (node.is_two_stage_gpu_agg && TryPrepareTwoStageGpuAggInput(state, node, input)) {
            prepared_special = true;
        }
#ifdef TQEX_PACKED_VARCHAR_130
        if (!prepared_special &&
            TryPrepareFusedCondCaseAggInput(state, node, input, pre_eval_keys, has_pre_eval_key,
                                            empty_special)) {
            prepared_special = true;
        }
#endif
        if (!prepared_special &&
            TryPrepareNarrowedExtractProjAggInput(state, node, input, narrowed_input_slot_for_key,
                                                  narrowed_strftime_fmt_for_key, empty_special)) {
            prepared_special = true;
        }
        if (prepared_special) {
            if (empty_special) {
                if (!node.groups.empty()) {
                    RecordEmptyGroupedAggVariant(state, override_opts);
                }
                return MakeEmptyTableFromSchema(node.output_types, node.output_bindings,
                                                state.device_id);
            }
            EnsureHostTableUploadedToGpu(state, input);
        } else {
            // Peel 0..4 PROJECTION layers when a decomposable AGGREGATE involves a computed
            // VARCHAR transform so huge (>3.75 GiB) flat VARCHAR pipelines run in bounded chunks
            // with zero store evictions and zero 32-bit offset overflow.
            std::vector<const TcrExecNode *> peeled_projs;
            const TcrExecNode *base_child = node.children[0].get();
            while (base_child != nullptr && base_child->kind == TcrExecNodeKind::PROJECTION &&
                   peeled_projs.size() < 4u && base_child->children.size() == 1u &&
                   base_child->children[0]) {
                peeled_projs.push_back(base_child);
                base_child = base_child->children[0].get();
            }
            const bool chunk_elig_any =
                (base_child != nullptr) &&
                IsAggregateEligibleForChunkedVarchar(node, peeled_projs, false);
            if (chunk_elig_any) {
                TcrDeviceTable base_tbl = ExecuteTcrExecNode(state, *base_child);
                EnsureHostTableUploadedToGpu(state, base_tbl);
                bool any_vref = false;
                for (size_t c = 0u; c < base_tbl.columns.size(); ++c) {
                    if (base_tbl.columns[c].dtype == TQEX_TCR_VARCHAR &&
                        base_tbl.columns[c].IsStoreRef()) {
                        any_vref = true;
                        break;
                    }
                }
                const uint64_t eff_rows =
                    (base_tbl.has_filter_bitmask && base_tbl.has_filter_surviving_count &&
                     base_tbl.filter_surviving_count <= base_tbl.row_count)
                        ? base_tbl.filter_surviving_count
                        : base_tbl.row_count;
                const bool chunk_proactive =
                    any_vref && eff_rows > 8388608ULL &&
                    IsAggregateEligibleForChunkedVarchar(node, peeled_projs, true);
                if (chunk_proactive) {
                    if (override_opts != nullptr) {
                        // Let TopN-over-Aggregate cleanly fall back to full chunked agg + SortV2.
                        throw TcrFlatVarcharOverflowException(
                            "NATIVE_PLAN_UNAVAILABLE: chunked_varchar_agg: defer TopN-over-Agg fusion");
                    }
                    TcrDeviceTable chunked_out;
                    if (TryExecuteChunkedVarcharAggregateOnBase(state, node, peeled_projs,
                                                                base_tbl, chunked_out)) {
                        if (captured_work_out != nullptr) {
                            captured_work_out->valid = false;
                        }
                        return chunked_out;
                    }
                }
                try {
                    TcrDeviceTable stage = ShareTcrTable(base_tbl);
                    for (size_t p = peeled_projs.size(); p > 0u; --p) {
                        stage = ExecuteProjectionNodeWithInput(state, *peeled_projs[p - 1u],
                                                               std::move(stage));
                    }
                    EnsureHostTableUploadedToGpu(state, stage);
                    if (override_opts == nullptr) {
                        return ExecuteAggregateNodeImpl(state, node, nullptr, captured_work_out,
                                                        &stage);
                    }
                    input = std::move(stage);
                } catch (const TcrFlatVarcharOverflowException &) {
                    if (override_opts != nullptr) {
                        throw;
                    }
                    TcrDeviceTable chunked_out;
                    if (TryExecuteChunkedVarcharAggregateOnBase(state, node, peeled_projs,
                                                                base_tbl, chunked_out)) {
                        if (captured_work_out != nullptr) {
                            captured_work_out->valid = false;
                        }
                        return chunked_out;
                    }
                    throw;
                }
            } else {
                input = ExecuteTcrExecNode(state, *node.children[0]);
                EnsureHostTableUploadedToGpu(state, input);
            }
        }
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
        bool need_compact = false;
        bool has_computed_varchar = false;
        for (size_t k = 0; !need_compact && k < num_keys; ++k) {
            if (node.groups[k]) {
                if (ExprContainsErrorFunction(*node.groups[k])) {
                    need_compact = true;
                } else if (IsComputedVarcharExpr(*node.groups[k], input) || ExprHasComputedVarcharTransform(*node.groups[k], false)) {
                    has_computed_varchar = true;
                }
            }
        }
        for (size_t a = 0; !need_compact && a < num_aggs; ++a) {
            if (node.expressions[a] &&
                node.expressions[a]->GetExpressionClass() == ExpressionClass::BOUND_AGGREGATE) {
                const BoundAggregateExpression &agg =
                    node.expressions[a]->Cast<BoundAggregateExpression>();
                for (size_t c = 0; !need_compact && c < agg.children.size(); ++c) {
                    if (agg.children[c]) {
                        if (ExprContainsErrorFunction(*agg.children[c])) {
                            need_compact = true;
                        } else if (IsComputedVarcharExpr(*agg.children[c], input) || ExprHasComputedVarcharTransform(*agg.children[c], false)) {
                            has_computed_varchar = true;
                        }
                    }
                }
                if (!need_compact && agg.filter && ExprContainsErrorFunction(*agg.filter)) {
                    need_compact = true;
                }
            }
        }
        if (!need_compact && has_computed_varchar && input.row_count >= 262144ULL) {
            uint64_t surv = 0ULL;
            bool have_surv = false;
            if (input.has_filter_surviving_count && input.filter_surviving_count <= input.row_count) {
                surv = input.filter_surviving_count;
                have_surv = true;
            } else if (TryCountBitmaskSetBitsOnGpu(state, input.filter_bitmask, input.row_count,
                                                   surv)) {
                input.has_filter_surviving_count = true;
                input.filter_surviving_count = surv;
                have_surv = true;
            }
            if (have_surv && surv <= 16777216ULL && surv * 4ULL < input.row_count) {
                need_compact = true;
            }
        }
        if (need_compact) {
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
    // Attempt 0 tries inline zero-copy VARCHAR length `val_transform`; if the native kernel
    // reports TQEX_GAGG_ERR_UNSUPPORTED for a specific variant/combination, attempt 1 falls back
    // cleanly to materialized evaluation.
    TcrDeviceTable work_table;
    std::vector<TqexGroupKeySpec> key_specs;
    std::vector<PreparedAggItem> items;
    const bool synthetic_count = (num_aggs == 0);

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
        bool all_small_temporal = true;
        uint64_t temporal_ndv_prod = 1ULL;
        const TcrExecNode *child_proj =
            (!node.children.empty() && node.children[0] &&
             node.children[0]->kind == TcrExecNodeKind::PROJECTION)
                ? node.children[0].get()
                : nullptr;
        for (size_t k = 0u; k < num_keys; ++k) {
            if (!node.groups[k]) {
                continue;
            }
            const Expression *eff_ke = node.groups[k].get();
            if (IsBareColumnOrBoundRef(*eff_ke) && child_proj != nullptr) {
                if (eff_ke->GetExpressionClass() == ExpressionClass::BOUND_REF) {
                    const BoundReferenceExpression &br = eff_ke->Cast<BoundReferenceExpression>();
                    if (br.index < child_proj->expressions.size() &&
                        child_proj->expressions[br.index]) {
                        eff_ke = child_proj->expressions[br.index].get();
                    }
                } else if (eff_ke->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
                    const BoundColumnRefExpression &cr = eff_ke->Cast<BoundColumnRefExpression>();
                    for (size_t pi = 0u; pi < child_proj->output_bindings.size() &&
                                         pi < child_proj->expressions.size();
                         ++pi) {
                        if (child_proj->output_bindings[pi] == cr.binding) {
                            if (child_proj->expressions[pi]) {
                                eff_ke = child_proj->expressions[pi].get();
                            }
                            break;
                        }
                    }
                }
            }
            SmallDomainExtractSpec tmp_spec;
            if (eff_ke != nullptr && TryMatchSmallDomainExtractExpr(*eff_ke, tmp_spec) &&
                tmp_spec.est_max_ndv > 0ULL) {
                if (temporal_ndv_prod <= 4194304ULL / tmp_spec.est_max_ndv) {
                    temporal_ndv_prod *= tmp_spec.est_max_ndv;
                } else {
                    temporal_ndv_prod = 4194304ULL;
                }
                continue;
            }
            all_small_temporal = false;
            if (eff_ke != nullptr && !IsBareColumnOrBoundRef(*eff_ke)) {
                has_computed_key = true;
            }
        }
        if (has_computed_key) {
            eff_opts.estimated_ndv = std::max<uint64_t>(
                eff_opts.estimated_ndv, std::min<uint64_t>(input.row_count, 4194304ULL));
        } else if (all_small_temporal && temporal_ndv_prod > 1ULL) {
            const uint64_t capped = std::min<uint64_t>(input.row_count, temporal_ndv_prod);
            if (eff_opts.estimated_ndv == 0ULL || eff_opts.estimated_ndv > capped) {
                eff_opts.estimated_ndv = capped;
            }
        }
    }

    TcrDeviceBuffer d_rep_row_ids;
    std::vector<TcrDeviceColumn> out_key_cols;
    std::vector<TcrDeviceColumn> out_agg_cols;
    TqexGroupAggResultDesc res_desc;
    std::memset(&res_desc, 0, sizeof(res_desc));
    bool any_val_transform = false;
    std::vector<uint8_t> narrowed_key_restore(num_keys, 0u);
    std::vector<std::string> narrowed_key_strftime_fmt(num_keys);
    bool any_narrowed_group_key = false;

    for (int vt_attempt = 0; vt_attempt < 2; ++vt_attempt) {
        const bool allow_inline_vlen = (vt_attempt == 0);
        any_val_transform = false;

        std::vector<LogicalType> input_col_types;
        input_col_types.reserve(input.columns.size());
        for (size_t ic = 0u; ic < input.columns.size(); ++ic) {
            input_col_types.push_back(input.columns[ic].logical_type);
        }

        for (int eval_pass = 0; eval_pass < 2; ++eval_pass) {
            try {
                work_table = TcrDeviceTable();
                work_table.row_count = input.row_count;
                work_table.device_id = state.device_id;
                ShareFilterBitmaskMeta(input, work_table);
                any_val_transform = false;
                narrowed_key_restore.assign(num_keys, 0u);
                narrowed_key_strftime_fmt.assign(num_keys, std::string());
                any_narrowed_group_key = false;
                std::unordered_map<const Expression *, std::string, CseExprKeyHash,
                                   CseExprKeyEqual>
                    narrowed_key_fmt_cache;

                std::unordered_map<const Expression *, uint32_t, CseExprKeyHash, CseExprKeyEqual>
                    eval_col_cache;
                std::unordered_map<const Expression *, uint32_t, CseExprKeyHash, CseExprKeyEqual>
                    narrowed_key_cache;
                std::unordered_map<const Expression *, uint32_t, CseExprKeyHash, CseExprKeyEqual>
                    cast_f64_cache;
                std::unordered_map<const Expression *, size_t, CseExprKeyHash, CseExprKeyEqual>
                    filter_mask_cache;
                std::unordered_map<uint32_t, uint32_t> vlen_src_col_cache;
                eval_col_cache.reserve(num_keys + num_aggs);

                key_specs.clear();
                key_specs.reserve(num_keys);
                for (size_t k = 0; k < num_keys; ++k) {
                    CheckNonBinaryCollationOrThrow(*node.groups[k]);
                    const Expression &ke = *node.groups[k];
                    const bool cse_ok = IsExprEligibleForCse(ke);
                    TcrDeviceColumn key_col;
                    bool hit_cse = false;
                    bool is_narrowed = false;
                    if (k < has_pre_eval_key.size() && has_pre_eval_key[k] != 0u) {
                        key_col = ShareTcrColumn(pre_eval_keys[k]);
                        hit_cse = true;
                    } else if (k < narrowed_input_slot_for_key.size() &&
                               narrowed_input_slot_for_key[k] >= 0 &&
                               static_cast<size_t>(narrowed_input_slot_for_key[k]) <
                                   input.columns.size()) {
                        key_col = ShareTcrColumn(
                            input.columns[static_cast<size_t>(narrowed_input_slot_for_key[k])]);
                        hit_cse = true;
                        is_narrowed = true;
                        narrowed_key_restore[k] = 1u;
                        if (k < narrowed_strftime_fmt_for_key.size()) {
                            narrowed_key_strftime_fmt[k] = narrowed_strftime_fmt_for_key[k];
                        }
                        any_narrowed_group_key = true;
                    } else if (cse_ok) {
                        std::unordered_map<const Expression *, uint32_t, CseExprKeyHash,
                                           CseExprKeyEqual>::const_iterator ncit =
                            narrowed_key_cache.find(&ke);
                        if (ncit != narrowed_key_cache.end()) {
                            key_col = ShareTcrColumn(work_table.columns[ncit->second]);
                            hit_cse = true;
                            is_narrowed = true;
                            narrowed_key_restore[k] = 1u;
                            std::unordered_map<const Expression *, std::string, CseExprKeyHash,
                                               CseExprKeyEqual>::const_iterator fit =
                                narrowed_key_fmt_cache.find(&ke);
                            if (fit != narrowed_key_fmt_cache.end()) {
                                narrowed_key_strftime_fmt[k] = fit->second;
                            }
                            any_narrowed_group_key = true;
                        } else {
                            std::unordered_map<const Expression *, uint32_t, CseExprKeyHash,
                                               CseExprKeyEqual>::const_iterator cit =
                                eval_col_cache.find(&ke);
                            if (cit != eval_col_cache.end()) {
                                key_col = ShareTcrColumn(work_table.columns[cit->second]);
                                hit_cse = true;
                            }
                        }
                    }
                    if (!hit_cse) {
                        SmallDomainExtractSpec ext_spec;
                        if (state.forced_variant.empty() &&
                            TryMatchSmallDomainExtractExpr(ke, ext_spec) &&
                            input.row_count >= (ext_spec.is_strftime ? 4096ULL : 262144ULL) &&
                            TryEvalNarrowedExtractKeyOnGpu(state, input, ext_spec,
                                                           ExprLoweringSite::GROUP_BY_KEY,
                                                           key_col)) {
                            is_narrowed = true;
                            narrowed_key_restore[k] = 1u;
                            if (ext_spec.is_strftime) {
                                narrowed_key_strftime_fmt[k] = ext_spec.strftime_fmt;
                            }
                            any_narrowed_group_key = true;
                        } else {
                            key_col =
                                EvaluateExprOnGpu(state, input, ke, ExprLoweringSite::GROUP_BY_KEY);
                        }
                    }
                    TqexGroupKeySpec ks;
                    std::memset(&ks, 0, sizeof(ks));
                    ks.col_idx = static_cast<uint32_t>(work_table.columns.size());
                    work_table.columns.push_back(std::move(key_col));
                    if (cse_ok && !hit_cse) {
                        if (is_narrowed) {
                            narrowed_key_cache[&ke] = ks.col_idx;
                            if (!narrowed_key_strftime_fmt[k].empty()) {
                                narrowed_key_fmt_cache[&ke] = narrowed_key_strftime_fmt[k];
                            }
                        } else {
                            eval_col_cache[&ke] = ks.col_idx;
                        }
                    }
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
                            throw NotImplementedException(
                                "Ordered aggregate expressions are unsupported");
                        }

                        const std::string lname = StringUtil::Lower(agg.function.name);
                        const bool is_distinct = agg.IsDistinct();
                        PreparedAggItem item;
                        item.return_type = agg.return_type;

                        if (lname == "count_star" || (lname == "count" && agg.children.empty())) {
                            item.agg_op = TQEX_GAGG_OP_COUNT_STAR;
                            item.kernel_out_dtype = TQEX_TCR_I64;
                        } else if (lname == "count") {
                            item.agg_op =
                                is_distinct ? TQEX_GAGG_OP_COUNT_DISTINCT : TQEX_GAGG_OP_COUNT;
                            item.has_value_col = true;
                            item.kernel_out_dtype = TQEX_TCR_I64;
                        } else if (lname == "sum" || lname == "sum_no_overflow") {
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
                        } else if (lname == "min") {
                            item.agg_op = TQEX_GAGG_OP_MIN;
                            item.has_value_col = true;
                            if (!TryMapLogicalTypeToBridgeDType(agg.return_type,
                                                                item.kernel_out_dtype)) {
                                throw NotImplementedException("Unsupported MIN return type: " +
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
                            const Expression &val_expr = *agg.children[0];
                            const LogicalType &val_ltype = val_expr.return_type;
                            bool need_dec_f64_cast = false;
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
                                    need_dec_f64_cast = true;
                                }
                            }

                            uint32_t vlen_src_idx = 0u;
                            uint8_t vlen_vt = static_cast<uint8_t>(TQEX_GAGG_VAL_IDENTITY);
                            if (allow_inline_vlen && !need_dec_f64_cast &&
                                IsAggOpEligibleForVarcharLenTransform(item.agg_op) &&
                                TryExtractVarcharLenAggInput(val_expr, input.bindings,
                                                             input_col_types, vlen_src_idx,
                                                             vlen_vt)) {
                                uint32_t eff_col_idx = 0u;
                                std::unordered_map<uint32_t, uint32_t>::const_iterator vit =
                                    vlen_src_col_cache.find(vlen_src_idx);
                                if (vit != vlen_src_col_cache.end()) {
                                    eff_col_idx = vit->second;
                                } else {
                                    eff_col_idx = static_cast<uint32_t>(work_table.columns.size());
                                    work_table.columns.push_back(
                                        ShareTcrColumn(input.columns[vlen_src_idx]));
                                    vlen_src_col_cache[vlen_src_idx] = eff_col_idx;
                                }
                                item.value_col_idx = eff_col_idx;
                                if (item.agg_op == TQEX_GAGG_OP_COUNT) {
                                    item.val_transform =
                                        static_cast<uint8_t>(TQEX_GAGG_VAL_IDENTITY);
                                } else {
                                    item.val_transform = vlen_vt;
                                    if (item.agg_op == TQEX_GAGG_OP_MIN ||
                                        item.agg_op == TQEX_GAGG_OP_MAX) {
                                        item.kernel_out_dtype = TQEX_TCR_I64;
                                        item.varchar_out_cap = 0ULL;
                                    }
                                    any_val_transform = true;
                                }
                            } else {
                                const bool cse_ok = IsExprEligibleForCse(val_expr);
                                uint32_t eff_col_idx = 0u;
                                bool resolved_col = false;
                                if (cse_ok && need_dec_f64_cast) {
                                    std::unordered_map<const Expression *, uint32_t,
                                                       CseExprKeyHash,
                                                       CseExprKeyEqual>::const_iterator fit =
                                        cast_f64_cache.find(&val_expr);
                                    if (fit != cast_f64_cache.end()) {
                                        eff_col_idx = fit->second;
                                        resolved_col = true;
                                    }
                                }
                                if (!resolved_col) {
                                    uint32_t raw_col_idx = 0u;
                                    bool found_raw = false;
                                    if (cse_ok) {
                                        std::unordered_map<const Expression *, uint32_t,
                                                           CseExprKeyHash,
                                                           CseExprKeyEqual>::const_iterator cit =
                                            eval_col_cache.find(&val_expr);
                                        if (cit != eval_col_cache.end()) {
                                            raw_col_idx = cit->second;
                                            found_raw = true;
                                        }
                                    }
                                    if (!found_raw) {
                                        TcrDeviceColumn val_col;
                                        if (item.agg_op != TQEX_GAGG_OP_COUNT_DISTINCT ||
                                            !TryEvalCompositeDistinctArgOnGpu(state, input,
                                                                              val_expr, val_col)) {
                                            val_col = EvaluateExprOnGpu(
                                                state, input, val_expr,
                                                ExprLoweringSite::AGG_INPUT);
                                        }
                                        raw_col_idx =
                                            static_cast<uint32_t>(work_table.columns.size());
                                        work_table.columns.push_back(std::move(val_col));
                                        if (cse_ok) {
                                            eval_col_cache[&val_expr] = raw_col_idx;
                                        }
                                    }
                                    if (need_dec_f64_cast) {
                                        TcrDeviceColumn cast_col = CastColumnOnGpu(
                                            state, work_table.columns[raw_col_idx],
                                            LogicalType::DOUBLE);
                                        eff_col_idx =
                                            static_cast<uint32_t>(work_table.columns.size());
                                        work_table.columns.push_back(std::move(cast_col));
                                        if (cse_ok) {
                                            cast_f64_cache[&val_expr] = eff_col_idx;
                                        }
                                    } else {
                                        eff_col_idx = raw_col_idx;
                                    }
                                }

                                const TcrDeviceColumn &eff_col = work_table.columns[eff_col_idx];
                                if ((item.agg_op == TQEX_GAGG_OP_MIN ||
                                     item.agg_op == TQEX_GAGG_OP_MAX) &&
                                    eff_col.dtype == TQEX_TCR_VARCHAR) {
                                    item.varchar_out_cap =
                                        eff_col.IsStoreRef()
                                            ? 0ULL
                                            : std::max<uint64_t>(16ULL, eff_col.byte_count);
                                }
                                item.value_col_idx = eff_col_idx;
                            }
                        }

                        if (agg.filter) {
                            const Expression &fexpr = *agg.filter;
                            const bool fcse_ok = IsExprEligibleForCse(fexpr);
                            bool hit_filter_cse = false;
                            if (fcse_ok) {
                                std::unordered_map<const Expression *, size_t, CseExprKeyHash,
                                                   CseExprKeyEqual>::const_iterator fit =
                                    filter_mask_cache.find(&fexpr);
                                if (fit != filter_mask_cache.end() && fit->second < items.size()) {
                                    item.filter_bitmask =
                                        items[fit->second].filter_bitmask.Share();
                                    item.has_filter_mask = true;
                                    hit_filter_cse = true;
                                }
                            }
                            if (!hit_filter_cse) {
                                TcrDeviceBuffer direct_fbits;
                                if (TryEvalSingleVNativeEmptyPredToBitmask(state, input, fexpr,
                                                                           direct_fbits)) {
                                    item.filter_bitmask = std::move(direct_fbits);
                                } else {
                                    TcrDeviceColumn fcol = EvaluateExprOnGpu(
                                        state, input, fexpr, ExprLoweringSite::AGG_FILTER);
                                    if (fcol.dtype != TQEX_TCR_BOOL) {
                                        fcol = CastColumnOnGpu(state, fcol, LogicalType::BOOLEAN);
                                    }
                                    item.filter_bitmask =
                                        PackBoolColumnToBitmaskOnGpu(fcol, state.device_id);
                                }
                                item.has_filter_mask = true;
                                if (fcse_ok) {
                                    filter_mask_cache[&fexpr] = items.size();
                                }
                            }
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
            as.val_transform = items[i].val_transform;
            as.d_filter_bitmask_or_null =
                items[i].has_filter_mask ? items[i].filter_bitmask.As<uint64_t>() : nullptr;
            agg_specs.push_back(as);
            const bool min_max_vt =
                (items[i].val_transform != static_cast<uint8_t>(TQEX_GAGG_VAL_IDENTITY)) &&
                (items[i].agg_op == TQEX_GAGG_OP_MIN || items[i].agg_op == TQEX_GAGG_OP_MAX);
            out_agg_types.push_back(min_max_vt ? LogicalType::BIGINT : items[i].return_type);
            out_agg_dtypes.push_back(items[i].kernel_out_dtype);
            out_agg_vcaps.push_back(items[i].varchar_out_cap);
        }

        d_rep_row_ids.Reset();
        out_key_cols.clear();
        out_agg_cols.clear();
        std::memset(&res_desc, 0, sizeof(res_desc));
        bool vt_unsupported = false;
        bool *vt_unsup_ptr = (allow_inline_vlen && any_val_transform) ? &vt_unsupported : nullptr;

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
                RunGroupedAggWithRetry(state, work_table, key_specs, sub_specs, sub_types,
                                       sub_dtypes, sub_vcaps, variant_hint, true, &eff_opts,
                                       sub_rep, sub_key_cols, sub_agg_cols, sub_desc, nullptr,
                                       nullptr, nullptr, vt_unsup_ptr);
                if (vt_unsupported) {
                    break;
                }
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
                RunGroupedAggWithRetry(state, work_table, key_specs, sub_specs, sub_types,
                                       sub_dtypes, sub_vcaps, variant_hint, true, &batch_opts,
                                       sub_rep, sub_key_cols, sub_agg_cols, sub_desc, nullptr,
                                       nullptr, nullptr, vt_unsup_ptr);
                if (vt_unsupported) {
                    break;
                }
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
                const TqexTcrTableDesc sort_key_desc = BuildSortOrKeyTableDescFlexSafe(sort_key_tbl, state.device_id, sort_key_views);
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
                    out_agg_cols.push_back(GatherTcrColumn(sub_agg_cols[i],
                                                           d_order_ids.As<int32_t>(),
                                                           expected_groups, false,
                                                           state.device_id));
                }
            }
        } else {
            RunGroupedAggWithRetry(state, work_table, key_specs, agg_specs, out_agg_types,
                                   out_agg_dtypes, out_agg_vcaps, variant_hint, true, &eff_opts,
                                   d_rep_row_ids, out_key_cols, out_agg_cols, res_desc, nullptr,
                                   nullptr, nullptr, vt_unsup_ptr);
        }

        if (vt_unsupported) {
            continue;
        }
        break;
    }

    TcrDeviceTable out;
    out.row_count = res_desc.out_num_groups;
    out.device_id = state.device_id;
    out.bindings = node.output_bindings;
    out.columns.reserve(num_keys + num_aggs);

    for (size_t k = 0; k < out_key_cols.size(); ++k) {
        TcrDeviceColumn kcol = std::move(out_key_cols[k]);
        if (k < narrowed_key_restore.size() && narrowed_key_restore[k] != 0u &&
            k < node.output_types.size()) {
            if (k < narrowed_key_strftime_fmt.size() && !narrowed_key_strftime_fmt[k].empty()) {
                kcol = RestoreStrftimeKeyColumnOnGpu(state, kcol, narrowed_key_strftime_fmt[k],
                                                     node.output_types[k]);
            } else {
                TqexTcrDType target_kdt = kcol.dtype;
                TryMapLogicalTypeToBridgeDType(node.output_types[k], target_kdt);
                if (kcol.dtype != target_kdt) {
                    kcol = CastColumnOnGpu(state, kcol, node.output_types[k]);
                } else {
                    kcol.logical_type = node.output_types[k];
                }
            }
        }
        out.columns.push_back(std::move(kcol));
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
        if (any_val_transform || any_narrowed_group_key) {
            captured_work_out->valid = false;
        } else {
            captured_work_out->work_table = std::move(work_table);
            captured_work_out->items = std::move(items);
            captured_work_out->valid = true;
        }
    }
    return out;
}

} // namespace

TcrDeviceTable ExecuteAggregateNode(TcrExecRuntimeState &state, const TcrExecNode &node) {
    return ExecuteAggregateNodeImpl(state, node, nullptr);
}

TcrDeviceTable ExecuteAggregateNodeOnTable(TcrExecRuntimeState &state, const TcrExecNode &node,
                                           TcrDeviceTable input) {
    return ExecuteAggregateNodeImpl(state, node, nullptr, nullptr, &input);
}

TcrDeviceTable ExecuteSortOrTopNNodeOnTable(TcrExecRuntimeState &state, const TcrExecNode &node,
                                            TcrDeviceTable input) {
    return ExecuteSortOrTopNOnTable(state, node, std::move(input));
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
    TcrDeviceTable keys;
    keys.row_count = input.row_count;
    keys.device_id = state.device_id;
    ShareFilterBitmaskMeta(input, keys);
    for (auto index : key_col_indices) {
        if (index >= input.columns.size()) throw InternalException("Invalid DISTINCT input");
        const auto &col = input.columns[index];
        CheckNonBinaryCollationInTypeOrThrow(col.logical_type);
        keys.columns.push_back(TcrTemporalComparisonKey(state, col));
    }
    if (keys.columns.size() > TQEX_GROUPED_AGG_MAX_KEYS) {
        auto rank = AssignCompositeGroupIdsHash(state, keys.columns);
        keys.columns.clear();
        keys.columns.push_back(std::move(rank));
    }
    std::vector<TqexGroupKeySpec> key_specs(keys.columns.size());
    for (size_t i = 0; i < key_specs.size(); ++i) key_specs[i].col_idx = static_cast<uint32_t>(i);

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
    RunGroupedAggWithRetry(state, keys, key_specs, agg_specs, agg_types, agg_dtypes, agg_vcaps,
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
    ShareFilterBitmaskMeta(input, out);
    out.columns.reserve(proj_node.expressions.size());
    std::unordered_map<const Expression *, size_t, CseExprKeyHash, CseExprKeyEqual> cse_cache;
    cse_cache.reserve(proj_node.expressions.size());
    for (size_t i = 0; i < proj_node.expressions.size(); ++i) {
        const Expression &e = *proj_node.expressions[i];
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
        const bool cse_ok = IsExprEligibleForCse(e);
        if (cse_ok) {
            std::unordered_map<const Expression *, size_t, CseExprKeyHash,
                               CseExprKeyEqual>::const_iterator cit = cse_cache.find(&e);
            if (cit != cse_cache.end()) {
                out.columns.push_back(ShareTcrColumn(out.columns[cit->second]));
                continue;
            }
        }
        const size_t out_idx = out.columns.size();
        out.columns.push_back(
            EvaluateExprOnGpu(state, input, e, ExprLoweringSite::PROJECTION));
        if (cse_ok) {
            cse_cache[&e] = out_idx;
        }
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
    if (lname == "sum" || lname == "sum_no_overflow") {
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
    if (lname == "min" || lname == "max") {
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
        if (work_table.columns[k].logical_type != agg_out.columns[k].logical_type ||
            work_table.columns[k].IsIndexedStoreRef()) {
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
        const TqexTcrTableDesc key_desc = BuildSortOrKeyTableDescFlexSafe(key_table, state.device_id, key_views);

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
        agg_node->has_extended_aggs || agg_node->has_grouping_sets ||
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

    std::vector<const TcrExecNode *> mid_projs;
    const TcrExecNode *mid_filter = nullptr;
    const TcrExecNode *cur_child = topn_node.children[0].get();
    while (cur_child && cur_child->kind == TcrExecNodeKind::PROJECTION && mid_projs.size() < 4u) {
        if (cur_child->children.size() != 1u || !cur_child->children[0] ||
            cur_child->expressions.size() != cur_child->output_bindings.size()) {
            return false;
        }
        mid_projs.push_back(cur_child);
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

    // Build base schema below optional PROJECTION stack (allowing non-throwing computed payload
    // expressions to be evaluated late ONLY on the `<= limit_k` winning base rows!).
    std::vector<StoreColSpec> base_specs;
    const vector<ColumnBinding> *cur_bindings_ptr =
        mid_filter ? &mid_filter->output_bindings : &scan_node->output_bindings;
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
    if (base_specs.size() != cur_bindings_ptr->size()) {
        return false;
    }
    const vector<ColumnBinding> base_bindings = *cur_bindings_ptr;

    std::vector<int> cur_base_slot(base_specs.size(), -1);
    for (size_t i = 0u; i < base_specs.size(); ++i) {
        cur_base_slot[i] = static_cast<int>(i);
    }
    bool has_late_mid_projs = false;
    for (size_t p = mid_projs.size(); p > 0u; --p) {
        const TcrExecNode *mp = mid_projs[p - 1u];
        std::unordered_map<uint64_t, size_t> prev_bind_to_slot;
        prev_bind_to_slot.reserve(cur_bindings_ptr->size());
        for (size_t i = 0u; i < cur_bindings_ptr->size(); ++i) {
            prev_bind_to_slot[PackBindingKey((*cur_bindings_ptr)[i])] = i;
        }
        std::vector<int> next_base_slot(mp->expressions.size(), -1);
        for (size_t i = 0u; i < mp->expressions.size(); ++i) {
            if (!mp->expressions[i]) {
                return false;
            }
            const Expression &pe = *mp->expressions[i];
            CheckNonBinaryCollationOrThrow(pe);
            bool is_pass = false;
            size_t slot = 0u;
            if (pe.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
                const BoundColumnRefExpression &cr = pe.Cast<BoundColumnRefExpression>();
                if (cr.depth == 0) {
                    std::unordered_map<uint64_t, size_t>::const_iterator bit =
                        prev_bind_to_slot.find(PackBindingKey(cr.binding));
                    if (bit != prev_bind_to_slot.end()) {
                        slot = bit->second;
                        is_pass = true;
                    }
                }
            } else if (pe.GetExpressionClass() == ExpressionClass::BOUND_REF) {
                const idx_t idx = pe.Cast<BoundReferenceExpression>().index;
                if (idx < cur_base_slot.size()) {
                    slot = static_cast<size_t>(idx);
                    is_pass = true;
                }
            }
            if (is_pass && cur_base_slot[slot] >= 0 &&
                base_specs[static_cast<size_t>(cur_base_slot[slot])].logical_type ==
                    pe.return_type) {
                next_base_slot[i] = cur_base_slot[slot];
            } else {
                if (!pruner_helpers::IsNonThrowingPayloadExpr(pe)) {
                    return false;
                }
                next_base_slot[i] = -1;
                has_late_mid_projs = true;
            }
        }
        cur_base_slot = std::move(next_base_slot);
        cur_bindings_ptr = &mp->output_bindings;
        if (cur_base_slot.size() != cur_bindings_ptr->size()) {
            return false;
        }
    }
    const vector<ColumnBinding> &pre_bindings = *cur_bindings_ptr;

    // Identify ONLY the base columns referenced by ORDER BY expressions (must map to passthrough
    // base slots so Top-K executes directly on base sort keys before late payload evaluation).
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
        CheckNonBinaryCollationOrThrow(*topn_node.orders[i].expression);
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
        if (pit == pre_bind_to_slot.end() || cur_base_slot[pit->second] < 0) {
            return false;
        }
        const StoreColSpec &bsp = base_specs[static_cast<size_t>(cur_base_slot[pit->second])];
        if (bsp.is_row_id) {
            any_ord_rowid = true;
        }
        ord_col_specs.push_back(bsp);
        ord_col_bindings.push_back(pre_bindings[pit->second]);
    }

    // Determine direct passthrough final output specs (used when !has_late_mid_projs).
    std::vector<StoreColSpec> final_specs;
    if (!has_late_mid_projs) {
        if (topn_node.projection_map.empty()) {
            final_specs.reserve(cur_base_slot.size());
            for (size_t i = 0u; i < cur_base_slot.size(); ++i) {
                final_specs.push_back(base_specs[static_cast<size_t>(cur_base_slot[i])]);
            }
        } else {
            final_specs.reserve(topn_node.projection_map.size());
            for (size_t i = 0; i < topn_node.projection_map.size(); ++i) {
                const idx_t src_c = topn_node.projection_map[i];
                if (src_c >= cur_base_slot.size() || cur_base_slot[src_c] < 0) {
                    return false;
                }
                final_specs.push_back(base_specs[static_cast<size_t>(cur_base_slot[src_c])]);
            }
        }
    } else if (!topn_node.projection_map.empty()) {
        for (size_t i = 0; i < topn_node.projection_map.size(); ++i) {
            if (topn_node.projection_map[i] >= cur_base_slot.size()) {
                return false;
            }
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

    std::unordered_map<uint32_t, TcrDeviceColumn> resident_refs;

    // Unified late materialization of `<= limit_k` winning base row IDs (supports both direct
    // passthrough payload fetch and late evaluation of non-throwing computed `mid_projs`).
    auto materialize_winning_rows = [&](const int32_t *rid_ptr, const TcrDeviceBuffer *rid_buf,
                                        uint64_t out_count, const char *host_tag,
                                        TcrDeviceTable &dst_out) -> bool {
        if (out_count == 0ULL) {
            dst_out = MakeEmptyTableFromSchema(topn_node.output_types, topn_node.output_bindings,
                                               state.device_id);
            return true;
        }
        if (!has_late_mid_projs) {
            if (TryMaterializeTinyTzdbRowsToHostTable(state, src, final_specs,
                                                      topn_node.output_types,
                                                      topn_node.output_bindings, rid_ptr, out_count,
                                                      host_tag, dst_out)) {
                return true;
            }
            std::vector<TcrDeviceColumn> final_cols;
            if (!MaterializeSelectedStoreColsOnGpu(state, src, final_specs, rid_ptr, out_count,
                                                   resident_refs, final_cols, rid_buf)) {
                return false;
            }
            dst_out = TcrDeviceTable();
            dst_out.row_count = out_count;
            dst_out.device_id = state.device_id;
            dst_out.bindings = topn_node.output_bindings;
            dst_out.columns = std::move(final_cols);
            return true;
        }
        std::vector<TcrDeviceColumn> base_cols;
        if (!MaterializeSelectedStoreColsOnGpu(state, src, base_specs, rid_ptr, out_count,
                                               resident_refs, base_cols, rid_buf)) {
            return false;
        }
        TcrDeviceTable stage;
        stage.row_count = out_count;
        stage.device_id = state.device_id;
        stage.bindings = base_bindings;
        stage.columns = std::move(base_cols);
        for (size_t p = mid_projs.size(); p > 0u; --p) {
            stage = ExecuteProjectionNodeWithInput(state, *mid_projs[p - 1u], std::move(stage));
        }
        if (!topn_node.projection_map.empty()) {
            TcrDeviceTable mapped;
            mapped.row_count = stage.row_count;
            mapped.device_id = state.device_id;
            mapped.bindings = topn_node.output_bindings;
            mapped.columns.reserve(topn_node.projection_map.size());
            for (size_t i = 0u; i < topn_node.projection_map.size(); ++i) {
                mapped.columns.push_back(
                    ShareTcrColumn(stage.columns[topn_node.projection_map[i]]));
            }
            dst_out = std::move(mapped);
            return true;
        }
        stage.bindings = topn_node.output_bindings;
        dst_out = std::move(stage);
        return true;
    };

    // F9: RG Zone-Map Top-K Pruning (best-first RowGroup ordering + metadata horizon pruning +
    // tie-safe progressive early termination on monotonic primary sort key `key0`).
    const uint64_t target_window =
        (limit_k <= 65536ULL && offset_m <= 65536ULL - limit_k) ? (offset_m + limit_k) : 0ULL;
    if (target_window >= 1ULL && target_window <= 65536ULL && !orders_have_error_fn &&
        !any_ord_rowid &&
        (state.forced_variant.empty() || state.forced_variant == "sort.v2_topn_gpu") &&
        src.total_rows <= static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) &&
        topn_node.orders[0].expression->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
        const BoundColumnRefExpression &ord0_cr =
            topn_node.orders[0].expression->Cast<BoundColumnRefExpression>();
        std::unordered_map<uint64_t, size_t>::const_iterator o0_it =
            (ord0_cr.depth == 0) ? pre_bind_to_slot.find(PackBindingKey(ord0_cr.binding))
                                 : pre_bind_to_slot.end();
        if (o0_it != pre_bind_to_slot.end() && cur_base_slot[o0_it->second] >= 0) {
            const StoreColSpec &ord0_spec =
                base_specs[static_cast<size_t>(cur_base_slot[o0_it->second])];
            const PhysicalType o0_phys = ord0_spec.logical_type.InternalType();
            const bool o0_zm_type_ok =
                !ord0_spec.is_row_id && !ord0_spec.is_varchar &&
                (o0_phys == PhysicalType::BOOL || o0_phys == PhysicalType::INT8 ||
                 o0_phys == PhysicalType::INT16 || o0_phys == PhysicalType::INT32 ||
                 o0_phys == PhysicalType::INT64 || o0_phys == PhysicalType::UINT8 ||
                 o0_phys == PhysicalType::UINT16 || o0_phys == PhysicalType::UINT32 ||
                 o0_phys == PhysicalType::UINT64);
            if (o0_zm_type_ok && ((src.tz && src.tz->rg_count() >= 2u) || (!has_any_filter && src.dt))) {
                const bool ord0_desc = (topn_node.orders[0].type == OrderType::DESCENDING);
                const bool ord0_nulls_first =
                    (topn_node.orders[0].null_order == OrderByNullType::NULLS_FIRST);
                std::vector<RowGroupInfo> rgs;
                size_t pre_pruned = 0u;
                bool rgs_ready = false;
                bool filter_eval_needed = false;
                std::vector<StoreColSpec> rg_fspecs;
                vector<ColumnBinding> rg_fbindings;
                vector<unique_ptr<Expression>> rg_fpreds;
                std::vector<uint8_t> rg_fslot_used;

                if (!has_any_filter) {
                    if (src.tz) {
                        rgs.reserve(src.tz->rg_count());
                        for (uint32_t rg = 0u; rg < src.tz->rg_count(); ++rg) {
                            const uint32_t rc = src.tz->row_count(rg);
                            if (rc == 0u) continue;
                            RowGroupInfo info;
                            info.rg_idx = rg;
                            info.row_start = src.tz->row_start(rg);
                            info.row_count = rc;
                            rgs.push_back(info);
                        }
                        rgs_ready =
                            (rgs.size() >= 2u) &&
                            RowGroupPruner::OrderRowGroupsForTopKTzdb(
                                *src.tz, ord0_spec.cidx, ord0_spec.logical_type, ord0_desc,
                                ord0_nulls_first, rgs);
                    } else if (src.dt != nullptr) {
                        RowGroupCollectionView rg_view;
                        std::vector<StorageIndex> empty_cols;
                        vector<StorageIndex> empty_sids;
                        vector<LogicalType> empty_stypes;
                        RowGroupPruneResult all_pr;
                        if (rg_view.Init(state.exec_ctx.client, *src.dt, empty_cols) &&
                            RowGroupPruner::PruneRowGroupsFromTableFiltersView(
                                rg_view, nullptr, empty_sids, empty_stypes, all_pr) &&
                            all_pr.surviving.size() >= 2u &&
                            RowGroupPruner::OrderRowGroupsForTopKView(
                                rg_view, ord0_spec.cidx, ord0_spec.logical_type, ord0_desc,
                                ord0_nulls_first, all_pr.surviving)) {
                            rgs = std::move(all_pr.surviving);
                            rgs_ready = true;
                        }
                    }
                    if (rgs_ready) {
                        pre_pruned = pruner_helpers::PruneUnfilteredTopKRowGroupsByZoneMap(
                            src.tz.get(), ord0_spec.cidx, target_window, ord0_desc,
                            ord0_nulls_first, rgs);
                    }
                } else if (src.tz &&
                           CollectStoreScanFilterSpecsAndPreds(
                               src, *scan_node, mid_filter, scan_out_specs, rg_fspecs,
                               rg_fbindings, rg_fpreds, rg_fslot_used)) {
                    for (size_t i = 0u; i < rg_fpreds.size(); ++i) {
                        if (rg_fpreds[i]) {
                            CheckNonBinaryCollationOrThrow(*rg_fpreds[i]);
                        }
                    }
                    if (rg_fpreds.empty()) {
                        rgs.reserve(src.tz->rg_count());
                        for (uint32_t rg = 0u; rg < src.tz->rg_count(); ++rg) {
                            const uint32_t rc = src.tz->row_count(rg);
                            if (rc == 0u) continue;
                            RowGroupInfo info;
                            info.rg_idx = rg;
                            info.row_start = src.tz->row_start(rg);
                            info.row_count = rc;
                            rgs.push_back(info);
                        }
                        if (rgs.size() >= 2u &&
                            RowGroupPruner::OrderRowGroupsForTopKTzdb(
                                *src.tz, ord0_spec.cidx, ord0_spec.logical_type, ord0_desc,
                                ord0_nulls_first, rgs)) {
                            pre_pruned = pruner_helpers::PruneUnfilteredTopKRowGroupsByZoneMap(
                                src.tz.get(), ord0_spec.cidx, target_window, ord0_desc,
                                ord0_nulls_first, rgs);
                            rgs_ready = true;
                        }
                    } else {
                        RowGroupPruneResult zm_pr;
                        if (TryPruneTzdbRowGroupsFromGpuPreds(*src.tz, rg_fspecs, rg_fbindings,
                                                              rg_fpreds, zm_pr)) {
                            if (zm_pr.surviving.empty()) {
                                if (zm_pr.pruned_rgs > 0u) {
                                    AddStorageRgPruned(static_cast<int64_t>(zm_pr.pruned_rgs));
                                }
                                SetStorageBackend("tzdb");
                                SetStorageIoTransport(
                                    IoTransportKindToName(src.tz->transport_kind()));
                                state.RecordVariant("sort.v2_topn_gpu", "sort_v2_topn");
                                out_table = MakeEmptyTableFromSchema(
                                    topn_node.output_types, topn_node.output_bindings,
                                    state.device_id);
                                return true;
                            }
                            rgs = std::move(zm_pr.surviving);
                            pre_pruned = zm_pr.pruned_rgs;
                        } else {
                            rgs.reserve(src.tz->rg_count());
                            for (uint32_t rg = 0u; rg < src.tz->rg_count(); ++rg) {
                                const uint32_t rc = src.tz->row_count(rg);
                                if (rc == 0u) continue;
                                RowGroupInfo info;
                                info.rg_idx = rg;
                                info.row_start = src.tz->row_start(rg);
                                info.row_count = rc;
                                rgs.push_back(info);
                            }
                        }
                        rgs_ready =
                            (rgs.size() >= 2u) &&
                            RowGroupPruner::OrderRowGroupsForTopKTzdb(
                                *src.tz, ord0_spec.cidx, ord0_spec.logical_type, ord0_desc,
                                ord0_nulls_first, rgs);
                        filter_eval_needed = true;
                    }
                }

                bool zm_separated = false;
                if (rgs_ready && rgs.size() >= 2u && rgs[0].has_order_minmax &&
                    rgs.back().has_order_minmax) {
                    // Require genuine ZoneMap separation between early and tail RGs so
                    // progressive early-termination actually skips substantial work.
                    const size_t early_i = std::min<size_t>(rgs.size() / 8u, 7u);
                    const size_t tail_i = (rgs.size() * 3u) / 4u;
                    if (rgs[early_i].has_order_minmax && rgs[tail_i].has_order_minmax) {
                        zm_separated =
                            ord0_desc ? (rgs[tail_i].order_max < rgs[early_i].order_min)
                                      : (rgs[tail_i].order_min > rgs[early_i].order_max);
                    }
                }
                bool ord_cols_all_warm = !ord_col_specs.empty();
                for (size_t oi = 0u; ord_cols_all_warm && oi < ord_col_specs.size(); ++oi) {
                    const StoreColSpec &osp = ord_col_specs[oi];
                    const tqex_gpu_store::ColKey ock{
                        src.table_hash, src.total_rows, osp.cidx, 0u};
                    TqexTcrStorageKind osk = TQEX_TCR_STORAGE_FLAT;
                    if (!src.store ||
                        !MapStoreLayoutToStorageKind(src.store->has_col(ock), osp.is_varchar,
                                                     osk)) {
                        ord_cols_all_warm = false;
                    }
                }
                const size_t total_rgs = rgs.size() + pre_pruned;
                const bool warm_skip_prog =
                    ord_cols_all_warm && (pre_pruned * 2u < total_rgs);
                const bool zm_informative =
                    rgs_ready && !rgs.empty() && !warm_skip_prog &&
                    (zm_separated || pre_pruned > rgs.size() / 4u);

                if (zm_informative) {
                    const TcrPrimitivesApiTable &papi = GetTcrPrimitivesApi();
                    auto run_topk_on_rids = [&](const TcrDeviceBuffer &cand_rids, uint64_t cand_cnt,
                                                TcrDeviceBuffer &win_rids_out, uint64_t &win_cnt_out,
                                                bool &have_kth_out, bool &kth_null_out,
                                                int64_t &kth_val_out) -> bool {
                        have_kth_out = false;
                        kth_null_out = false;
                        kth_val_out = 0LL;
                        if (cand_cnt == 0ULL) {
                            win_rids_out.Reset();
                            win_cnt_out = 0ULL;
                            return true;
                        }
                        std::vector<TcrDeviceColumn> ocols;
                        if (!MaterializeSelectedStoreColsOnGpu(
                                state, src, ord_col_specs, cand_rids.As<int32_t>(), cand_cnt,
                                resident_refs, ocols, &cand_rids)) {
                            return false;
                        }
                        TcrDeviceTable oin;
                        oin.row_count = cand_cnt;
                        oin.device_id = state.device_id;
                        oin.bindings = ord_col_bindings;
                        oin.columns = std::move(ocols);

                        TcrDeviceTable ktbl;
                        ktbl.row_count = cand_cnt;
                        ktbl.device_id = state.device_id;
                        std::vector<TqexSortKeySpec> kspecs;
                        kspecs.reserve(topn_node.orders.size());
                        for (size_t i = 0u; i < topn_node.orders.size(); ++i) {
                            const TcrExecOrderSpec &ord = topn_node.orders[i];
                            TcrDeviceColumn kcol = EvaluateExprOnGpu(
                                state, oin, *ord.expression, ExprLoweringSite::PROJECTION);
                            TqexSortKeySpec ks;
                            std::memset(&ks, 0, sizeof(ks));
                            ks.col_idx = static_cast<uint32_t>(ktbl.columns.size());
                            uint32_t fl = (ord.type == OrderType::DESCENDING) ? TQEX_TCR_ORDER_DESC
                                                                              : TQEX_TCR_ORDER_ASC;
                            fl |= (ord.null_order == OrderByNullType::NULLS_FIRST)
                                      ? TQEX_TCR_ORDER_NULLS_FIRST
                                      : TQEX_TCR_ORDER_NULLS_LAST;
                            ks.order_flags = fl;
                            ktbl.columns.push_back(std::move(kcol));
                            kspecs.push_back(ks);
                        }
                        std::vector<TqexTcrColumnView> kviews;
                        const TqexTcrTableDesc kdesc = BuildSortOrKeyTableDescFlexSafe(ktbl, state.device_id, kviews);
                        const uint64_t want = std::min<uint64_t>(target_window, cand_cnt);
                        TqexSortPlanDesc plan;
                        std::memset(&plan, 0, sizeof(plan));
                        plan.num_keys = static_cast<uint32_t>(kspecs.size());
                        plan.stable_tiebreak = 1u;
                        plan.has_limit = 1u;
                        plan.limit_k = want;
                        plan.offset_m = 0ULL;
                        plan.keys = &kspecs[0];

                        TcrDeviceBuffer d_pos(want * sizeof(uint32_t), state.device_id);
                        uint64_t out_c = 0ULL;
                        DispatchSortV2MultiKey(kdesc, plan, d_pos.As<uint32_t>(), &out_c,
                                               state.device_id);
                        state.RecordKernelLaunch(1ULL);
                        if (out_c == 0ULL) {
                            win_rids_out.Reset();
                            win_cnt_out = 0ULL;
                            return true;
                        }
                        win_rids_out.Allocate(out_c * sizeof(uint32_t), state.device_id);
                        TqexTcrColumnView sv;
                        std::memset(&sv, 0, sizeof(sv));
                        sv.data = cand_rids.Data();
                        sv.row_count = cand_cnt;
                        sv.dtype = TQEX_TCR_U32;
                        sv.storage_kind = TQEX_TCR_STORAGE_FLAT;
                        TqexTcrColumnView mv;
                        std::memset(&mv, 0, sizeof(mv));
                        mv.data = win_rids_out.Data();
                        mv.row_count = out_c;
                        mv.dtype = TQEX_TCR_U32;
                        mv.storage_kind = TQEX_TCR_STORAGE_FLAT;
                        CheckTcrStatus(papi.gather(&sv, d_pos.As<int32_t>(), out_c, 0u, &mv,
                                                   state.device_id),
                                       "TopNZoneMap:map_win_rids");
                        state.RecordKernelLaunch(1ULL);
                        win_cnt_out = out_c;
                        if (out_c >= target_window) {
                            TcrDeviceColumn kth_col = GatherTcrColumn(
                                ktbl.columns[0], d_pos.As<int32_t>() + (target_window - 1ULL),
                                1ULL, false, state.device_id);
                            Vector one_vec(kth_col.logical_type, 1);
                            DownloadTcrColumnToVector(kth_col, 0ULL, 1ULL, state.device_id,
                                                      one_vec);
                            have_kth_out = pruner_helpers::ExtractTopKKeyInt64(
                                one_vec.GetValue(0), kth_col.logical_type, kth_null_out,
                                kth_val_out);
                        }
                        return true;
                    };

                    size_t loaded_end = 0u;
                    size_t upper_bound_end = rgs.size();
                    size_t batch_sz = 1u;
                    TcrDeviceBuffer carry_rids;
                    uint64_t carry_cnt = 0ULL;
                    bool rg_ok = true;
                    const size_t bail_limit = filter_eval_needed ? 16u : 32u;

                    while (loaded_end < upper_bound_end) {
                        if (pre_pruned == 0u && loaded_end >= bail_limit &&
                            (upper_bound_end - loaded_end) > bail_limit) {
                            rg_ok = false;
                            break;
                        }
                        const size_t next_end = std::min<size_t>(upper_bound_end, loaded_end + batch_sz);
                        std::vector<RowGroupInfo> batch_rgs(rgs.begin() + loaded_end,
                                                            rgs.begin() + next_end);
                        TcrDeviceBuffer d_batch_rids;
                        uint64_t batch_cnt = 0ULL;
                        if (!pruner_helpers::BuildRowIdsFromRowGroupsOnGpu(
                                state, batch_rgs, d_batch_rids, batch_cnt)) {
                            rg_ok = false;
                            break;
                        }
                        if (filter_eval_needed && batch_cnt > 0ULL) {
                            std::vector<StoreColSpec> active_fspecs;
                            std::vector<size_t> active_fslots;
                            for (size_t fi = 0u; fi < rg_fspecs.size(); ++fi) {
                                if (fi < rg_fslot_used.size() && rg_fslot_used[fi] == 0u) continue;
                                active_fspecs.push_back(rg_fspecs[fi]);
                                active_fslots.push_back(fi);
                            }
                            std::vector<TcrDeviceColumn> fcols;
                            if (!MaterializeSelectedStoreColsOnGpu(
                                    state, src, active_fspecs, d_batch_rids.As<int32_t>(),
                                    batch_cnt, resident_refs, fcols, &d_batch_rids)) {
                                rg_ok = false;
                                break;
                            }
                            TcrDeviceTable ftbl;
                            ftbl.row_count = batch_cnt;
                            ftbl.device_id = state.device_id;
                            ftbl.bindings = rg_fbindings;
                            ftbl.columns.resize(rg_fspecs.size());
                            for (size_t fi = 0u; fi < rg_fspecs.size(); ++fi) {
                                ftbl.columns[fi].logical_type = rg_fspecs[fi].logical_type;
                                ftbl.columns[fi].dtype = rg_fspecs[fi].dtype;
                                ftbl.columns[fi].row_count = batch_cnt;
                                ftbl.columns[fi].device_id = state.device_id;
                            }
                            for (size_t ai = 0u; ai < active_fslots.size(); ++ai) {
                                ftbl.columns[active_fslots[ai]] = std::move(fcols[ai]);
                            }
                            TcrDeviceColumn fpred;
                            try {
                                fpred = EvaluateConjunctionOnGpu(state, ftbl, rg_fpreds,
                                                                 ExprLoweringSite::WHERE_FILTER);
                            } catch (const OutOfRangeException &) {
                                rg_ok = false;
                                break;
                            } catch (const ConversionException &) {
                                rg_ok = false;
                                break;
                            }
                            if (fpred.IsStoreRef()) EnsureFlatOnGpu(fpred, state.device_id);
                            if (fpred.dtype != TQEX_TCR_BOOL) {
                                fpred = CastColumnOnGpu(state, fpred, LogicalType::BOOLEAN);
                            }
                            TcrDeviceBuffer d_sub_pos(batch_cnt * sizeof(uint32_t), state.device_id);
                            uint64_t sub_surv = 0ULL;
                            CheckTcrStatus(
                                papi.select_nonzero(
                                    fpred.data.As<uint8_t>(),
                                    fpred.has_nulls ? fpred.valid_bits.As<uint64_t>() : nullptr,
                                    batch_cnt, d_sub_pos.As<uint32_t>(), &sub_surv,
                                    state.device_id),
                                "TopNZoneMap:batch_filter_select");
                            state.RecordKernelLaunch(1ULL);
                            if (sub_surv == 0ULL) {
                                batch_cnt = 0ULL;
                                d_batch_rids.Reset();
                            } else if (sub_surv < batch_cnt) {
                                TcrDeviceBuffer d_mapped(sub_surv * sizeof(uint32_t),
                                                         state.device_id);
                                TqexTcrColumnView sv, mv;
                                std::memset(&sv, 0, sizeof(sv));
                                sv.data = d_batch_rids.Data();
                                sv.row_count = batch_cnt;
                                sv.dtype = TQEX_TCR_U32;
                                sv.storage_kind = TQEX_TCR_STORAGE_FLAT;
                                std::memset(&mv, 0, sizeof(mv));
                                mv.data = d_mapped.Data();
                                mv.row_count = sub_surv;
                                mv.dtype = TQEX_TCR_U32;
                                mv.storage_kind = TQEX_TCR_STORAGE_FLAT;
                                CheckTcrStatus(papi.gather(&sv, d_sub_pos.As<int32_t>(), sub_surv,
                                                           0u, &mv, state.device_id),
                                               "TopNZoneMap:batch_filter_map");
                                state.RecordKernelLaunch(1ULL);
                                d_batch_rids = std::move(d_mapped);
                                batch_cnt = sub_surv;
                            }
                        }

                        bool have_kth = false;
                        bool kth_null = false;
                        int64_t kth_val = 0LL;
                        if (batch_cnt > 0ULL) {
                            TcrDeviceBuffer cand_rids;
                            uint64_t cand_cnt = 0ULL;
                            if (carry_cnt == 0ULL) {
                                cand_rids = std::move(d_batch_rids);
                                cand_cnt = batch_cnt;
                            } else {
                                cand_cnt = carry_cnt + batch_cnt;
                                cand_rids.Allocate(cand_cnt * sizeof(uint32_t), state.device_id);
                                TqexTcrColumnView lv, rv, dv;
                                std::memset(&lv, 0, sizeof(lv));
                                std::memset(&rv, 0, sizeof(rv));
                                std::memset(&dv, 0, sizeof(dv));
                                lv.data = carry_rids.Data();
                                lv.row_count = carry_cnt;
                                lv.dtype = TQEX_TCR_U32;
                                lv.storage_kind = TQEX_TCR_STORAGE_FLAT;
                                rv.data = d_batch_rids.Data();
                                rv.row_count = batch_cnt;
                                rv.dtype = TQEX_TCR_U32;
                                rv.storage_kind = TQEX_TCR_STORAGE_FLAT;
                                dv.data = cand_rids.Data();
                                dv.row_count = cand_cnt;
                                dv.dtype = TQEX_TCR_U32;
                                dv.storage_kind = TQEX_TCR_STORAGE_FLAT;
                                CheckTcrStatus(papi.elementwise_where(
                                                   TQEX_TCR_EW_CAT, nullptr, &lv, &rv, 0LL, 0LL,
                                                   &dv, state.device_id),
                                               "TopNZoneMap:cat_carry_batch_rids");
                                state.RecordKernelLaunch(1ULL);
                            }
                            TcrDeviceBuffer next_carry;
                            uint64_t next_cnt = 0ULL;
                            try {
                                if (!run_topk_on_rids(cand_rids, cand_cnt, next_carry, next_cnt,
                                                      have_kth, kth_null, kth_val)) {
                                    rg_ok = false;
                                    break;
                                }
                            } catch (const OutOfRangeException &) {
                                rg_ok = false;
                                break;
                            } catch (const ConversionException &) {
                                rg_ok = false;
                                break;
                            }
                            carry_rids = std::move(next_carry);
                            carry_cnt = next_cnt;
                        }

                        loaded_end = next_end;
                        batch_sz = std::min<size_t>(batch_sz * 2u, 16u);
                        if (have_kth) {
                            while (upper_bound_end > loaded_end &&
                                   RowGroupPruner::CanTerminateTopKBeforeRowGroup(
                                       carry_cnt, target_window, kth_null, kth_val,
                                       rgs[upper_bound_end - 1u], ord0_desc, ord0_nulls_first)) {
                                --upper_bound_end;
                            }
                        }
                    }

                    if (rg_ok) {
                        const size_t total_pruned = pre_pruned + (rgs.size() - loaded_end);
                        if (total_pruned > 0u) {
                            AddStorageRgPruned(static_cast<int64_t>(total_pruned));
                        }
                        if (src.tz) {
                            SetStorageBackend("tzdb");
                            SetStorageIoTransport(IoTransportKindToName(src.tz->transport_kind()));
                        }
                        state.RecordVariant("sort.v2_topn_gpu", "sort_v2_topn");
                        if (carry_cnt <= offset_m) {
                            out_table = MakeEmptyTableFromSchema(
                                topn_node.output_types, topn_node.output_bindings, state.device_id);
                            return true;
                        }
                        const uint64_t final_cnt =
                            std::min<uint64_t>(limit_k, carry_cnt - offset_m);
                        TcrDeviceBuffer d_sliced;
                        const TcrDeviceBuffer *final_buf = &carry_rids;
                        if (offset_m > 0ULL) {
                            d_sliced.Allocate(final_cnt * sizeof(uint32_t), state.device_id);
                            TcrDeviceBuffer d_seq = MakeArangeI32OnGpu(
                                static_cast<int64_t>(offset_m), final_cnt, state.device_id);
                            TqexTcrColumnView sv, dv;
                            std::memset(&sv, 0, sizeof(sv));
                            sv.data = carry_rids.Data();
                            sv.row_count = carry_cnt;
                            sv.dtype = TQEX_TCR_U32;
                            sv.storage_kind = TQEX_TCR_STORAGE_FLAT;
                            std::memset(&dv, 0, sizeof(dv));
                            dv.data = d_sliced.Data();
                            dv.row_count = final_cnt;
                            dv.dtype = TQEX_TCR_U32;
                            dv.storage_kind = TQEX_TCR_STORAGE_FLAT;
                            CheckTcrStatus(papi.gather(&sv, d_seq.As<int32_t>(), final_cnt, 0u, &dv,
                                                       state.device_id),
                                           "TopNZoneMap:slice_offset_rids");
                            state.RecordKernelLaunch(2ULL);
                            final_buf = &d_sliced;
                        }
                        if (materialize_winning_rows(final_buf->As<int32_t>(), final_buf, final_cnt,
                                                     "TryExecuteTopNOverStoreScan:rg_topk_d2h",
                                                     out_table)) {
                            return true;
                        }
                        return false;
                    }
                }
            }
        }
    }

    bool ord_has_varchar = false;
    bool ord_cold_exceeds_budget = false;
    bool ord_all_resident = !ord_col_specs.empty();
    {
        const uint64_t budget_bytes =
            (has_any_filter && src.tz) ? EstimateCoordinatedStoreBudgetBytes() : 0ULL;
        uint64_t total_ord_needed =
            (has_any_filter && src.tz) ? GetStoreResidentBytesSafe(src) : 0ULL;
        for (size_t i = 0u; i < ord_col_specs.size(); ++i) {
            if (ord_col_specs[i].is_varchar) {
                ord_has_varchar = true;
            }
            if (ord_col_specs[i].is_row_id) {
                ord_all_resident = false;
                continue;
            }
            const tqex_gpu_store::ColKey ck{
                src.table_hash, src.total_rows, ord_col_specs[i].cidx, 0u};
            TqexTcrStorageKind sk = TQEX_TCR_STORAGE_FLAT;
            const bool is_res =
                (src.store != nullptr) &&
                MapStoreLayoutToStorageKind(src.store->has_col(ck), ord_col_specs[i].is_varchar, sk);
            if (!is_res) {
                ord_all_resident = false;
                if (has_any_filter && src.tz && budget_bytes > 0ULL) {
                    const uint64_t est_b = EstimateTzdbFullColGpuBytes(*src.tz, ord_col_specs[i]);
                    if (est_b <= std::numeric_limits<uint64_t>::max() - total_ord_needed) {
                        total_ord_needed += est_b;
                    } else {
                        total_ord_needed = std::numeric_limits<uint64_t>::max();
                    }
                    if (total_ord_needed > budget_bytes) {
                        ord_cold_exceeds_budget = true;
                    }
                }
            }
        }
    }

    // Use bitmask-filtered SortV2 directly over zero-copy store-refs whenever order keys include
    // VARCHAR (avoiding large flat string gathers), >2 sort columns, >250M rows, or all sort keys
    // are already resident in GpuColumnStore for a bounded Top-K (skips 400 MiB d_surv_ids +
    // 100M-row select_nonzero + sort-key gather via direct WhereValidKernel bitmask packing).
    const bool bounded_hot_topk =
        ord_all_resident && src.total_rows >= 262144ULL && offset_m <= 65536ULL &&
        limit_k <= 65536ULL - offset_m;
    const bool try_filtered_sort_direct =
        has_any_filter && filtered_sort_api.Available() && !orders_have_error_fn &&
        !any_ord_rowid && !ord_cold_exceeds_budget &&
        (ord_has_varchar || ord_col_specs.size() > 2u || src.total_rows > 250000000ULL ||
         bounded_hot_topk);

    // Step 1: Evaluate filter predicates on ONLY filter columns.
    bool has_sel = false;
    TcrDeviceBuffer d_surv_ids;
    uint64_t surviving = src.total_rows;
    TcrDeviceColumn pred_col;
    TcrDeviceBuffer direct_bitmask;
    if (!TryEvalStoreScanFiltersToSelection(
            state, src, *scan_node, mid_filter, scan_out_specs, resident_refs, has_sel, d_surv_ids,
            surviving, &pred_col, try_filtered_sort_direct, ord_has_varchar, false,
            &direct_bitmask)) {
        return false;
    }

    // Zero-copy bitmask-filtered TopN fast path (avoids select_nonzero + string/sort-key gather!).
    const bool have_direct_mask =
        !direct_bitmask.Empty() ||
        (pred_col.row_count == src.total_rows && pred_col.dtype == TQEX_TCR_BOOL);
    if (try_filtered_sort_direct && has_sel && have_direct_mask) {
        TcrDeviceBuffer d_filter_bits;
        if (!direct_bitmask.Empty()) {
            d_filter_bits = std::move(direct_bitmask);
        } else {
            d_filter_bits = PackBoolColumnToBitmaskOnGpu(pred_col, state.device_id);
            state.RecordKernelLaunch(1ULL);
        }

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
                const TqexTcrTableDesc key_desc = BuildSortOrKeyTableDescFlexSafe(key_table, state.device_id, key_views);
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
                    return materialize_winning_rows(
                        d_topn_rids.As<int32_t>(), &d_topn_rids, out_count,
                        "TryExecuteTopNOverStoreScan:host_direct_rids_d2h", out_table);
                }
            }
        }

        // Filtered TopN symbol declined or order key threw on masked row: reuse `d_filter_bits`
        // (or `pred_col`) to compact surviving IDs cleanly with zero duplicate filter evaluation.
        const TcrPrimitivesApiTable &papi = GetTcrPrimitivesApi();
        if (!d_filter_bits.Empty()) {
            uint64_t alloc_rows = src.total_rows;
            uint64_t est_surv = 0ULL;
            if (TryCountBitmaskSetBitsOnGpu(state, d_filter_bits, src.total_rows, est_surv)) {
                if (est_surv == 0ULL) {
                    if (state.forced_variant.empty() || state.forced_variant == "sort.v2_topn_gpu") {
                        state.RecordVariant("sort.v2_topn_gpu", "sort_v2_topn");
                    }
                    out_table = MakeEmptyTableFromSchema(
                        topn_node.output_types, topn_node.output_bindings, state.device_id);
                    return true;
                }
                alloc_rows = std::min<uint64_t>(est_surv, src.total_rows);
            }
            d_surv_ids.Allocate(alloc_rows * sizeof(uint32_t), state.device_id);
            CheckTcrStatus(papi.select_nonzero(nullptr, d_filter_bits.As<uint64_t>(),
                                               src.total_rows, d_surv_ids.As<uint32_t>(),
                                               &surviving, state.device_id),
                           "TryExecuteTopNOverStoreScan:fallback_select_nonzero_bits");
        } else {
            d_surv_ids.Allocate(src.total_rows * sizeof(uint32_t), state.device_id);
            CheckTcrStatus(
                papi.select_nonzero(pred_col.data.As<uint8_t>(),
                                    pred_col.has_nulls ? pred_col.valid_bits.As<uint64_t>()
                                                       : nullptr,
                                    src.total_rows, d_surv_ids.As<uint32_t>(), &surviving,
                                    state.device_id),
                "TryExecuteTopNOverStoreScan:fallback_select_nonzero");
        }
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
    const TqexTcrTableDesc key_desc = BuildSortOrKeyTableDescFlexSafe(key_table, state.device_id, key_views);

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

    // Step 4: Decode/fetch ALL output payload columns (and evaluate late `mid_projs` if any)
    // ONLY for the `out_count` winning rows!
    const TcrDeviceBuffer *final_rid_buf =
        (has_sel && !use_zero_copy_masked_sort && out_count > 0ULL) ? &d_final_rids : &d_topn_pos;
    return materialize_winning_rows(final_rid_ptr, final_rid_buf, out_count,
                                    "TryExecuteTopNOverStoreScan:host_direct_rids2_d2h", out_table);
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
        agg_node->has_extended_aggs || agg_node->has_grouping_sets ||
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
    state.stats.host_sort_rows += nrows;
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

    // F12: Filter + inline E3 expression sort key + Top-N / Order-By fast path.
    {
        TcrDeviceTable expr_sorted;
        if (TryExecuteFusedExprSortOnTable(state, node, input, expr_sorted)) {
            return expr_sorted;
        }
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
                const TqexTcrTableDesc key_desc = BuildSortOrKeyTableDescFlexSafe(key_table, state.device_id, key_views);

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

    CompactWideSortKeys(state, key_table, key_specs);
    std::vector<TqexTcrColumnView> key_views;
    const TqexTcrTableDesc key_desc = BuildSortOrKeyTableDescFlexSafe(key_table, state.device_id, key_views);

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
        try {
            if (TryExecuteTopNOverAggregate(state, node, fused_out)) {
                return fused_out;
            }
        } catch (const TcrFlatVarcharOverflowException &) {
            // Fall through cleanly to chunked aggregate execution followed by SortV2.
        }
#ifdef TQEX_PACKED_VARCHAR_130
        try {
            if (TryExecuteTopNOverStoreScan(state, node, fused_out)) {
                return fused_out;
            }
        } catch (const TcrFlatVarcharOverflowException &) {
            // Fall through cleanly to chunked Top-N execution.
        }
#endif
    }
    TcrDeviceTable fallback_child;
    bool has_fallback_child = false;
    {
        TcrDeviceTable fused_expr_out;
        try {
            if (TryExecuteFusedExprSortTopN(state, node, fused_expr_out, &fallback_child,
                                            &has_fallback_child)) {
                return fused_expr_out;
            }
        } catch (const TcrFlatVarcharOverflowException &) {
            has_fallback_child = false;
        }
    }
    if (node.kind == TcrExecNodeKind::TOP_N && !has_fallback_child && !node.children.empty() &&
        node.children[0]) {
        std::vector<const TcrExecNode *> peeled_projs;
        const TcrExecNode *base_child = node.children[0].get();
        while (base_child != nullptr && base_child->kind == TcrExecNodeKind::PROJECTION &&
               peeled_projs.size() < 4u && base_child->children.size() == 1u &&
               base_child->children[0]) {
            peeled_projs.push_back(base_child);
            base_child = base_child->children[0].get();
        }
        bool has_vxform = false;
        for (size_t p = 0u; !has_vxform && p < peeled_projs.size(); ++p) {
            for (size_t i = 0u; i < peeled_projs[p]->expressions.size(); ++i) {
                if (peeled_projs[p]->expressions[i] &&
                    ExprHasComputedVarcharTransform(*peeled_projs[p]->expressions[i], false)) {
                    has_vxform = true;
                    break;
                }
            }
        }
        for (size_t i = 0u; !has_vxform && i < node.orders.size(); ++i) {
            if (node.orders[i].expression &&
                ExprHasComputedVarcharTransform(*node.orders[i].expression, false)) {
                has_vxform = true;
            }
        }
        if (has_vxform && base_child != nullptr) {
            TcrDeviceTable base_tbl = ExecuteTcrExecNode(state, *base_child);
            EnsureHostTableUploadedToGpu(state, base_tbl);
            try {
                TcrDeviceTable stage = ShareTcrTable(base_tbl);
                for (size_t p = peeled_projs.size(); p > 0u; --p) {
                    stage = ExecuteProjectionNodeWithInput(state, *peeled_projs[p - 1u],
                                                           std::move(stage));
                }
                return ExecuteSortOrTopNOnTable(state, node, std::move(stage));
            } catch (const TcrFlatVarcharOverflowException &) {
                TcrDeviceTable chunked_out;
                if (TryExecuteChunkedVarcharTopNOnBase(state, node, peeled_projs, base_tbl,
                                                       chunked_out)) {
                    return chunked_out;
                }
                throw;
            }
        }
    }
    TcrDeviceTable input = has_fallback_child
                               ? std::move(fallback_child)
                               : ExecuteTcrExecNode(state, *node.children[0]);
    return ExecuteSortOrTopNOnTable(state, node, std::move(input));
}

// Fuses `LIMIT [OFFSET] -> [0..4 non-throwing PROJECTION] -> ORDER_BY` into `TOP_N`,
// unlocking bounded Top-K (including RG ZoneMap Top-K + late payload materialization)
// instead of full-table sorting!
static bool TryExecuteLimitOverOrderBy(TcrExecRuntimeState &state, const TcrExecNode &limit_node,
                                       TcrDeviceTable &out_table) {
    if (limit_node.kind != TcrExecNodeKind::LIMIT || !limit_node.has_limit ||
        limit_node.limit_val < 0LL ||
        (limit_node.has_offset && limit_node.offset_val < 0LL) ||
        limit_node.children.size() != 1u || !limit_node.children[0]) {
        return false;
    }
    if (!state.forced_variant.empty() && state.forced_variant != "sort.v2_topn_gpu") {
        return false;
    }
    std::vector<const TcrExecNode *> proj_chain;
    const TcrExecNode *cur = limit_node.children[0].get();
    while (cur != nullptr && cur->kind == TcrExecNodeKind::PROJECTION && proj_chain.size() < 4u) {
        if (cur->children.size() != 1u || !cur->children[0] ||
            cur->expressions.size() != cur->output_bindings.size()) {
            return false;
        }
        for (size_t i = 0u; i < cur->expressions.size(); ++i) {
            if (!cur->expressions[i]) {
                return false;
            }
            CheckNonBinaryCollationOrThrow(*cur->expressions[i]);
            if (!pruner_helpers::IsNonThrowingPayloadExpr(*cur->expressions[i])) {
                return false;
            }
        }
        proj_chain.push_back(cur);
        cur = cur->children[0].get();
    }
    if (cur == nullptr || cur->kind != TcrExecNodeKind::ORDER_BY || cur->orders.empty() ||
        cur->children.size() != 1u || !cur->children[0]) {
        return false;
    }

    TcrExecNode synth_topn;
    synth_topn.kind = TcrExecNodeKind::TOP_N;
    synth_topn.original_type = LogicalOperatorType::LOGICAL_TOP_N;
    synth_topn.output_bindings = cur->output_bindings;
    synth_topn.output_types = cur->output_types;
    synth_topn.projection_map = cur->projection_map;
    synth_topn.children = cur->children;
    synth_topn.has_limit = true;
    synth_topn.limit_val = limit_node.limit_val;
    synth_topn.has_offset = limit_node.has_offset;
    synth_topn.offset_val = limit_node.has_offset ? limit_node.offset_val : 0LL;
    synth_topn.orders.reserve(cur->orders.size());
    for (size_t i = 0u; i < cur->orders.size(); ++i) {
        if (!cur->orders[i].expression) {
            return false;
        }
        TcrExecOrderSpec os;
        os.type = cur->orders[i].type;
        os.null_order = cur->orders[i].null_order;
        os.expression = cur->orders[i].expression->Copy();
        synth_topn.orders.push_back(std::move(os));
    }

    TcrDeviceTable stage = ExecuteSortOrTopNNode(state, synth_topn);
    for (size_t p = proj_chain.size(); p > 0u; --p) {
        if (stage.row_count == 0ULL) {
            stage = MakeEmptyTableFromSchema(proj_chain[p - 1u]->output_types,
                                             proj_chain[p - 1u]->output_bindings, state.device_id);
        } else {
            EnsureHostTableUploadedToGpu(state, stage);
            stage = ExecuteProjectionNodeWithInput(state, *proj_chain[p - 1u], std::move(stage));
        }
    }
    stage.bindings = limit_node.output_bindings;
    out_table = std::move(stage);
    return true;
}

TcrDeviceTable ExecuteLimitNode(TcrExecRuntimeState &state, const TcrExecNode &node) {
    {
        TcrDeviceTable fused_out;
        if (TryExecuteLimitOverOrderBy(state, node, fused_out)) {
            return fused_out;
        }
        try {
            if (TryExecuteLimitOverAggregate(state, node, fused_out)) {
                return fused_out;
            }
        } catch (const TcrFlatVarcharOverflowException &) {
            // Fall through cleanly to chunked aggregate execution followed by LIMIT slice.
        }
        if (TryExecuteEarlyStopScanLimit(state, node, fused_out)) {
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
            ShareFilterBitmaskMeta(input, key_table);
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

    if (key_specs.size() > TQEX_GROUPED_AGG_MAX_KEYS) {
        auto rank = AssignCompositeGroupIdsHash(state, key_table.columns);
        key_table.columns.clear();
        key_table.columns.push_back(std::move(rank));
        key_specs.assign(1u, TqexGroupKeySpec{});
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
