// SPDX-License-Identifier: Apache-2.0
// Shared operator runtime helpers, lazy native API loaders, and grouped-agg retry driver.
// Strict -std=c++11.

#include "executor/ops_internal.hpp"
#include "planner/fragment_tpch_ops.hpp"
#include "planner/column_type.hpp"
#include "planner/expr_cast_policy.hpp"
#include "planner/gpu_cost_model.hpp"
#include "abi/ops_dispatch.hpp"
#include "abi/string_expr_loader.hpp"
#include "storage/gpu_column_store_loader_internal.hpp"
#include "abi/column_bridge.hpp"
#include "abi/nested_column_bridge.hpp"
#include "executor/explain_analyze.hpp"
#include "executor/composite_keys.hpp"
#include "executor/expr_eval.hpp"
#include "executor/expr_eval_internal.hpp"
#include "executor/fragment_executor.hpp"
#include "executor/case_enum_key.hpp"
#include "executor/chunked_varchar_ops.hpp"
#include "executor/ops_agg_ext.hpp"
#include "executor/ops_join_sip.hpp"
#include "executor/ops_scan_limit.hpp"
#include "executor/ops_window_ext.hpp"
#include "executor/ops_pruner_helpers.hpp"
#include "abi/primitives_loader.hpp"
#include "storage/tzdb_cpu_plan.hpp"
#include "storage/tzdb_store.hpp"
#include "storage/tzdb_table_function.hpp"
#include "storage/duckdb_storage_stats.hpp"
#include "storage/row_group_pruner.hpp"
#include "tenzza_storage_api.h"
#include "tenzza_types.h"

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
namespace tenzza {

using namespace ops_detail;

namespace ops_detail {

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
        const PrimitivesApiTable &papi = GetPrimitivesApi();
        if (papi.library_loaded && !papi.library_path.empty()) {
            h = dlopen(papi.library_path.c_str(), RTLD_LAZY | RTLD_LOCAL | RTLD_NOLOAD);
            if (!h) {
                h = dlopen(papi.library_path.c_str(), RTLD_LAZY | RTLD_LOCAL);
            }
        }
    }
    if (h) {
        void *p = dlsym(h, "tenzza_sort_multi_key_filtered");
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
        const PrimitivesApiTable &papi = GetPrimitivesApi();
        if (papi.library_loaded && !papi.library_path.empty()) {
            h = dlopen(papi.library_path.c_str(), RTLD_LAZY | RTLD_LOCAL | RTLD_NOLOAD);
            if (!h) {
                h = dlopen(papi.library_path.c_str(), RTLD_LAZY | RTLD_LOCAL);
            }
        }
    }
#ifdef TENZZA_PACKED_VARCHAR_130
    if (!h) {
        const TenzzaColumnStoreAPI *store_api =
            NativeEngineBackend::FastGpuColumnStoreAPI();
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
        void *p0 = dlsym(h, "tenzza_string_local_dict_slice_group_agg");
        void *p1 = dlsym(h, "tenzza_string_local_dict_count_pred");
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

DeviceTable MakeEmptyTableFromSchema(const vector<LogicalType> &types,
                                        const vector<ColumnBinding> &bindings,
                                        int32_t device_id) {
    DeviceTable tbl;
    tbl.row_count = 0ULL;
    tbl.device_id = device_id;
    tbl.bindings = bindings;
    tbl.columns.reserve(types.size());
    for (size_t i = 0; i < types.size(); ++i) {
        TenzzaDType dt = TENZZA_DTYPE_I64;
        if (!TryMapLogicalTypeToBridgeDType(types[i], dt)) {
            throw NotImplementedException("Unsupported column type in empty GPU table: " +
                                          types[i].ToString());
        }
        tbl.columns.push_back(AllocateDeviceColumn(types[i], dt, 0ULL, 0ULL, true, device_id));
    }
    return tbl;
}

} // namespace ops_detail

namespace {

const char *AggVariantEnumToId(int32_t variant_enum) {
    switch (variant_enum) {
    case TENZZA_AGG_VARIANT_A0_TREE_RLE:
        return "agg.a0_tree_rle";
    case TENZZA_AGG_VARIANT_A1_SMEM_DIRECT:
        return "agg.a1_smem_direct";
    case TENZZA_AGG_VARIANT_A2_SMEM_SPILL:
        return "agg.a2_smem_spill";
    case TENZZA_AGG_VARIANT_A3_COMPRESSED_PREAGG:
        return "agg.a3_compressed_preagg";
    case TENZZA_AGG_VARIANT_A4_GLOBAL_HASH:
        return "agg.a4_global_hash";
    case TENZZA_AGG_VARIANT_A5_RADIX_PARTITIONED:
        return "agg.a5_radix_partitioned";
    case TENZZA_AGG_VARIANT_A6_SORT_RADIX257:
        return "agg.a6_sort_radix257";
    case TENZZA_AGG_VARIANT_A7_BLOOM_TOPK:
        return "agg.a7_bloom_topk";
    case TENZZA_AGG_VARIANT_A8_UNORDERED_LIMIT:
        return "agg.a8_unordered_limit";
    case TENZZA_AGG_VARIANT_L2_RADIX:
        return "agg.l2_radix";
    case TENZZA_AGG_VARIANT_L2_RADIX_BITMASK_DISTINCT:
        return "agg.l2_radix_bitmask_distinct";
    default:
        return "agg.a4_global_hash";
    }
}

const char *AggVariantEnumToFamily(int32_t variant_enum) {
    switch (variant_enum) {
    case TENZZA_AGG_VARIANT_A0_TREE_RLE:
        return "ungrouped_fixed_aggregate";
    case TENZZA_AGG_VARIANT_A1_SMEM_DIRECT:
        return "grouped_fixed_count_topn";
    case TENZZA_AGG_VARIANT_A2_SMEM_SPILL:
        return "grouped_agg_smem_spill";
    case TENZZA_AGG_VARIANT_A3_COMPRESSED_PREAGG:
        return "grouped_agg_compressed_preagg";
    case TENZZA_AGG_VARIANT_A5_RADIX_PARTITIONED:
        return "grouped_pair_heavy_agg";
    case TENZZA_AGG_VARIANT_A6_SORT_RADIX257:
        return "grouped_agg_sort_radix257";
    case TENZZA_AGG_VARIANT_A7_BLOOM_TOPK:
        return "grouped_agg_bloom_topk";
    case TENZZA_AGG_VARIANT_A8_UNORDERED_LIMIT:
        return "grouped_agg_unordered_limit";
    case TENZZA_AGG_VARIANT_L2_RADIX:
        return "grouped_agg_l2_radix";
    case TENZZA_AGG_VARIANT_L2_RADIX_BITMASK_DISTINCT:
        return "grouped_agg_l2_radix_bitmask";
    default:
        return "grouped_aggregate_scan";
    }
}

} // namespace

namespace ops_detail {

bool TryParseForcedAggVariant(const std::string &forced, int32_t &out_hint) {
    if (forced == "agg.a0_tree_rle") {
        out_hint = TENZZA_AGG_VARIANT_A0_TREE_RLE;
        return true;
    }
    if (forced == "agg.a1_smem_direct") {
        out_hint = TENZZA_AGG_VARIANT_A1_SMEM_DIRECT;
        return true;
    }
    if (forced == "agg.a2_smem_spill") {
        out_hint = TENZZA_AGG_VARIANT_A2_SMEM_SPILL;
        return true;
    }
    if (forced == "agg.a3_compressed_preagg") {
        out_hint = TENZZA_AGG_VARIANT_A3_COMPRESSED_PREAGG;
        return true;
    }
    if (forced == "agg.a4_global_hash") {
        out_hint = TENZZA_AGG_VARIANT_A4_GLOBAL_HASH;
        return true;
    }
    if (forced == "agg.a5_radix_partitioned") {
        out_hint = TENZZA_AGG_VARIANT_A5_RADIX_PARTITIONED;
        return true;
    }
    if (forced == "agg.a6_sort_radix257") {
        out_hint = TENZZA_AGG_VARIANT_A6_SORT_RADIX257;
        return true;
    }
    if (forced == "agg.a7_bloom_topk") {
        out_hint = TENZZA_AGG_VARIANT_A7_BLOOM_TOPK;
        return true;
    }
    if (forced == "agg.a8_unordered_limit") {
        out_hint = TENZZA_AGG_VARIANT_A8_UNORDERED_LIMIT;
        return true;
    }
    if (forced == "agg.l2_radix") {
        out_hint = TENZZA_AGG_VARIANT_L2_RADIX;
        return true;
    }
    if (forced == "agg.l2_radix_bitmask_distinct") {
        out_hint = TENZZA_AGG_VARIANT_L2_RADIX_BITMASK_DISTINCT;
        return true;
    }
    return false;
}

bool IsAggOpEligibleForVarcharLenTransform(TenzzaAggOpKind op) {
    return op == TENZZA_AGG_OP_SUM_I128 || op == TENZZA_AGG_OP_SUM_F64 ||
           op == TENZZA_AGG_OP_AVG || op == TENZZA_AGG_OP_MIN ||
           op == TENZZA_AGG_OP_MAX || op == TENZZA_AGG_OP_VAR_SAMP ||
           op == TENZZA_AGG_OP_VAR_POP || op == TENZZA_AGG_OP_STDDEV_SAMP ||
           op == TENZZA_AGG_OP_STDDEV_POP || op == TENZZA_AGG_OP_COUNT;
}

// Recognizes inline VARCHAR length scalar functions (optionally wrapped in lossless widening
// numeric casts) over a direct input VARCHAR column reference so grouped/ungrouped aggregation
// can consume zero-copy compressed VARCHAR storage via `TenzzaAggSpec::val_transform` without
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
    uint8_t vt = static_cast<uint8_t>(TENZZA_AGG_VAL_IDENTITY);
    if (lname == "strlen" || lname == "octet_length") {
        // DuckDB `strlen` and `octet_length` return UTF-8 byte length (octet count).
        vt = static_cast<uint8_t>(TENZZA_AGG_VAL_VARCHAR_OCTET_LEN);
    } else if (lname == "length" || lname == "len" || lname == "char_length" ||
               lname == "character_length") {
        // DuckDB `length` / `char_length` / `character_length` return UTF-8 codepoint count.
        vt = static_cast<uint8_t>(TENZZA_AGG_VAL_VARCHAR_CHAR_LEN);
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

// Counts valid-and-true rows in a flat BOOL column via ungrouped A0 SUM_I128 without allocating a
// full-table 4-byte/row selection buffer or running CUB select_nonzero.
bool TryCountBoolTrueOnGpu(ExecRuntimeState &state, const DeviceColumn &bool_col,
                           uint64_t &count_out) {
    count_out = 0ULL;
    if (bool_col.dtype != TENZZA_DTYPE_BOOL || !bool_col.IsFlat()) {
        return false;
    }
    if (bool_col.row_count == 0ULL || bool_col.data.Empty()) {
        return true;
    }
    if (bool_col.row_count >= static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        return false;
    }
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    if (!api.HasGroupedAgg()) {
        return false;
    }

    DeviceColumn bool_flat_holder;
    const DeviceColumn *eff_bool = &bool_col;
    if (bool_col.IsIndexedStoreRef()) {
        bool_flat_holder = MaterializeStoreRefToFlatOnGpu(bool_col, state.device_id);
        eff_bool = &bool_flat_holder;
    }
    TenzzaColumnView in_view = eff_bool->MakeView();
    if (!bool_col.has_nulls) {
        in_view.d_valid_bits = nullptr;
    }
    TenzzaTableDesc in_desc;
    std::memset(&in_desc, 0, sizeof(in_desc));
    in_desc.num_cols = 1u;
    in_desc.row_count = bool_col.row_count;
    in_desc.cols = &in_view;

    TenzzaAggSpec agg_spec;
    std::memset(&agg_spec, 0, sizeof(agg_spec));
    agg_spec.agg_op = TENZZA_AGG_OP_SUM_I128;
    agg_spec.value_col_idx = 0u;
    agg_spec.distinct_tier_hint = TENZZA_AGG_DISTINCT_AUTO;

    TenzzaAggPlanDesc plan;
    std::memset(&plan, 0, sizeof(plan));
    plan.variant_hint = TENZZA_AGG_VARIANT_A0_TREE_RLE;
    plan.num_keys = 0u;
    plan.num_aggs = 1u;
    plan.order_by_agg_idx = std::numeric_limits<uint32_t>::max();
    plan.aggs = &agg_spec;

    DeviceColumn out_sum = AllocateDeviceColumn(LogicalType::HUGEINT, TENZZA_DTYPE_I128, 1ULL, 0ULL,
                                                   true, state.device_id);
    TenzzaColumnView out_view = out_sum.MakeMutableView();
    DeviceBuffer d_rep(sizeof(uint32_t), state.device_id);

    TenzzaAggResultDesc res_desc;
    std::memset(&res_desc, 0, sizeof(res_desc));
    res_desc.capacity_groups = 1ULL;
    res_desc.d_rep_row_ids_out = d_rep.As<uint32_t>();
    res_desc.out_agg_cols = &out_view;

    const int32_t rc = api.agg_eval(&in_desc, &plan, &res_desc, state.device_id);
    if (rc != TENZZA_AGG_OK || res_desc.out_num_groups != 1ULL) {
        return false;
    }
    state.RecordKernelLaunch(1ULL);

    if (out_view.has_nulls == 0u) {
        TenzzaI128 sum_val;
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
bool TryCountBitmaskSetBitsOnGpu(ExecRuntimeState &state, const DeviceBuffer &bitmask,
                                 uint64_t row_count, uint64_t &count_out) {
    count_out = 0ULL;
    if (row_count == 0ULL || bitmask.Empty()) {
        return true;
    }
    if (row_count >= static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        return false;
    }
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    if (!api.HasGroupedAgg()) {
        return false;
    }

    TenzzaColumnView in_view;
    std::memset(&in_view, 0, sizeof(in_view));
    in_view.d_data = bitmask.Data();
    in_view.d_valid_bits = bitmask.As<uint64_t>();
    in_view.row_count = row_count;
    in_view.dtype = TENZZA_DTYPE_U8;
    in_view.storage_kind = TENZZA_STORAGE_FLAT;
    in_view.has_nulls = 1u;

    TenzzaTableDesc in_desc;
    std::memset(&in_desc, 0, sizeof(in_desc));
    in_desc.num_cols = 1u;
    in_desc.row_count = row_count;
    in_desc.cols = &in_view;

    TenzzaAggSpec agg_spec;
    std::memset(&agg_spec, 0, sizeof(agg_spec));
    agg_spec.agg_op = TENZZA_AGG_OP_COUNT;
    agg_spec.value_col_idx = 0u;
    agg_spec.distinct_tier_hint = TENZZA_AGG_DISTINCT_AUTO;

    TenzzaAggPlanDesc plan;
    std::memset(&plan, 0, sizeof(plan));
    plan.variant_hint = TENZZA_AGG_VARIANT_A0_TREE_RLE;
    plan.num_keys = 0u;
    plan.num_aggs = 1u;
    plan.order_by_agg_idx = std::numeric_limits<uint32_t>::max();
    plan.aggs = &agg_spec;

    DeviceColumn out_cnt =
        AllocateDeviceColumn(LogicalType::BIGINT, TENZZA_DTYPE_I64, 1ULL, 0ULL, true, state.device_id);
    TenzzaColumnView out_view = out_cnt.MakeMutableView();
    DeviceBuffer d_rep(sizeof(uint32_t), state.device_id);

    TenzzaAggResultDesc res_desc;
    std::memset(&res_desc, 0, sizeof(res_desc));
    res_desc.capacity_groups = 1ULL;
    res_desc.d_rep_row_ids_out = d_rep.As<uint32_t>();
    res_desc.out_agg_cols = &out_view;

    const int32_t rc = api.agg_eval(&in_desc, &plan, &res_desc, state.device_id);
    if (rc != TENZZA_AGG_OK || res_desc.out_num_groups != 1ULL) {
        return false;
    }
    state.RecordKernelLaunch(1ULL);

    int64_t cnt_val = 0LL;
    out_cnt.data.CopyToHost(&cnt_val, sizeof(int64_t));
    count_out = (cnt_val > 0LL) ? static_cast<uint64_t>(cnt_val) : 0ULL;
    return true;
}

// Fuses packing a flat BOOL column (nullable or non-null) and intersecting it with an existing
// row bitmask into a single portable `tenzza_prim_pack_bool_to_bitmask` launch (zero dummy
// byte-array copy, zero memset, zero intermediate bitmask).
DeviceBuffer PackAndIntersectBoolWithBitmaskOnGpu(ExecRuntimeState &state,
                                                     const DeviceColumn &bool_col,
                                                     const DeviceBuffer &existing_bits) {
    const uint64_t n = bool_col.row_count;
    const uint64_t words = BitmaskWordCount(n);
    if (n == 0ULL || existing_bits.Empty() || bool_col.data.Empty()) {
        DeviceBuffer empty_bits(words * sizeof(uint64_t), state.device_id);
        if (words > 0ULL) {
            empty_bits.Memset(0, words * sizeof(uint64_t));
        }
        return empty_bits;
    }
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    if (papi.pack_bool_to_bitmask != nullptr && bool_col.dtype == TENZZA_DTYPE_BOOL &&
        bool_col.IsFlat()) {
        DeviceBuffer out_bits(words * sizeof(uint64_t), state.device_id);
        CheckPrimStatus(papi.pack_bool_to_bitmask(
                           bool_col.data.As<uint8_t>(),
                           bool_col.has_nulls ? bool_col.valid_bits.As<uint64_t>() : nullptr,
                           existing_bits.As<uint64_t>(), n, out_bits.As<uint64_t>(), 0u,
                           state.device_id),
                       "PackAndIntersectBoolWithBitmaskOnGpu:pack_bool_to_bitmask");
        state.RecordKernelLaunch(1ULL);
        return out_bits;
    }
    DeviceBuffer u_bits = PackBoolColumnToBitmaskOnGpu(bool_col, state.device_id);
    DeviceBuffer out_bits = IntersectBitmasksOnGpu(existing_bits, u_bits, n, state.device_id);
    state.RecordKernelLaunch(2ULL);
    return out_bits;
}

// Executes GPU grouped aggregation over `work_table` returning key/agg outputs and rep row IDs.
// When `fused_expr_or_null` is non-null, dispatches via `tenzza_agg_eval_fused`
// for inline E3 bytecode filter/key/aggregate-input fusion (F1/F2).
DeviceColumn BuildRowIdI32ColumnOnGpu(uint64_t row_count, int32_t device_id) {
    DeviceColumn col =
        AllocateDeviceColumn(LogicalType::INTEGER, TENZZA_DTYPE_I32, row_count, 0ULL, false, device_id);
    if (row_count > 0ULL) {
        const uint32_t start0 = 0u;
        const uint32_t off0 = 0u;
        const uint32_t len0 = static_cast<uint32_t>(row_count);
        const PrimitivesApiTable &papi = GetPrimitivesApi();
        if (!papi.fill_spans_u32) {
            throw InternalException("Missing fill_spans_u32 primitive for nested aggregate");
        }
        const int32_t rc = papi.fill_spans_u32(
            &start0, &off0, &len0, 1u, row_count, col.data.As<uint32_t>(), device_id);
        if (rc != TENZZA_PRIM_OK) {
            throw InternalException("Failed to build GPU row-id column for nested aggregate");
        }
    }
    return col;
}

DeviceColumn GatherNestedAggWinnerOnGpu(ExecRuntimeState &state, const DeviceColumn &orig_nested,
                                        const DeviceColumn &win_ids_col, uint64_t out_n) {
    if (out_n == 0ULL) {
        return AllocateDeviceColumn(orig_nested.logical_type, orig_nested.dtype, 0ULL, 0ULL, true,
                                    state.device_id);
    }
    if (win_ids_col.has_nulls && !win_ids_col.valid_bits.Empty()) {
        DeviceColumn neg1 = MakeConstantColumnOnGpu(Value::INTEGER(-1), LogicalType::INTEGER,
                                                    out_n, state.device_id);
        DeviceColumn masked_ids = expr_eval_detail::EvalBinaryVmOp(
            state, TENZZA_EOP_COALESCE, win_ids_col, neg1, LogicalType::INTEGER, TENZZA_DTYPE_I32);
        return GatherColumn(orig_nested, masked_ids.data.As<int32_t>(), out_n, true,
                            state.device_id);
    }
    return GatherColumn(orig_nested, win_ids_col.data.As<int32_t>(), out_n, false, state.device_id);
}

void PrepareNestedExtAggRewrite(ExecRuntimeState &state, const DeviceTable &work_table,
                                const std::vector<uint8_t> &encoded_nested_col,
                                std::vector<TenzzaColumnView> &work_views,
                                std::vector<TenzzaAggSpec> &eff_agg_specs,
                                std::vector<TenzzaAggExtSpec> &eff_ext_specs,
                                std::vector<LogicalType> &eff_out_agg_types,
                                std::vector<TenzzaDType> &eff_out_agg_dtypes,
                                std::vector<int32_t> &nested_agg_orig_col,
                                std::vector<DeviceColumn> &nested_row_id_holders,
                                bool &eff_batch_has_ext) {
    nested_agg_orig_col.assign(eff_agg_specs.size(), -1);
    for (size_t a = 0u; a < eff_agg_specs.size(); ++a) {
        const uint32_t vc = eff_agg_specs[a].value_col_idx;
        const int32_t op = eff_agg_specs[a].agg_op;
        if (vc < encoded_nested_col.size() && encoded_nested_col[vc] != 0u &&
            (op == TENZZA_AGG_OP_MIN || op == TENZZA_AGG_OP_MAX || op == TENZZA_AGG_OP_FIRST ||
             op == TENZZA_AGG_OP_LAST || op == TENZZA_AGG_OP_ANY_VALUE ||
             op == TENZZA_AGG_OP_ARG_MIN || op == TENZZA_AGG_OP_ARG_MAX ||
             op == TENZZA_AGG_OP_ARG_MIN_NULL || op == TENZZA_AGG_OP_ARG_MAX_NULL)) {
            nested_agg_orig_col[a] = static_cast<int32_t>(vc);
            eff_batch_has_ext = true;
        }
    }
    if (!eff_batch_has_ext) return;
    if (eff_ext_specs.size() < eff_agg_specs.size()) {
        const size_t prev_sz = eff_ext_specs.size();
        eff_ext_specs.resize(eff_agg_specs.size());
        for (size_t a = prev_sz; a < eff_ext_specs.size(); ++a) {
            std::memset(&eff_ext_specs[a], 0, sizeof(TenzzaAggExtSpec));
            eff_ext_specs[a].order_col_idx = std::numeric_limits<uint32_t>::max();
        }
    }
    DeviceColumn base_row_id_holder;
    for (size_t a = 0u; a < eff_agg_specs.size(); ++a) {
        if (nested_agg_orig_col[a] < 0) continue;
        if (base_row_id_holder.data.Empty() && work_table.row_count > 0ULL) {
            base_row_id_holder = BuildRowIdI32ColumnOnGpu(work_table.row_count, state.device_id);
        }
        const uint32_t orig_c = static_cast<uint32_t>(nested_agg_orig_col[a]);
        const DeviceColumn &orig_col = work_table.columns[orig_c];
        DeviceColumn rid_col = ShareColumn(base_row_id_holder);
        if (orig_col.has_nulls && !orig_col.valid_bits.Empty()) {
            rid_col.valid_bits = orig_col.valid_bits.Share();
            rid_col.has_nulls = true;
        }
        const uint32_t rid_col_idx = static_cast<uint32_t>(work_views.size());
        nested_row_id_holders.push_back(std::move(rid_col));
        work_views.push_back(nested_row_id_holders.back().MakeView());
        if (eff_agg_specs[a].agg_op == TENZZA_AGG_OP_MIN ||
            eff_agg_specs[a].agg_op == TENZZA_AGG_OP_MAX) {
            eff_ext_specs[a].order_col_idx = orig_c;
            eff_agg_specs[a].agg_op = (eff_agg_specs[a].agg_op == TENZZA_AGG_OP_MIN)
                                          ? TENZZA_AGG_OP_ARG_MIN
                                          : TENZZA_AGG_OP_ARG_MAX;
        }
        eff_agg_specs[a].value_col_idx = rid_col_idx;
        eff_out_agg_types[a] = LogicalType::INTEGER;
        eff_out_agg_dtypes[a] = TENZZA_DTYPE_I32;
    }
}


static uint64_t EstimateFixedDTypeOutBytes(TenzzaDType dt) {
    switch (dt) {
    case TENZZA_DTYPE_I8:
    case TENZZA_DTYPE_U8:
    case TENZZA_DTYPE_BOOL: return 2ULL;
    case TENZZA_DTYPE_I16:
    case TENZZA_DTYPE_U16: return 3ULL;
    case TENZZA_DTYPE_I32:
    case TENZZA_DTYPE_U32:
    case TENZZA_DTYPE_F32: return 5ULL;
    case TENZZA_DTYPE_I64:
    case TENZZA_DTYPE_U64:
    case TENZZA_DTYPE_F64: return 9ULL;
    case TENZZA_DTYPE_I128: return 17ULL;
    default: return 128ULL;
    }
}

uint64_t ComputeSafeHighCardGroupCap(int32_t device_id, uint64_t eff_input_rows,
                                     uint64_t estimated_ndv, bool has_limit, uint32_t num_keys,
                                     uint32_t num_aggs, bool all_fixed_keys_and_aggs,
                                     uint64_t bytes_per_group, uint64_t default_cap,
                                     uint64_t initial_floor) {
    const uint64_t max_possible = std::max<uint64_t>(1ULL, eff_input_rows);
    uint64_t eff_floor = initial_floor;
    if (eff_input_rows >= 1000000ULL && num_keys > 0u && !has_limit && all_fixed_keys_and_aggs) {
        eff_floor = std::max<uint64_t>(eff_floor, std::min<uint64_t>(eff_input_rows, 16384ULL));
    }
    uint64_t free_vram = 0ULL;
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    if (papi.library_loaded && papi.mem_arbitrator_stats != nullptr) {
        TenzzaMemoryArbitratorStats st;
        std::memset(&st, 0, sizeof(st));
        if (papi.mem_arbitrator_stats(device_id, &st) == TENZZA_OK) {
            const uint64_t budget =
                (st.effective_budget_bytes > 0ULL) ? st.effective_budget_bytes : st.total_vram_bytes;
            const uint64_t used = st.store_live_bytes + st.query_live_bytes + st.scratch_live_bytes;
            if (budget > used) free_vram = budget - used;
        }
    }
    if (free_vram == 0ULL) {
        TenzzaDeviceInfo dev_info;
        std::memset(&dev_info, 0, sizeof(dev_info));
        if (NativeEngineBackend::QueryDeviceInfo(device_id, dev_info) &&
            dev_info.total_vram_bytes > 0ULL) {
            free_vram = (dev_info.total_vram_bytes * 60ULL) / 100ULL;
        }
    }
    const uint64_t kMaxHighCardCap = 29360128ULL;  // 28M groups
    const uint64_t kHardOutBytesCap = 2684354560ULL; // 2.5 GiB
    const uint64_t vram_budget =
        (free_vram > 0ULL) ? std::min<uint64_t>(kHardOutBytesCap, (free_vram * 15ULL) / 100ULL)
                           : (256ULL << 20);
    const uint64_t bpg = std::max<uint64_t>(16ULL, bytes_per_group);
    const uint64_t vram_safe_cap = std::max<uint64_t>(eff_floor, vram_budget / bpg);

    uint64_t target = default_cap;
    const uint64_t safe_ceiling = std::min<uint64_t>(kMaxHighCardCap, vram_safe_cap);
    if (estimated_ndv > 0ULL) {
        // Multi-key / large-table NDV estimates frequently under-predict 2x-4x; grant generous
        // headroom strictly bounded by live arbitrator headroom (zero eviction risk).
        const bool high_row_compact =
            all_fixed_keys_and_aggs && !has_limit && eff_input_rows >= 20000000ULL &&
            num_keys >= 1u && num_keys <= 2u && num_aggs >= 1u && num_aggs <= 2u;
        const bool generous = (num_keys >= 2u) || (all_fixed_keys_and_aggs && eff_input_rows >= 2000000ULL);
        uint64_t with_headroom = max_possible;
        if (high_row_compact) {
            with_headroom = (estimated_ndv <= std::numeric_limits<uint64_t>::max() / 4ULL)
                                ? (estimated_ndv * 4ULL)
                                : max_possible;
        } else if (generous) {
            with_headroom = (estimated_ndv <= std::numeric_limits<uint64_t>::max() / 2ULL)
                                ? (estimated_ndv * 2ULL)
                                : max_possible;
        } else {
            with_headroom = (estimated_ndv <= (std::numeric_limits<uint64_t>::max() / 3ULL) * 2ULL)
                                ? (estimated_ndv + (estimated_ndv >> 1u))
                                : max_possible;
        }
        target = std::min<uint64_t>(with_headroom, safe_ceiling);
        if (all_fixed_keys_and_aggs && !has_limit && eff_input_rows >= 2000000ULL &&
            estimated_ndv >= 131072ULL) {
            const uint64_t min_hi_cap = std::min<uint64_t>(eff_input_rows,
                                                           std::min<uint64_t>(default_cap, safe_ceiling));
            if (target < min_hi_cap) target = min_hi_cap;
        }
    } else if (!has_limit && eff_input_rows >= 20000000ULL && all_fixed_keys_and_aggs &&
               num_keys >= 1u && num_keys <= 2u && num_aggs >= 1u && num_aggs <= 2u) {
        target = std::min<uint64_t>(eff_input_rows, safe_ceiling);
    } else if (!has_limit && eff_input_rows >= 2000000ULL && all_fixed_keys_and_aggs) {
        const uint64_t want = std::max<uint64_t>(default_cap, 5242880ULL);
        target = std::min<uint64_t>(eff_input_rows, std::min<uint64_t>(want, safe_ceiling));
    } else {
        target = std::min<uint64_t>(eff_input_rows, std::min<uint64_t>(default_cap, safe_ceiling));
    }
    return std::min<uint64_t>(max_possible, std::max<uint64_t>(eff_floor, target));
}


void RunGroupedAggWithRetry(ExecRuntimeState &state, const DeviceTable &work_table,
                            const std::vector<TenzzaAggKeySpec> &key_specs,
                            const std::vector<TenzzaAggSpec> &agg_specs,
                            const std::vector<LogicalType> &out_agg_types,
                            const std::vector<TenzzaDType> &out_agg_dtypes,
                            const std::vector<uint64_t> &out_agg_varchar_caps,
                            int32_t variant_hint, bool materialize_keys,
                            const GroupedAggExecOptions *opts_or_null,
                            DeviceBuffer &d_rep_row_ids_out,
                            std::vector<DeviceColumn> &out_key_cols,
                            std::vector<DeviceColumn> &out_agg_cols,
                            TenzzaAggResultDesc &final_res,
                            const TenzzaAggFusedExprInput *fused_expr_or_null,
                            const std::vector<LogicalType> *fused_key_types_or_null,
                            const std::vector<TenzzaDType> *fused_key_dtypes_or_null,
                            bool *unsupported_out) {
    if (unsupported_out != nullptr) {
        *unsupported_out = false;
    }
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    if (fused_expr_or_null != nullptr) {
        if (!api.HasGroupedAggFused()) {
            throw NotImplementedException(
                "Native GPU agg_eval_fused symbol unavailable in libtenzza_engine.so");
        }
    } else if (!api.HasGroupedAgg()) {
        throw NotImplementedException(
            "Native GPU grouped_agg_v2 symbol unavailable in libtenzza_engine.so");
    }

    const GroupedAggExecOptions default_opts;
    const GroupedAggExecOptions &opts = opts_or_null ? *opts_or_null : default_opts;

    // agg_eval natively consumes FLAT, FIXED_COMP_REF, VARCHAR_NATIVE_REF,
    // VARCHAR_DICT_REF, VARCHAR_DICT_TRANSIENT (canonical keys), and IndexedStoreRef
    // VARCHAR_NATIVE_REF keys (FlexStrColDev). Native nested keys are encoded via
    // tenzza_prim_nested_encode_sort_key for grouping while preserving exact native output.
    std::vector<uint8_t> nonkey_col(work_table.columns.size(), 0u);
    for (size_t a = 0u; a < agg_specs.size(); ++a) {
        if (agg_specs[a].value_col_idx < nonkey_col.size()) {
            nonkey_col[agg_specs[a].value_col_idx] = 1u;
        }
    }
    std::vector<DeviceColumn> mat_holders(work_table.columns.size());
    std::vector<uint8_t> encoded_nested_col(work_table.columns.size(), 0u);
    std::vector<const DeviceColumn *> eff_cols(work_table.columns.size(), nullptr);
    std::vector<TenzzaColumnView> work_views;
    work_views.reserve(work_table.columns.size());
    bool has_transient_dict_key = false;
    for (size_t c = 0; c < work_table.columns.size(); ++c) {
        const DeviceColumn &col = work_table.columns[c];
        if (col.IsNativeNested()) {
            mat_holders[c] = EncodeNativeNestedSortKeyOnGpu(col, state.device_id);
            encoded_nested_col[c] = 1u;
            eff_cols[c] = &mat_holders[c];
            work_views.push_back(mat_holders[c].MakeView());
        } else if (col.IsTransientDict()) {
            // Preserve canonical transient dict keys on compact dict codes even under
            // disable_specializations (general A4/A5 natively group on compact dict codes and
            // fall back cleanly on TENZZA_AGG_ERR_UNSUPPORTED if materialization is needed).
            if (nonkey_col[c] != 0u) {
                mat_holders[c] = MaterializeTransientDictToFlatOnGpu(col, state.device_id);
                eff_cols[c] = &mat_holders[c];
                work_views.push_back(mat_holders[c].MakeView());
            } else if (!col.dict_is_canonical) {
                mat_holders[c] = CanonicalizeTransientDictOnGpu(col, state.device_id);
                eff_cols[c] = &mat_holders[c];
                work_views.push_back(mat_holders[c].MakeView());
                has_transient_dict_key = true;
            } else {
                eff_cols[c] = &col;
                work_views.push_back(col.MakeView());
                has_transient_dict_key = true;
            }
        } else if (col.IsIndexedStoreRef() &&
                   (fused_expr_or_null != nullptr || nonkey_col[c] != 0u ||
                    !col.CanUseIndexedFlexStr())) {
            mat_holders[c] = MaterializeStoreRefToFlatOnGpu(col, state.device_id);
            eff_cols[c] = &mat_holders[c];
            work_views.push_back(mat_holders[c].MakeView());
        } else {
            eff_cols[c] = &col;
            work_views.push_back(col.MakeViewAllowIndexed());
        }
    }
    std::vector<TenzzaAggSpec> eff_agg_specs = agg_specs;
    std::vector<TenzzaAggExtSpec> nested_ext_specs;
    std::vector<LogicalType> eff_out_agg_types = out_agg_types;
    std::vector<TenzzaDType> eff_out_agg_dtypes = out_agg_dtypes;
    std::vector<int32_t> nested_agg_orig_col(agg_specs.size(), -1);
    bool use_nested_ext_agg = false;
    DeviceColumn nested_row_id_holder;
    for (size_t a = 0u; a < eff_agg_specs.size(); ++a) {
        const uint32_t vc = eff_agg_specs[a].value_col_idx;
        if ((eff_agg_specs[a].agg_op == TENZZA_AGG_OP_MIN ||
             eff_agg_specs[a].agg_op == TENZZA_AGG_OP_MAX) &&
            vc < encoded_nested_col.size() && encoded_nested_col[vc] != 0u) {
            use_nested_ext_agg = true;
            nested_agg_orig_col[a] = static_cast<int32_t>(vc);
        }
    }
    if (use_nested_ext_agg) {
        if (fused_expr_or_null != nullptr || !api.HasGroupedAggExt()) {
            throw NotImplementedException("Nested MIN/MAX requires extended GPU aggregation API");
        }
        nested_row_id_holder = BuildRowIdI32ColumnOnGpu(work_table.row_count, state.device_id);
        const uint32_t row_id_col_idx = static_cast<uint32_t>(work_views.size());
        work_views.push_back(nested_row_id_holder.MakeView());
        eff_cols.push_back(&nested_row_id_holder);
        nested_ext_specs.resize(eff_agg_specs.size());
        for (size_t a = 0u; a < eff_agg_specs.size(); ++a) {
            std::memset(&nested_ext_specs[a], 0, sizeof(TenzzaAggExtSpec));
            nested_ext_specs[a].order_col_idx = std::numeric_limits<uint32_t>::max();
            if (nested_agg_orig_col[a] >= 0) {
                nested_ext_specs[a].order_col_idx = static_cast<uint32_t>(nested_agg_orig_col[a]);
                eff_agg_specs[a].agg_op = (eff_agg_specs[a].agg_op == TENZZA_AGG_OP_MIN)
                                              ? TENZZA_AGG_OP_ARG_MIN
                                              : TENZZA_AGG_OP_ARG_MAX;
                eff_agg_specs[a].value_col_idx = row_id_col_idx;
                eff_out_agg_types[a] = LogicalType::INTEGER;
                eff_out_agg_dtypes[a] = TENZZA_DTYPE_I32;
            }
        }
    }

    // AC-M4.5: When specializations are disabled, route even ungrouped aggregates through
    // Tier-1 general A4_GLOBAL_HASH via a 1-value constant INT32 key (since tenzza_agg_eval
    // restricts num_keys==0 exclusively to A0_TREE_RLE), and force grouped aggs onto A4/A5.
    const bool use_dummy_a4_ungrouped =
        state.disable_specializations && key_specs.empty() && work_table.row_count > 0ULL &&
        fused_expr_or_null == nullptr;
    DeviceColumn dummy_ungrouped_key_col;
    std::vector<TenzzaAggKeySpec> eff_key_specs = key_specs;
    if (use_dummy_a4_ungrouped) {
        dummy_ungrouped_key_col = MakeConstantColumnOnGpu(
            Value::INTEGER(0), LogicalType::INTEGER, work_table.row_count, state.device_id);
        const uint32_t dummy_col_idx = static_cast<uint32_t>(work_views.size());
        work_views.push_back(dummy_ungrouped_key_col.MakeView());
        eff_cols.push_back(&dummy_ungrouped_key_col);
        TenzzaAggKeySpec dks;
        std::memset(&dks, 0, sizeof(dks));
        dks.col_idx = dummy_col_idx;
        eff_key_specs.push_back(dks);
    }

    TenzzaTableDesc work_desc;
    std::memset(&work_desc, 0, sizeof(work_desc));
    work_desc.num_cols = static_cast<uint32_t>(work_views.size());
    work_desc.row_count = work_table.row_count;
    work_desc.cols = work_views.empty() ? nullptr : &work_views[0];

    int32_t eff_variant_hint = variant_hint;
    if (use_dummy_a4_ungrouped) {
        eff_variant_hint = TENZZA_AGG_VARIANT_A4_GLOBAL_HASH;
    } else if (eff_key_specs.empty()) {
        if (eff_variant_hint != TENZZA_AGG_VARIANT_AUTO &&
            eff_variant_hint != TENZZA_AGG_VARIANT_A0_TREE_RLE) {
            eff_variant_hint = TENZZA_AGG_VARIANT_AUTO;
        }
    } else if (state.disable_specializations && !eff_key_specs.empty()) {
        if (eff_variant_hint != TENZZA_AGG_VARIANT_A4_GLOBAL_HASH &&
            eff_variant_hint != TENZZA_AGG_VARIANT_A5_RADIX_PARTITIONED) {
            const bool prefer_a5 =
                (opts.estimated_ndv >= 2000000ULL) ||
                (opts.estimated_ndv == 0ULL && work_table.row_count >= 8000000ULL);
            eff_variant_hint = prefer_a5 ? TENZZA_AGG_VARIANT_A5_RADIX_PARTITIONED
                                         : TENZZA_AGG_VARIANT_A4_GLOBAL_HASH;
        }
    }
    const bool eff_has_limit = opts.has_limit && !state.disable_specializations;

    TenzzaAggPlanDesc plan;
    std::memset(&plan, 0, sizeof(plan));
    plan.variant_hint = eff_variant_hint;
    plan.num_keys = static_cast<uint32_t>(eff_key_specs.size());
    plan.num_aggs = static_cast<uint32_t>(agg_specs.size());
    plan.has_limit = eff_has_limit ? 1u : 0u;
    plan.limit_k = eff_has_limit ? opts.limit_k : 0ULL;
    plan.offset_m = eff_has_limit ? opts.offset_m : 0ULL;
    plan.order_by_agg_idx = eff_has_limit ? opts.order_by_agg_idx
                                          : std::numeric_limits<uint32_t>::max();
    plan.order_desc = (eff_has_limit && opts.order_desc) ? 1u : 0u;
    plan._pad[0] = eff_has_limit ? opts.sec_tiebreak_flags : 0u;
    plan._pad[1] = eff_has_limit ? opts.sec_tiebreak_key_idx : 0u;
    plan.d_global_filter_bitmask_or_null =
        work_table.has_filter_bitmask ? work_table.filter_bitmask.As<uint64_t>() : nullptr;
    plan.keys = eff_key_specs.empty() ? nullptr : &eff_key_specs[0];
    plan.aggs = eff_agg_specs.empty() ? nullptr : &eff_agg_specs[0];

    const uint64_t eff_input_rows =
        (work_table.has_filter_bitmask && work_table.has_filter_surviving_count &&
         work_table.filter_surviving_count <= work_table.row_count)
            ? work_table.filter_surviving_count
            : work_table.row_count;
    const uint64_t max_possible_groups =
        (plan.num_keys == 0u || use_dummy_a4_ungrouped) ? 1ULL
                                                        : std::max<uint64_t>(1ULL, eff_input_rows);
    const bool limit_bounds_output =
        eff_has_limit && opts.limit_k > 0ULL &&
        (eff_variant_hint == TENZZA_AGG_VARIANT_AUTO ||
         eff_variant_hint == TENZZA_AGG_VARIANT_A7_BLOOM_TOPK ||
         eff_variant_hint == TENZZA_AGG_VARIANT_A8_UNORDERED_LIMIT);

    bool any_encoded_nested_key = false;
    bool all_fixed_out = true;
    uint64_t out_bpg = 0ULL;
    for (uint32_t k = 0u; k < plan.num_keys; ++k) {
        if (k < key_specs.size() && key_specs[k].col_idx < encoded_nested_col.size() &&
            encoded_nested_col[key_specs[k].col_idx] != 0u) {
            any_encoded_nested_key = true;
        }
        if (materialize_keys) {
            const bool has_inline_k =
                (fused_expr_or_null != nullptr && fused_expr_or_null->key_progs_or_null != nullptr &&
                 fused_expr_or_null->key_progs_or_null[k] != nullptr);
            const TenzzaDType kdt =
                has_inline_k
                    ? ((fused_key_dtypes_or_null != nullptr && k < fused_key_dtypes_or_null->size())
                           ? (*fused_key_dtypes_or_null)[k]
                           : static_cast<TenzzaDType>(
                                 fused_expr_or_null->key_progs_or_null[k]->output_dtype))
                    : eff_cols[eff_key_specs[k].col_idx]->dtype;
            if (kdt == TENZZA_DTYPE_VARCHAR || IsNativeNestedDType(kdt)) all_fixed_out = false;
            out_bpg += ops_detail::EstimateFixedDTypeOutBytes(kdt);
        }
    }
    for (uint32_t a = 0u; a < plan.num_aggs; ++a) {
        const TenzzaDType adt = eff_out_agg_dtypes[a];
        if (adt == TENZZA_DTYPE_VARCHAR || IsNativeNestedDType(adt)) all_fixed_out = false;
        out_bpg += ops_detail::EstimateFixedDTypeOutBytes(adt);
    }
    const bool need_rep_ids = !materialize_keys || any_encoded_nested_key;
    if (need_rep_ids) out_bpg += sizeof(uint32_t);

    uint64_t cap_groups = 1ULL;
    if (plan.num_keys == 0u || use_dummy_a4_ungrouped) {
        cap_groups = 1ULL;
    } else if (limit_bounds_output) {
        cap_groups = std::min<uint64_t>(max_possible_groups, opts.limit_k);
    } else {
        const uint64_t default_cap =
            (eff_input_rows >= 10000000ULL && all_fixed_out)
                ? 6291456ULL
                : ((eff_input_rows >= 2000000ULL) ? 4194304ULL : 1048576ULL);
        cap_groups = ops_detail::ComputeSafeHighCardGroupCap(
            state.device_id, eff_input_rows, opts.estimated_ndv, eff_has_limit, plan.num_keys,
            plan.num_aggs, all_fixed_out, out_bpg, default_cap, 64ULL);
    }
    if (plan.num_keys > 0u && !use_dummy_a4_ungrouped && eff_input_rows >= 262144ULL &&
        plan.partition_bits == 0u) {
        const GpuHardwareCostProfile hw = QueryGpuHardwareCostProfile(state.device_id);
        if (hw.unified_memory || hw.l2_cache_bytes <= (32ULL << 20)) {
            const uint64_t est_g = (opts.estimated_ndv > 0ULL) ? opts.estimated_ndv : cap_groups;
            const uint32_t slot_b = static_cast<uint32_t>(std::max<uint64_t>(24ULL, out_bpg + 16ULL));
            if (ShouldUseL2RadixAgg(hw, est_g, slot_b)) {
                plan.partition_bits = SelectAdaptiveL2RadixPartBits(hw, est_g, slot_b, 4u, 8u);
            }
        }
    }

    const uint64_t kMaxFlatVarcharCap = 0xF0000000ULL;
    const uint64_t kInitVarcharCap = 256ULL << 20;
    uint64_t varchar_out_boost = 1ULL;
    bool saw_any_out_varchar = false;
    for (int attempt = 0; attempt < 24; ++attempt) {
        if (attempt > 0) {
            plan.ndv_hint = cap_groups;
        } else if (opts.estimated_ndv > 0ULL) {
            plan.ndv_hint = std::min<uint64_t>(max_possible_groups, opts.estimated_ndv);
        } else {
            plan.ndv_hint = 0ULL;
        }
        if (need_rep_ids) {
            d_rep_row_ids_out.Allocate(cap_groups * sizeof(uint32_t), state.device_id);
        } else {
            d_rep_row_ids_out.Reset();
        }

        auto compute_varchar_out_cap = [&](const DeviceColumn *src_col_or_null,
                                           uint64_t explicit_cap) -> uint64_t {
            const bool src_has_exact =
                (src_col_or_null != nullptr && !src_col_or_null->IsStoreRef() &&
                 src_col_or_null->byte_count > 0ULL);
            const uint64_t base_per_group = 128ULL;
            uint64_t est = (cap_groups <= kMaxFlatVarcharCap / base_per_group)
                               ? std::max<uint64_t>(1048576ULL, cap_groups * base_per_group)
                               : kMaxFlatVarcharCap;
            const uint64_t boost_cap =
                (varchar_out_boost <= kMaxFlatVarcharCap / kInitVarcharCap)
                    ? (kInitVarcharCap * varchar_out_boost)
                    : kMaxFlatVarcharCap;
            if (varchar_out_boost == 1ULL) {
                if (est > kInitVarcharCap) {
                    est = kInitVarcharCap;
                }
            } else {
                const uint64_t scaled = (est <= kMaxFlatVarcharCap / varchar_out_boost)
                                            ? (est * varchar_out_boost)
                                            : kMaxFlatVarcharCap;
                est = std::min<uint64_t>(scaled, boost_cap);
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
        std::vector<TenzzaColumnView> out_key_views;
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
                    const TenzzaDType kdt =
                        (fused_key_dtypes_or_null != nullptr &&
                         k < fused_key_dtypes_or_null->size())
                            ? (*fused_key_dtypes_or_null)[k]
                            : static_cast<TenzzaDType>(
                                  fused_expr_or_null->key_progs_or_null[k]->output_dtype);
                    out_key_cols.push_back(AllocateDeviceColumn(kltype, kdt, cap_groups, 0ULL, true,
                                                                state.device_id));
                    out_key_views.push_back(out_key_cols.back().MakeMutableView());
                    continue;
                }
                const DeviceColumn &src_k = *eff_cols[eff_key_specs[k].col_idx];
                uint64_t vcap = 0ULL;
                if (src_k.dtype == TENZZA_DTYPE_VARCHAR) {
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
        std::vector<TenzzaColumnView> out_agg_views;
        out_agg_cols.reserve(plan.num_aggs);
        out_agg_views.reserve(plan.num_aggs);
        for (uint32_t a = 0u; a < plan.num_aggs; ++a) {
            uint64_t avcap = 0ULL;
            if (eff_out_agg_dtypes[a] == TENZZA_DTYPE_VARCHAR) {
                any_out_varchar = true;
                const bool has_inline_a =
                    (fused_expr_or_null != nullptr &&
                     fused_expr_or_null->agg_progs_or_null != nullptr &&
                     fused_expr_or_null->agg_progs_or_null[a] != nullptr);
                const DeviceColumn *src_a =
                    (!has_inline_a && eff_agg_specs[a].agg_op != TENZZA_AGG_OP_COUNT_STAR &&
                     eff_agg_specs[a].value_col_idx < eff_cols.size())
                        ? eff_cols[eff_agg_specs[a].value_col_idx]
                        : nullptr;
                avcap = compute_varchar_out_cap(src_a, out_agg_varchar_caps[a]);
                if (avcap > max_vcap_allocated) {
                    max_vcap_allocated = avcap;
                }
            }
            out_agg_cols.push_back(AllocateDeviceColumn(eff_out_agg_types[a], eff_out_agg_dtypes[a],
                                                        cap_groups, avcap, true,
                                                        state.device_id));
            out_agg_views.push_back(out_agg_cols.back().MakeMutableView());
        }

        std::memset(&final_res, 0, sizeof(final_res));
        final_res.capacity_groups = cap_groups;
        final_res.d_rep_row_ids_out = need_rep_ids ? d_rep_row_ids_out.As<uint32_t>() : nullptr;
        final_res.out_key_cols = out_key_views.empty() ? nullptr : &out_key_views[0];
        final_res.out_agg_cols = out_agg_views.empty() ? nullptr : &out_agg_views[0];

        const int32_t rc =
            use_nested_ext_agg
                ? api.agg_eval_ext(&work_desc, &plan, &nested_ext_specs[0], &final_res,
                                   state.device_id)
                : ((fused_expr_or_null != nullptr)
                       ? api.agg_eval_fused(&work_desc, &plan, fused_expr_or_null, &final_res,
                                            state.device_id)
                       : api.agg_eval(&work_desc, &plan, &final_res, state.device_id));
        if (any_out_varchar) {
            saw_any_out_varchar = true;
        }
        if (rc == TENZZA_AGG_ERR_BUFFER_TOO_SMALL) {
            const bool varchar_shortage =
                any_out_varchar &&
                ((final_res.out_num_groups > 0ULL && final_res.out_num_groups <= cap_groups) ||
                 limit_bounds_output);
            if (varchar_shortage) {
                if (max_vcap_allocated < kMaxFlatVarcharCap && varchar_out_boost < 4096ULL) {
                    varchar_out_boost *= 2ULL;
                    continue;
                }
                throw FlatVarcharOverflowException(
                    "NATIVE_PLAN_UNAVAILABLE: grouped aggregation flat VARCHAR output exceeded 32-bit capacity");
            }
            uint64_t next_cap = std::max<uint64_t>(cap_groups * 2ULL, final_res.out_num_groups);
            if (next_cap <= cap_groups) {
                next_cap = cap_groups + 1024ULL;
            }
            if (next_cap > max_possible_groups && max_possible_groups > cap_groups) {
                next_cap = max_possible_groups;
            }
            if (next_cap <= cap_groups) {
                if (any_out_varchar) {
                    throw FlatVarcharOverflowException(
                        "NATIVE_PLAN_UNAVAILABLE: grouped aggregation flat VARCHAR output buffer too small");
                }
                ThrowOnAggStatus(rc);
            }
            cap_groups = next_cap;
            continue;
        }
        if (rc == TENZZA_AGG_ERR_UNSUPPORTED && has_transient_dict_key) {
            for (size_t c = 0; c < work_table.columns.size(); ++c) {
                if (eff_cols[c] != nullptr && eff_cols[c]->IsTransientDict()) {
                    mat_holders[c] =
                        MaterializeTransientDictToFlatOnGpu(*eff_cols[c], state.device_id);
                    eff_cols[c] = &mat_holders[c];
                    work_views[c] = mat_holders[c].MakeView();
                }
            }
            has_transient_dict_key = false;
            continue;
        }
        if (rc == TENZZA_AGG_ERR_UNSUPPORTED &&
            plan.variant_hint == TENZZA_AGG_VARIANT_L2_RADIX &&
            state.forced_variant.empty()) {
            plan.variant_hint = TENZZA_AGG_VARIANT_AUTO;
            continue;
        }
        if (rc == TENZZA_AGG_ERR_UNSUPPORTED && unsupported_out != nullptr) {
            *unsupported_out = true;
            return;
        }
        if (rc != TENZZA_AGG_OK) {
            ThrowOnAggStatus(rc);
        }

        const uint64_t out_n = final_res.out_num_groups;
        if (use_dummy_a4_ungrouped) {
            out_key_cols.clear();
            if (out_n == 0ULL) {
                final_res.out_num_groups = 1ULL;
                for (size_t a = 0; a < out_agg_cols.size(); ++a) {
                    const int32_t op = eff_agg_specs[a].agg_op;
                    if (op == TENZZA_AGG_OP_COUNT_STAR || op == TENZZA_AGG_OP_COUNT ||
                        op == TENZZA_AGG_OP_COUNT_DISTINCT) {
                        out_agg_cols[a] = MakeConstantColumnOnGpu(
                            Value::BIGINT(0), eff_out_agg_types[a], 1ULL, state.device_id);
                    } else if (IsNativeNestedDType(out_agg_dtypes[a])) {
                        out_agg_cols[a] = MakeAllNullNativeNestedColumnOnGpu(
                            out_agg_types[a], 1ULL, state.device_id);
                    } else {
                        out_agg_cols[a] =
                            MakeAllNullColumnOnGpu(out_agg_types[a], 1ULL, state.device_id);
                    }
                }
            } else {
                for (size_t a = 0; a < out_agg_cols.size(); ++a) {
                    out_agg_cols[a].row_count = out_n;
                    out_agg_cols[a].byte_count = out_agg_views[a].byte_count;
                    out_agg_cols[a].has_nulls = (out_agg_views[a].has_nulls != 0u);
                    if (use_nested_ext_agg && a < nested_agg_orig_col.size() &&
                        nested_agg_orig_col[a] >= 0) {
                        const uint32_t orig_c = static_cast<uint32_t>(nested_agg_orig_col[a]);
                        out_agg_cols[a] = GatherNestedAggWinnerOnGpu(
                            state, work_table.columns[orig_c], out_agg_cols[a], out_n);
                        continue;
                    }
                    if (out_agg_cols[a].dtype == TENZZA_DTYPE_VARCHAR) {
                        EnsureVarcharLengthsOnGpu(out_agg_cols[a], state.device_id);
                    }
                }
            }
            if (state.profiler != nullptr) {
                state.profiler->RecordNdvOnActiveNode(1ULL, 1ULL);
            }
            state.RecordVariant("agg.a4_global_hash", "grouped_aggregate_scan");
            state.RecordKernelLaunch(1ULL);
            return;
        }
        for (size_t k = 0; k < out_key_cols.size(); ++k) {
            if (k < key_specs.size() && key_specs[k].col_idx < encoded_nested_col.size() &&
                encoded_nested_col[key_specs[k].col_idx] != 0u) {
                const uint32_t cidx = key_specs[k].col_idx;
                out_key_cols[k] = GatherColumn(work_table.columns[cidx],
                                               d_rep_row_ids_out.As<int32_t>(), out_n, false,
                                               state.device_id);
                continue;
            }
            out_key_cols[k].row_count = out_n;
            out_key_cols[k].byte_count = out_key_views[k].byte_count;
            out_key_cols[k].has_nulls = (out_key_views[k].has_nulls != 0u);
            if (out_key_cols[k].dtype == TENZZA_DTYPE_VARCHAR) {
                EnsureVarcharLengthsOnGpu(out_key_cols[k], state.device_id);
            }
        }
        for (size_t a = 0; a < out_agg_cols.size(); ++a) {
            out_agg_cols[a].row_count = out_n;
            out_agg_cols[a].byte_count = out_agg_views[a].byte_count;
            out_agg_cols[a].has_nulls = (out_agg_views[a].has_nulls != 0u);
            if (use_nested_ext_agg && a < nested_agg_orig_col.size() &&
                nested_agg_orig_col[a] >= 0) {
                const uint32_t orig_c = static_cast<uint32_t>(nested_agg_orig_col[a]);
                out_agg_cols[a] = GatherNestedAggWinnerOnGpu(state, work_table.columns[orig_c],
                                                             out_agg_cols[a], out_n);
                continue;
            }
            if (out_agg_cols[a].dtype == TENZZA_DTYPE_VARCHAR) {
                EnsureVarcharLengthsOnGpu(out_agg_cols[a], state.device_id);
            }
        }

        if (state.profiler != nullptr) {
            state.profiler->RecordNdvOnActiveNode(opts.estimated_ndv, out_n);
        }
        if (final_res.spill_triggered != 0u) {
            state.RecordVariant("agg.a2_smem_spill", "grouped_agg_smem_spill");
        }
        if (state.disable_specializations && key_specs.empty()) {
            state.RecordVariant("agg.a4_global_hash", "grouped_aggregate_scan");
        } else {
            state.RecordVariant(AggVariantEnumToId(final_res.executed_variant),
                                AggVariantEnumToFamily(final_res.executed_variant));
        }
        state.RecordKernelLaunch(1ULL);
        return;
    }

    if (saw_any_out_varchar) {
        throw FlatVarcharOverflowException(
            "NATIVE_PLAN_UNAVAILABLE: grouped aggregation flat VARCHAR output exceeded maximum resize attempts");
    }
    throw InternalException("Grouped aggregation exceeded maximum buffer resize attempts");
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

} // namespace ops_detail

namespace {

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

} // namespace

namespace ops_detail {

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

void RecordEmptyGroupedAggVariant(ExecRuntimeState &state,
                                  const GroupedAggExecOptions *override_opts) {
    // Empty input selects no physical implementation. In particular it
    // cannot count as proof that a forced kernel ran.
    if (!state.forced_variant.empty()) return;
    if (state.disable_specializations) {
        state.RecordVariant("agg.a4_global_hash", "grouped_aggregate_scan");
        return;
    }
    if (override_opts != nullptr && override_opts->has_limit &&
        override_opts->order_by_agg_idx != std::numeric_limits<uint32_t>::max()) {
        state.RecordVariant("agg.a7_bloom_topk", "grouped_agg_bloom_topk");
    } else if (override_opts != nullptr && override_opts->has_limit) {
        state.RecordVariant("agg.a8_unordered_limit", "grouped_agg_unordered_limit");
    } else {
        state.RecordVariant("agg.a4_global_hash", "grouped_aggregate_scan");
    }
}

} // namespace ops_detail

DeviceTable DeduplicateTableOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                     const std::vector<idx_t> &key_col_indices) {
    if (input.row_count == 0ULL) {
        DeviceTable empty;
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
            DeviceBuffer d_ids(input.row_count * sizeof(uint32_t), state.device_id);
            uint64_t surv = 0ULL;
            const PrimitivesApiTable &papi = GetPrimitivesApi();
            CheckPrimStatus(papi.select_nonzero(nullptr, input.filter_bitmask.As<uint64_t>(),
                                               input.row_count, d_ids.As<uint32_t>(), &surv,
                                               state.device_id),
                           "DeduplicateTableOnGpu:empty_keys_select_nonzero");
            state.RecordKernelLaunch(1ULL);
            if (surv == 0ULL) {
                DeviceTable empty;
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
            return GatherTable(input, d_ids.As<int32_t>(), 1ULL, false, state.device_id);
        }
        return SliceTable(input, 0ULL, 1ULL, state.device_id);
    }
    DeviceTable keys;
    keys.row_count = input.row_count;
    keys.device_id = state.device_id;
    ShareFilterBitmaskMeta(input, keys);
    for (auto index : key_col_indices) {
        if (index >= input.columns.size()) throw InternalException("Invalid DISTINCT input");
        const auto &col = input.columns[index];
        CheckNonBinaryCollationInTypeOrThrow(col.logical_type);
        keys.columns.push_back(MakeTemporalComparisonKey(state, col));
    }
    if (keys.columns.size() > TENZZA_AGG_MAX_KEYS) {
        auto rank = AssignCompositeGroupIdsHash(state, keys.columns);
        keys.columns.clear();
        keys.columns.push_back(std::move(rank));
    }
    std::vector<TenzzaAggKeySpec> key_specs(keys.columns.size());
    for (size_t i = 0; i < key_specs.size(); ++i) key_specs[i].col_idx = static_cast<uint32_t>(i);

    std::vector<TenzzaAggSpec> agg_specs(1);
    std::memset(&agg_specs[0], 0, sizeof(TenzzaAggSpec));
    agg_specs[0].agg_op = TENZZA_AGG_OP_COUNT_STAR;

    std::vector<LogicalType> agg_types;
    agg_types.push_back(LogicalType::BIGINT);
    std::vector<TenzzaDType> agg_dtypes;
    agg_dtypes.push_back(TENZZA_DTYPE_I64);
    std::vector<uint64_t> agg_vcaps;
    agg_vcaps.push_back(0ULL);

    DeviceBuffer d_rep_row_ids;
    std::vector<DeviceColumn> out_key_cols;
    std::vector<DeviceColumn> out_agg_cols;
    TenzzaAggResultDesc res_desc;
    RunGroupedAggWithRetry(state, keys, key_specs, agg_specs, agg_types, agg_dtypes, agg_vcaps,
                           TENZZA_AGG_VARIANT_AUTO, false, nullptr, d_rep_row_ids, out_key_cols,
                           out_agg_cols, res_desc);

    return GatherTable(input, d_rep_row_ids.As<int32_t>(), res_desc.out_num_groups, false,
                          state.device_id);
}

namespace ops_detail {

DeviceTable ApplyProjectionOnTable(ExecRuntimeState &state, const ExecNode &proj_node,
                                      const DeviceTable &input) {
    if (IsHostBackedTable(input)) {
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
                    return MakeHostBackedTable(state, proj_coll, proj_node.output_bindings);
                }
            }
        }
    }
    DeviceTable out;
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
                DeviceColumn shared = ShareColumn(input.columns[col_idx]);
                shared.logical_type = cr.return_type;
                out.columns.push_back(std::move(shared));
                continue;
            }
        } else if (ecls == ExpressionClass::BOUND_REF) {
            const BoundReferenceExpression &br = e.Cast<BoundReferenceExpression>();
            if (br.index < input.columns.size() &&
                input.columns[br.index].logical_type == br.return_type) {
                CheckNonBinaryCollationOrThrow(e);
                DeviceColumn shared = ShareColumn(input.columns[br.index]);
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
                out.columns.push_back(ShareColumn(out.columns[cit->second]));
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

// M5 Routing Hook B helper: attempts single-pass L2-radix + 64b/256b bitmask COUNT(DISTINCT).
// Returns false on TENZZA_AGG_ERR_UNSUPPORTED (or ineligible inputs) so caller falls back
// cleanly to standard A4/A5 RunGroupedAggWithRetry.
bool TryRunL2RadixBitmaskAggWithRetry(ExecRuntimeState &state, const DeviceTable &work_table,
                                      const std::vector<TenzzaAggKeySpec> &key_specs,
                                      const std::vector<TenzzaAggSpec> &agg_specs,
                                      const std::vector<LogicalType> &out_agg_types,
                                      const std::vector<TenzzaDType> &out_agg_dtypes,
                                      const std::vector<uint64_t> &out_agg_varchar_caps,
                                      const std::vector<TenzzaBitmaskDistinctHint> &hints,
                                      const GroupedAggExecOptions &opts,
                                      DeviceBuffer &d_rep_row_ids_out,
                                      std::vector<DeviceColumn> &out_key_cols,
                                      std::vector<DeviceColumn> &out_agg_cols,
                                      TenzzaAggResultDesc &final_res) {
    if (state.disable_specializations || hints.empty() || work_table.columns.empty() ||
        key_specs.size() > TENZZA_AGG_MAX_KEYS || agg_specs.empty() ||
        agg_specs.size() > TENZZA_AGG_MAX_AGGS) {
        return false;
    }
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    if (!api.HasAggL2RadixBitmask()) {
        return false;
    }

    std::vector<uint8_t> nonkey_col(work_table.columns.size(), 0u);
    for (size_t a = 0u; a < agg_specs.size(); ++a) {
        if (agg_specs[a].value_col_idx < nonkey_col.size()) {
            nonkey_col[agg_specs[a].value_col_idx] = 1u;
        }
    }
    std::vector<DeviceColumn> mat_holders(work_table.columns.size());
    std::vector<const DeviceColumn *> eff_cols(work_table.columns.size(), nullptr);
    std::vector<TenzzaColumnView> work_views;
    work_views.reserve(work_table.columns.size());
    for (size_t c = 0u; c < work_table.columns.size(); ++c) {
        const DeviceColumn &col = work_table.columns[c];
        if (col.IsNativeNested()) {
            return false;
        }
        if (col.IsTransientDict()) {
            if (nonkey_col[c] != 0u) {
                mat_holders[c] = MaterializeTransientDictToFlatOnGpu(col, state.device_id);
                eff_cols[c] = &mat_holders[c];
                work_views.push_back(mat_holders[c].MakeView());
            } else if (!col.dict_is_canonical) {
                mat_holders[c] = CanonicalizeTransientDictOnGpu(col, state.device_id);
                eff_cols[c] = &mat_holders[c];
                work_views.push_back(mat_holders[c].MakeViewAllowIndexed());
            } else {
                eff_cols[c] = &col;
                work_views.push_back(col.MakeViewAllowIndexed());
            }
        } else if (col.IsIndexedStoreRef() && !col.CanUseIndexedFlexStr()) {
            mat_holders[c] = MaterializeStoreRefToFlatOnGpu(col, state.device_id);
            eff_cols[c] = &mat_holders[c];
            work_views.push_back(mat_holders[c].MakeView());
        } else {
            eff_cols[c] = &col;
            work_views.push_back(col.MakeViewAllowIndexed());
        }
    }

    TenzzaTableDesc work_desc;
    std::memset(&work_desc, 0, sizeof(work_desc));
    work_desc.num_cols = static_cast<uint32_t>(work_views.size());
    work_desc.row_count = work_table.row_count;
    work_desc.cols = &work_views[0];

    TenzzaAggPlanDesc plan;
    std::memset(&plan, 0, sizeof(plan));
    plan.variant_hint = TENZZA_AGG_VARIANT_L2_RADIX_BITMASK_DISTINCT;
    plan.num_keys = static_cast<uint32_t>(key_specs.size());
    plan.num_aggs = static_cast<uint32_t>(agg_specs.size());
    plan.order_by_agg_idx = std::numeric_limits<uint32_t>::max();
    plan.d_global_filter_bitmask_or_null =
        work_table.has_filter_bitmask ? work_table.filter_bitmask.As<uint64_t>() : nullptr;
    plan.keys = key_specs.empty() ? nullptr : &key_specs[0];
    plan.aggs = &agg_specs[0];

    const uint64_t eff_input_rows =
        (work_table.has_filter_bitmask && work_table.has_filter_surviving_count &&
         work_table.filter_surviving_count <= work_table.row_count)
            ? work_table.filter_surviving_count
            : work_table.row_count;
    const uint64_t max_possible_groups =
        (plan.num_keys == 0u) ? 1ULL : std::max<uint64_t>(1ULL, eff_input_rows);
    uint64_t cap_groups = 1ULL;
    if (plan.num_keys > 0u) {
        bool all_fixed_bm = true;
        uint64_t bm_bpg = 0ULL;
        for (uint32_t k = 0u; k < plan.num_keys; ++k) {
            const TenzzaDType kdt = eff_cols[key_specs[k].col_idx]->dtype;
            if (kdt == TENZZA_DTYPE_VARCHAR || IsNativeNestedDType(kdt)) all_fixed_bm = false;
            bm_bpg += ops_detail::EstimateFixedDTypeOutBytes(kdt);
        }
        for (uint32_t a = 0u; a < plan.num_aggs; ++a) {
            const TenzzaDType adt = out_agg_dtypes[a];
            if (adt == TENZZA_DTYPE_VARCHAR || IsNativeNestedDType(adt)) all_fixed_bm = false;
            bm_bpg += ops_detail::EstimateFixedDTypeOutBytes(adt);
        }
        const uint64_t bm_default_cap =
            (eff_input_rows >= 10000000ULL && all_fixed_bm)
                ? 6291456ULL
                : ((eff_input_rows >= 2000000ULL) ? 4194304ULL : 1048576ULL);
        cap_groups = ops_detail::ComputeSafeHighCardGroupCap(
            state.device_id, eff_input_rows, opts.estimated_ndv, false, plan.num_keys,
            plan.num_aggs, all_fixed_bm, bm_bpg, bm_default_cap, 64ULL);
        if (eff_input_rows >= 262144ULL && plan.partition_bits == 0u) {
            const GpuHardwareCostProfile hw = QueryGpuHardwareCostProfile(state.device_id);
            if (hw.unified_memory || hw.l2_cache_bytes <= (32ULL << 20)) {
                const uint64_t est_g = (opts.estimated_ndv > 0ULL) ? opts.estimated_ndv : cap_groups;
                const uint32_t slot_b = static_cast<uint32_t>(std::max<uint64_t>(32ULL, bm_bpg + 32ULL));
                plan.partition_bits = SelectAdaptiveL2RadixPartBits(hw, est_g, slot_b, 4u, 8u);
            }
        }
    }

    const uint64_t kMaxFlatVarcharCap = 0xF0000000ULL;
    const uint64_t kInitVarcharCap = 256ULL << 20;
    uint64_t varchar_out_boost = 1ULL;
    for (int attempt = 0; attempt < 16; ++attempt) {
        plan.ndv_hint = (attempt > 0) ? cap_groups
                                      : std::min<uint64_t>(max_possible_groups, opts.estimated_ndv);
        (void)d_rep_row_ids_out;

        bool any_out_varchar = false;
        uint64_t max_vcap_allocated = 0ULL;
        out_key_cols.clear();
        std::vector<TenzzaColumnView> out_key_views;
        out_key_cols.reserve(plan.num_keys);
        out_key_views.reserve(plan.num_keys);
        for (uint32_t k = 0u; k < plan.num_keys; ++k) {
            const DeviceColumn &src_k = *eff_cols[key_specs[k].col_idx];
            uint64_t vcap = 0ULL;
            if (src_k.dtype == TENZZA_DTYPE_VARCHAR) {
                any_out_varchar = true;
                const uint64_t est = std::min<uint64_t>(
                    kMaxFlatVarcharCap,
                    std::max<uint64_t>(1048576ULL, cap_groups * 128ULL * varchar_out_boost));
                vcap = (varchar_out_boost == 1ULL) ? std::min<uint64_t>(est, kInitVarcharCap) : est;
                if (vcap > max_vcap_allocated) max_vcap_allocated = vcap;
            }
            out_key_cols.push_back(AllocateDeviceColumn(src_k.logical_type, src_k.dtype, cap_groups,
                                                        vcap, true, state.device_id));
            out_key_views.push_back(out_key_cols.back().MakeMutableView());
        }

        out_agg_cols.clear();
        std::vector<TenzzaColumnView> out_agg_views;
        out_agg_cols.reserve(plan.num_aggs);
        out_agg_views.reserve(plan.num_aggs);
        for (uint32_t a = 0u; a < plan.num_aggs; ++a) {
            uint64_t avcap = 0ULL;
            if (out_agg_dtypes[a] == TENZZA_DTYPE_VARCHAR) {
                any_out_varchar = true;
                const uint64_t base_vc =
                    (out_agg_varchar_caps[a] > 0ULL) ? out_agg_varchar_caps[a] : 1048576ULL;
                avcap = std::min<uint64_t>(kMaxFlatVarcharCap, base_vc * varchar_out_boost);
                if (avcap > max_vcap_allocated) max_vcap_allocated = avcap;
            }
            out_agg_cols.push_back(AllocateDeviceColumn(out_agg_types[a], out_agg_dtypes[a],
                                                        cap_groups, avcap, true, state.device_id));
            out_agg_views.push_back(out_agg_cols.back().MakeMutableView());
        }

        std::memset(&final_res, 0, sizeof(final_res));
        final_res.capacity_groups = cap_groups;
        final_res.d_rep_row_ids_out = nullptr;
        final_res.out_key_cols = out_key_views.empty() ? nullptr : &out_key_views[0];
        final_res.out_agg_cols = &out_agg_views[0];

        const int32_t rc = api.agg_l2_radix_bitmask_eval(
            &work_desc, &plan, &hints[0], static_cast<uint32_t>(hints.size()), &final_res,
            state.device_id);
        if (rc == TENZZA_AGG_ERR_UNSUPPORTED) {
            out_key_cols.clear();
            out_agg_cols.clear();
            return false;
        }
        if (rc == TENZZA_AGG_ERR_BUFFER_TOO_SMALL) {
            const bool varchar_shortage =
                any_out_varchar && final_res.out_num_groups > 0ULL &&
                final_res.out_num_groups <= cap_groups;
            if (varchar_shortage && max_vcap_allocated < kMaxFlatVarcharCap &&
                varchar_out_boost < 4096ULL) {
                varchar_out_boost *= 4ULL;
                continue;
            }
            uint64_t next_cap = std::max<uint64_t>(cap_groups * 2ULL, final_res.out_num_groups);
            if (next_cap > max_possible_groups && max_possible_groups > cap_groups) {
                next_cap = max_possible_groups;
            }
            if (next_cap <= cap_groups) {
                return false;
            }
            cap_groups = next_cap;
            continue;
        }
        if (rc != TENZZA_AGG_OK) {
            ThrowOnAggStatus(rc);
        }

        const uint64_t out_n = final_res.out_num_groups;
        for (size_t k = 0u; k < out_key_cols.size(); ++k) {
            out_key_cols[k].row_count = out_n;
            out_key_cols[k].byte_count = out_key_views[k].byte_count;
            out_key_cols[k].has_nulls = (out_key_views[k].has_nulls != 0u);
            if (out_key_cols[k].dtype == TENZZA_DTYPE_VARCHAR) {
                EnsureVarcharLengthsOnGpu(out_key_cols[k], state.device_id);
            }
        }
        for (size_t a = 0u; a < out_agg_cols.size(); ++a) {
            out_agg_cols[a].row_count = out_n;
            out_agg_cols[a].byte_count = out_agg_views[a].byte_count;
            out_agg_cols[a].has_nulls = (out_agg_views[a].has_nulls != 0u);
            if (out_agg_cols[a].dtype == TENZZA_DTYPE_VARCHAR) {
                EnsureVarcharLengthsOnGpu(out_agg_cols[a], state.device_id);
            }
        }
        if (state.profiler != nullptr) {
            state.profiler->RecordNdvOnActiveNode(opts.estimated_ndv, out_n);
        }
        const int32_t exec_var =
            (final_res.executed_variant != TENZZA_AGG_VARIANT_AUTO)
                ? final_res.executed_variant
                : static_cast<int32_t>(TENZZA_AGG_VARIANT_L2_RADIX_BITMASK_DISTINCT);
        state.RecordVariant(AggVariantEnumToId(exec_var), AggVariantEnumToFamily(exec_var));
        state.RecordKernelLaunch(1ULL);
        return true;
    }
    return false;
}

// M5 Routing Hook E helper: packs a short VARCHAR column (verified max_len <= 15 or runtime
// h_all_short_out == 1) once into order-preserving 128-bit keys (d_hi, d_lo).
bool TryPackShortStringKey128OnGpu(ExecRuntimeState &state, const DeviceColumn &str_col,
                                   const uint64_t *d_filter_bits_or_null,
                                   DeviceColumn &out_hi_col, DeviceColumn &out_lo_col) {
    if (state.disable_specializations || str_col.dtype != TENZZA_DTYPE_VARCHAR ||
        str_col.row_count == 0ULL || str_col.IsIndexedStoreRef() || str_col.IsTransientDict()) {
        return false;
    }
    const TenzzaStringPackShortKey128AccessorFn pack_fn = GetStringPackShortKey128Fn();
    if (pack_fn == nullptr) {
        return false;
    }
    CheckNonBinaryCollationInTypeOrThrow(str_col.logical_type);
    if (d_filter_bits_or_null == nullptr && !str_col.IsStoreRef() &&
        str_col.byte_count > str_col.row_count * 15ULL) {
        return false;
    }
    DeviceColumn hi_col = AllocateDeviceColumn(LogicalType::UBIGINT, TENZZA_DTYPE_U64,
                                               str_col.row_count, 0ULL, false, state.device_id);
    DeviceColumn lo_col = AllocateDeviceColumn(LogicalType::UBIGINT, TENZZA_DTYPE_U64,
                                               str_col.row_count, 0ULL, false, state.device_id);
    const TenzzaColumnView src_view = str_col.MakeView();
    uint8_t all_short = 0u;
    const int32_t rc = pack_fn(&src_view, d_filter_bits_or_null, hi_col.data.As<uint64_t>(),
                               lo_col.data.As<uint64_t>(), &all_short, state.device_id);
    if (rc != TENZZA_OK || all_short == 0u) {
        return false;
    }
    hi_col.has_nulls = false;
    lo_col.has_nulls = false;
    state.RecordVariant("str.short_key128", "string_short_key128");
    state.RecordKernelLaunch(1ULL);
    out_hi_col = std::move(hi_col);
    out_lo_col = std::move(lo_col);
    return true;
}

} // namespace ops_detail

} // namespace tenzza
} // namespace duckdb
